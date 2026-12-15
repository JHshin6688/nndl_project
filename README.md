# Do MoE Experts in a Captioning Model Use the Image?

We train a small image-captioning model whose decoder contains one MoE layer at the **word positions**. The
experts process words only, and the image reaches them only through attention. We ask how much, and through
what, the image takes part in which expert handles a word:

- How much does the image decide which expert handles a word? (same caption, other image: `r`)
- When the text is the same, does the expert follow the object in the image? (positions that have read only `<bos> a`: `A`)
- Are the words that need the image handled by particular experts? (object covered in the image: `d - c` per expert)

This repository holds the model, training, sharing of trained runs, the caption-quality and word-position
checks, and these experiments (section 5).

All code lives in [`moe/`](moe/). **Run every command from inside `moe/`**: `feats/`, `runs/`, `logs/`,
`results*/`, `eval_cache/` and `vocab.json` are created relative to the current directory.

## Model

```
COCO image --(squash to 224x224)--> frozen DINO ViT-S/16 --> 196 patch features (384-d)
   --> linear projection + learned position --> [196 image tokens | caption word tokens]
   --> 3-layer transformer decoder; in one block the FFN is split by position type:
         word positions  -> router + 8 experts (top-1 MoE)
         image positions -> one ordinary FFN, no router
   --> next-word logits at the word positions
```

- Encoder: `vit_small_patch16_224.dino` from `timm`, frozen; features are pre-computed once.
- Decoder: 3 blocks, width 384, 6 heads. The split block is `--moe-layer 0` (block 1) or `--moe-layer 1` (block 2).
  `--moe-layer -1` gives a dense baseline with identical everything else.
- Attention mask: image tokens attend to all image tokens (bidirectional) and never to words; words attend
  to all image tokens and to earlier words.
- MoE: softmax router, top-1 routing, output multiplied by the router probability (`model.py`). Only word
  positions reach it. A sample has 196 image tokens and about 11 words, so a router shared by both would be
  trained almost entirely by image tokens; with the split, the 8 experts are trained by words only and the
  picture reaches them only through attention.
- Loss: `caption cross-entropy + lambda * balance loss` (Switch-style, `n * sum_i f_i P_i`, computed over the
  word positions of a batch). `--lam 0` turns the balance loss off.
- Training in fp16 autocast with `GradScaler` (T4 has no bf16).

## Setup

Tested on a GCP VM with one NVIDIA T4 (n1-standard-8, 30 GB RAM, ~200 GB disk), PyTorch 2.9.

```bash
pip install timm                                          # features
pip install pycocotools pycocoevalcap nltk                # evaluation (NLTK tagger data is downloaded on first use)
pip install huggingface_hub                               # sharing trained runs (section 4)

mkdir -p ~/coco && cd ~/coco
wget -c http://images.cocodataset.org/zips/train2017.zip \
        http://images.cocodataset.org/zips/val2017.zip \
        http://images.cocodataset.org/annotations/annotations_trainval2017.zip
for f in *.zip; do unzip -q -o "$f"; done        # -> train2017/ val2017/ annotations/
```

Memory note: training reads the train features (~18 GB, float16) memory-mapped. The machine still needs that
much free RAM for the file cache, but several runs started on the same machine share one copy.

## 1. Data: image features and captions

| File | Role |
|---|---|
| `prepare_features.py` | Runs the frozen DINO encoder over COCO and stores patch features. |
| `data.py` | Word-level tokenizer, vocabulary, train/dev/val splits, batch assembly. |

```bash
python3 prepare_features.py        # writes feats/
```

Outputs in `feats/`: `train.npy` (118,287 x 196 x 384, fp16), `val.npy` (5,000 x 196 x 384), and
`train_ids.json` / `val_ids.json` (image ids in row order).

Design choices that matter when reading results:

- Images are **squashed** to 224x224 (no crop), ImageNet mean/std normalisation, bicubic resize. The
  segmentation masks used in evaluation get the identical squash, so patch labels line up.
- The CLS token is dropped: 14x14 = 196 patch tokens per image. Each patch feature already mixes information
  from other patches (ViT self-attention).
- Captions: lowercase, split on `[a-z0-9]+('[a-z]+)?`, at most 24 words, `<bos> ... <eos>`; vocabulary =
  words with frequency >= 5 in the training split (`vocab.json`, created on first use).
- Every (image, caption) pair is one sample (~5 per image, ~580k for training).
- Splits: **train** = train2017 except the last 2,000 images; **dev** = those last 2,000 images (used for
  pilots and for monitoring the validation loss); **val** = val2017 (used only for final evaluation).

## 2. Training

| File | Role |
|---|---|
| `model.py` | `Captioner` and the `MoE` layer. |
| `train.py` | Trains one run; saves a checkpoint after every epoch, keeps the best epoch, and resumes automatically. |
| `run_all.sh` | Runs the 15 runs of the experiment (2 MoE positions x balance loss on/off x 3 seeds, plus the dense baseline x 3 seeds). |
| `pilot.py` | Quick check on dev: caption NLL, word load per expert, and NLL increase when the MoE output (word positions) or the image FFN output (image positions) is removed. |

```bash
# one run
python3 train.py --name block2_bal_s0 --moe-layer 1 --lam 0.01 --seed 0      # defaults: 4 epochs, batch 256, lr 3e-4

# all 15 runs; re-running the same command resumes unfinished runs
tmux new -s train
bash run_all.sh                    # one after another
JOBS=3 bash run_all.sh             # three at a time on the same GPU
SEEDS="0" bash run_all.sh          # only seed 0 (5 runs)
```

Runs in `run_all.sh` (suffix `_s0/_s1/_s2` = seed):

| Run name | MoE in | `--moe-layer` | Balance loss |
|---|---|---|---|
| `block1_bal` | block 1 | 0 | on, lambda = 0.01 |
| `block1_nobal` | block 1 | 0 | off (lambda = 0) |
| `block2_bal` | block 2 | 1 | on, lambda = 0.01 |
| `block2_nobal` | block 2 | 1 | off (lambda = 0) |
| `dense` | none (dense baseline) | -1 | none |

Outputs per run: `runs/<name>/ckpt.pt` (model, optimizer, args; overwritten every epoch, so it is the last epoch),
`runs/<name>/best.pt` (model and args of the epoch with the lowest dev NLL),
`runs/<name>/log.jsonl` (dev NLL per epoch), `logs/<name>.log` (full output; follow it with
`tail -f logs/<name>.log`). Failed runs are listed in `logs/failed.txt`; the script then continues with the next run.

Notes:
- About 11 min/epoch on a T4 for one run at a time, so one 4-epoch run is ~45 min.
- `JOBS=n` starts n runs at once. They share the GPU, so this only saves time while a single run leaves the
  GPU partly idle: time one run and then two together (`s/it` in the logs, `nvidia-smi`) before choosing n.
- 8 epochs overfit: dev NLL is lowest around epoch 4 and rises afterwards, and the rise differs between
  conditions. Use the 4-epoch default so that conditions are compared at similar caption quality.
- Quick pilot of a finished run: `python3 pilot.py runs/<name> [runs/<name2> ...]` (MoE runs only).

## 3. Evaluation

| File | Role |
|---|---|
| `eval_models.py` | Main entry point: caption quality and the word-position checks for given runs. |
| `evalkit.py` | Shared code: val data, COCO patch labels, POS tags, model with interventions on the MoE layer. |
| `summarize.py` | Aggregates `results/*.json` into tables (mean +- std over seeds). |

```bash
# first call builds eval_cache/ (patch labels, POS tags) and may download the NLTK tagger
python3 eval_models.py runs/block2_bal_s0 runs/block2_nobal_s0 --out results
python3 eval_models.py runs/block2_bal_s0 --out results --parts cap     # caption quality only
python3 summarize.py results                                            # -> results/summary.md
```

Options: `--ckpt last|best` (default `last` = `ckpt.pt`; `best` = `best.pt`), `--parts cap,q2,q3` (default all),
`--n-caption-images` (val images for q2/q3, default 1000),
`--min-share` (experts below this token share are ignored in swap loss, default 0.02).
Evaluation uses val2017 and can run while training is running (it slows training down a little).

| Part | What it measures |
|---|---|
| `cap` | Greedy decoding on val2017: BLEU-4, CIDEr, mean length, distinct words, object-word recall and hallucination rate (37 COCO classes with word lists). |
| `q2` | Mutual information between expert and part of speech (current word and next word) at word positions, with shuffled-label baselines, plus how much the current word identity and position explain the routing. |
| `q3` | Swap loss at word positions: `S = sum_{i!=j} D(i->j) / ((n-1) sum_i D(i->0))`, with full delta matrices. `S` is only reported when removing an expert raises the loss by >= 0.005 nats on average. |

Outputs in `--out`: `<run>.json` (all numbers), `<run>_captions.json` (first 300 generated captions), `summary.md`.

The image positions are not routed, so there is no routing map over image patches. Checkpoints of MoE runs
trained before the split (router shared by image and word positions) do not load into this model.

Caveats when interpreting results:
- When one expert receives almost all word positions, removing the MoE output at word positions mostly measures
  "the FFN is needed", not expert specialisation; compare with the swap loss and expert load.
- Which expert becomes the word expert differs between seeds, so analyse per run and do not pool by expert index.
- POS tags come from NLTK's tagger on lowercase captions and are approximate.

## 4. Sharing trained runs (Hugging Face)

| File | Role |
|---|---|
| `hub.py` | Uploads run folders to one Hugging Face model repository and downloads them again. |

Everyone on the team can then evaluate the same checkpoints without retraining.

```bash
hf auth login                      # once per machine; or: export HF_TOKEN=...  (write access to upload, read access to download)

python3 hub.py push nndl-team-moe/captioning-moe runs/block2_bal_s0 runs/block2_nobal_s0     # or runs/*
python3 hub.py list nndl-team-moe/captioning-moe
python3 hub.py pull nndl-team-moe/captioning-moe block2_bal_s0 block2_nobal_s0               # or --all

HUB_REPO=nndl-team-moe/captioning-moe bash run_all.sh                              # upload each run as soon as it finishes
```

- The team's runs are in `nndl-team-moe/captioning-moe`, a **private** repository of the team organization
  `nndl-team-moe`: you need to be a member of the organization (role `write` to push) before you can push or pull.
- Any other `<owner>/<repo>` works the same way. A repository is created on the first push and is private
  unless `--public` is given.
- Layout: one folder per run with `ckpt.pt` (last epoch), `best.pt` (lowest dev NLL), `log.jsonl` and the
  `vocab.json` the run was trained with. `runs.json` and the repository's `README.md` list every uploaded run
  with its settings, epochs, and last and best dev NLL.
- `pull` puts a run into `runs/<name>/`, where `eval_models.py` and `pilot.py` expect it, and copies its
  `vocab.json` to the current folder if there is none. If the local `vocab.json` differs from the run's, it
  prints a warning: word ids would not match, so evaluate that run with its own vocabulary.
- `--no-last` skips `ckpt.pt` (about three times the size of `best.pt` because of the optimizer state).
- `push --tag v1` tags the current set of runs; `pull --revision v1` and `list --revision v1` read that set
  even after runs are replaced later.
- Pushing a run again replaces its files and its table row. Runs trained before `best.pt` existed are
  uploaded with `ckpt.pt` only.
- The token is read from the login or from `HF_TOKEN`; it is not written anywhere by the code.

## 5. Image swap and occlusion experiments

Question: the experts process words only, and the image reaches them only through attention. How much, and
through what, does the image take part in which expert handles a word?

| File | Role |
|---|---|
| `experiments.py` | Runs the experiments on trained runs, saves every word position and computes the measures. |
| `objects.py` | Word lists that link caption words to the 80 COCO object classes; stop words. |
| `summarize_ab.py` | Aggregates `results_ab/*.json` into tables. |

The experiments feed the true captions of val2017 images to a trained model (nothing is generated) and record,
at every word position, the chosen expert, the router probabilities and the next-word loss. Each caption is run
three times and only the image differs. val2017 is not used in training or in choosing the checkpoint.

```bash
python3 experiments.py runs/block* runs/dense* --out results_ab                      # all runs
python3 experiments.py runs/block1_bal_s0 --out results_ab --parts swap             # one run, one part
python3 summarize_ab.py results_ab                                                  # -> results_ab/summary.md
```

| Measure | Part | What it says | 0 means | Reference |
|---|---|---|---|---|
| `r` | `swap` | How much the image decides which expert handles a word | the text alone decides | dense model + k-means |
| `A` | `swap` (own image) | Whether the expert follows the object in the image when the text is the same | the expert says nothing about the object | experts shuffled across images |
| `d - c` per expert | `occlusion` | Whether the words that need the image are handled by particular experts | covering the object costs no more than the control | standard error over images; expert labels shuffled |

**Image swap** (`swap`): own image | an image with a similar caption | an unrelated image.
- Data: all 5,000 val2017 images, the first 5 captions of each (`--captions-per-image`). Image features come
  from `feats/val.npy`.
- Captions are compared by their content words (stop words removed). Similar = the other image that has the
  caption with the highest Jaccard overlap. Unrelated = a random image none of whose captions shares a content
  word with the caption.
- `r` = share of word positions whose expert differs from the own-image run, divided by the share expected for
  two unrelated assignments (`1 - sum_i u_i v_i`, with `u`, `v` the expert usage of the two runs). 0: the text
  alone decides the expert. 1: the two assignments are as different as unrelated ones. Also reported: the
  increase of the next-word loss.
- Reference from a dense run: it has no experts, so its word-position vectors are taken at the input of the FFN
  of block 1 and of block 2 (the vector a router reads when the MoE sits there), grouped into 8 clusters with
  k-means on the own-image run, and the cluster plays the expert. `r` is computed in the same way. Compare a
  `block1_*` run with `k-means block1` and a `block2_*` run with `k-means block2`.

**Same text, different image** (computed in `swap` from the own-image run): the captions that begin with "a"
followed by a word that names a COCO object which is also marked in the image ("a dog ...").
- At word position 1 of these captions the text read so far is exactly `<bos> a`, and the position predicts
  the object word. The text is the same in all of them, so a different expert can only come from the image.
- `A = I(E; C) / H(C)`, with `E` the expert at that position and `C` the group of the object (the 12 COCO
  supercategories). 0: the expert says nothing about the group. 1: the expert identifies the group.
- Reference: the same number with the experts shuffled across images (1,000 times; mean and 95% point). The
  captions of one image give the same input at this position, so they are not separate observations: the
  number of images is what counts (on val2017: 7,518 positions on 3,043 images). `A` is also given without the
  group person, which holds most of the positions. The summary has the table of expert x object group for
  every run.

**Occlusion** (`occlusion`): own image | a mentioned object covered | the same boxes moved off the object.
- Data: every (image, object class) pair where a caption mentions the class (`objects.py`) and COCO marks it in
  the image. All bounding boxes of the class are covered with gray on the 224 x 224 image before the encoder,
  and the encoder is run again (needs the val2017 images in `--coco`).
- A pair is kept when the boxes cover at most 1/3 of the image (`--max-area`) and can be shifted together to a
  place inside the image where they do not touch the original boxes. That shifted copy is the control. On
  val2017: 8,858 pairs, 2,808 too large, 875 without a control place, 5,175 kept.
- `d` = loss with the object covered minus loss with the own image, `c` = the same for the control; for all
  words, for the words that name the object, and per expert (the expert chosen with the own image).
- How far the experts lie apart in `d - c`: the range (highest minus lowest expert mean) and the standard
  deviation over experts, weighted by their shares; experts with less than 1% of the positions are left out.
- Noise: every expert's `d - c` has a standard error, and the range a 2.5% - 97.5% interval, from drawing the
  images again with replacement (1,000 times; the word positions of an image stay together). Reference: the
  range with the expert labels shuffled across the word positions (1,000 times); positions of one image are
  related, so this is a lower bound of the noise. The `d - c` of a dense run over all words gives the scale.

The replacement images and the features of the covered images do not depend on the model. They are computed on
the first call and kept in `eval_cache/`, so every run is measured on the same samples. `--ckpt best|last`
(default `best`), `--seed` (random choices: unrelated image, place of the control boxes, shuffles, k-means start).

Outputs in `--out`: `<run>_swap.json`, `<run>_occlusion.json` (summary numbers) and `<run>_swap.npz`,
`<run>_occlusion.npz` (one row per word position: token ids, expert, router probabilities and loss in the three
runs; for swap also the object after "a" of every caption; for occlusion also the sample's class, box area and
whether the word names the object). Expert numbers are not comparable between runs, so per-expert results are
reported per run. Dense runs have no experts: they get the loss numbers (how much the loss rises when the image
is swapped or the object is covered) and the k-means reference, whose cluster of every word position is saved
in place of the expert.

## Tests (CPU, synthetic data, no COCO needed)

```bash
python3 smoke_test.py          # training (MoE in block 1 and 2, balance loss on and off, dense), resume, pilot
python3 smoke_test_eval.py     # evaluation pipeline and intervention checks (uses a stub POS tagger)
python3 smoke_test_hub.py      # push / pull with a local folder standing in for Hugging Face (no network)
python3 smoke_test_experiments.py   # the experiments and their measures on fake COCO files, with an encoder without the DINO weights
```