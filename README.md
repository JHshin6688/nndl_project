# Do MoE Experts Divide Roles on Image Tokens?

We train a small image-captioning model whose decoder contains one MoE layer and ask what the experts do on **image tokens**:

- **Q1** Do experts align with image content (routing-object alignment)?
- **Q2** Do experts also relate to language (part of speech at word positions)?
- **Q3** Are experts interchangeable (swap loss)?
- **Q4** Is the expert that receives an object's patches needed to produce the word that names it?
- **Q5** How does the scope and strength of the balance loss change the answers?

Because the model is trained only to produce captions, any division of labor is measured *under
language supervision*; Q2, Q4 and the caption-quality metrics are there to account for that.

All code lives in [`moe/`](moe/). **Run every command from inside `moe/`**: `feats/`, `runs/`, `logs/`,
`results*/`, `eval_cache/` and `vocab.json` are created relative to the current directory.

## Model

```
COCO image --(squash to 224x224)--> frozen DINO ViT-S/16 --> 196 patch features (384-d)
   --> linear projection + learned position --> [196 image tokens | caption word tokens]
   --> 3-layer transformer decoder, one block's FFN replaced by an 8-expert top-1 MoE
   --> next-word logits at the word positions
```

- Encoder: `vit_small_patch16_224.dino` from `timm`, frozen; features are pre-computed once.
- Decoder: 3 blocks, width 384, 6 heads. The MoE layer is block index `--moe-layer` (0 or 1; we use 1).
  `--moe-layer -1` gives a dense baseline with identical everything else.
- Attention mask: image tokens attend to all image tokens (bidirectional) and never to words; words attend
  to all image tokens and to earlier words. Hence image routing does not depend on the caption.
- MoE: softmax router, top-1 routing, output multiplied by the router probability (`model.py`).
- Loss: `caption cross-entropy + lambda * balance loss` (Switch-style, `n * sum_i f_i P_i`).
  `--balance split` computes it separately over image and word positions and sums the two;
  `--balance pooled` computes it over all positions at once. This choice matters: pooled, the 196 image
  tokens dominate and one expert takes almost all word positions.
  `--balance word` computes it over word positions only, so image routing is left unconstrained (as with
  `lambda = 0`) while word routing gets the same pressure as the word term of `split`.
- Training in fp16 autocast with `GradScaler` (T4 has no bf16).

## Setup

Tested on a GCP VM with one NVIDIA T4 (n1-standard-8, 30 GB RAM, ~200 GB disk), PyTorch 2.9.

```bash
pip install timm                                          # features
pip install pycocotools pycocoevalcap nltk matplotlib     # evaluation (NLTK tagger data is downloaded on first use)
pip install huggingface_hub                               # sharing trained runs (section 4)

mkdir -p ~/coco && cd ~/coco
wget -c http://images.cocodataset.org/zips/train2017.zip \
        http://images.cocodataset.org/zips/val2017.zip \
        http://images.cocodataset.org/annotations/annotations_trainval2017.zip
for f in *.zip; do unzip -q -o "$f"; done        # -> train2017/ val2017/ annotations/
```

Memory note: training loads the train features (~18 GB, float16) into RAM.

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
| `run_all.sh` | Runs all conditions for 3 seeds. |
| `pilot.py` | Quick check on dev: caption NLL, expert load, and NLL increase when the MoE output is removed at image / word positions. |

```bash
# one run
python3 train.py --name lam1e-2_s0 --moe-layer 1 --lam 0.01 --seed 0      # defaults: 4 epochs, batch 256, lr 3e-4

# all conditions (3 seeds x 8 conditions = 24 runs); re-running the same command resumes unfinished runs
tmux new -s train
bash run_all.sh 1                  # argument = MoE layer
```

Conditions in `run_all.sh` (suffix `_s0/_s1/_s2` = seed):

| Run name | MoE | lambda | Balance scope |
|---|---|---|---|
| `dense` | none | - | - |
| `lam0` | yes | 0 | - |
| `lam1e-3`, `lam1e-2` | yes | 1e-3, 1e-2 | split (image and word separately) |
| `pooled1e-3`, `pooled1e-2` | yes | 1e-3, 1e-2 | pooled over all positions |
| `word1e-3`, `word1e-2` | yes | 1e-3, 1e-2 | word positions only (image routing unconstrained) |

Outputs per run: `runs/<name>/ckpt.pt` (model, optimizer, args; overwritten every epoch, so it is the last epoch),
`runs/<name>/best.pt` (model and args of the epoch with the lowest dev NLL),
`runs/<name>/log.jsonl` (dev NLL per epoch), `logs/<name>.log` (full stdout). Failed runs are listed in
`logs/failed.txt`; the script then continues with the next run.

Notes:
- About 11 min/epoch on a T4, so one 4-epoch run is ~45 min and all 24 runs ~18 h.
- 8 epochs overfit: dev NLL is lowest around epoch 4 and rises afterwards, and the rise differs between
  conditions. Use the 4-epoch default so that conditions are compared at similar caption quality.
- Quick pilot of a finished run: `python3 pilot.py runs/<name> [runs/<name2> ...]` (MoE runs only).

## 3. Evaluation

| File | Role |
|---|---|
| `eval_models.py` | Main entry point: caption quality, Q1-Q4 for given runs. |
| `evalkit.py` | Shared code: val data, COCO patch labels, POS tags, model with scoped interventions, k-means baseline. |
| `viz_routing.py` | Routing map and top-9 patches per expert figures. |
| `summarize.py` | Aggregates `results/*.json` into tables (mean +- std over seeds). |

```bash
# first call builds eval_cache/ (patch labels, POS tags) and may download the NLTK tagger
python3 eval_models.py runs/lam1e-2_s0 runs/pooled1e-2_s0 --out results --viz 8
python3 eval_models.py runs/dense_s0 --out results --parts cap          # dense: caption quality only
python3 summarize.py results                                            # -> results/summary.md
```

Options: `--ckpt last|best` (default `last` = `ckpt.pt`; `best` = `best.pt`), `--parts cap,q1,q2,q3,q4` (default all),
`--n-caption-images` (val images for Q2/Q3, default 1000),
`--q4-images`, `--min-share` (experts below this token share are ignored in swap loss, default 0.02),
`--viz N`. Evaluation uses val2017 and can run while training is running (it slows training down a little).

| Part | What it measures |
|---|---|
| `cap` | Greedy decoding on val2017: BLEU-4, CIDEr, mean length, distinct words, object-word recall and hallucination rate (37 COCO classes with word lists). |
| `q1` | Each patch gets the majority COCO label of its pixels (background + 80 classes). Reports IoU(expert, class) and `A = I(E;C)/H(C)`, against baselines: random assignment, 8 spatial zones, k-means on encoder features, k-means on the router input. |
| `q2` | Mutual information between expert and part of speech (current word and next word) at word positions, with shuffled-label baselines, plus how much the current word identity and position explain the routing. |
| `q3` | Swap loss separately for image and word positions: `S = sum_{i!=j} D(i->j) / ((n-1) sum_i D(i->0))`, with full delta matrices. `S` is only reported when removing an expert raises the loss by >= 0.005 nats on average. |
| `q4` | For each class: zero the MoE output on that class's patches and measure the NLL increase of the words naming it and of other nouns, against a random-patch control and an expert-matched control. |

Outputs in `--out`: `<run>.json` (all numbers), `<run>_captions.json` (first 300 generated captions),
`<run>_routing_maps.png`, `<run>_top9.png`, `summary.md`.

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

python3 hub.py push nndl-team-moe/captioning-moe runs/lam1e-2_s0 runs/dense_s0     # or runs/*
python3 hub.py list nndl-team-moe/captioning-moe
python3 hub.py pull nndl-team-moe/captioning-moe lam1e-2_s0 dense_s0               # or --all

HUB_REPO=nndl-team-moe/captioning-moe bash run_all.sh 1                            # upload each run as soon as it finishes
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

## Tests (CPU, synthetic data, no COCO needed)

```bash
python3 smoke_test.py          # training, resume, pilot
python3 smoke_test_eval.py     # evaluation pipeline and intervention checks (uses a stub POS tagger)
python3 smoke_test_hub.py      # push / pull with a local folder standing in for Hugging Face (no network)
```