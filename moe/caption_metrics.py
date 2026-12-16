"""Caption quality with the standard COCO caption evaluation (the code behind the COCO evaluation server):
Stanford PTB tokenizer, then BLEU-1..4, METEOR, ROUGE-L, CIDEr-D and SPICE against the five human captions.
Every model writes one caption per val2017 image (greedy decoding, as in eval_models.py).
Needs Java (tokenizer, METEOR, SPICE). Run from moe/:
    PYTHONPATH=. python3 caption_metrics.py runs/block* runs/dense* --out results_cap5"""
import argparse, glob, json, os, re, time, numpy as np, torch
import evalkit as K
from data import build_vocab
from eval_models import generate
from experiments import Val

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*")
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--out", default="results_cap5")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--images", type=int, default=0, help="only the first N val images (0 = all)")
ap.add_argument("--no-spice", action="store_true", help="skip SPICE (the slowest metric)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NAMES = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE"]

if a.runs:
    from pycocotools.coco import COCO
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = build_vocab(a.coco, a.feats)
    val = Val(a.coco, a.feats, vocab, 5)
    val.vocab = vocab
    if a.images:
        val.ids, val.feats = val.ids[:a.images], val.feats[:a.images]
    coco = COCO(f"{a.coco}/annotations/captions_val2017.json")
    gts = PTBTokenizer().tokenize({i: coco.imgToAnns[i] for i in val.ids})  # human captions, tokenized once
    for run in a.runs:
        name, t0 = os.path.basename(os.path.normpath(run)), time.time()
        model, targs = K.load_model(run, len(vocab), dev, a.ckpt)
        gen = generate(model, val, dev)
        caps = [{"image_id": i, "caption": " ".join(g) if g else "a"} for i, g in zip(val.ids, gen)]
        json.dump(caps, open(f"{a.out}/{name}_captions.json", "w"))
        res = PTBTokenizer().tokenize({c["image_id"]: [c] for c in caps})
        scorers = [(Bleu(4), NAMES[:4]), (Meteor, "METEOR"), (Rouge(), "ROUGE_L"), (Cider(), "CIDEr")]
        if not a.no_spice:
            from pycocoevalcap.spice.spice import Spice
            scorers.append((Spice, "SPICE"))
        out = {"run": run, "ckpt": a.ckpt, "n_images": len(caps), "mean_len": float(np.mean([len(g) for g in gen]))}
        for scorer, method in scorers:
            try:  # one metric failing (for example no Java) must not lose the others
                score, _ = (scorer() if isinstance(scorer, type) else scorer).compute_score(gts, res)
            except Exception as err:
                print(f"{name}: {method} failed: {err!r}", flush=True)
                continue
            out.update(dict(zip(method, score)) if isinstance(method, list) else {method: float(score)})
        json.dump(out, open(f"{a.out}/{name}.json", "w"), indent=1)
        print(f"{name}: " + "  ".join(f"{k} {100 * out[k]:.1f}" for k in NAMES if k in out) + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)

# table over everything in the output folder: mean +- std over seeds, times 100 as in the papers
groups = {}
for f in sorted(glob.glob(f"{a.out}/*.json")):
    if not f.endswith("_captions.json"):
        groups.setdefault(re.sub(r"_s\d+$", "", os.path.basename(f)[:-5]), []).append(json.load(open(f)))
cols = ["Bleu_1", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr", "SPICE"]
lines = ["### Caption quality, standard COCO evaluation (val2017, greedy decoding; scores x 100, mean +- std over seeds)\n",
         "| condition | n | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
for cond, rs in sorted(groups.items()):
    cell = lambda k: "-" if any(k not in r for r in rs) else "%.1f±%.1f" % (100 * np.mean([r[k] for r in rs]), 100 * np.std([r[k] for r in rs]))
    lines.append(f"| {cond} | {len(rs)} | " + " | ".join(cell(k) for k in cols) + " |")
open(f"{a.out}/summary.md", "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
