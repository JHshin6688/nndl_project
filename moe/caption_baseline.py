"""Object recall / hallucination over the 80 COCO classes for every model, and the same numbers for the human captions.

Reads the generated captions that caption_metrics.py saved (results_cap5/<run>_captions.json); nothing is generated.
  objects  recall = of the objects that cover at least --min-patches of the 196 patches, the share the caption names;
           hallucination = of the objects the caption names, the share that is not in the photo (COCO instances).
           Words -> classes with objects.find_mentions (80 classes), as in expert_numbers.py and expert_off_captions.py.
           Human: each of the first 5 reference captions of an image is scored on its own, then averaged.
  text     leave one out: human caption k is scored against the other 4 references (k = 0..4, averaged), with
           BLEU-1..4, METEOR, ROUGE-L and CIDEr-D (PTB tokenizer). The models are scored against the same 4-reference
           sets (BLEU, ROUGE-L, CIDEr; no METEOR, to save time), so that the two rows use the same references.
Needs Java. Run from moe/:  PYTHONPATH=. python3 caption_baseline.py     (writes results_base/)"""
import argparse, glob, json, os, re, numpy as np
import evalkit as K
from data import tokenize
from objects import find_mentions

ap = argparse.ArgumentParser()
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--cap", default="results_cap5")
ap.add_argument("--out", default="results_base")
ap.add_argument("--min-patches", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from pycocotools.coco import COCO
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

ids = json.load(open(f"{a.feats}/val_ids.json"))
labels, present, names = K.patch_labels(a.coco, ids)
present = present.copy()
big = np.stack([np.bincount(l, minlength=len(names)) for l in labels]) >= a.min_patches
big[:, 0] = present[:, 0] = False
cls_of = {nm: k for k, nm in enumerate(names)}
row_of = {i: r for r, i in enumerate(ids)}


def objects(rows, word_lists):
    """Totals over captions; rows[c] = image row of caption c."""
    hit = tot = hall = men = 0
    for r, ws in zip(rows, word_lists):
        m = np.zeros(len(names), bool)
        for nm in find_mentions(ws):
            m[cls_of[nm]] = True
        hit, tot = hit + int((big[r] & m).sum()), tot + int(big[r].sum())
        hall, men = hall + int((m & ~present[r]).sum()), men + int(m.sum())
    return {"recall": hit / max(tot, 1), "halluc": hall / max(men, 1), "mentions_per_caption": men / len(rows)}


coco = COCO(f"{a.coco}/annotations/captions_val2017.json")
refs = {i: coco.imgToAnns[i][:5] for i in ids}
assert all(len(v) == 5 for v in refs.values())
tok = PTBTokenizer().tokenize({(i, k): [refs[i][k]] for i in ids for k in range(5)})   # one Java call
gts4 = [{i: [tok[(i, q)][0] for q in range(5) if q != k] for i in ids} for k in range(5)]


def text_scores(res_per_k, meteor=False):
    s = []
    for k in range(5):
        res = res_per_k(k)
        b = Bleu(4).compute_score(gts4[k], res, verbose=0)[0]
        d = {"Bleu_1": b[0], "Bleu_4": b[3], "ROUGE_L": float(Rouge().compute_score(gts4[k], res)[0]),
             "CIDEr": float(Cider().compute_score(gts4[k], res)[0])}
        if meteor:
            d["METEOR"] = float(Meteor().compute_score(gts4[k], res)[0])
        s.append(d)
    return {m: float(np.mean([d[m] for d in s])) for m in s[0]}


out = {}
# human captions
rows = [row_of[i] for i in ids for k in range(5)]
out["human"] = objects(rows, [tokenize(refs[i][k]["caption"]) for i in ids for k in range(5)])
out["human"].update(text_scores(lambda k: {i: [tok[(i, k)][0]] for i in ids}, meteor=True))
print("human", {k: round(v, 4) for k, v in out["human"].items()}, flush=True)
# models
for f in sorted(glob.glob(f"{a.cap}/*_captions.json")):
    name = os.path.basename(f)[:-len("_captions.json")]
    caps = {c["image_id"]: c["caption"] for c in json.load(open(f))}
    assert set(caps) == set(ids), name
    r = objects([row_of[i] for i in ids], [caps[i].split() for i in ids])
    gt = PTBTokenizer().tokenize({i: [{"caption": caps[i]}] for i in ids})
    r.update(text_scores(lambda k: gt))
    out[name] = r
    print(name, {k: round(v, 4) for k, v in r.items()}, flush=True)
json.dump(out, open(f"{a.out}/summary.json", "w"), indent=1)

cols = ["recall", "halluc", "mentions_per_caption", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr"]
groups = {}
for name, r in out.items():
    groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(r)
lines = ["### Objects (80 classes) and text scores against 4 references (leave one out; x 100; mean +- std over seeds)\n",
         "| condition | n | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
for cond, rs in sorted(groups.items(), key=lambda x: (x[0] != "human", x[0])):
    f = lambda k: "-" if any(k not in r for r in rs) else (
        "%.2f±%.2f" % (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs])) if k == "mentions_per_caption"
        else "%.1f±%.1f" % (100 * np.mean([r[k] for r in rs]), 100 * np.std([r[k] for r in rs])))
    lines.append(f"| {cond} | {len(rs)} | " + " | ".join(f(k) for k in cols) + " |")
open(f"{a.out}/summary.md", "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
