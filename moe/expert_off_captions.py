"""Captions written with one expert switched off.

For every MoE run and every expert i, the model writes one caption per val2017 image (greedy decoding, as in
caption_metrics.py) while
  zero    the output of expert i is set to 0 at the positions routed to it, or
  second  the positions routed to expert i are processed by their second-choice expert.
The captions of the same model without any change are the reference (base).
Per condition: BLEU-4, ROUGE-L and CIDEr (standard COCO evaluation code, PTB tokenizer), the share of captions that
differ from the base caption, and object recall / hallucination rate over the 80 COCO classes
(objects.find_mentions), also per object group. Dense runs have no expert and are skipped.
Needs Java (PTB tokenizer). Run from moe/:
    PYTHONPATH=. python3 expert_off_captions.py runs/block*_bal_s*     (no runs = only rebuild the tables)"""
import argparse, glob, json, os, re, time, types, numpy as np, torch, torch.nn.functional as F
import evalkit as K
from data import PAD, build_vocab
from eval_models import generate
from experiments import Val
from objects import find_mentions

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*")
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--out", default="results_off")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--images", type=int, default=0, help="only the first N val images (0 = all)")
ap.add_argument("--kinds", default="zero,second")
ap.add_argument("--min-patches", type=int, default=4, help="an object counts as visible from this many patches")
ap.add_argument("--redo", action="store_true", help="recompute runs that already have a result file")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
N = K.N_EXP
KINDS = [k for k in a.kinds.split(",") if k]
SCORES = ["Bleu_4", "ROUGE_L", "CIDEr"]


def moe_forward(self, h, valid):
    """model.MoE.forward at evaluation time, plus self.iv = ("zero", i) | ("second", i), as in expert_numbers.py.
    The output keeps the router weight of the expert that was chosen originally."""
    B, L, d = h.shape
    x = h.reshape(B * L, d)
    top = F.softmax(self.router(x).float(), dim=-1).topk(2, -1)
    e, run, iv = top.indices[:, 0], top.indices[:, 0], self.iv
    self.route = e.reshape(B, L)
    if iv and iv[0] == "second":
        run = torch.where(e == iv[1], top.indices[:, 1], e)
    out = None
    for i in range(self.n):
        idx = (run == i).nonzero(as_tuple=True)[0]
        if idx.numel():
            y = self.experts[i](x[idx])
            out = y.new_zeros(B * L, d) if out is None else out
            out.index_copy_(0, idx, y)
    out = out * top.values[:, :1].to(out.dtype)
    if iv and iv[0] == "zero":
        out = out.masked_fill((e == iv[1]).unsqueeze(-1), 0)
    return out.reshape(B, L, d)


@torch.no_grad()
def expert_share(model, val, gen, dev, bs=250):
    """Share of the word positions of the base captions that the router gives to each expert."""
    cnt = np.zeros(N)
    for s in range(0, len(gen), bs):
        t = val.tokens(gen[s:s + bs]).to(dev)
        f = torch.from_numpy(np.asarray(val.feats[s:s + bs])).to(dev).float()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            model(f, t[:, :-1])
        cnt += np.bincount(model.moe.route[t[:, 1:] != PAD].cpu().numpy(), minlength=N)
    return (cnt / cnt.sum()).tolist()


def object_scores(gen, base):
    """Recall: of the objects visible in the photo, the share the caption names. Hallucination: of the objects the
    caption names, the share that is not in the photo. Counts per object group are kept for the tables."""
    ment = np.zeros((len(gen), len(names)), bool)
    for r, g in enumerate(gen):
        for nm in find_mentions(g):
            ment[r, cls_of[nm]] = True
    hit, tot, hall, men = (big & ment).sum(0), big.sum(0), (ment & ~present).sum(0), ment.sum(0)
    grp = {s: [int(x[sup_idx == k].sum()) for x in (hit, tot, hall, men)] for k, s in enumerate(SUP)}
    return {"recall": float(hit.sum() / max(tot.sum(), 1)), "halluc": float(hall.sum() / max(men.sum(), 1)),
            "group": grp, "mean_len": float(np.mean([len(g) for g in gen])),
            "changed": float(np.mean([g != b for g, b in zip(gen, base)]))}


if a.runs:
    from pycocotools.coco import COCO
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = build_vocab(a.coco, a.feats)
    val = Val(a.coco, a.feats, vocab, 5)
    val.vocab = vocab
    labels, present, names = K.patch_labels(a.coco, val.ids)   # [image, 196], 0 = background, 1..80 = object classes
    if a.images:
        val.ids, val.feats = val.ids[:a.images], val.feats[:a.images]
    n_img = len(val.ids)
    labels, present = labels[:n_img], present[:n_img].copy()
    big = np.stack([np.bincount(l, minlength=len(names)) for l in labels]) >= a.min_patches
    big[:, 0] = present[:, 0] = False
    cls_of = {nm: k for k, nm in enumerate(names)}
    cats = json.load(open(f"{a.coco}/annotations/instances_val2017.json"))["categories"]
    sup_of = {c["name"]: c["supercategory"] for c in cats}
    SUP = sorted(set(sup_of.values()))
    sup_idx = np.array([-1] + [SUP.index(sup_of[nm]) for nm in names[1:]])
    coco = COCO(f"{a.coco}/annotations/captions_val2017.json")
    gts = PTBTokenizer().tokenize({i: coco.imgToAnns[i] for i in val.ids})  # human captions, tokenized once
    for run in a.runs:
        name, t0 = os.path.basename(os.path.normpath(run)), time.time()
        if os.path.exists(f"{a.out}/{name}.json") and not a.redo:
            print("have", name, flush=True)
            continue
        model, targs = K.load_model(run, len(vocab), dev, a.ckpt)
        if model.moe is None:
            print("no experts, skipped:", name, flush=True)
            continue
        model.moe.iv = None
        model.moe.forward = types.MethodType(moe_forward, model.moe)
        conds = [("base", -1)] + [(k, i) for k in KINDS for i in range(N)]
        gens = []
        for kind, i in conds:
            model.moe.iv = None if kind == "base" else (kind, i)
            gens.append(generate(model, val, dev))
        model.moe.iv = None
        share = expert_share(model, val, gens[0], dev)
        # one tokenizer call for all conditions of the run
        tok = PTBTokenizer().tokenize({(c, r): [{"caption": " ".join(g) if g else "a"}]
                                       for c, gen in enumerate(gens) for r, g in enumerate(gen)})
        res = {"run": name, "ckpt": a.ckpt, "n_images": n_img, "moe_layer": targs.get("moe_layer"),
               "lam": targs.get("lam"), "seed": targs.get("seed"), "share": share, **{k: [] for k in KINDS}}
        for c, ((kind, i), gen) in enumerate(zip(conds, gens)):
            r_ = {val.ids[r]: tok[(c, r)] for r in range(n_img)}
            m = object_scores(gen, gens[0])
            m["Bleu_4"] = float(Bleu(4).compute_score(gts, r_, verbose=0)[0][3])
            m["ROUGE_L"] = float(Rouge().compute_score(gts, r_)[0])
            m["CIDEr"] = float(Cider().compute_score(gts, r_)[0])
            if kind == "base":
                res["base"] = m
            else:
                res[kind].append(m)
        json.dump(res, open(f"{a.out}/{name}.json", "w"), indent=1)
        text = [[" ".join(g) for g in gen] for gen in gens]  # base: one list; zero / second: one list per expert
        json.dump({"image_ids": val.ids, "base": text[0], **{k: [text[c] for c, (kk, _) in enumerate(conds) if kk == k]
                                                             for k in KINDS}}, open(f"{a.out}/{name}_captions.json", "w"))
        print("done %s  CIDEr %.1f  %.1f min" % (name, 100 * res["base"]["CIDEr"], (time.time() - t0) / 60), flush=True)


# ------------------------------------------------------------------ tables
def ms(v, fmt="%.1f"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return "-" if not v else (fmt + "±" + fmt) % (np.mean(v), np.std(v)) if len(v) > 1 else fmt % v[0]


def worst_group(m, base, min_images=50):
    """Object group whose recall falls the most (groups visible in at least min_images photos)."""
    best = None
    for s, (hit, tot, _, _) in m["group"].items():
        if tot >= min_images:
            d = 100 * (hit / tot - base["group"][s][0] / base["group"][s][1])
            if best is None or d < best[1]:
                best = (s, d)
    return "-" if best is None or best[1] >= 0 else "%s %+.1f" % best


runs = [json.load(open(f)) for f in sorted(glob.glob(f"{a.out}/*.json")) if not f.endswith("_captions.json")]
groups = {}
for r in runs:
    groups.setdefault(re.sub(r"_s\d+$", "", r["run"]), []).append(r)
d100 = lambda r, k, i, key: 100 * (r[k][i][key] - r["base"][key])
lines = ["### Captions written with one expert off (val2017, greedy decoding; mean +- std over seeds)\n",
         "base = the model as trained. zero = output of the expert set to 0, second = its positions sent to the "
         "second-choice expert. Each cell first averages over the 8 experts of a run; 'worst' takes the expert with the "
         "largest fall. Scores x 100, changes in points. changed = share of captions that differ from the base caption. "
         "recall = objects visible in the photo that the caption names, halluc. = named objects that are not in the "
         "photo (80 COCO classes).\n",
         "| condition | n | off | CIDEr base | CIDEr change | worst | BLEU-4 change | ROUGE-L change | changed % | recall base | recall change | halluc. base | halluc. change |",
         "|---" * 13 + "|"]
for cond, rs in sorted(groups.items()):
    for k in [k for k in ("zero", "second") if all(r.get(k) for r in rs)]:
        av = lambda key: ms([np.mean([d100(r, k, i, key) for i in range(N)]) for r in rs], "%+.1f")
        lines.append(f"| {cond} | {len(rs)} | {k} | " + " | ".join([
            ms([100 * r["base"]["CIDEr"] for r in rs]), av("CIDEr"),
            ms([min(d100(r, k, i, "CIDEr") for i in range(N)) for r in rs], "%+.1f"), av("Bleu_4"), av("ROUGE_L"),
            ms([100 * np.mean([r[k][i]["changed"] for i in range(N)]) for r in rs]),
            ms([100 * r["base"]["recall"] for r in rs]), av("recall"),
            ms([100 * r["base"]["halluc"] for r in rs]), av("halluc")]) + " |")
open(f"{a.out}/summary.md", "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))

pe = ["### Per expert (share = share of the word positions of the base captions routed to the expert)\n",
      "| run | expert | share % | off | CIDEr change | changed % | recall change | halluc. change | group with the largest recall fall |",
      "|---" * 9 + "|"]
for r in runs:
    for i in np.argsort(r["share"])[::-1]:
        for k in [k for k in ("zero", "second") if r.get(k)]:
            m = r[k][i]
            pe.append("| %s | E%d | %.1f | %s | %+.1f | %.1f | %+.1f | %+.1f | %s |" % (
                r["run"], i, 100 * r["share"][i], k, d100(r, k, i, "CIDEr"), 100 * m["changed"],
                d100(r, k, i, "recall"), d100(r, k, i, "halluc"), worst_group(m, r["base"])))
open(f"{a.out}/per_expert.md", "w").write("\n".join(pe) + "\n")
