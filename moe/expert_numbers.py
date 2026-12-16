"""Attention numbers per word position, and expert swap / disable, for every run.

Part 1 (every run, also dense): for each word position and each of the 3 blocks, read the attention weights
(averaged over heads) and describe them with the COCO labels of the 196 patches:
  img    share of the attention on the 196 image patches (the rest is on earlier words)
  conc   number of patches the image attention is spread over, exp(entropy): 1 = one patch, 196 = even
  bg     share of the image attention on background patches (none of the 80 object classes)
  ment   share on patches of the objects that the caption mentions (and that are in the photo)
  tgt    share on the object that the word being produced names (object-word positions only)
  prev   share on the last object mentioned before this position;  next: on the next object to be mentioned
         (at an object-word position, next is that object)
  group  share per object group (background + 12 COCO supercategories)
Part 2 (MoE runs): for every expert i, the loss of every position when (zero) the output of expert i is set to 0,
(second) the positions of expert i are processed by their second-choice expert, (swap) by expert j, for every j.
The attention of the MoE block is computed before the expert, so Part 1 does not change under Part 2.
Run from moe/:  PYTHONPATH=. python3 expert_numbers.py runs/block* runs/dense*   (no runs = only rebuild the tables)"""
import argparse, glob, json, os, re, time, types, numpy as np, torch, torch.nn.functional as F
import evalkit as K
from data import PAD, EOS, MAX_WORDS, build_vocab
from experiments import Val
from model import N_IMG
from objects import find_mentions

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*")
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--out", default="results_num")
ap.add_argument("--images", type=int, default=5000)
ap.add_argument("--per-image", type=int, default=5, help="captions per image")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--no-iv", action="store_true", help="skip Part 2 (swap / disable)")
ap.add_argument("--redo", action="store_true", help="recompute runs that already have a result file")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
N = K.N_EXP
IMG, CONC, BG, MENT, TGT, PREV, NEXT = range(7)       # columns of att[position, block, :]
A_BG, A_MENT, A_TGT, A_PREV, A_NEXT = range(5)        # columns of area[position, :]
ART = "a an the".split()
PREP = ("on in of with at to near by next from under behind over beside down up through into onto across along "
        "around above below between inside outside front").split()
KINDS = ["article", "preposition", "object word", "other word", "<eos>"]
vocab = build_vocab(a.coco, a.feats)
V = np.array(vocab)
cats = json.load(open(f"{a.coco}/annotations/instances_val2017.json"))["categories"]
sup_of = {c["name"]: c["supercategory"] for c in cats}
SUP = ["background"] + sorted(set(sup_of.values()))


# ------------------------------------------------------------------ Part 1 and 2: one result file per run
def moe_forward(self, h, valid):
    """model.MoE.forward at evaluation time, plus self.iv = ("zero", i) | ("second", i) | ("swap", i, j).
    As in evalkit, the output keeps the router weight of the expert that was chosen originally."""
    B, L, d = h.shape
    x = h.reshape(B * L, d)
    top = F.softmax(self.router(x).float(), dim=-1).topk(2, -1)
    e, run, iv = top.indices[:, 0], top.indices[:, 0], self.iv
    self.route, self.top_p = e.reshape(B, L), top.values[:, 0].reshape(B, L)
    if iv and iv[0] == "swap":
        run = torch.where(e == iv[1], torch.full_like(e, iv[2]), e)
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


def collect(run, name):
    model, targs = K.load_model(run, len(vocab), dev, a.ckpt)
    moe, L = model.moe, targs["moe_layer"]
    if moe is not None:
        moe.iv, moe.forward = None, types.MethodType(moe_forward, moe)
    seen = {}
    hooks = [b.register_forward_pre_hook(lambda m, args, k=k: seen.__setitem__(k, args[:2])) for k, b in enumerate(model.blocks)]
    keys = "row pos inp tgt tcls pcls ncls tany loss att grp area expert top_p zero second swap".split()
    out = {k: [] for k in keys}

    def losses(f, inp, tgt, valid):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(f, inp)
        return F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), ignore_index=PAD, reduction="none").view_as(tgt)[valid]

    nan = torch.tensor(float("nan"), device=dev)
    ent = lambda z: torch.exp(-(z * torch.log(z.clamp_min(1e-12))).sum(1))
    for s in range(0, len(items), 250):
        part = torch.arange(s, min(s + 250, len(items)), device=dev)
        tok = val.tokens([val.words[i][j] for i, j in items[s:s + 250]])
        inp, tgt = tok[:, :-1].to(dev), tok[:, 1:].to(dev)
        valid = tgt != PAD
        f = val.get([i for i, _ in items[s:s + 250]]).to(dev).float()
        base = losses(f, inp, tgt, valid)
        it = part[:, None].expand_as(inp)[valid]
        pos = torch.arange(inp.shape[1], device=dev).expand_as(inp)[valid]
        row, tc, pc, nc = item_row[it], TC[it, pos], PC[it, pos], NC[it, pos]
        ar, mm = area[row], MM[it]
        pick = lambda m, c: torch.where(c > 0, m.gather(1, c[:, None])[:, 0], nan)
        att, grp = [], []
        for k, blk in enumerate(model.blocks):
            x, mask = seen[k]
            B, n, d = x.shape
            q, key, _ = blk.qkv(blk.n1(x.float())).reshape(B, n, 3, blk.heads, d // blk.heads).permute(2, 0, 3, 1, 4)
            w = (q[:, :, N_IMG:] @ key.transpose(-1, -2)) / (d // blk.heads) ** 0.5
            w = w.masked_fill(~mask[N_IMG:], float("-inf")).softmax(-1).mean(1)[valid]  # [positions, 196 + words]
            share = w[:, :N_IMG].sum(1)
            p = w[:, :N_IMG] / share[:, None]                                         # over the patches, sums to 1
            m = torch.zeros(len(p), len(names), device=dev).scatter_add_(1, lab_t[row], p)  # per class
            att.append(torch.stack([share, ent(p), m[:, 0], (m * mm).sum(1), pick(m, tc), pick(m, pc), pick(m, nc)], 1))
            grp.append(m @ to_sup)
        new = {"row": row, "pos": pos, "inp": inp[valid], "tgt": tgt[valid], "tcls": tc, "pcls": pc, "ncls": nc,
               "tany": TA[it, pos], "loss": base, "att": torch.stack(att, 1).half(), "grp": torch.stack(grp, 1).half(),
               "area": torch.stack([ar[:, 0], (ar * mm).sum(1), pick(ar, tc), pick(ar, pc), pick(ar, nc)], 1).half()}
        if moe is not None:
            e = moe.route[valid]
            new.update(expert=e, top_p=moe.top_p[valid])
            if not a.no_iv:
                zero, second, swap = (base[:, None].repeat(1, N) for _ in range(3))
                for i in e.unique().tolist():   # an expert without positions in this batch changes nothing
                    for kind, store in (("zero", zero), ("second", second)):
                        moe.iv = (kind, i)
                        store[:, i] = losses(f, inp, tgt, valid)
                    for j in range(N):
                        if j != i:
                            moe.iv = ("swap", i, j)
                            swap[e == i, j] = losses(f, inp, tgt, valid)[e == i]
                moe.iv = None
                new.update(zero=zero, second=second, swap=swap)
        for k, v in new.items():
            out[k].append(v.cpu())
    for h in hooks:
        h.remove()
    np.savez_compressed(f"{a.out}/{name}.npz", moe_layer=L, **{k: torch.cat(v).numpy() for k, v in out.items() if v})


if a.runs:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = Val(a.coco, a.feats, vocab, a.per_image)
    n_img = min(a.images, len(val.ids))
    items = [(i, j) for i in range(n_img) for j in range(len(val.words[i]))]
    labels, _, names = K.patch_labels(a.coco, val.ids)   # [image, 196], 0 = background, 1..80 = object classes
    area_np = np.stack([np.bincount(l, minlength=len(names)) for l in labels[:n_img]]) / N_IMG
    cls_of = {nm: k for k, nm in enumerate(names)}
    W = MAX_WORDS + 1
    TC, PC, NC, TA = (np.zeros((len(items), W), np.int64) for _ in range(4))  # class of the target word / previous / next object
    MM = np.zeros((len(items), len(names)), np.float32)                        # objects mentioned by the caption and in the photo
    for t, (i, j) in enumerate(items):
        ws = val.words[i][j][:MAX_WORDS]
        c = np.zeros(len(ws) + 1, np.int64)
        for nm, idx in find_mentions(ws).items():
            TA[t, idx] = 1
            if area_np[i, cls_of[nm]] > 0:
                c[idx] = cls_of[nm]
                MM[t, cls_of[nm]] = 1
        last = 0
        for p in range(len(c)):
            TC[t, p], PC[t, p] = c[p], last
            last = c[p] or last
        nxt = 0
        for p in range(len(c) - 1, -1, -1):
            nxt = c[p] or nxt
            NC[t, p] = nxt
    TC, PC, NC, TA, MM = (torch.from_numpy(z).to(dev) for z in (TC, PC, NC, TA, MM))
    item_row = torch.tensor([i for i, _ in items], device=dev)
    lab_t = torch.from_numpy(labels[:n_img].astype(np.int64)).to(dev)
    area = torch.from_numpy(area_np.astype(np.float32)).to(dev)
    to_sup = torch.zeros(len(names), len(SUP), device=dev)
    for k, nm in enumerate(names):
        to_sup[k, SUP.index(sup_of[nm]) if k else 0] = 1
    for run in a.runs:
        name, t0 = os.path.basename(os.path.normpath(run)), time.time()
        if os.path.exists(f"{a.out}/{name}.npz") and not a.redo:
            print("have", name, flush=True)
            continue
        with torch.no_grad():
            collect(run, name)
        print("done %s  %.1f min" % (name, (time.time() - t0) / 60), flush=True)


# ------------------------------------------------------------------ tables
rng = np.random.default_rng(0)
stoi = {w: k for k, w in enumerate(vocab)}
art_ids, prep_ids = [stoi[w] for w in ART if w in stoi], [stoi[w] for w in PREP if w in stoi]
mean = lambda x: float(np.nanmean(x)) if len(x) and np.isfinite(x).any() else float("nan")


def within(y, g):
    """Sum of squares of y around the mean of its group."""
    g = np.unique(g, return_inverse=True)[1]
    return float(((y - (np.bincount(g, y) / np.bincount(g))[g]) ** 2).sum())


def one_run(f):
    z = dict(np.load(f))
    name, L, P = os.path.basename(f)[:-4], int(z["moe_layer"]), len(z["loss"])
    att, area, grp = z["att"].astype(np.float32), z["area"].astype(np.float32), z["grp"].astype(np.float32)
    kind = np.full(P, 3)
    kind[np.isin(z["tgt"], art_ids)], kind[np.isin(z["tgt"], prep_ids)] = 0, 1
    kind[z["tany"] > 0], kind[z["tgt"] == EOS] = 2, 4
    noun = z["tcls"] > 0
    r = {"name": name, "cond": re.sub(r"_s\d+$", "", name), "L": L, "P": P, "n_noun": int(noun.sum()),
         "noun": [[mean(att[noun, b, TGT]), mean(att[noun, b, TGT]) / mean(area[noun, A_TGT])] for b in range(3)],
         "noun_area": mean(area[noun, A_TGT]), "views": {}}
    for rb in ([L] if L >= 0 else [0, 1]):   # the block whose attention is read: the MoE block; both for dense
        X = att[:, rb]
        v = r["views"][rb] = {"kinds": [], "experts": []}
        for c in range(len(KINDS)):
            m = kind == c
            v["kinds"].append([m.mean(), mean(X[m, IMG]), mean(X[m, PREV]), mean(area[m, A_PREV]), mean(X[m, NEXT]),
                               mean(area[m, A_NEXT]), mean(1 - X[m, BG] - X[m, MENT]), mean(1 - area[m, A_BG] - area[m, A_MENT]),
                               mean(X[m, BG]), mean(area[m, A_BG]), mean(X[m, CONC])])
    if L < 0:
        return r
    e, inp, X = z["expert"], z["inp"], att[:, L]
    share = np.bincount(e, minlength=N) / P
    cnt = np.zeros((len(V), N))
    np.add.at(cnt, (inp, e), 1)
    r.update(top_share=share.max(), word_decides=cnt.max(1).sum() / P, active=int((share >= 0.01).sum()), add={})
    order0 = np.argsort(inp, kind="stable")
    for col, nm, ac in ((IMG, "img", None), (MENT, "ment", A_MENT), (BG, "bg", A_BG), (CONC, "conc", None)):
        y = X[:, col].astype(np.float64) - (area[:, ac] if ac is not None else 0)   # ment, bg: minus the area share
        w0 = within(y, inp)
        sh = []
        for _ in range(20):   # expert labels shuffled among the positions that have the same input word
            es = np.empty_like(e)
            es[np.lexsort((rng.random(P), inp))] = e[order0]
            sh.append(1 - within(y, inp * N + es) / w0)
        r["add"][nm] = [1 - w0 / float(((y - y.mean()) ** 2).sum()), 1 - within(y, inp * N + e) / w0, float(np.quantile(sh, 0.95))]
    iv = "zero" in z
    if iv:
        ar_ = np.arange(P)
        dz, ds = z["zero"][ar_, e] - z["loss"], z["second"][ar_, e] - z["loss"]
        sw = z["swap"] - z["loss"][:, None]
        dsw = sw.sum(1) / (N - 1)                                   # mean over the 7 other experts (own column is 0)
        ind = (z["zero"].sum(1) - z["zero"][ar_, e]) / (N - 1) - z["loss"]  # another expert switched off
        four = lambda m: [m.mean(), mean(dz[m]), mean(ds[m]), mean(dsw[m]), mean(dsw[m]) / mean(dz[m]) if mean(dz[m]) else float("nan")]
        r["iv"] = four(np.ones(P, bool)) + [mean(ind)]
        lo, hi = np.quantile(X[:, IMG], [1 / 3, 2 / 3])
        main = grp[:, L].argmax(1)
        g = [("word produced: " + KINDS[c], kind == c) for c in range(len(KINDS))]
        g += [("image share: low third", X[:, IMG] <= lo), ("image share: middle third", (X[:, IMG] > lo) & (X[:, IMG] <= hi)),
              ("image share: high third", X[:, IMG] > hi)]
        g += [("most attention on: " + SUP[k], main == k) for k in range(len(SUP))]
        r["iv_groups"] = {nm: four(m) for nm, m in g if m.any()}
    v = r["views"][L]
    for i in np.argsort(-share):
        m = e == i
        if share[i] < 0.005:
            continue
        c = np.bincount(inp[m], minlength=len(V))
        row = {"expert": int(i), "share": share[i], "words": " ".join("%s %.0f%%" % (V[k], 100 * c[k] / m.sum()) for k in np.argsort(-c)[:3] if c[k]),
               "num": [mean(X[m, IMG]), mean(X[m, PREV]), mean(X[m, NEXT]), mean(X[m, BG]), mean(area[m, A_BG]), mean(X[m, CONC])],
               "noun": [int((m & noun).sum()), mean(X[m & noun, TGT]) / mean(area[m & noun, A_TGT]) if (m & noun).any() else float("nan")]}
        if iv:
            best = np.array([mean(sw[m, j]) if j != i else np.inf for j in range(N)])
            row["iv"] = [mean(dz[m]), mean(ds[m]), mean(dsw[m]), mean(dsw[m]) / mean(dz[m]) if mean(dz[m]) else float("nan"),
                         int(best.argmin()), float(best.min())] + [mean(dz[m & (kind == c)]) for c in range(4)]
        v["experts"].append(row)
    return r


def ms(vals, fmt="%.2f"):
    vals = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    return "-" if not len(vals) else (fmt + "±" + fmt) % (vals.mean(), vals.std()) if len(vals) > 1 else fmt % vals[0]


def table(title, head, rows):
    return ["\n### " + title + "\n", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


R = [one_run(f) for f in sorted(glob.glob(f"{a.out}/*.npz"))]
conds = sorted({r["cond"] for r in R})
by = lambda c: [r for r in R if r["cond"] == c]
S, E = [], []
S += table("1. Check of the numbers: positions that produce an object word (object in the photo). att = share of the image "
           "attention on that object, x = att / the object's share of the image area (1 = no more than its area)",
           ["condition", "n", "positions", "area", "block 1 att", "x", "block 2 att", "x", "block 3 att", "x"],
           [[c, len(by(c)), by(c)[0]["n_noun"], ms([r["noun_area"] for r in by(c)])] +
            [ms([r["noun"][b][k] for r in by(c)]) for b in range(3) for k in range(2)] for c in conds])
views = [(c, rb) for c in conds for rb in sorted(by(c)[0]["views"])]
lab = lambda c, rb: c if by(c)[0]["L"] >= 0 else "%s, block %d" % (c, rb + 1)
S += table("2. Attention by the kind of word being produced (attention of the MoE block; dense: block 1 and block 2). "
           "Pairs are attention / area. prev = the last object mentioned before, next = the next object to be mentioned "
           "(at an object-word position: that object), not mentioned = objects in the photo that the caption does not name",
           ["condition", "word produced", "share of positions", "img", "prev object", "next object", "not mentioned", "background", "conc"],
           [[lab(c, rb), KINDS[k], ms([r["views"][rb]["kinds"][k][0] for r in by(c)])] + [ms([r["views"][rb]["kinds"][k][1] for r in by(c)])] +
            ["%s / %s" % (ms([r["views"][rb]["kinds"][k][q] for r in by(c)]), ms([r["views"][rb]["kinds"][k][q + 1] for r in by(c)])) for q in (2, 4, 6, 8)] +
            [ms([r["views"][rb]["kinds"][k][10] for r in by(c)], "%.0f")] for c, rb in views for k in range(len(KINDS))])
moe = [c for c in conds if by(c)[0]["L"] >= 0]
S += table("3. What the expert adds beyond the input word. word = share of the variance of the number explained by the input word; "
           "expert = share of the remaining variance explained by the expert; (95%) = the same with expert labels shuffled within each input word. "
           "ment and bg are taken minus the area share of those patches, so that the photo's content alone gives 0",
           ["condition", "n", "largest expert", "experts over 1%", "input word fixes expert"] + ["%s: %s" % (nm, x) for nm in ("img", "ment", "bg", "conc") for x in ("word", "expert", "(95%)")],
           [[c, len(by(c)), ms([r["top_share"] for r in by(c)]), ms([r["active"] for r in by(c)], "%.1f"), ms([r["word_decides"] for r in by(c)], "%.3f")] +
            [ms([r["add"][nm][k] for r in by(c)], "%.3f") for nm in ("img", "ment", "bg", "conc") for k in range(3)] for c in moe])
ivc = [c for c in moe if all("iv" in r for r in by(c))]
if ivc:
    S += table("4. Swap / disable: loss increase (nats per word) at the positions of the expert that is changed. zero = its output set to 0, "
               "second = sent to the second-choice expert, swap = processed by another expert (mean of the 7), S = swap / zero, "
               "other = loss increase at a position when an expert that is not its own is set to 0",
               ["condition", "n", "zero", "second", "swap", "S", "other"],
               [[c, len(by(c))] + [ms([r["iv"][k] for r in by(c)], "%.3f") for k in (1, 2, 3, 4, 5)] for c in ivc])
    gs = list(dict.fromkeys(g for c in ivc for r in by(c) for g in r["iv_groups"]))
    S += table("5. Swap / disable by group of positions (same columns; share = share of the word positions)",
               ["condition", "group", "share", "zero", "second", "swap", "S"],
               [[c, g] + [ms([r["iv_groups"][g][k] for r in by(c) if g in r["iv_groups"]], "%.3f") for k in range(5)] for c in ivc for g in gs
                if np.mean([r["iv_groups"].get(g, [0])[0] for r in by(c)]) >= 0.02])
f2 = lambda x: "-" if not np.isfinite(x) else "%.2f" % x
E += table("Experts of each run (attention of the MoE block). x = att / area at the object-word positions of the expert",
           ["run", "expert", "share", "top input words", "img", "prev", "next", "bg / area", "conc", "object-word positions", "x"],
           [[r["name"], "E%d" % x["expert"], "%.3f" % x["share"], x["words"]] + [f2(x["num"][k]) for k in range(3)] +
            ["%s / %s" % (f2(x["num"][3]), f2(x["num"][4])), "%.0f" % x["num"][5], x["noun"][0], f2(x["noun"][1])]
            for r in R if r["L"] >= 0 for x in r["views"][r["L"]]["experts"]])
if ivc:
    E += table("Swap / disable per expert: loss increase at its own positions. best = the expert that replaces it at the lowest cost; "
               "the last four columns are zero split by the kind of word being produced",
               ["run", "expert", "share", "zero", "second", "swap", "S", "best", "best swap"] + ["zero: " + k for k in KINDS[:4]],
               [[r["name"], "E%d" % x["expert"], "%.3f" % x["share"]] + [f2(v) for v in x["iv"][:4]] + ["E%d" % x["iv"][4], f2(x["iv"][5])] +
                [f2(v) for v in x["iv"][6:]] for r in R if "iv" in r for x in r["views"][r["L"]]["experts"]])
open(f"{a.out}/summary.md", "w").write("\n".join(S) + "\n")
open(f"{a.out}/per_expert.md", "w").write("\n".join(E) + "\n")
print("\n".join(S))
print("\nwrote %s/summary.md and %s/per_expert.md (tables per expert)" % (a.out, a.out))
