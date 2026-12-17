"""Extra numbers for the report, read from the result files that already exist (no model is run).

Reads results_num/<run>.npz (expert_numbers.py) and results_ab/<run>_swap.npz (experiments.py) and writes
results_extra/: <run>.json, summary.md, per_expert.md, swap_matrix.md.

  routing     largest expert share (U_max) and word-level routing purity (P_word: share of positions whose expert
              is the most common expert of their input word, counted on the same positions)
  variance    R = 1 - W(g, e) / W(g): share of the within-group variance of an attention measure that the expert
              explains, for g = input word and g = (input word, position); reference = expert labels shuffled
              within each group (--shuffles times; 95th percentile, maximum, and how many shuffles reach R)
              measures: image share, effective patch count, attention on mentioned objects minus their patch share
              (positions whose caption mentions an object in the photo), target-object attention ratio
              (positions whose next word names an object in the photo)
  groups      loss increase under disabling / second choice / swapping (mean of the 7 other experts) at an expert's
              own positions, split by the kind of the next word, the supercategory of the object it names and the
              image share (thirds)
  per word    image swap: share of positions of a frequent input word whose expert changes (similar / unrelated)
  per expert  share, most common input words, input-word types, mean image share
  swap matrix loss increase at the positions of expert i when expert j processes them

Run from moe/:  python3 report_extras.py   (options: --num results_num --ab results_ab --out results_extra)
"""
import argparse, glob, json, os, re
import numpy as np
from objects import CLASS_WORDS

ap = argparse.ArgumentParser()
ap.add_argument("--num", default="results_num")
ap.add_argument("--ab", default="results_ab")
ap.add_argument("--out", default="results_extra")
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--names", default="eval_cache/val_class_names.json", help="class names in label order (evalkit.patch_labels)")
ap.add_argument("--vocab", default="vocab.json")
ap.add_argument("--shuffles", type=int, default=1000)
ap.add_argument("--words", type=int, default=15, help="frequent input words in the per-word table")
ap.add_argument("--runs", default="", help="only runs whose name contains this text")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

N = 8
IMG, CONC, BG, MENT, TGT = range(5)        # columns of att[position, block, :] in expert_numbers.py
A_BG, A_MENT, A_TGT = range(3)             # columns of area[position, :]
EOS, BOS = 2, 1
vocab = json.load(open(a.vocab))
stoi = {w: k for k, w in enumerate(vocab)}
ART = "a an the".split()
PREP = ("on in of with at to near by next from under behind over beside down up through into onto across along "
        "around above below between inside outside front").split()
OBJ = {w for ws in CLASS_WORDS.values() for w in ws if " " not in w}
TYPES = ["<bos>", "article", "preposition", "object word", "-ing word", "other"]


def word_type(w):
    if w == "<bos>":
        return 0
    if w in ART:
        return 1
    if w in PREP:
        return 2
    if w in OBJ:
        return 3
    if w.endswith("ing") and len(w) > 4:
        return 4
    return 5


INP_TYPE = np.array([word_type(w) for w in vocab])
TGT_KINDS = ["article", "preposition", "object word", "other word", "<eos>"]
names = json.load(open(a.names))
cats = json.load(open(f"{a.coco}/annotations/instances_val2017.json"))["categories"]
sup_of = {c["name"]: c["supercategory"] for c in cats}
SUP = sorted(set(sup_of.values()))
CLS_SUP = np.array([-1] + [SUP.index(sup_of[n]) for n in names[1:]])
rng = np.random.default_rng(0)


def within(y, key, size):
    """Sum of squares of y around the means of the groups in key (integers below size)."""
    s = np.bincount(key, y, minlength=size)
    n = np.bincount(key, minlength=size)
    m = n > 0
    return float((y * y).sum() - (s[m] ** 2 / n[m]).sum())


def variance_share(ys, e, g, shuffles):
    """ys: name -> values at these positions; g: group ids 0..G-1. R for each y, and R with labels shuffled in g."""
    G = int(g.max()) + 1
    order = np.argsort(g, kind="stable")
    w0 = {k: within(y, g, G) for k, y in ys.items()}
    obs = {k: 1 - within(y, g * N + e, G * N) / w0[k] for k, y in ys.items()}
    sh = {k: [] for k in ys}
    for _ in range(shuffles):
        perm = np.argsort(g + rng.random(len(g)))   # positions in group order, random inside each group
        es = np.empty_like(e)
        es[perm] = e[order]
        for k, y in ys.items():
            sh[k].append(1 - within(y, g * N + es, G * N) / w0[k])
    out = {}
    for k in ys:
        s = np.array(sh[k])
        out[k] = {"R": obs[k], "shuffle95": float(np.quantile(s, 0.95)), "shuffle_max": float(s.max()),
                  "shuffles_at_least_R": int((s >= obs[k]).sum()), "shuffles": shuffles, "positions": int(len(e))}
    return out


def one_run(f):
    z = np.load(f)
    if "expert" not in z.files:
        return None
    name, L = os.path.basename(f)[:-4], int(z["moe_layer"])
    e, inp, pos, tgt = (z[k].astype(np.int64) for k in ("expert", "inp", "pos", "tgt"))
    att, area = z["att"][:, L].astype(np.float64), z["area"].astype(np.float64)
    tcls, tany, P = z["tcls"].astype(np.int64), z["tany"], len(e)
    r = {"name": name, "cond": re.sub(r"_s\d+$", "", name), "moe_block": L + 1, "positions": P}
    # routing
    share = np.bincount(e, minlength=N) / P
    cnt = np.zeros((len(vocab), N))
    np.add.at(cnt, (inp, e), 1)
    r["U_max"], r["P_word"] = float(share.max()), float(cnt.max(1).sum() / P)
    r["expert_share"] = share.tolist()
    # variance shares
    img, conc = att[:, IMG], att[:, CONC]
    ment = att[:, MENT] - area[:, A_MENT]
    has_m = area[:, A_MENT] > 0
    t_ok = (tcls > 0) & (area[:, A_TGT] > 0)
    ratio = att[:, TGT] / np.where(t_ok, area[:, A_TGT], 1)
    r["variance"] = {}
    for gname, gfull in (("word", inp), ("word_pos", inp * 64 + pos)):
        g = np.unique(gfull, return_inverse=True)[1]
        v = variance_share({"image_share": img, "effective_patches": conc}, e, g, a.shuffles)
        gm = np.unique(gfull[has_m], return_inverse=True)[1]
        v.update(variance_share({"mentioned_minus_area": ment[has_m]}, e[has_m], gm, a.shuffles))
        gt = np.unique(gfull[t_ok], return_inverse=True)[1]
        v.update(variance_share({"target_ratio": ratio[t_ok]}, e[t_ok], gt, a.shuffles))
        r["variance"][gname] = v
    # interventions by group
    if "zero" in z.files:
        ar = np.arange(P)
        base = z["loss"].astype(np.float64)
        dz, ds = z["zero"][ar, e] - base, z["second"][ar, e] - base
        sw = z["swap"].astype(np.float64) - base[:, None]
        dsw = sw.sum(1) / (N - 1)
        kind = np.full(P, 3)
        kind[np.isin(tgt, [stoi[w] for w in ART if w in stoi])] = 0
        kind[np.isin(tgt, [stoi[w] for w in PREP if w in stoi])] = 1
        kind[tany > 0], kind[tgt == EOS] = 2, 4
        lo, hi = np.quantile(img, [1 / 3, 2 / 3])
        groups = [("all", np.ones(P, bool))]
        groups += [("next word: " + TGT_KINDS[k], kind == k) for k in range(5)]
        groups += [("next object: " + SUP[k], (tcls > 0) & (CLS_SUP[tcls] == k)) for k in range(len(SUP))]
        groups += [("image share: low third", img <= lo), ("image share: middle third", (img > lo) & (img <= hi)),
                   ("image share: high third", img > hi)]
        r["interventions"] = {g: {"share": float(m.mean()), "disable": float(dz[m].mean()), "second": float(ds[m].mean()),
                                  "swap": float(dsw[m].mean())} for g, m in groups if m.sum() >= 200}
        mat = np.full((N, N), np.nan)
        for i in range(N):
            m = e == i
            if m.sum() >= 50:
                mat[i] = sw[m].mean(0)
                mat[i, i] = 0.0
        r["swap_matrix"] = mat.tolist()
    # per expert
    r["experts"] = []
    for i in np.argsort(-share):
        m = e == i
        if not m.any():
            continue
        c = np.bincount(inp[m], minlength=len(vocab))
        t = np.bincount(INP_TYPE[inp[m]], minlength=len(TYPES)) / m.sum()
        r["experts"].append({"expert": int(i), "share": float(share[i]), "image_share": float(img[m].mean()),
                             "top_words": [[vocab[k], float(c[k] / m.sum())] for k in np.argsort(-c)[:5] if c[k]],
                             "input_types": t.tolist()})
    # image swap per input word
    fab = f"{a.ab}/{name}_swap.npz"
    if os.path.exists(fab):
        s = np.load(fab)
        ex, wi = s["pos_expert"].astype(np.int64), s["pos_input_id"].astype(np.int64)
        r["image_swap"] = {"similar": float((ex[:, 0] != ex[:, 1]).mean()), "unrelated": float((ex[:, 0] != ex[:, 2]).mean()),
                           "per_word": {}}
        c2 = np.zeros((len(vocab), N))
        np.add.at(c2, (wi, ex[:, 0]), 1)
        for w in np.bincount(wi, minlength=len(vocab)).argsort()[::-1][:a.words].tolist():
            m = wi == w
            if not m.any():
                continue
            r["image_swap"]["per_word"][vocab[w]] = {"n": int(m.sum()), "purity": float(c2[w].max() / m.sum()),
                                                     "similar": float((ex[m, 0] != ex[m, 1]).mean()),
                                                     "unrelated": float((ex[m, 0] != ex[m, 2]).mean())}
    return r


files = [f for f in sorted(glob.glob(f"{a.num}/*.npz")) if a.runs in os.path.basename(f)]
R = []
for f in files:
    r = one_run(f)
    if r is None:
        continue
    json.dump(r, open(f"{a.out}/{r['name']}.json", "w"), indent=1)
    R.append(r)
    print("done", r["name"], flush=True)


# ------------------------------------------------------------------ tables (mean ± std over seeds)
def ms(v, fmt="%.3f"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    return "-" if not len(v) else (fmt % v[0] if len(v) == 1 else (fmt + "±" + fmt) % (v.mean(), v.std()))


def table(title, head, rows):
    return ["", "### " + title, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(map(str, x)) + " |" for x in rows]


conds = list(dict.fromkeys(r["cond"] for r in R))
by = lambda c: [r for r in R if r["cond"] == c]
S = table("Routing: largest expert share U_max and word-level routing purity P_word", ["condition", "n", "U_max", "P_word"],
          [[c, len(by(c)), ms([r["U_max"] for r in by(c)]), ms([r["P_word"] for r in by(c)])] for c in conds])
MEAS = ["image_share", "effective_patches", "mentioned_minus_area", "target_ratio"]
for gname, gl in (("word_pos", "(input word, position)"), ("word", "input word")):
    S += table(f"Variance share R explained by the expert within {gl} groups; shuffle = expert labels shuffled within the "
               f"groups ({a.shuffles} times): 95th percentile / maximum; k = shuffles with R at least the observed one (summed over seeds)",
               ["condition", "n"] + [f"{m}: {x}" for m in MEAS for x in ("R", "shuffle 95%", "shuffle max", "k")],
               [[c, len(by(c))] + [v for m in MEAS for v in (ms([r["variance"][gname][m]["R"] for r in by(c)]),
                                                             ms([r["variance"][gname][m]["shuffle95"] for r in by(c)]),
                                                             ms([r["variance"][gname][m]["shuffle_max"] for r in by(c)]),
                                                             str(sum(r["variance"][gname][m]["shuffles_at_least_R"] for r in by(c))))]
                for c in conds])
S += table("Positions used per measure (first seed)", ["condition"] + MEAS,
           [[c] + [str(by(c)[0]["variance"]["word_pos"][m]["positions"]) for m in MEAS] for c in conds])
ivc = [c for c in conds if all("interventions" in r for r in by(c))]
gs = list(dict.fromkeys(g for c in ivc for r in by(c) for g in r["interventions"]))
S += table("Loss increase (nats per word) at an expert's own positions, by group of positions",
           ["condition", "group", "share", "disable", "second", "swap"],
           [[c, g] + [ms([r["interventions"][g][k] for r in by(c) if g in r["interventions"]]) for k in ("share", "disable", "second", "swap")]
            for c in ivc for g in gs if any(g in r["interventions"] for r in by(c))])
abc = [c for c in conds if all("image_swap" in r for r in by(c))]
S += table("Image swap: share of positions whose expert changes", ["condition", "n", "similar", "unrelated"],
           [[c, len(by(c)), ms([r["image_swap"]["similar"] for r in by(c)]), ms([r["image_swap"]["unrelated"] for r in by(c)])] for c in abc])
for c in abc:
    ws = list(by(c)[0]["image_swap"]["per_word"])
    S += table(f"Image swap per input word: {c} (purity = share of the word's positions at its most common expert)",
               ["word", "n (first seed)", "purity", "similar", "unrelated"],
               [[w, by(c)[0]["image_swap"]["per_word"][w]["n"]] +
                [ms([r["image_swap"]["per_word"][w][k] for r in by(c) if w in r["image_swap"]["per_word"]]) for k in ("purity", "similar", "unrelated")]
                for w in ws])
open(f"{a.out}/summary.md", "w").write("\n".join(S) + "\n")

E = table("Experts of each run: share, mean image share, most common input words, input-word types",
          ["run", "expert", "share", "image share", "top input words"] + TYPES,
          [[r["name"], "E%d" % x["expert"], "%.3f" % x["share"], "%.2f" % x["image_share"],
            ", ".join("%s %.0f%%" % (w, 100 * p) for w, p in x["top_words"])] + ["%.2f" % t for t in x["input_types"]]
           for r in R for x in r["experts"] if x["share"] >= 0.005])
open(f"{a.out}/per_expert.md", "w").write("\n".join(E) + "\n")
M = []
for r in R:
    if "swap_matrix" in r:
        M += table(f"{r['name']}: loss increase at the positions of expert i (row) when expert j (column) processes them",
                   ["i \\ j"] + ["E%d" % j for j in range(N)],
                   [["E%d (%.3f)" % (i, r["expert_share"][i])] + ["-" if not np.isfinite(v) else "%.2f" % v for v in row]
                    for i, row in enumerate(r["swap_matrix"])])
open(f"{a.out}/swap_matrix.md", "w").write("\n".join(M) + "\n")
print("\n".join(S))
print(f"\nwrote {a.out}/summary.md, per_expert.md, swap_matrix.md")
