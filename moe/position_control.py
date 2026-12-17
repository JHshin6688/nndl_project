"""Attention numbers per expert with the word position held fixed (reads the npz files of expert_numbers.py).

Image share falls along the caption by itself, so a difference between experts in the image share of the same
input word could come from where in the caption the word stands. Here the expert's contribution is measured
after the input word AND its position are fixed, and compared with expert labels shuffled within the same
(word, position) group.

Run from moe/:  python3 position_control.py results_num/*.npz   (out: results_pos/)
"""
import argparse, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", default="results_pos")
ap.add_argument("--shuffles", type=int, default=20)
ap.add_argument("--words", type=int, default=20, help="most frequent input words kept for the per-word table")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

IMG, CONC, BG, MENT = 0, 1, 2, 3          # columns of att[position, block, :] in expert_numbers.py
A_BG, A_MENT = 0, 1                       # columns of area[position, :]
N = 8
rng = np.random.default_rng(0)


def within(y, g):
    """Sum of squares of y around the mean of its group."""
    g = np.unique(g, return_inverse=True)[1]
    return float(((y - (np.bincount(g, y) / np.bincount(g))[g]) ** 2).sum())


def one_run(f):
    z = np.load(f)
    if "expert" not in z.files:
        return None
    name, L = os.path.basename(f)[:-4], int(z["moe_layer"])
    e, inp, pos = z["expert"].astype(np.int64), z["inp"].astype(np.int64), z["pos"].astype(np.int64)
    att, area = z["att"][:, L].astype(np.float64), z["area"].astype(np.float64)
    P = len(e)
    wp = inp * 64 + pos                                   # group = (input word, position)
    r = {"name": name, "cond": re.sub(r"_s\d+$", "", name), "P": P,
         "pos_decides": 0.0, "img_pos_corr": float(np.corrcoef(att[:, IMG], pos)[0, 1]), "measures": {}}
    # share of positions whose (word, position) group alone fixes the expert
    g = np.unique(wp, return_inverse=True)[1]
    c = np.zeros((g.max() + 1, N))
    np.add.at(c, (g, e), 1)
    r["word_pos_decides"] = float(c.max(1).sum() / P)
    order = np.argsort(wp, kind="stable")
    for col, nm, ac in ((IMG, "img", None), (MENT, "ment", A_MENT), (BG, "bg", A_BG), (CONC, "conc", None)):
        y = att[:, col] - (area[:, ac] if ac is not None else 0)
        ok = np.isfinite(y)
        y_, e_, inp_, wp_ = y[ok], e[ok], inp[ok], wp[ok]
        tot = float(((y_ - y_.mean()) ** 2).sum())
        w_word, w_wp = within(y_, inp_), within(y_, wp_)
        ex_word = 1 - within(y_, inp_ * N + e_) / w_word          # expert beyond the word (as in expert_numbers.py)
        ex_wp = 1 - within(y_, wp_ * N + e_) / w_wp               # expert beyond word and position
        o = np.argsort(wp_, kind="stable")
        sh = []
        for _ in range(a.shuffles):
            es = np.empty_like(e_)
            es[np.lexsort((rng.random(len(e_)), wp_))] = e_[o]
            sh.append(1 - within(y_, wp_ * N + es) / w_wp)
        r["measures"][nm] = {"word": 1 - w_word / tot, "word_pos": 1 - w_wp / tot,
                             "expert_beyond_word": ex_word, "expert_beyond_word_pos": ex_wp,
                             "shuffle95": float(np.quantile(sh, 0.95))}
    # per frequent input word: image share per expert, raw and with the position effect of that word removed
    y = att[:, IMG]
    words = np.bincount(inp).argsort()[::-1][:a.words]
    per = {}
    for w in words.tolist():
        m = inp == w
        yw, pw, ew = y[m], pos[m], e[m]
        pm = np.bincount(pw, yw, minlength=64) / np.maximum(np.bincount(pw, minlength=64), 1)
        res = yw - pm[pw] + yw.mean()                            # image share with this word's position means removed
        per[str(w)] = {"n": int(m.sum()), "experts": {str(k): [int((ew == k).sum()), float(yw[ew == k].mean()), float(res[ew == k].mean()),
                                                                float(pw[ew == k].mean())]
                                                       for k in np.unique(ew).tolist() if (ew == k).sum() >= 0.05 * m.sum()}}
    r["per_word"] = per
    return r


runs = [r for r in (one_run(f) for f in sorted(a.files)) if r is not None]
for r in runs:
    json.dump(r, open(f"{a.out}/{r['name']}.json", "w"), indent=1)
    print("done", r["name"], flush=True)

ms = lambda v, fmt="%.3f": (fmt % np.mean(v)) + ("" if len(v) < 2 else ("±" + fmt % np.std(v)))
conds = list(dict.fromkeys(r["cond"] for r in runs))
lines = ["# Expert beyond the input word, with and without the word position held fixed", "",
         "word = variance share explained by the input word; word+pos = by (input word, position); "
         "expert after word = share of the remaining variance explained by the expert after the word; "
         "expert after word+pos = the same after word and position; (95%) = expert labels shuffled within (word, position). "
         "ment and bg are taken minus the area share of those patches. Mean ± std over seeds.", ""]
hdr = ["condition", "n", "(word,pos) fixes expert"] + [f"{m}: {k}" for m in ("img", "ment", "bg", "conc")
                                                         for k in ("word", "word+pos", "expert after word", "expert after word+pos", "(95%)")]
lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for c in conds:
    rs = [r for r in runs if r["cond"] == c]
    row = [c, str(len(rs)), ms([r["word_pos_decides"] for r in rs])]
    for m in ("img", "ment", "bg", "conc"):
        for k in ("word", "word_pos", "expert_beyond_word", "expert_beyond_word_pos", "shuffle95"):
            row.append(ms([r["measures"][m][k] for r in rs]))
    lines.append("| " + " | ".join(row) + " |")
open(f"{a.out}/summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
