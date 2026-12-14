"""Aggregate results/*.json into per-condition tables (mean +- std over seeds).
usage: python3 summarize.py results [results/summary.md]"""
import glob, json, os, re, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results"
outf = sys.argv[2] if len(sys.argv) > 2 else f"{d}/summary.md"
groups = {}
for f in sorted(glob.glob(f"{d}/*.json")):
    if f.endswith("_captions.json"):
        continue
    r = json.load(open(f))
    if "run" not in r:
        continue
    groups.setdefault(re.sub(r"_s\d+$", "", os.path.basename(f)[:-5]), []).append(r)


def g(r, *path):
    for p in path:
        if r is None or p not in r:
            return None
        r = r[p]
    return r


def cell(rs, *path, fmt="{:.3f}"):
    v = [g(r, *path) for r in rs]
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return (fmt + "±" + fmt).format(np.mean(v), np.std(v)) if len(v) > 1 else fmt.format(v[0])


tables = {
    "Caption quality (val2017, greedy)": [("BLEU-4", ("caption", "bleu4")), ("CIDEr", ("caption", "cider")),
        ("obj recall", ("caption", "object_recall")), ("halluc.", ("caption", "hallucination_rate")),
        ("distinct words", ("caption", "distinct_words"))],
    "Q2 expert vs part of speech (content tags), A = I(E;POS)/H(POS)": [("top word-expert share", ("q2", "top_share")),
        ("A input POS", ("q2", "A_in_content")), ("shuffled", ("q2", "A_in_content_shuffled")),
        ("A target POS", ("q2", "A_tgt_content")), ("shuffled", ("q2", "A_tgt_content_shuffled")),
        ("word-identity frac", ("q2", "word_identity_frac")), ("shuffled", ("q2", "word_identity_frac_shuffled"))],
    "Q3 swap loss at word positions": [("S", ("q3", "word", "S")), ("#active experts", ("q3", "word", "n_active")),
        ("zero-all (nats)", ("q3", "word", "delta_zero_all")), ("mean zero one expert", ("q3", "word", "mean_zero")),
        ("mean swap", ("q3", "word", "mean_swap"))],
}
lines = []
for title, cols in tables.items():
    lines += [f"\n### {title}\n", "| condition | n | " + " | ".join(c for c, _ in cols) + " |",
              "|---" * (len(cols) + 2) + "|"]
    for cond, rs in groups.items():
        lines.append(f"| {cond} | {len(rs)} | " + " | ".join(cell(rs, *p, fmt="{:.4g}") for _, p in cols) + " |")
open(outf, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
