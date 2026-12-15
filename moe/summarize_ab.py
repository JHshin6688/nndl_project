"""Tables from the outputs of experiments.py: per condition (mean +- std over seeds) and per expert of every run.
usage: python3 summarize_ab.py results_ab [results_ab/summary.md]"""
import glob, json, os, re, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results_ab"
outf = sys.argv[2] if len(sys.argv) > 2 else f"{d}/summary.md"
runs = {part: {os.path.basename(f)[:-len(part) - 6]: json.load(open(f)) for f in sorted(glob.glob(f"{d}/*_{part}.json"))}
        for part in ("swap", "occlusion")}
def split(name):  # "dense_s0" -> ("dense", "_s0")
    m = re.search(r"_s\d+$", name)
    return (name[:m.start()], m.group()) if m else (name, "")


# a dense run has no experts; in the tables of r its two k-means references stand as conditions of their own
runs["kmeans"] = {f"{split(name)[0]} k-means {b}{split(name)[1]}": k
                  for name, r in runs["swap"].items() for b, k in r.get("kmeans", {}).items()}


def g(r, *path):
    for p in path:
        if isinstance(p, int):  # index into a list
            r = r[p] if isinstance(r, list) and len(r) > p else None
        else:
            r = r[p] if isinstance(r, dict) and p in r else None
        if r is None:
            return None
    return r


def cell(rs, *path):
    v = [x for x in (g(r, *path) for r in rs) if x is not None]
    if not v:
        return "-"
    if all(isinstance(x, int) for x in v):  # counts
        return f"{np.mean(v):.0f}"
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


change = [("similar: changed", ("similar", "change_rate")), ("chance", ("similar", "chance_rate")), ("r", ("similar", "r")),
          ("unrelated: changed", ("unrelated", "change_rate")), ("chance", ("unrelated", "chance_rate")), ("r", ("unrelated", "r"))]
between = lambda words: [(c, ("d_minus_c_between_experts", words, *k)) for c, k in
                         [("experts", ("n_experts",)), ("range", ("range",)), ("range 2.5%", ("range_ci95", 0)), ("range 97.5%", ("range_ci95", 1)),
                          ("shuffled", ("shuffled_range_mean",)), ("shuffled 95%", ("shuffled_range_p95",)), ("std", ("std",))]]
align = lambda key: [(c, ("after_a", key, k)) for c, k in
                     [("positions", "n"), ("images", "n_images"), ("A", "A"), ("shuffled", "shuffled_mean"), ("shuffled 95%", "shuffled_p95")]]
tables = {
    "swap": {
        "Image swap: share of word positions whose expert changes (chance = two unrelated assignments; r = changed / chance)": change,
        "Image swap: next-word loss (nats per word)":
            [("own image", ("loss", "original")), ("similar: increase", ("similar", "loss_increase")),
             ("unrelated: increase", ("unrelated", "loss_increase"))],
        'Same text "<bos> a", own image: A = I(expert; object group) / H(object group)': align("all"),
        'Same text "<bos> a", own image: A without the group person': align("without_person"),
    },
    "kmeans": {
        "Image swap, reference: dense model, 8 k-means clusters of the word-position vectors in place of the experts": change,
    },
    "occlusion": {
        "Occlusion: loss increase, d = object covered, c = control boxes (nats per word)":
            [("own image", ("loss", "original")), ("d all words", ("d_object_mean",)), ("c all words", ("c_control_mean",)),
             ("d - c all words", ("d_minus_c_mean",)),
             ("d object words", ("target_is_object_word", "d_object")), ("c object words", ("target_is_object_word", "c_control")),
             ("d other words", ("other_positions", "d_object")), ("c other words", ("other_positions", "c_control"))],
        "Occlusion: how far the experts lie apart in d - c, all word positions (range 2.5% / 97.5% = images drawn again; "
        "shuffled = expert labels shuffled across positions)": between("all_words"),
        "Occlusion: how far the experts lie apart in d - c, positions that predict the object word": between("object_words"),
        "Occlusion: share of word positions whose expert changes":
            [("object: changed", ("routing_change", "object", "change_rate")), ("r", ("routing_change", "object", "r")),
             ("control: changed", ("routing_change", "control", "change_rate")), ("r", ("routing_change", "control", "r"))],
    },
}
lines = []
for part, per_part in tables.items():
    groups = {}
    for name, r in runs[part].items():
        groups.setdefault(split(name)[0], []).append(r)
    for title, cols in per_part.items():
        rows = [(cond, rs, [cell(rs, *p) for _, p in cols]) for cond, rs in groups.items()]
        rows = [x for x in rows if any(c != "-" for c in x[2])]  # e.g. dense runs in a table about experts
        if not rows:
            continue
        lines += [f"\n### {title}\n", "| condition | n | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 2) + "|"]
        lines += [f"| {cond} | {len(rs)} | " + " | ".join(cells) + " |" for cond, rs, cells in rows]

# expert numbers mean different things in different runs, so the per-expert rows are not averaged over seeds
f = lambda v: "-" if v is None else f"{v:.3f}"
pm = lambda v, se: f(v) if v is None or se is None else f"{v:.3f}±{se:.3f}"
lines += ["\n### Occlusion per expert (expert chosen with the own image; rows sorted by share of word positions; "
          "± = standard error over images)\n",
          "| run | expert | share | d all | c all | d - c all | d object words | c object words | d - c object words |", "|---" * 9 + "|"]
for name, r in runs["occlusion"].items():
    for e in sorted(r.get("per_expert", []), key=lambda e: -e["share"]):  # dense runs have no experts
        lines.append(f"| {name} | {e['expert']} | {e['share']:.3f} | {f(e['d_object'])} | {f(e['c_control'])} | {pm(e['d_minus_c'], e.get('d_minus_c_se'))} | "
                     f"{f(e['d_object_at_object_words'])} | {f(e['c_control_at_object_words'])} | {pm(e['d_minus_c_at_object_words'], e.get('d_minus_c_at_object_words_se'))} |")
lines += ['\n### Same text "<bos> a", own image: share of each object group\'s positions that goes to each expert\n',
          "| run | object group | positions | " + " | ".join(f"E{e}" for e in range(8)) + " |", "|---" * 11 + "|"]
for name, r in runs["swap"].items():
    counts = g(r, "after_a", "groups") or {}
    for grp, share in sorted((g(r, "after_a", "expert_share_by_group") or {}).items(), key=lambda x: -counts[x[0]]):
        lines.append(f"| {name} | {grp} | {counts[grp]} | " + " | ".join(f"{v:.2f}" for v in share) + " |")
open(outf, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
