"""Tables from the outputs of experiments.py: per condition (mean +- std over seeds) and per expert of every run.
usage: python3 summarize_ab.py results_ab [results_ab/summary.md]"""
import glob, json, os, re, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results_ab"
outf = sys.argv[2] if len(sys.argv) > 2 else f"{d}/summary.md"
runs = {part: {os.path.basename(f)[:-len(part) - 6]: json.load(open(f)) for f in sorted(glob.glob(f"{d}/*_{part}.json"))}
        for part in ("swap", "occlusion")}


def g(r, *path):
    for p in path:
        if r is None or p not in r:
            return None
        r = r[p]
    return r


def cell(rs, *path):
    v = [x for x in (g(r, *path) for r in rs) if x is not None]
    if not v:
        return "-"
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


tables = {
    "swap": {
        "A. Image swap: share of word positions whose expert changes (chance = independent choices; relative = changed / chance)":
            [("similar: changed", ("similar", "change_rate")), ("chance", ("similar", "chance_rate")), ("relative", ("similar", "relative")),
             ("unrelated: changed", ("unrelated", "change_rate")), ("chance", ("unrelated", "chance_rate")), ("relative", ("unrelated", "relative"))],
        "A. Image swap: next-word loss (nats per word)":
            [("own image", ("loss", "original")), ("similar: increase", ("similar", "loss_increase")),
             ("unrelated: increase", ("unrelated", "loss_increase"))],
    },
    "occlusion": {
        "B. Occlusion: loss increase, d = object covered, c = control boxes (nats per word)":
            [("own image", ("loss", "original")), ("d all words", ("d_object_mean",)), ("c all words", ("c_control_mean",)),
             ("d object words", ("target_is_object_word", "d_object")), ("c object words", ("target_is_object_word", "c_control")),
             ("d other words", ("other_positions", "d_object")), ("c other words", ("other_positions", "c_control"))],
        "B. Occlusion: share of word positions whose expert changes":
            [("object: changed", ("routing_change", "object", "change_rate")), ("relative", ("routing_change", "object", "relative")),
             ("control: changed", ("routing_change", "control", "change_rate")), ("relative", ("routing_change", "control", "relative"))],
    },
}
lines = []
for part, per_part in tables.items():
    groups = {}
    for name, r in runs[part].items():
        groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(r)
    for title, cols in per_part.items():
        lines += [f"\n### {title}\n", "| condition | n | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 2) + "|"]
        for cond, rs in groups.items():
            lines.append(f"| {cond} | {len(rs)} | " + " | ".join(cell(rs, *p) for _, p in cols) + " |")

# expert numbers mean different things in different runs, so the per-expert rows are not averaged over seeds
f = lambda v: "-" if v is None else f"{v:.3f}"
lines += ["\n### B. Occlusion per expert (expert chosen with the own image; rows sorted by share of word positions)\n",
          "| run | expert | share | d all | c all | d object words | c object words |", "|---" * 7 + "|"]
for name, r in runs["occlusion"].items():
    for e in sorted(r.get("per_expert", []), key=lambda e: -e["share"]):  # dense runs have no experts
        lines.append(f"| {name} | {e['expert']} | {e['share']:.3f} | {f(e['d_object'])} | {f(e['c_control'])} | "
                     f"{f(e['d_object_at_object_words'])} | {f(e['c_control_at_object_words'])} |")
open(outf, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
