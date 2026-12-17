"""Attention heatmaps of chosen word positions, for the report's example figures.

Candidates are chosen by fixed rules from the results_num files (expert_numbers.py), then the attention of the
MoE block (heads averaged, image part renormalised) is recomputed for those positions and drawn over the photo.
  measure  positions that produce an object word: highest target-object attention ratio (attention on the object /
           its area share), one position per image, object area between --min-area and --max-area
  split    one (input word, position) group, positions sent to its two most common experts: the positions with the
           highest router probability for each expert. --split RUN:WORD:POS fixes the group (default: the first "a"
           in block1_lam0.1_s0); --auto-split RUN also searches RUN for the (word, position) group whose two main
           experts differ most in image share
Output (--out, default results_attn): one sheet per set (<set>.png, to look at and pick from) and picks.json with,
for every tile, the run, image id, caption, position, expert, numbers, the 14x14 attention map, the 14x14 patch
labels and the photo as a small JPEG (base64), so the final figure can be drawn without the VM.
Run from moe/:  PYTHONPATH=. python3 attention_examples.py"""
import argparse, base64, io, json, os, numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import evalkit as K
from data import build_vocab
from experiments import Val
from model import N_IMG

ap = argparse.ArgumentParser()
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--runs", default="runs")
ap.add_argument("--num", default="results_num")
ap.add_argument("--out", default="results_attn")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--measure-run", default="block1_bal_s0")
ap.add_argument("--min-area", type=float, default=0.04)
ap.add_argument("--max-area", type=float, default=0.35)
ap.add_argument("--split", default="block1_lam0.1_s0:a:1")
ap.add_argument("--auto-split", default="block2_bal_s0")
ap.add_argument("--n", type=int, default=16, help="tiles per set (split: per expert n / 2)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
IMG, TGT = 0, 4                      # columns of att in results_num
A_TGT = 2                            # column of area
vocab = build_vocab(a.coco, a.feats)
stoi = {w: k for k, w in enumerate(vocab)}
val = Val(a.coco, a.feats, vocab, 5)
items = [(i, j) for i in range(min(5000, len(val.ids))) for j in range(len(val.words[i]))]  # as in expert_numbers.py
labels, _, names = K.patch_labels(a.coco, val.ids)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_num(run):
    z = dict(np.load(f"{a.num}/{run}.npz"))
    z["item"] = np.cumsum(z["pos"] == 0) - 1          # positions are stored item after item, each starting at 0
    assert z["item"][-1] == len(items) - 1, "results_num does not match the item list"
    return z


def one_per_image(cand, score, k):
    seen, out = set(), []
    for t in cand[np.argsort(-score)]:
        if z_row[t] not in seen:
            seen.add(z_row[t]), out.append(t)
        if len(out) == k:
            break
    return out


picks = []
# ---------------------------------------------------------------- measure
z = load_num(a.measure_run)
L, z_row = int(z["moe_layer"]), z["row"]
ar = z["area"][:, A_TGT].astype(np.float32)
ok = (z["tcls"] > 0) & (ar >= a.min_area) & (ar <= a.max_area)
ratio = z["att"][:, L, TGT].astype(np.float32) / np.maximum(ar, 1e-6)
c = np.nonzero(ok)[0]
med = np.median(ratio[c])
print("measure: %d object-word positions, median ratio %.2f" % (len(c), med), flush=True)
for t in one_per_image(c, ratio[c], a.n):
    picks.append(dict(set="measure", run=a.measure_run, t=int(t), note="ratio %.1f" % ratio[t]))
for t in one_per_image(c, -np.abs(ratio[c] - med), 4):   # four typical ones, to compare with
    picks.append(dict(set="measure_typical", run=a.measure_run, t=int(t), note="ratio %.1f" % ratio[t]))


# ---------------------------------------------------------------- split
def split_set(run, word, pos, tag):
    global z_row
    z = load_num(run)
    z_row = z["row"]
    m = np.nonzero((z["inp"] == stoi[word]) & (z["pos"] == pos))[0]
    cnt = np.bincount(z["expert"][m], minlength=K.N_EXP)
    e1, e2 = np.argsort(-cnt)[:2]
    L = int(z["moe_layer"])
    print("%s: %s %s@%d: %d positions, experts %s; E%d %.2f / E%d %.2f image share" % (
        tag, run, word, pos, len(m), cnt.tolist(), e1, z["att"][m[z["expert"][m] == e1], L, IMG].astype(float).mean(),
        e2, z["att"][m[z["expert"][m] == e2], L, IMG].astype(float).mean()), flush=True)
    for e in (e1, e2):
        me = m[z["expert"][m] == e]
        for t in one_per_image(me, z["top_p"][me].astype(np.float32), a.n // 2):
            picks.append(dict(set=tag, run=run, t=int(t), note="E%d  p %.2f  img %.2f" % (e, z["top_p"][t], z["att"][t, L, IMG])))


run, word, pos = a.split.split(":")
split_set(run, word, int(pos), "split")
if a.auto_split:
    z = load_num(a.auto_split)
    L = int(z["moe_layer"])
    key = z["inp"].astype(np.int64) * 100 + z["pos"]
    best = None
    for k in np.unique(key):
        m = key == k
        if m.sum() < 300:
            continue
        e = z["expert"][m]
        cnt = np.bincount(e, minlength=K.N_EXP)
        e1, e2 = np.argsort(-cnt)[:2]
        if cnt[e2] < 0.25 * m.sum():
            continue
        im = z["att"][m, L, IMG].astype(float)
        d = abs(im[e == e1].mean() - im[e == e2].mean())
        if best is None or d > best[0]:
            best = (d, k)
    if best:
        split_set(a.auto_split, vocab[best[1] // 100], int(best[1] % 100), "split_auto")
    else:
        print("split_auto: no (word, position) group with two experts over 25%", flush=True)

# ---------------------------------------------------------------- attention maps
for run in dict.fromkeys(p["run"] for p in picks):
    z = load_num(run)
    model, targs = K.load_model(f"{a.runs}/{run}", len(vocab), dev, a.ckpt)
    L = targs["moe_layer"]
    seen = {}
    hook = model.blocks[L].register_forward_pre_hook(lambda m, args: seen.__setitem__("x", args[:2]))
    blk = model.blocks[L]
    for p in [p for p in picks if p["run"] == run]:
        t = p["t"]
        i, j = items[z["item"][t]]
        ws, pos = val.words[i][j], int(z["pos"][t])
        tok = val.tokens([ws]).to(dev)
        with torch.no_grad():
            model(val.get([i]).to(dev).float(), tok[:, :-1])
            x, mask = seen["x"]
            B, n, d = x.shape
            q, kk, _ = blk.qkv(blk.n1(x.float())).reshape(B, n, 3, blk.heads, d // blk.heads).permute(2, 0, 3, 1, 4)
            w = (q[:, :, N_IMG + pos:N_IMG + pos + 1] @ kk.transpose(-1, -2)) / (d // blk.heads) ** 0.5  # [1, heads, 1, n]
            w = w.masked_fill(~mask[N_IMG + pos], float("-inf")).softmax(-1).mean(1)[0, 0]
        share = float(w[:N_IMG].sum())
        amap = (w[:N_IMG] / share).reshape(14, 14).cpu().numpy()
        assert abs(share - float(z["att"][t, L, IMG])) < 0.01, (run, t, share, float(z["att"][t, L, IMG]))
        img = Image.open(f"{a.coco}/val2017/{val.ids[i]:012d}.jpg").convert("RGB")
        img.thumbnail((320, 320))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        words = ["<bos>"] + ws[:24] + ["<eos>"]
        p.update(image_id=int(val.ids[i]), caption=" ".join(ws), pos=pos, input=words[pos], target=words[pos + 1],
                 expert=int(z["expert"][t]) if "expert" in z else -1, img_share=share,
                 target_class=names[int(z["tcls"][t])] if z["tcls"][t] else "", target_label=int(z["tcls"][t]),
                 attn=np.round(amap, 5).tolist(), labels=labels[i].reshape(14, 14).tolist(),
                 jpeg=base64.b64encode(buf.getvalue()).decode(), _img=img)
    hook.remove()

# ---------------------------------------------------------------- sheets
for s in dict.fromkeys(p["set"] for p in picks):
    ps = [p for p in picks if p["set"] == s]
    cols = 4
    rows = -(-len(ps) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.3))
    for ax in np.ravel(axs):
        ax.axis("off")
    for k, (ax, p) in enumerate(zip(np.ravel(axs), ps)):
        img = p["_img"]
        W, H = img.size
        ax.imshow(img)
        ax.imshow(np.array(p["attn"]) / np.max(p["attn"]), extent=(0, W, H, 0), cmap="inferno", alpha=0.55, interpolation="bilinear")
        if p["target_label"]:
            ax.contour((np.arange(14) + 0.5) * W / 14, (np.arange(14) + 0.5) * H / 14, (np.array(p["labels"]) == p["target_label"]).astype(float),
                       levels=[0.5], colors="cyan", linewidths=1)
        cap = p["caption"].split()
        cap = " ".join(cap[:p["pos"]] + ["[" + p["target"] + "]"] + cap[p["pos"] + 1:]) if p["pos"] < len(cap) else p["caption"] + " [<eos>]"
        ax.set_title("#%d  %s\n%s  in: %s\n%s" % (k + 1, p["image_id"], p["note"], p["input"], cap[:60]), fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(f"{a.out}/{s}.png", dpi=110)
    plt.close(fig)
    print("wrote %s/%s.png (%d tiles)" % (a.out, s, len(ps)), flush=True)
for p in picks:
    p.pop("_img", None)
json.dump(picks, open(f"{a.out}/picks.json", "w"))
print("wrote %s/picks.json" % a.out)
