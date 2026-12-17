"""Attention data for the report's Figure 3(a): images that share one caption prefix but are routed to different experts.
Writes data only (no figures); the figure is drawn elsewhere from these files.

Reads the per-run files of prefix_forced_routing.py (results_prefix/per_run/<run>/prefix_routing_raw.csv.gz) and takes
the images that carry one prefix (each image once per prefix). For all of them it reruns the model on <bos> + prefix
(fp32, eval mode, best.pt) and reads, at the last prefix position, the MoE block's attention before routing: the 6 heads
are averaged first, then the 196 image entries are taken and renormalised to sum to 1 (the image share is kept
separately), plus the router probabilities. The map is the 14 x 14 patch grid of the 224 x 224 squashed image that the
DINO features were computed from, so it maps linearly onto the original photo. For every expert with at least
--min-images of these images, the --per-expert images with the highest router probability are picked.
Check per case: recomputed expert, router probability, image share and class shares against the saved run.

Output (--out, default results_fig3):
  <run>__<prefix>__all.json  every image of the prefix: image ids, expert, router probabilities, image share,
                             attention maps (float16, base64) and patch labels (uint8, base64)
  <run>__<prefix>__E<e>.json one per expert: aggregate numbers, and for each pick the 14 x 14 attention map, the 14 x 14
                             COCO patch labels, numbers, and the original val2017 JPEG as base64, unchanged
  picks.csv (all picks without images), checks.json
Run from moe/:  PYTHONPATH=. python3 figure3_attention.py
  options: --case RUN:PREFIX (repeatable; default four cases below)  --per-expert 6  --min-images 5  --batch 256"""
import argparse, base64, csv, gzip, json, os
import numpy as np, torch
from PIL import Image
import evalkit as K
from data import build_vocab, BOS, UNK
from experiments import Val
from model import N_IMG

ap = argparse.ArgumentParser()
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--runs", default="runs")
ap.add_argument("--prefix-dir", default="results_prefix")
ap.add_argument("--out", default="results_fig3")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--case", action="append", help="RUN:PREFIX (words separated by spaces, without <bos>)")
ap.add_argument("--per-expert", type=int, default=6)
ap.add_argument("--min-images", type=int, default=5)
ap.add_argument("--batch", type=int, default=256)
a = ap.parse_args()
cases = a.case or ["block1_bal_s0:a group of", "block1_bal_s0:a", "block1_lam0.1_s0:a", "block2_bal_s0:a group of"]
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = build_vocab(a.coco, a.feats)
stoi = {w: k for k, w in enumerate(vocab)}
val = Val(a.coco, a.feats, vocab, 5)
row_of = {int(i): r for r, i in enumerate(val.ids)}
labels, _, names = K.patch_labels(a.coco, val.ids)
NC = len(names)
picks_out, checks = [], []
assert N_IMG == 196

for case in cases:
    run, prefix = case.split(":", 1)
    rows = []
    with gzip.open(f"{a.prefix_dir}/per_run/{run}/prefix_routing_raw.csv.gz", "rt", newline="") as fh:
        rd = csv.DictReader(fh)
        catcols = [c for c in rd.fieldnames if c.startswith("cat_")]
        for r in rd:
            if r["prefix"] == prefix:
                rows.append(r)
    if not rows:
        print("no pairs for", case, flush=True)
        continue
    experts = sorted({int(r["selected_expert"]) for r in rows})
    model, targs = K.load_model(f"{a.runs}/{run}", len(vocab), dev, a.ckpt)
    L = targs["moe_layer"]
    blk = model.blocks[L]
    seen = {}
    hook = blk.register_forward_pre_hook(lambda m, args: seen.__setitem__("x", args[:2]))
    words = [] if prefix == "<bos>" else prefix.split()
    tok = torch.tensor([[BOS] + [stoi.get(w, UNK) for w in words]], device=dev)
    words = words or ["<bos>"]
    tag = prefix.replace("<bos>", "bos").replace(" ", "_")
    t = tok.shape[1] - 1                                       # last prefix position
    print("%s '%s': %d images, experts %s" % (run, prefix, len(rows),
          {e: sum(int(r["selected_expert"]) == e for r in rows) for e in experts}), flush=True)
    # every image of the prefix: attention row of the last prefix position in the MoE block, router probabilities
    iids = [int(r["image_id"]) for r in rows]
    rws = [row_of[i] for i in iids]
    N = len(rows)
    A = np.zeros((N, N_IMG), np.float32)
    S = np.zeros(N, np.float32)
    P = np.zeros((N, 8), np.float32)
    for s in range(0, N, a.batch):
        rb = rws[s:s + a.batch]
        with torch.no_grad():
            model(val.get(rb).to(dev).float(), tok.expand(len(rb), -1))
            x, mask = seen["x"]
            B, n, d = x.shape
            dh = d // blk.heads
            q, k, _ = blk.qkv(blk.n1(x.float())).reshape(B, n, 3, blk.heads, dh).permute(2, 0, 3, 1, 4)  # [B, H, n, dh]
            w = (q[:, :, N_IMG + t:N_IMG + t + 1] @ k.transpose(-1, -2))[:, :, 0] / dh ** 0.5          # [B, H, n]
            w = w.masked_fill(~mask[N_IMG + t], float("-inf")).softmax(-1).mean(1)                   # heads averaged
            sh = w[:, :N_IMG].sum(-1)
            S[s:s + len(rb)] = sh.cpu().numpy()
            A[s:s + len(rb)] = (w[:, :N_IMG] / sh[:, None]).cpu().numpy()
            P[s:s + len(rb)] = model.moe.probs[:, t].float().cpu().numpy()
    hook.remove()
    lab = labels[rws].astype(np.int64)                                     # [N, 196]
    CS = np.zeros((N, NC))
    np.add.at(CS, (np.repeat(np.arange(N), N_IMG), lab.ravel()), A.ravel())  # class shares of the image attention
    E_re = P.argmax(1)
    saved_e = np.array([int(r["selected_expert"]) for r in rows])
    saved_p = np.array([float(r["selected_prob"]) for r in rows])
    saved_s = np.array([float(r["image_share"]) for r in rows])
    ck = {"run": run, "prefix": prefix, "n_images": N, "expert_mismatches": int((E_re != saved_e).sum()),
          "max_prob_diff": float(np.abs(P.max(1) - saved_p).max()), "max_image_share_diff": float(np.abs(S - saved_s).max())}
    if catcols:
        ck["max_category_share_diff"] = float(np.abs(CS - np.array([[float(r[c]) for c in catcols] for r in rows])).max())
    checks.append(ck)
    print("  check", ck, flush=True)
    b64 = lambda arr: base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()
    allf = f"{a.out}/{run}__{tag}__all.json"
    json.dump({"run": run, "moe_block": L + 1, "prefix": prefix, "input_word": words[-1], "n_images": N,
               "category_names": names, "image_id": iids, "expert": E_re.tolist(),
               "router_probs": np.round(P, 5).tolist(), "image_share": np.round(S, 5).tolist(),
               "attention_f16_b64": b64(A.astype("<f2")), "attention_shape": [N, 14, 14],
               "labels_u8_b64": b64(lab.astype(np.uint8)), "labels_shape": [N, 14, 14],
               "note": "attention: MoE block, last prefix position, 6 heads averaged, image part renormalised to sum 1; "
                       "row-major 14 x 14 grid of the 224 x 224 squashed image. labels: majority COCO class per patch, 0 = background."},
              open(allf, "w"))
    print("  all images -> %s (%.1f MB)" % (allf, os.path.getsize(allf) / 1e6), flush=True)
    for e in experts:
        idx = np.where(E_re == e)[0]
        if len(idx) == 0:
            continue
        mcat = CS[idx].mean(0)
        top = np.argsort(-mcat[1:])[:3] + 1
        agg = {"n_images": int(len(idx)), "n_images_prefix": N,
               "mean_image_share": float(S[idx].mean()), "mean_router_probability": float(P[idx, e].mean()),
               "mean_background_share": float(mcat[0]),
               "top_categories": [[names[c], float(mcat[c])] for c in top]}
        out = {"run": run, "moe_block": L + 1, "prefix": prefix, "input_word": words[-1], "expert": int(e),
               "aggregate": agg, "picks": []}
        if len(idx) >= a.min_images:
            order = idx[np.argsort(-P[idx, e], kind="stable")][: a.per_expert]
            for rank, j in enumerate(order, 1):
                iid = iids[j]
                cs = CS[j]
                tc = int(np.argmax(cs[1:]) + 1)
                img_path = f"{a.coco}/val2017/{iid:012d}.jpg"
                with Image.open(img_path) as im:
                    W_, H_ = im.size
                pk = {"image_id": iid, "rank": rank, "router_probability": float(P[j, e]), "image_share": float(S[j]),
                      "background_share": float(cs[0]), "top_attended_category": names[tc], "category_attention_share": float(cs[tc]),
                      "category_shares": {names[c]: round(float(cs[c]), 5) for c in np.argsort(-cs)[:6] if cs[c] > 0},
                      "width": W_, "height": H_, "attention": np.round(A[j].reshape(14, 14), 6).tolist(),
                      "labels": lab[j].reshape(14, 14).tolist(),
                      "selection_rule": "top %d by router probability among the expert's images with this prefix" % a.per_expert}
                picks_out.append({"run": run, "prefix": prefix, "input_word": words[-1], "expert_id": int(e),
                                  **{k_: v for k_, v in pk.items() if k_ not in ("attention", "labels", "category_shares")}})
                pk["jpeg_base64"] = base64.b64encode(open(img_path, "rb").read()).decode()
                out["picks"].append(pk)
        fn = f"{a.out}/{run}__{tag}__E{e}.json"
        json.dump(out, open(fn, "w"))
        print("  E%d: %d images, %d picks -> %s (%.1f MB)" % (e, len(idx), len(out["picks"]), fn, os.path.getsize(fn) / 1e6), flush=True)

with open(f"{a.out}/picks.csv", "w", newline="") as fh:
    if picks_out:
        w = csv.DictWriter(fh, fieldnames=list(picks_out[0]))
        w.writeheader()
        w.writerows(picks_out)
bad = [c for c in checks if c["expert_mismatches"] or c["max_prob_diff"] > 1e-3 or c["max_image_share_diff"] > 1e-3]
json.dump({"cases": checks, "bad": bad}, open(f"{a.out}/checks.json", "w"), indent=1)
print("checks: %d cases, %d with mismatches" % (len(checks), len(bad)), flush=True)
