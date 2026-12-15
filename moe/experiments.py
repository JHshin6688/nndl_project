"""Image swap and occlusion experiments on trained runs, with the three measures r, A and d - c.

usage (from moe/):
  python3 experiments.py runs/block2_bal_s0 runs/block2_nobal_s0 --out results_ab
  python3 experiments.py runs/block1_bal_s0 --parts swap --ckpt last

Both feed the true captions of val2017 images (nothing is generated) and record, for every word position,
the chosen expert, the router probabilities and the next-word loss. Each caption is run three times, and
only the image input differs between the three runs:
  swap       own image | an image with a similar caption | an unrelated image
  occlusion  own image | a mentioned object covered by gray boxes | the same boxes moved off the object
The choice of replacement images and the features of the covered images do not depend on the model. They are
computed once and kept in eval_cache/, so further runs only need the decoder.

Measures (all in <run>_swap.json / <run>_occlusion.json):
  r      swap: share of word positions whose expert changes / the share expected for two unrelated assignments
  A      own image only: at the position that has read exactly "<bos> a" and predicts an object word,
         A = I(expert; object group) / H(object group), next to the same number with the experts shuffled
         across images
  d - c  occlusion: loss increase with the object covered minus loss increase with the control, per expert
         (with a standard error over images), and how far the experts lie apart, next to the same number with
         the expert labels shuffled
Dense runs have no experts. They get the loss numbers, and for r a reference: their word-position vectors at
the place where a router would read them are grouped into 8 clusters (k-means), and the cluster plays the expert.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from data import build_vocab, load_captions, BOS, EOS, PAD, UNK, MAX_WORDS
import evalkit as K
from evalkit import N_EXP, clean
from model import N_IMG
from objects import find_mentions, content_words

SIZE = 224  # side of the squashed image that the encoder sees (prepare_features.py)


# ================================================================ data
class Val:
    """val2017: features (memory-mapped), tokenized captions (the first `per_image` of each image), image files."""

    def __init__(self, coco, feats, vocab, per_image):
        self.ids = json.load(open(f"{feats}/val_ids.json"))
        self.feats = np.load(f"{feats}/val.npy", mmap_mode="r")
        caps = load_captions(coco, "val")
        self.words = [caps[i][:per_image] for i in self.ids]  # [image][caption] -> list of words
        self.stoi = {w: k for k, w in enumerate(vocab)}

    def tokens(self, word_lists):
        """Same layout as data.Split: <bos> words <eos>, padded to the longest caption of the batch."""
        t = [[BOS] + [self.stoi.get(w, UNK) for w in ws[:MAX_WORDS]] + [EOS] for ws in word_lists]
        n = max(map(len, t))
        return torch.tensor([x + [PAD] * (n - len(x)) for x in t])

    def get(self, rows):
        rows = np.asarray(rows)
        order = np.argsort(rows, kind="stable")  # read the memory-mapped file in row order, then restore the order
        out = np.empty((len(rows), *self.feats.shape[1:]), self.feats.dtype)
        out[order] = self.feats[rows[order]]
        return torch.from_numpy(out)


@torch.no_grad()
def collect(model, feats_per_run, t, device, hidden=False):
    """The same captions with several image inputs. Arrays over the valid word positions of the batch:
    row, pos, input_id, target_id, expert [P, R], probs [P, R, N_EXP], loss [P, R] (R = number of runs).
    Position p has word p-1 as input (<bos> at p = 0) and word p as target. A dense model has no expert / probs.
    hidden=True (dense models): also "hidden" [P, R, 2, d], the input of the FFN of block 1 and of block 2 at the
    word positions. This is the vector that the router reads when the MoE sits in that block."""
    inp, tgt = t[:, :-1].to(device), t[:, 1:].to(device)
    valid = tgt != PAD
    E, P, L, H = [], [], [], []
    taps = [blk.n2.register_forward_hook(lambda _m, _i, out: H[-1].append(out[:, N_IMG:][valid].to(torch.float16).cpu()))
            for blk in model.blocks[:2]] if hidden else []
    for f in feats_per_run:
        H.append([])
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(f.to(device).float(), inp)
        nll = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), ignore_index=PAD, reduction="none").view_as(tgt)
        L.append(nll[valid])
        if model.moe is not None:
            E.append(model.moe.route[valid]); P.append(model.moe.probs[valid])
    for tap in taps:
        tap.remove()
    row, pos = valid.nonzero(as_tuple=True)
    out = {"row": row.cpu().numpy(), "pos": pos.cpu().numpy(),
           "input_id": inp[valid].cpu().numpy(), "target_id": tgt[valid].cpu().numpy(),
           "loss": torch.stack(L, 1).cpu().numpy()}
    if E:
        out["expert"] = torch.stack(E, 1).cpu().numpy().astype(np.uint8)
        out["probs"] = torch.stack(P, 1).float().cpu().numpy().astype(np.float16)
    if hidden:
        out["hidden"] = torch.stack([torch.stack(h, 1) for h in H], 1).numpy()
    return out


def change_stats(expert, other):
    """Share of word positions whose expert differs between run 0 and run `other`, with its scale:
    chance = the share that would differ if the two runs chose experts independently of each other while
    using each expert as often as they do: 1 - sum_i u_i v_i."""
    u = np.bincount(expert[:, 0], minlength=N_EXP) / len(expert)
    v = np.bincount(expert[:, other], minlength=N_EXP) / len(expert)
    rate, chance = float((expert[:, 0] != expert[:, other]).mean()), float(1.0 - (u * v).sum())
    return {"change_rate": rate, "chance_rate": chance, "r": rate / chance if chance > 0 else None}


# ================================================================ reference for r: k-means on a dense model
def nearest(x, centers, chunk=65536):
    """Index of the nearest center for every row of x (numpy [n, d])."""
    return torch.cat([torch.cdist(torch.from_numpy(x[s:s + chunk]).to(centers), centers).argmin(1)
                      for s in range(0, len(x), chunk)]).cpu().numpy()


def kmeans(x, k, seed, device, restarts=4, steps=100):
    """Plain k-means: k-means++ start, Lloyd steps until no point moves, the best of `restarts` by the summed
    squared distance to the centers. x: numpy [n, d]. Returns the centers [k, d] (float32 tensor on `device`)."""
    X = torch.from_numpy(x).to(device, torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best, best_cost = None, None
    for _ in range(restarts):
        c = X[torch.randint(len(X), (1,), generator=gen).to(device)]
        for _ in range(k - 1):  # next start: a point drawn with probability ~ squared distance to the nearest start
            d2 = torch.cdist(X, c).min(1).values.double().square().cpu()
            c = torch.cat([c, X[torch.multinomial(d2 + 1e-12, 1, generator=gen).to(device)]])
        lab = None
        for _ in range(steps):
            dist = torch.cdist(X, c)
            new = dist.argmin(1)
            if lab is not None and bool((new == lab).all()):
                break
            lab = new
            n = torch.bincount(lab, minlength=k)
            c = torch.zeros_like(c).index_add_(0, lab, X) / n.clamp(min=1).unsqueeze(1)
            if bool((n == 0).any()):  # an empty cluster restarts at the points farthest from their center
                far = dist.min(1).values.topk(int((n == 0).sum())).indices
                c[n == 0] = X[far]
        cost = float(torch.cdist(X, c).min(1).values.square().sum())
        if best_cost is None or cost < best_cost:
            best, best_cost = c, cost
    return best


def cluster_reference(hidden, seed, device):
    """hidden [P, R, 2, d] of a dense model. For block 1 and block 2: 8 clusters fitted on the own-image run
    (run 0), then every run assigned to its nearest center. Returns {"block1": labels [P, R], "block2": ...}."""
    out = {}
    for b in range(hidden.shape[2]):
        centers = kmeans(np.ascontiguousarray(hidden[:, 0, b]), N_EXP, seed, device)
        out[f"block{b + 1}"] = np.stack([nearest(np.ascontiguousarray(hidden[:, k, b]), centers)
                                         for k in range(hidden.shape[1])], 1).astype(np.uint8)
    return out


# ================================================================ A: same text, different image
def object_after_a(coco, val, items):
    """The captions that begin with "a" + a word that names an object which COCO also marks in the image.
    At word position 1 of such a caption the text read so far is exactly "<bos> a", the same in all of them,
    and the position predicts the object word. ("an" is left out: it already narrows down the next word.)
    Returns arrays over items: the object's class and its group (COCO supercategory), "" where the caption does
    not qualify."""
    inst = json.load(open(f"{coco}/annotations/instances_val2017.json"))
    group = {c["name"]: c.get("supercategory", c["name"]) for c in inst["categories"]}
    name_of = {c["id"]: c["name"] for c in inst["categories"]}
    present = {}
    for a in inst["annotations"]:
        present.setdefault(a["image_id"], set()).add(name_of[a["category_id"]])
    cls, grp = [], []
    for i, j in items:
        ws = val.words[i][j][:MAX_WORDS]
        name = ""
        if len(ws) > 1 and ws[0] == "a":
            name = next((n for n, idx in find_mentions(ws).items() if 1 in idx and n in present.get(val.ids[i], ())), "")
        cls.append(name); grp.append(group.get(name, ""))
    return np.array(cls), np.array(grp)


def alignment(expert, group, image, rng, shuffles=1000):
    """A = I(E; C) / H(C): the share of the information about the object group C that the expert choice E carries
    (0 = none, 1 = the expert identifies the group). The plug-in estimate is above 0 even for unrelated labels,
    so the same number is computed with the link between image and expert broken. The captions of one image
    give the same input at this position (same image, same text), so they are not separate observations: the
    experts are shuffled across images, and all positions of an image keep one expert."""
    names, c = np.unique(group, return_inverse=True)
    imgs, first, inv = np.unique(image, return_index=True, return_inverse=True)
    if len(names) < 2:
        return {"n": int(len(c)), "n_images": int(len(imgs)), "A": None}
    mi, _, hc = K.mi_pair(expert, c, N_EXP, len(names))
    per_image = expert[first]
    sh = np.array([K.mutual_info(K.joint(per_image[rng.permutation(len(imgs))][inv], c, N_EXP, len(names)))
                   for _ in range(shuffles)]) / hc
    return {"n": int(len(c)), "n_images": int(len(imgs)), "A": mi / hc, "shuffled_mean": float(sh.mean()),
            "shuffled_p95": float(np.quantile(sh, 0.95)), "shuffled_max": float(sh.max()), "H_group_bits": hc / np.log(2)}


def after_a_stats(pos, item_group, item_image, seed):
    """The numbers of A from the own-image run. pos: the per-position arrays of run_swap."""
    m = (pos["pos"] == 1) & (item_group[pos["item"]] != "")
    g, img = item_group[pos["item"][m]], item_image[pos["item"][m]]
    names, counts = np.unique(g, return_counts=True)
    out = {"n_positions": int(m.sum()), "n_images": int(len(np.unique(img))), "groups": {str(n): int(k) for n, k in zip(names, counts)}}
    if "expert" in pos and m.any():
        e, rng = pos["expert"][m, 0], np.random.default_rng(seed)
        out["all"] = alignment(e, g, img, rng)
        out["without_person"] = alignment(e[g != "person"], g[g != "person"], img[g != "person"], rng)
        # rows: object group, columns: expert; share of the group's positions that the expert handles
        out["expert_share_by_group"] = {str(n): np.bincount(e[g == n], minlength=N_EXP) / (g == n).sum() for n in names}
    return out


# ================================================================ Experiment A: image swap
SWAP_RUNS = ("original", "similar", "unrelated")


def choose_swaps(words, items, seed, chunk=512):
    """The similar and the unrelated image of every (image, caption) item.

    Captions are compared by their content words (stop words removed). For a caption:
      similar   = the other image that has the caption most like it (Jaccard: shared / union word count;
                  ties go to the lower image index)
      unrelated = a random image none of whose captions shares a content word with it
                  (if there is no such image: one of the least-sharing images)
    Returns arrays over items: similar, unrelated (image rows), similar_jaccard, similar_overlap,
    unrelated_overlap (shared word counts), n_content (content words of the caption)."""
    n_img = len(words)
    cw = [[content_words(c) for c in per] for per in words]
    index = {w: k for k, w in enumerate(sorted(set().union(*(c for per in cw for c in per))))}
    cap_image = torch.tensor([i for i, per in enumerate(cw) for _ in per])
    slot = torch.cat([torch.arange(len(per)) for per in cw])  # caption number inside its image
    Kw = torch.zeros(len(cap_image), len(index))  # one row per caption of every image
    r = 0
    for per in cw:
        for c in per:
            Kw[r, [index[w] for w in c]] = 1.0
            r += 1
    k_size, max_slots = Kw.sum(1), int(slot.max()) + 1
    gen = torch.Generator().manual_seed(seed)
    out = {k: np.zeros(len(items), np.int64) for k in ("similar", "unrelated", "similar_overlap", "unrelated_overlap", "n_content")}
    out["similar_jaccard"] = np.zeros(len(items), np.float32)
    for s in range(0, len(items), chunk):
        part = items[s:s + chunk]
        C = torch.zeros(len(part), len(index))
        for q, (i, j) in enumerate(part):
            C[q, [index[w] for w in cw[i][j]]] = 1.0
        c_size = C.sum(1)
        inter = C @ Kw.T  # [queries, captions] shared word counts
        jac = inter / (c_size[:, None] + k_size[None, :] - inter).clamp(min=1.0)
        best = torch.full((len(part), n_img, max_slots), -1.0)  # per image: its best-matching caption
        best[:, cap_image, slot] = jac
        shared = torch.zeros(len(part), n_img, max_slots)
        shared[:, cap_image, slot] = inter
        img_jac, img_arg = best.max(2)
        img_shared = shared.max(2).values  # most words shared with any caption of the image
        rows, own = torch.arange(len(part)), torch.tensor([i for i, _ in part])
        img_jac[rows, own] = -1.0
        sim = img_jac.argmax(1)
        least = img_shared.clone()
        least[rows, own] = 1e9
        noise = torch.rand(least.shape, generator=gen)
        noise[least > least.min(1, keepdim=True).values] = -1.0  # keep only the least-sharing images (normally 0 shared)
        unrel = noise.argmax(1)
        sl = slice(s, s + len(part))
        out["n_content"][sl], out["similar"][sl], out["unrelated"][sl] = c_size.numpy(), sim.numpy(), unrel.numpy()
        out["similar_jaccard"][sl] = img_jac[rows, sim].numpy()
        out["similar_overlap"][sl] = shared[rows, sim, img_arg[rows, sim]].numpy()
        out["unrelated_overlap"][sl] = img_shared[rows, unrel].numpy()
    return out


def swap_pairs(val, items, seed, cache):
    f = f"{cache}/swap_pairs_{len(val.ids)}x{len(items)}_seed{seed}.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    print("choosing replacement images for", len(items), "captions ...", flush=True)
    pick = choose_swaps(val.words, items, seed)
    np.savez(f, **pick)
    return pick


def run_swap(model, val, items, pick, after_a, device, bs, seed):
    parts = []
    for s in range(0, len(items), bs):
        part, sl = items[s:s + bs], slice(s, s + bs)
        t = val.tokens([val.words[i][j] for i, j in part])
        p = collect(model, [val.get([i for i, _ in part]), val.get(pick["similar"][sl]), val.get(pick["unrelated"][sl])], t, device,
                    hidden=model.moe is None)
        p["item"] = p.pop("row") + s
        parts.append(p)
    pos = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    clusters = cluster_reference(pos.pop("hidden"), seed, device) if "hidden" in pos else {}
    pos.update({f"cluster_{b}": lab for b, lab in clusters.items()})
    ids = np.asarray(val.ids)
    arrays = {"runs": np.array(SWAP_RUNS), "item_image_id": ids[[i for i, _ in items]],
              "item_caption": np.array([j for _, j in items]),
              "item_object_after_a": after_a[0], "item_object_group_after_a": after_a[1],
              "item_similar_image_id": ids[pick["similar"]], "item_unrelated_image_id": ids[pick["unrelated"]],
              "item_similar_jaccard": pick["similar_jaccard"], "item_similar_overlap": pick["similar_overlap"],
              "item_unrelated_overlap": pick["unrelated_overlap"], "item_n_content": pick["n_content"],
              **{f"pos_{k}": v for k, v in pos.items()}}
    expert, loss = pos.get("expert"), pos["loss"]  # expert is None for a dense model
    summary = {"n_captions": len(items), "n_word_positions": int(len(loss)),
               "loss": {r: float(loss[:, k].mean()) for k, r in enumerate(SWAP_RUNS)},
               "similar": {}, "unrelated": {}, "after_a": after_a_stats(pos, after_a[1], np.array([i for i, _ in items]), seed),
               "similar_jaccard_mean": float(pick["similar_jaccard"].mean()),
               "shared_words_mean": {"similar": float(pick["similar_overlap"].mean()),
                                     "unrelated": float(pick["unrelated_overlap"].mean()),
                                     "caption_content_words": float(pick["n_content"].mean())}}
    if expert is not None:
        summary["usage"] = {r: np.bincount(expert[:, k], minlength=N_EXP) / len(expert) for k, r in enumerate(SWAP_RUNS)}
        summary["similar"], summary["unrelated"] = change_stats(expert, 1), change_stats(expert, 2)
        # position 0 has the <bos> input, the same token in every caption
        summary["change_rate_by_position"] = {r: [float((expert[pos["pos"] == p, 0] != expert[pos["pos"] == p, k]).mean())
                                                  for p in range(min(12, int(pos["pos"].max()) + 1))]
                                              for k, r in enumerate(SWAP_RUNS) if k > 0}
    for k, r in enumerate(SWAP_RUNS[1:], 1):
        summary[r]["loss_increase"] = summary["loss"][r] - summary["loss"]["original"]
    if clusters:  # dense model: the clusters play the experts
        summary["kmeans"] = {b: {"usage": np.bincount(lab[:, 0], minlength=N_EXP) / len(lab),
                                 "similar": change_stats(lab, 1), "unrelated": change_stats(lab, 2)} for b, lab in clusters.items()}
    return arrays, summary


# ================================================================ Experiment B: occlusion
OCC_RUNS = ("original", "object", "control")


def scale_boxes(boxes_xywh, width, height, size=SIZE):
    """COCO [x, y, w, h] boxes in original pixels -> integer [x0, y0, x1, y1] (x1, y1 exclusive) in the squashed
    size x size image. Rounded outwards so that the whole object stays covered."""
    b = np.asarray(boxes_xywh, np.float64).reshape(-1, 4)
    sx, sy = size / width, size / height
    out = np.stack([np.floor(b[:, 0] * sx), np.floor(b[:, 1] * sy),
                    np.ceil((b[:, 0] + b[:, 2]) * sx), np.ceil((b[:, 1] + b[:, 3]) * sy)], 1).clip(0, size).astype(np.int64)
    return out[(out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])]


def boxes_mask(boxes, size=SIZE):
    m = np.zeros((size, size), bool)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = True
    return m


def control_offsets(boxes, size=SIZE):
    """Every shift (dx, dy) that keeps all boxes inside the image and makes no shifted box touch an original box."""
    dxs = np.arange(-boxes[:, 0].min(), size - boxes[:, 2].max() + 1)
    dys = np.arange(-boxes[:, 1].min(), size - boxes[:, 3].max() + 1)
    a, b = boxes[:, None, :], boxes[None, :, :]  # shifted box, original box
    ox = (a[..., 0, None] + dxs < b[..., 2, None]) & (b[..., 0, None] < a[..., 2, None] + dxs)  # [n, n, ndx]
    oy = (a[..., 1, None] + dys < b[..., 3, None]) & (b[..., 1, None] < a[..., 3, None] + dys)  # [n, n, ndy]
    n = len(boxes)
    hit = np.einsum("px,py->xy", ox.reshape(n * n, -1).astype(np.int32), oy.reshape(n * n, -1).astype(np.int32)) > 0
    ix, iy = np.nonzero(~hit)
    return np.stack([dxs[ix], dys[iy]], 1)


def build_samples(coco, val, max_area, seed):
    """One sample per (image, object class) that a caption mentions, that COCO marks in the image, whose boxes
    cover at most `max_area` of the image and can be moved to a place where they do not touch the object.
    A sample: image (row), image_id, category, boxes / control_boxes ([n, 4], squashed pixels), area, shift,
    captions = [[caption number, [indices of the words that mention the class]], ...]."""
    inst = json.load(open(f"{coco}/annotations/instances_val2017.json"))
    name_to_id = {c["name"]: c["id"] for c in inst["categories"]}
    sizes = {im["id"]: (im["width"], im["height"]) for im in inst["images"]}
    files = {im["id"]: im["file_name"] for im in inst["images"]}
    boxes = {}
    for a in inst["annotations"]:  # every instance of the class, crowds included
        boxes.setdefault(a["image_id"], {}).setdefault(a["category_id"], []).append(a["bbox"])
    rng = np.random.default_rng(seed)
    counts = {"mentioned_and_present": 0, "dropped_too_large": 0, "dropped_no_control_place": 0, "kept": 0}
    samples = []
    for k, image_id in enumerate(val.ids):
        per_class = {}
        for j, ws in enumerate(val.words[k]):
            for name, idx in find_mentions(ws[:MAX_WORDS]).items():
                per_class.setdefault(name, []).append([j, idx])
        for name in sorted(per_class):
            raw = boxes.get(image_id, {}).get(name_to_id.get(name))
            if not raw:
                continue  # mentioned, but COCO marks no such object in this image
            bx = scale_boxes(raw, *sizes[image_id])
            if len(bx) == 0:
                continue
            counts["mentioned_and_present"] += 1
            area = float(boxes_mask(bx).mean())
            if area > max_area:
                counts["dropped_too_large"] += 1
                continue
            shifts = control_offsets(bx)
            if len(shifts) == 0:
                counts["dropped_no_control_place"] += 1
                continue
            dx, dy = (int(v) for v in shifts[rng.integers(len(shifts))])
            counts["kept"] += 1
            samples.append({"image": k, "image_id": image_id, "file": files[image_id], "category": name,
                            "boxes": bx.tolist(), "control_boxes": (bx + np.array([dx, dy, dx, dy])).tolist(),
                            "area": area, "shift": [dx, dy], "captions": per_class[name]})
    return samples, counts


@torch.no_grad()
def occlusion_features(coco, val, max_area, seed, cache, device, pretrained=True, bs=128):
    """Samples and the encoder features of their two covered images, computed once and kept in `cache`.
    The gray fill is the ImageNet mean colour, which is exactly zero after normalisation, so the boxes are
    written as zeros into the normalised image (the same as painting the squashed image gray)."""
    tag = f"{cache}/occlusion_{len(val.ids)}_area{max_area:.3f}_seed{seed}"
    if all(os.path.exists(f"{tag}{s}") for s in (".json", "_object.npy", "_control.npy")):
        meta = json.load(open(f"{tag}.json"))
        return meta, np.load(f"{tag}_object.npy", mmap_mode="r"), np.load(f"{tag}_control.npy", mmap_mode="r")
    import timm
    from torch.utils.data import DataLoader
    from prepare_features import Images
    samples, counts = build_samples(coco, val, max_area, seed)
    print("occlusion samples:", counts, flush=True)
    if not samples:
        raise SystemExit("no usable (image, object) pairs")
    vit = timm.create_model("vit_small_patch16_224.dino", pretrained=pretrained).to(device).eval()
    enc = lambda x: vit.forward_features(x.to(device, non_blocking=True))[:, 1:].float().cpu().numpy().astype(np.float16)
    loader = DataLoader(Images(f"{coco}/val2017", [s["file"] for s in samples]), batch_size=bs, num_workers=8)
    obj = np.lib.format.open_memmap(f"{tag}_object.npy.tmp", mode="w+", dtype=np.float16, shape=(len(samples), 196, 384))
    ctl = np.lib.format.open_memmap(f"{tag}_control.npy.tmp", mode="w+", dtype=np.float16, shape=(len(samples), 196, 384))
    n, diff = 0, None
    for x in loader:
        xo, xc = x.clone(), x.clone()
        for r, s in enumerate(samples[n:n + len(x)]):
            for x0, y0, x1, y1 in s["boxes"]:
                xo[r, :, y0:y1, x0:x1] = 0.0
            for x0, y0, x1, y1 in s["control_boxes"]:
                xc[r, :, y0:y1, x0:x1] = 0.0
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            obj[n:n + len(x)], ctl[n:n + len(x)] = enc(xo), enc(xc)
            if diff is None:  # the stored features of the untouched images should match a fresh encoding
                rows = [s["image"] for s in samples[:len(x)]]
                diff = float(np.abs(enc(x).astype(np.float32) - val.get(rows).numpy().astype(np.float32)).max())
        n += len(x)
        if (n // bs) % 10 == 0:
            print(f"occlusion features {n}/{len(samples)}", flush=True)
    obj.flush(); ctl.flush()
    del obj, ctl
    meta = {"samples": samples, "counts": counts, "stored_vs_fresh_feature_max_abs_diff": diff}
    os.replace(f"{tag}_object.npy.tmp", f"{tag}_object.npy"); os.replace(f"{tag}_control.npy.tmp", f"{tag}_control.npy")
    json.dump(meta, open(f"{tag}.json", "w"))
    return meta, np.load(f"{tag}_object.npy", mmap_mode="r"), np.load(f"{tag}_control.npy", mmap_mode="r")


def expert_spread(v, expert, image, rng, shuffles=1000, min_share=0.01):
    """How far the experts lie apart in the mean of v over their word positions: range = highest - lowest mean,
    std = standard deviation of the means weighted by the experts' shares. Experts with less than `min_share`
    of the positions are left out. Two views of the noise:
      se, range_ci95  the images are drawn again with replacement (all word positions of an image stay together):
                      standard error of every expert's mean, and the 2.5% - 97.5% interval of the range
      shuffled_*      the expert labels are shuffled across the positions (every expert keeps its number of
                      positions). Positions of one image are related, so this is a lower bound of the noise."""
    n = np.bincount(expert, minlength=N_EXP)
    keep = n >= max(1.0, min_share * len(expert))

    def spread(lab):
        m = np.bincount(lab, weights=v, minlength=N_EXP)[keep] / n[keep]
        w = n[keep] / n[keep].sum()
        return m.max() - m.min(), np.sqrt((w * (m - (w * m).sum()) ** 2).sum())

    if keep.sum() < 2:
        return {"n_experts": int(keep.sum()), "range": None, "std": None}
    sh = np.array([spread(rng.permutation(expert)) for _ in range(shuffles)])
    rg, sd = spread(expert)
    imgs, inv = np.unique(image, return_inverse=True)  # per image: sum of v and number of positions of every expert
    tot, cnt = np.zeros((len(imgs), N_EXP)), np.zeros((len(imgs), N_EXP))
    np.add.at(tot, (inv, expert), v); np.add.at(cnt, (inv, expert), 1.0)
    draw = rng.multinomial(len(imgs), np.full(len(imgs), 1.0 / len(imgs)), size=shuffles).astype(np.float64)
    means = (draw @ tot)[:, keep] / np.maximum((draw @ cnt)[:, keep], 1.0)
    se = np.full(N_EXP, np.nan)
    se[keep] = means.std(0)
    lo, hi = np.quantile(means.max(1) - means.min(1), [0.025, 0.975])
    return {"n_experts": int(keep.sum()), "n_images": int(len(imgs)), "range": float(rg), "range_ci95": [float(lo), float(hi)],
            "std": float(sd), "se": se,
            "shuffled_range_mean": float(sh[:, 0].mean()), "shuffled_range_p95": float(np.quantile(sh[:, 0], 0.95)),
            "shuffled_std_mean": float(sh[:, 1].mean()), "shuffled_std_p95": float(np.quantile(sh[:, 1], 0.95))}


def run_occlusion(model, val, meta, f_obj, f_ctl, device, bs, seed):
    """d = loss(object covered) - loss(original), c = loss(control) - loss(original), per word position."""
    samples = meta["samples"]
    rows = [(k, j, idx) for k, s in enumerate(samples) for j, idx in s["captions"]]  # one row per (sample, caption)
    parts = []
    for s in range(0, len(rows), bs):
        part = rows[s:s + bs]
        ks = np.array([k for k, _, _ in part])
        t = val.tokens([val.words[samples[k]["image"]][j] for k, j, _ in part])
        fo, fc = (torch.from_numpy(np.stack([f[k] for k in ks])) for f in (f_obj, f_ctl))
        p = collect(model, [val.get([samples[k]["image"] for k in ks]), fo, fc], t, device)
        row = p.pop("row")
        mention = [set(idx) for _, _, idx in part]
        # word w is the target of position w and the input of position w + 1
        p["target_is_mention"] = np.array([q in mention[r] for r, q in zip(row, p["pos"])])
        p["input_is_mention"] = np.array([(q - 1) in mention[r] for r, q in zip(row, p["pos"])])
        p["sample"], p["caption"] = ks[row], np.array([part[r][1] for r in row])
        parts.append(p)
    pos = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    arrays = {"runs": np.array(OCC_RUNS), "sample_image_id": np.array([s["image_id"] for s in samples]),
              "sample_category": np.array([s["category"] for s in samples]),
              "sample_area": np.array([s["area"] for s in samples], np.float32),
              "sample_n_boxes": np.array([len(s["boxes"]) for s in samples]),
              "sample_shift": np.array([s["shift"] for s in samples]),
              **{f"pos_{k}": v for k, v in pos.items()}}
    expert, loss = pos.get("expert"), pos["loss"]  # expert is None for a dense model
    d, c, tm = loss[:, 1] - loss[:, 0], loss[:, 2] - loss[:, 0], pos["target_is_mention"]
    mean = lambda v, m: float(v[m].mean()) if m.any() else None
    summary = {"samples": meta["counts"], "n_captions": len(rows), "n_word_positions": int(len(loss)),
               "stored_vs_fresh_feature_max_abs_diff": meta["stored_vs_fresh_feature_max_abs_diff"],
               "loss": {r: float(loss[:, k].mean()) for k, r in enumerate(OCC_RUNS)},
               "d_object_mean": float(d.mean()), "c_control_mean": float(c.mean()), "d_minus_c_mean": float((d - c).mean()),
               "target_is_object_word": {"n": int(tm.sum()), "d_object": mean(d, tm), "c_control": mean(c, tm)},
               "other_positions": {"n": int((~tm).sum()), "d_object": mean(d, ~tm), "c_control": mean(c, ~tm)}}
    if expert is not None:
        per_expert = []
        for e in range(N_EXP):  # the expert chosen with the untouched image
            m = expert[:, 0] == e
            per_expert.append({"expert": e, "n": int(m.sum()), "share": float(m.mean()), "d_object": mean(d, m), "c_control": mean(c, m),
                               "d_minus_c": mean(d - c, m), "n_object_words": int((m & tm).sum()),
                               "d_object_at_object_words": mean(d, m & tm), "c_control_at_object_words": mean(c, m & tm),
                               "d_minus_c_at_object_words": mean(d - c, m & tm)})
        summary["per_expert"] = per_expert
        rng, img = np.random.default_rng(seed), np.array([s["image"] for s in samples])[pos["sample"]]
        between = {"all_words": expert_spread(d - c, expert[:, 0], img, rng),
                   "object_words": expert_spread((d - c)[tm], expert[tm, 0], img[tm], rng)}
        for e in per_expert:  # standard error over images; None for experts left out of the spread
            e["d_minus_c_se"] = between["all_words"].get("se", [None] * N_EXP)[e["expert"]]
            e["d_minus_c_at_object_words_se"] = between["object_words"].get("se", [None] * N_EXP)[e["expert"]]
        summary["d_minus_c_between_experts"] = between
        summary["routing_change"] = {"object": change_stats(expert, 1), "control": change_stats(expert, 2)}
    return arrays, summary


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--out", default="results_ab")
    ap.add_argument("--parts", default="swap,occlusion")
    ap.add_argument("--ckpt", default="best", choices=["last", "best"], help="best = best.pt (lowest dev NLL), last = ckpt.pt")
    ap.add_argument("--captions-per-image", type=int, default=5)
    ap.add_argument("--max-area", type=float, default=1 / 3, help="occlusion: the covered boxes may take at most this share of the image")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the random choices (unrelated image, place of the control boxes, shuffles, k-means start)")
    ap.add_argument("--cache", default="eval_cache")
    ap.add_argument("--random-encoder", action="store_true", help="tests only: encoder without the DINO weights")
    a = ap.parse_args()
    parts = a.parts.split(",")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache, exist_ok=True)
    vocab = build_vocab(a.coco, a.feats)
    val = Val(a.coco, a.feats, vocab, a.captions_per_image)
    items = [(i, j) for i, per in enumerate(val.words) for j in range(len(per))]
    print("val images:", len(val.ids), "| captions:", len(items), flush=True)
    pick = swap_pairs(val, items, a.seed, a.cache) if "swap" in parts else None
    after_a = object_after_a(a.coco, val, items) if "swap" in parts else None
    occ = occlusion_features(a.coco, val, a.max_area, a.seed, a.cache, device, not a.random_encoder) if "occlusion" in parts else None

    for run_dir in a.runs:
        name, t0 = os.path.basename(os.path.normpath(run_dir)), time.time()
        model, targs = K.load_model(run_dir, len(vocab), device, a.ckpt)
        for part in parts:
            arrays, summary = run_swap(model, val, items, pick, after_a, device, a.batch, a.seed) if part == "swap" else \
                run_occlusion(model, val, *occ, device, a.batch, a.seed)
            np.savez_compressed(f"{a.out}/{name}_{part}.npz", vocab=np.array(vocab), **arrays)
            json.dump(clean({"run": run_dir, "args": targs, "ckpt": a.ckpt, **summary}), open(f"{a.out}/{name}_{part}.json", "w"), indent=1)
        print(f"{name}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
