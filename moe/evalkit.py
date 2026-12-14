"""Shared evaluation utilities. Imports data.py / model.py read-only (nothing in them is modified)."""
import json, os, types
import numpy as np, torch, torch.nn.functional as F
from data import PAD, BOS, EOS, UNK, MAX_WORDS, load_captions
from model import Captioner, N_IMG

N_EXP = 8
POS_LIST = ["NOUN", "VERB", "ADJ", "ADP", "DET", "NUM", "ADV", "PRON", "CONJ", "PART", "X", "BOS", "EOS"]
POS_IDX = {p: i for i, p in enumerate(POS_LIST)}
SPECIAL_POS = {POS_IDX["BOS"], POS_IDX["EOS"]}

# COCO category name -> words that name it (lowercase, matches data.tokenize)
CLASS_WORDS = {
    "person": "person people man men woman women boy boys girl girls child children kid kids guy lady player skier snowboarder surfer",
    "bicycle": "bicycle bicycles bike bikes", "car": "car cars", "motorcycle": "motorcycle motorcycles motorbike motorbikes",
    "airplane": "airplane airplanes plane planes jet jets", "bus": "bus buses", "train": "train trains",
    "truck": "truck trucks", "boat": "boat boats ship", "bench": "bench benches", "bird": "bird birds",
    "cat": "cat cats kitten", "dog": "dog dogs puppy", "horse": "horse horses", "sheep": "sheep lamb lambs",
    "cow": "cow cows cattle", "elephant": "elephant elephants", "bear": "bear bears", "zebra": "zebra zebras",
    "giraffe": "giraffe giraffes", "umbrella": "umbrella umbrellas", "kite": "kite kites",
    "skateboard": "skateboard skateboards", "surfboard": "surfboard surfboards", "tennis racket": "racket racquet",
    "bottle": "bottle bottles", "cup": "cup cups mug", "bowl": "bowl bowls", "pizza": "pizza pizzas",
    "cake": "cake cakes", "chair": "chair chairs", "couch": "couch sofa", "bed": "bed beds",
    "dining table": "table tables", "toilet": "toilet toilets", "tv": "tv television", "laptop": "laptop laptops",
    "clock": "clock clocks",
}
CLASS_WORDS = {k: set(v.split()) for k, v in CLASS_WORDS.items()}


def clean(x):
    """JSON-safe: numpy -> python, nan/inf -> None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


# ---------------------------------------------------------------- information measures
def joint(a, b, na, nb):
    return np.bincount(np.asarray(a, np.int64).ravel() * nb + np.asarray(b, np.int64).ravel(),
                       minlength=na * nb).reshape(na, nb).astype(np.float64)


def entropy(counts):
    p = np.asarray(counts, np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def mutual_info(J):
    P = J / J.sum()
    pa, pb = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log(P[nz] / (pa @ pb)[nz])).sum())


def mi_pair(a, b, na, nb):
    """I(A;B), H(A), H(B) from two integer label arrays."""
    J = joint(a, b, na, nb)
    return mutual_info(J), entropy(J.sum(1)), entropy(J.sum(0))


# ---------------------------------------------------------------- POS tagging
def penn_to_pos(tag):
    if tag.startswith("NN"): return "NOUN"
    if tag.startswith("VB") or tag == "MD": return "VERB"
    if tag.startswith("JJ"): return "ADJ"
    if tag in ("IN", "TO"): return "ADP"
    if tag in ("DT", "PDT", "WDT"): return "DET"
    if tag == "CD": return "NUM"
    if tag.startswith("RB"): return "ADV"
    if tag in ("PRP", "PRP$", "WP", "WP$"): return "PRON"
    if tag == "CC": return "CONJ"
    if tag == "RP": return "PART"
    return "X"


def nltk_tagger(word_lists):
    import nltk
    try:
        nltk.pos_tag(["a", "dog"])
    except LookupError:
        for r in ("averaged_perceptron_tagger_eng", "averaged_perceptron_tagger"):
            nltk.download(r, quiet=True)
        nltk.pos_tag(["a", "dog"])  # raises with a clear message if the data is still missing
    return [[penn_to_pos(t) for _, t in nltk.pos_tag(w)] if w else [] for w in word_lists]


# ---------------------------------------------------------------- data
class EvalData:
    """val2017 captions + features (memory-mapped) + POS tags, token layout identical to data.Split."""

    def __init__(self, coco, feats, vocab, cache="eval_cache", tagger=nltk_tagger):
        os.makedirs(cache, exist_ok=True)
        self.coco, self.vocab = coco, vocab
        self.ids = json.load(open(f"{feats}/val_ids.json"))
        meta = json.load(open(f"{coco}/annotations/captions_val2017.json"))
        fn = {d["id"]: d["file_name"] for d in meta["images"]}
        self.files = [fn[i] for i in self.ids]
        self.feats = np.load(f"{feats}/val.npy", mmap_mode="r")
        caps = load_captions(coco, "val")
        stoi = {w: i for i, w in enumerate(vocab)}
        self.stoi = stoi
        rows, toks, words = [], [], []
        self.refs = {}
        for r, i in enumerate(self.ids):
            self.refs[r] = [" ".join(c) for c in caps[i]]
            for c in caps[i]:
                c = c[:MAX_WORDS]
                t = [BOS] + [stoi.get(w, UNK) for w in c] + [EOS]
                toks.append(t + [PAD] * (MAX_WORDS + 2 - len(t)))
                rows.append(r)
                words.append(c)
        self.rows, self.words = np.array(rows), words
        self.toks = torch.tensor(toks)
        f = f"{cache}/val_pos_{len(words)}.npy"
        if os.path.exists(f):
            self.pos = np.load(f)
        else:
            print("POS tagging", len(words), "captions ...", flush=True)
            tags = tagger(words)
            pos = np.full((len(words), MAX_WORDS + 2), -1, dtype=np.int8)
            for k, (w, tg) in enumerate(zip(words, tags)):
                pos[k, 0] = POS_IDX["BOS"]
                for j, t in enumerate(tg):
                    pos[k, 1 + j] = POS_IDX[t]
                pos[k, 1 + len(w)] = POS_IDX["EOS"]
            np.save(f, pos)
            self.pos = pos
        # union of caption words per image
        self.img_words = {}
        for r, w in zip(self.rows, self.words):
            self.img_words.setdefault(int(r), set()).update(w)


def patch_labels(coco, ids, cache="eval_cache"):
    """Majority class of each 16x16 patch of the 224x224-squashed image. 0 = background, 1..80 = COCO classes.
    Also returns names (index = label) and present[r, k] = class k appears anywhere in image r."""
    f1, f2, f3 = (f"{cache}/val_patch_labels.npy", f"{cache}/val_present.npy", f"{cache}/val_class_names.json")
    if all(os.path.exists(f) for f in (f1, f2, f3)):
        return np.load(f1), np.load(f2), json.load(open(f3))
    from pycocotools.coco import COCO
    from PIL import Image
    co = COCO(f"{coco}/annotations/instances_val2017.json")
    cat_ids = sorted(co.getCatIds())
    names = ["background"] + [c["name"] for c in co.loadCats(cat_ids)]
    cat_to_idx = {c: k + 1 for k, c in enumerate(cat_ids)}
    labels = np.zeros((len(ids), N_IMG), np.uint8)
    present = np.zeros((len(ids), len(names)), bool)
    for r, i in enumerate(ids):
        info = co.imgs[i]
        m = np.zeros((info["height"], info["width"]), np.uint8)
        # large objects first so small ones stay visible on top
        for a in sorted(co.loadAnns(co.getAnnIds(imgIds=i)), key=lambda a: -a["area"]):
            k = cat_to_idx[a["category_id"]]
            m[co.annToMask(a) > 0] = k
            present[r, k] = True
        m = np.array(Image.fromarray(m).resize((224, 224), Image.NEAREST))  # same squash as the image
        p = m.reshape(14, 16, 14, 16).transpose(0, 2, 1, 3).reshape(N_IMG, 256)
        ks = np.array([0] + sorted(set(np.unique(p).tolist()) - {0}))
        cnt = np.stack([(p == k).sum(1) for k in ks], 1)
        labels[r] = ks[cnt.argmax(1)]
        if r % 500 == 0:
            print("labels", r, "/", len(ids), flush=True)
    np.save(f1, labels), np.save(f2, present), json.dump(names, open(f3, "w"))
    return labels, present, names


# ---------------------------------------------------------------- model with interventions
def _forward(self, h, valid):
    """Same computation as model.MoE.forward, plus scoped interventions read from self._iv:
       scope: 'image'|'word'; swap=(i,j); zero_expert=i; zero_all=True; zero_pos=bool[B,196] (image patches)."""
    B, L, d = h.shape
    x = h.reshape(B * L, d)
    p = F.softmax(self.router(x).float(), dim=-1)
    top_p, e = p.max(-1)
    self.route, self.probs = e.reshape(B, L), p.reshape(B, L, self.n)
    run, zsel = e, None
    iv = getattr(self, "_iv", None)
    if iv:
        pos = torch.arange(L, device=h.device).repeat(B)
        scope = iv.get("scope")
        inscope = None if scope is None else (pos < N_IMG if scope == "image" else pos >= N_IMG)
        if "swap" in iv:
            i, j = iv["swap"]
            run = torch.where(inscope & (e == i), torch.full_like(e, j), e)
        if "zero_expert" in iv:
            zsel = inscope & (e == iv["zero_expert"])
        if iv.get("zero_all"):
            zsel = inscope
        if "zero_pos" in iv:
            z = torch.zeros(B, L, dtype=torch.bool, device=h.device)
            z[:, :N_IMG] = iv["zero_pos"]
            zsel = z.reshape(-1)
    out = None
    for i in range(self.n):
        idx = (run == i).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        y = self.experts[i](x[idx])
        if out is None:
            out = y.new_zeros(B * L, d)
        out.index_copy_(0, idx, y)
    out = out * top_p.unsqueeze(-1).to(out.dtype)  # weight = router prob of the originally routed expert
    if zsel is not None:
        out = out.masked_fill(zsel.unsqueeze(-1), 0)
    return out.reshape(B, L, d)


def load_model(run, vocab_size, device, which="last"):
    """which = "last" (ckpt.pt, the final epoch) or "best" (best.pt, the epoch with the lowest dev NLL)."""
    c = torch.load(f"{run}/{'best.pt' if which == 'best' else 'ckpt.pt'}", map_location=device)
    model = Captioner(vocab_size, moe_layer=c["args"]["moe_layer"]).to(device).eval()
    model.load_state_dict(c["model"])
    if model.moe is not None:
        model.moe._iv = None
        model.moe.forward = types.MethodType(_forward, model.moe)
    return model, c["args"]


class Subset:
    """Pre-assembled batches over the captions of selected val images (features kept on the device once)."""

    def __init__(self, data, img_rows, device, batch=256):
        img_rows = np.asarray(sorted(img_rows))
        local = {int(r): k for k, r in enumerate(img_rows)}
        self.device, self.img_rows = device, img_rows
        self.feats = torch.from_numpy(np.ascontiguousarray(data.feats[img_rows])).to(device)  # fp16
        sel = np.where(np.isin(data.rows, img_rows))[0]
        self.batches = []
        for s in range(0, len(sel), batch):
            idx = sel[s:s + batch]
            t = data.toks[idx]
            n = int((t != PAD).sum(1).max())
            t = t[:, :n]
            pos = torch.from_numpy(data.pos[idx][:, :n].astype(np.int64))
            self.batches.append({
                "idx": idx, "img": torch.tensor([local[int(r)] for r in data.rows[idx]]).to(device),
                "inp": t[:, :-1].to(device), "tgt": t[:, 1:].to(device), "pin": pos[:, :-1], "ptg": pos[:, 1:]})


@torch.no_grad()
def run(model, sub, iv=None, per_token=False, collect_route=False):
    """Mean caption NLL (nats/word). iv: dict, or callable(batch)->dict, applied to the MoE layer."""
    dev = sub.device
    model.eval()
    tot, cnt, per, routes = 0.0, 0, [], []
    for b in sub.batches:
        if model.moe is not None:
            model.moe._iv = iv(b) if callable(iv) else iv
        f = sub.feats[b["img"]].float()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits = model(f, b["inp"])
        nll = F.cross_entropy(logits.float().flatten(0, 1), b["tgt"].flatten(), ignore_index=PAD,
                              reduction="none").view_as(b["tgt"])
        tot += nll.sum().item()
        cnt += (b["tgt"] != PAD).sum().item()
        if per_token:
            per.append(nll.cpu().numpy())
        if collect_route:
            routes.append(model.moe.route[:, N_IMG:].cpu().numpy())
    if model.moe is not None:
        model.moe._iv = None
    return tot / cnt, per, routes


@torch.no_grad()
def image_pass(model, data, device, bs=250, want_h=False):
    """Router decisions for every image token. Image tokens never attend to words, so a one-word input suffices."""
    N = len(data.ids)
    route = np.zeros((N, N_IMG), np.uint8)
    probs = np.zeros((N, N_IMG, N_EXP), np.float16)
    hs = np.zeros((N, N_IMG, 384), np.float16) if want_h else None
    store = {}
    hook = model.moe.register_forward_pre_hook(lambda m, a: store.__setitem__("h", a[0][:, :N_IMG])) if want_h else None
    for s in range(0, N, bs):
        f = torch.from_numpy(np.asarray(data.feats[s:s + bs])).to(device).float()
        words = torch.full((len(f), 1), BOS, device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            model(f, words)
        route[s:s + bs] = model.moe.route[:, :N_IMG].cpu().numpy()
        probs[s:s + bs] = model.moe.probs[:, :N_IMG].cpu().numpy()
        if want_h:
            hs[s:s + bs] = store["h"].float().cpu().numpy()
    if hook:
        hook.remove()
    return route, probs, hs


# ---------------------------------------------------------------- k-means baseline
def kmeans(X, k=N_EXP, iters=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = X.float()
    C = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
    return C


def kmeans_assign(X, C, chunk=100000):
    return torch.cat([torch.cdist(X[s:s + chunk].float(), C).argmin(1) for s in range(0, len(X), chunk)])


def kmeans_labels(arr, n_fit=200000, seed=0):
    """arr: (N,196,d) -> (N,196) cluster ids. Fit on a random subset of tokens."""
    N, P, d = arr.shape
    flat = torch.from_numpy(np.ascontiguousarray(arr.reshape(-1, d)))
    g = torch.Generator().manual_seed(seed)
    sub = flat[torch.randperm(len(flat), generator=g)[:n_fit]]
    C = kmeans(sub, seed=seed)
    return kmeans_assign(flat, C).numpy().reshape(N, P)


def position_zones():
    r, c = np.divmod(np.arange(N_IMG), 14)
    return (r // 7) * 4 + (c // 4)  # 2 x 4 spatial zones
