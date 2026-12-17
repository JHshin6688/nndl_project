"""Identical-prefix routing and word-based forced routing on the trained MoE runs (teacher forcing, no retraining).

Run from moe/:
  PYTHONPATH=. python3 prefix_forced_routing.py runs/block[12]_*_s[0-9]   # the 24 MoE runs, then the tables
  PYTHONPATH=. python3 prefix_forced_routing.py                         # only rebuild the combined files / tables
Options: --out results_prefix  --ckpt best  --images 5000  --per-image 5  --min-images 10  --min-count 100  --batch 128

Data: val2017, the first --per-image captions of each image (the same captions as expert_numbers.py), tokenized as in
training (data.py: <bos> + at most 24 words + <eos>, words outside the vocabulary become <unk>). Every word position
of a caption is one prediction: position t reads <bos> w_1 .. w_t and predicts w_{t+1} (or <eos>). Padding is left out.
Everything runs in fp32 and eval mode. Expert ids are not matched across models.

Experiment 1, identical prefixes.  The prefix of position t is <bos> w_1 .. w_t (the token ids above; w_{t+1} is not
part of it), its length is t (0 = the <bos>-only position, kept apart). Because the decoder is causal, the state at
the last position of a prefix depends only on the image and the prefix, so each (image, prefix) pair is counted once
(its first occurrence). Prefixes that occur with at least --min-images distinct images are analysed. At the last
position we record the selected expert, the 8 router probabilities, the image share of the MoE block's attention and
how the image attention divides over the 80 COCO classes + background (heads averaged, before routing).
  D(p) = 1 - sum_e n(p,e) (n(p,e) - 1) / (N(p) (N(p) - 1)): the chance that two different images with prefix p are
  sent to different experts. "pair-weighted" means weighted by N(p), the number of (prefix, image) pairs.

Experiment 2, word-based forced routing.  On the held-out training images (data.N_DEV = 2000, not val2017) each
model's router picks an expert for every input word; for words seen at least --min-count times as input
(special tokens left out) e*(w) = argmax_e N(w, e) (ties: the lowest expert id; ties are counted) and
C(w) = max_e N(w, e) / sum_e N(w, e). Bins: Low C < 0.5, Medium 0.5 <= C < 0.8, High C >= 0.8.
On val2017, at every position whose input word has an e*: (A) original routing, (B) the position is sent to e*(w_t),
(C) the position is sent to its second-choice expert. In B and C only that ONE position changes; the router output
and the hidden state are kept, the expert's output is multiplied by the original top-1 probability (no
renormalization), and the loss is read at the same position. Positions before it are untouched by construction
(causal mask) and positions after it are not scored for this change, so earlier interventions never reach later
losses. This is computed for all positions at once: after the MoE block, every later block is run on the original
stream X and on the changed stream A, and position t's query, key and value come from A while all other keys and
values come from X (attention scores and weights of row t with its own column replaced). --check compares this with
running the model once per changed position.
  S = positions with e_t != e*(w_t). dL_word = L_forced - L_orig, dL_second = L_second - L_orig, nats per token,
  both on S. Also dL_forced over all eligible positions (unchanged ones count as 0).
Note: expert_numbers.py's "second" changes all positions of one expert at the same time and runs under fp16
autocast, so those numbers are not reused here.

Output (--out): per_run/<run>/... and the combined files
  prefix_availability.csv, prefix_frequency.csv                 (no model)
  prefix_routing_by_prefix.csv, prefix_routing_summary.csv, prefix_attention_by_expert.csv, prefix_examples.csv
  word_expert_mapping.csv, word_coverage.csv, forced_routing_by_word.csv, forced_routing_by_bin.csv,
  forced_routing_summary.csv, tables.md
  per_run/<run>/prefix_routing_raw.csv.gz, forced_routing_raw.csv.gz   (one row per pair / eligible position)
"""
import argparse, csv, glob, gzip, json, os, time, types
from collections import Counter
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*")
ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
ap.add_argument("--feats", default="feats")
ap.add_argument("--out", default="results_prefix")
ap.add_argument("--ckpt", default="best")
ap.add_argument("--images", type=int, default=5000)
ap.add_argument("--per-image", type=int, default=5)
ap.add_argument("--min-images", type=int, default=10)
ap.add_argument("--min-count", type=int, default=100)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--check", type=int, default=48, help="positions compared with one model run each (0 = no check)")
ap.add_argument("--redo", action="store_true")
a = ap.parse_args()

THRESH = sorted({2, 10, 30, 50, 100, a.min_images})
RT = [t for t in THRESH if t >= a.min_images]          # thresholds of the routing summary
BINS = ["Low", "Medium", "High"]
LAM = {"nobal": 0.0, "lam0.001": 0.001, "bal": 0.01, "lam0.1": 0.1}
NE = 8


def info(name):
    """block, lambda, seed from a run name like block1_lam0.1_s2."""
    p = name.split("_")
    return {"model_id": name, "moe_block": int(p[0][5:]), "lambda": LAM.get(p[1], p[1]), "seed": int(p[2][1:])}


def write_csv(path, head, rows):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fmt(x, nd=4):
    return "" if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else (round(float(x), nd) if isinstance(x, (float, np.floating)) else x)


def gini(counts):
    n = counts.sum()
    return float("nan") if n < 2 else 1.0 - float((counts * (counts - 1)).sum()) / (n * (n - 1))


os.makedirs(f"{a.out}/per_run", exist_ok=True)

# =========================================================== model-free part: captions, prefixes, availability
if a.runs or not os.path.exists(f"{a.out}/prefix_availability.csv"):
    from data import BOS, EOS, PAD, UNK, MAX_WORDS, build_vocab
    from experiments import Val
    vocab = build_vocab(a.coco, a.feats)
    val = Val(a.coco, a.feats, vocab, a.per_image)
    n_img = min(a.images, len(val.ids))
    items = [(i, j) for i in range(n_img) for j in range(len(val.words[i]))]
    stoi = val.stoi
    # flat arrays over all word positions, item-major, t = 0..n (the order of the valid positions of a batch)
    trie, parent, last_tok = {}, [-1], [BOS]           # prefix id 0 = <bos>
    F_row, F_item, F_t, F_inp, F_tgt, F_pid = [], [], [], [], [], []
    for k, (i, j) in enumerate(items):
        toks = [BOS] + [stoi.get(w, UNK) for w in val.words[i][j][:MAX_WORDS]] + [EOS]
        pid = 0
        for t in range(len(toks) - 1):
            if t > 0:
                key = (pid, toks[t])
                if key not in trie:
                    trie[key] = len(parent)
                    parent.append(pid)
                    last_tok.append(toks[t])
                pid = trie[key]
            F_row.append(i); F_item.append(k); F_t.append(t); F_inp.append(toks[t]); F_tgt.append(toks[t + 1]); F_pid.append(pid)
    F_row, F_item, F_t, F_inp, F_tgt, F_pid = map(np.array, (F_row, F_item, F_t, F_inp, F_tgt, F_pid))
    parent, n_pref = np.array(parent), len(parent)
    plen = np.zeros(n_pref, int)
    for p in range(1, n_pref):                         # children always have larger ids than their parent
        plen[p] = plen[parent[p]] + 1

    def ptext(p):
        ws = []
        while p > 0:
            ws.append(vocab[last_tok[p]])
            p = parent[p]
        return " ".join(reversed(ws)) if ws else "<bos>"

    key = F_pid.astype(np.int64) * n_img + F_row
    _, first = np.unique(key, return_index=True)       # first occurrence of every (prefix, image) pair
    pair_pid, pair_row = F_pid[first], F_row[first]
    N_img = np.bincount(pair_pid, minlength=n_pref)    # distinct images per prefix
    N_pos = np.bincount(F_pid, minlength=n_pref)       # positions per prefix (repeats within an image counted)
    flag = np.zeros(len(F_pid), bool)
    flag[first[N_img[pair_pid] >= a.min_images]] = True  # positions of Experiment 1

    # ---- availability (written once; it does not depend on the model)
    rows, freq = [], []
    for L in list(range(0, int(plen.max()) + 1)) + ["1+"]:
        sel = plen >= 1 if L == "1+" else plen == L
        r = [L, int(sel.sum())]
        for th in THRESH:
            ps = sel & (N_img >= th)
            imgs = np.unique(pair_row[ps[pair_pid]])
            r += [int(ps.sum()), int(N_img[ps].sum()), len(imgs)]
        rows.append(r)
        if L != "1+":
            top = np.where(sel)[0][np.argsort(-N_img[sel], kind="stable")[:30]]
            freq += [[L, k + 1, ptext(p), int(N_img[p]), int(N_pos[p])] for k, p in enumerate(top)]
    head = ["prefix_length", "unique_prefixes"] + [f"{c}_ge{th}" for th in THRESH for c in ("prefixes", "pairs", "images")]
    write_csv(f"{a.out}/prefix_availability.csv", head, rows)
    write_csv(f"{a.out}/prefix_frequency.csv", ["prefix_length", "rank", "prefix", "n_images", "n_positions"], freq)
    json.dump({"images": n_img, "captions": len(items), "positions": int(len(F_pid)), "per_image": a.per_image,
               "prefixes": int(n_pref), "exp1_pairs": int(flag.sum()), "min_images": a.min_images},
              open(f"{a.out}/data_info.json", "w"), indent=1)
    print("availability: %d captions, %d positions, %d prefixes, %d (prefix, image) pairs with >= %d images"
          % (len(items), len(F_pid), n_pref, flag.sum(), a.min_images), flush=True)

# =========================================================== per run
if a.runs:
    import torch, torch.nn.functional as F
    import evalkit as K
    from data import Split
    from model import N_IMG
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels, _, names = K.patch_labels(a.coco, val.ids)
    lab_t = torch.from_numpy(labels[:n_img].astype(np.int64)).to(dev)
    NC = len(names)
    dev_split = Split(a.coco, a.feats, vocab, "dev")
    V = len(vocab)

    def heads(blk, x):
        B, L, d = x.shape
        q, k, v = blk.qkv(blk.n1(x)).reshape(B, L, 3, blk.heads, d // blk.heads).permute(2, 0, 3, 1, 4)
        return q, k, v                                      # [B, H, L, dh]

    def merge(o):
        B, H, L, dh = o.shape
        return o.transpose(1, 2).reshape(B, L, H * dh)

    def later_block(blk, X, alts, mask):
        """A dense block after the MoE block. X: original stream. alts: streams that differ from X at word rows;
        row t of an alternative stream stands for the world in which only position t was changed."""
        q, k, v = heads(blk, X)
        sc = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
        P = sc.masked_fill(~mask, float("-inf")).softmax(-1)
        Xo = X + blk.proj(merge(P @ v))
        out = [Xo + blk.mlp(blk.n2(Xo))]
        for A in alts:
            q2, k2, v2 = heads(blk, A)
            s2 = (q2 @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
            dg = (q2 * k2).sum(-1) / q.shape[-1] ** 0.5                       # own key comes from A
            s2 = s2 - torch.diag_embed(s2.diagonal(dim1=-2, dim2=-1)) + torch.diag_embed(dg)
            P2 = s2.masked_fill(~mask, float("-inf")).softmax(-1)
            o2 = P2 @ v + P2.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) * (v2 - v)  # own value comes from A
            Ao = A + blk.proj(merge(o2))
            out.append(Ao + blk.mlp(blk.n2(Ao)))
        return out

    def run_batch(model, f, inp, forced=None):
        """Returns logits for (orig, forced, second), routing, attention numbers of the MoE block.
        forced: long [B, T] expert per position (-1 = keep the original expert)."""
        B, T = inp.shape
        x = torch.cat([model.proj(f) + model.img_pos, model.word(inp) + model.word_pos[:T]], 1)
        L = x.shape[1]
        mask = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        mask[:N_IMG, :N_IMG] = True
        valid = torch.cat([torch.ones(B, N_IMG, dtype=torch.bool, device=x.device), inp != PAD], 1)
        streams, r = [x], {}
        for bi, blk in enumerate(model.blocks):
            if bi < M:
                streams = [blk(streams[0], mask, valid)]
            elif bi == M:
                X = streams[0]
                q, k, v = heads(blk, X)
                P = ((q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5).masked_fill(~mask, float("-inf")).softmax(-1)
                xm = X + blk.proj(merge(P @ v))
                w = P[:, :, N_IMG:].mean(1)                                        # [B, T, L], heads averaged
                r["img"] = w[..., :N_IMG].sum(-1)
                r["patch"] = w[..., :N_IMG] / r["img"].unsqueeze(-1)
                h = blk.n2(xm)
                img = blk.img_ffn(h[:, :N_IMG])
                hw = h[:, N_IMG:]
                moe = blk.mlp
                p = F.softmax(moe.router(hw).float(), -1)
                top = p.topk(2, -1)
                Y = torch.stack([moe.experts[i](hw) for i in range(moe.n)], 2)    # [B, T, 8, d]
                wt = top.values[..., :1]
                pick = lambda e: Y.gather(2, e[..., None, None].expand(B, T, 1, Y.shape[-1]))[:, :, 0] * wt
                e1, e2 = top.indices[..., 0], top.indices[..., 1]
                ef = e1 if forced is None else torch.where(forced >= 0, forced, e1)
                streams = [xm + torch.cat([img, pick(e)], 1) for e in (e1, ef, e2)]
                r.update(p=p, e1=e1, e2=e2, top_p=top.values[..., 0])
            else:
                streams = later_block(blk, streams[0], streams[1:], mask)
        r["logits"] = [model.head(model.norm(s[:, N_IMG:])) for s in streams]
        return r

    def ref_forward(self, h, valid):
        """model.MoE.forward, with self._force = (t, expert) changing one word position of a batch of one."""
        B, L, d = h.shape
        x = h.reshape(B * L, d)
        p = F.softmax(self.router(x).float(), dim=-1)
        top_p, e = p.max(-1)
        run = e.clone()
        if self._force is not None:
            run[self._force[0]] = self._force[1]
        out = x.new_zeros(B * L, d)
        for i in range(self.n):
            idx = (run == i).nonzero(as_tuple=True)[0]
            if idx.numel():
                out.index_copy_(0, idx, self.experts[i](x[idx]))
        return (out * top_p.unsqueeze(-1)).reshape(B, L, d)

    def check(model, f, inp, tgt, forced, r, n):
        """Single-position losses of run_batch against one full model run per changed position."""
        moe = model.moe
        old = moe.forward
        moe.forward, moe._force = types.MethodType(ref_forward, moe), None
        base = model(f, inp)
        d0 = (base - r["logits"][0]).abs().max().item()
        lf = [F.cross_entropy(lg.flatten(0, 1), tgt.flatten(), reduction="none").view_as(tgt) for lg in r["logits"]]
        cand = [(b, t) for b in range(inp.shape[0]) for t in range(inp.shape[1]) if tgt[b, t] != PAD]
        rng = np.random.default_rng(0)
        ch = [c for c in cand if forced[c] >= 0 and forced[c] != r["e1"][c]]
        picks = ch[: n // 2] + [cand[i] for i in rng.choice(len(cand), min(n - min(n // 2, len(ch)), len(cand)), replace=False)]
        diff = 0.0
        for b, t in picks:
            for s, ex in ((1, int(forced[b, t]) if forced[b, t] >= 0 else int(r["e1"][b, t])), (2, int(r["e2"][b, t]))):
                moe._force = (t, ex)
                lg = model(f[b:b + 1], inp[b:b + 1])
                ref = F.cross_entropy(lg[0, t:t + 1], tgt[b, t:t + 1]).item()
                diff = max(diff, abs(ref - lf[s][b, t].item()))
        moe.forward, moe._force = old, None
        return {"logit_diff_orig": d0, "loss_diff_single_position": diff, "positions": len(picks), "changed": min(n // 2, len(ch))}

    for run_dir in a.runs:
        name = os.path.basename(os.path.normpath(run_dir))
        od = f"{a.out}/per_run/{name}"
        if os.path.exists(f"{od}/done.json") and not a.redo:
            print("have", name, flush=True)
            continue
        os.makedirs(od, exist_ok=True)
        t0 = time.time()
        model, targs = K.load_model(run_dir, V, dev, a.ckpt)
        if model.moe is None:
            print("skip (dense)", name, flush=True)
            continue
        M = targs["moe_layer"]
        mi = info(name)
        mcols = [mi["moe_block"], mi["lambda"], mi["seed"], name]
        MH = ["moe_block", "lambda", "seed", "model_id"]
        with torch.no_grad():
            # ---------------- dev: N(w, e) on the held-out training images
            Nwe = np.zeros((V, NE), np.int64)
            for s in range(0, len(dev_split), 256):
                f, inp, tgt = dev_split.batch(np.arange(s, min(s + 256, len(dev_split))), dev)
                r = run_batch(model, f, inp)
                ok = (tgt != PAD) & (inp > UNK)
                np.add.at(Nwe, (inp[ok].cpu().numpy(), r["e1"][ok].cpu().numpy()), 1)
            tot = Nwe.sum(1)
            sel_w = np.where(tot >= a.min_count)[0]
            estar = np.full(V, -1, np.int64)
            Cw = np.full(V, np.nan)
            binw = np.full(V, -1)
            mx = Nwe.max(1)
            estar[sel_w] = Nwe[sel_w].argmax(1)                 # ties -> lowest expert id
            Cw[sel_w] = mx[sel_w] / tot[sel_w]
            binw[sel_w] = np.where(Cw[sel_w] < 0.5, 0, np.where(Cw[sel_w] < 0.8, 1, 2))
            ties = (Nwe == mx[:, None]).sum(1) > 1
            write_csv(f"{od}/word_expert_mapping.csv", MH + ["word", "n_dev", "e_star", "C", "bin", "tie"] + [f"n_e{e}" for e in range(NE)],
                      [mcols + [vocab[w], int(tot[w]), int(estar[w]), fmt(Cw[w]), BINS[binw[w]], int(ties[w])] + Nwe[w].tolist()
                       for w in sel_w[np.argsort(-tot[sel_w])]])
            estar_t = torch.from_numpy(estar).to(dev)

            # ---------------- val: original / forced / second, attention numbers
            keys = "e1 e2 top_p L0 L1 L2 img".split()
            col = {k: [] for k in keys}
            col["p"], col["cat"] = [], []
            ck = None
            for s in range(0, len(items), a.batch):
                ids = items[s:s + a.batch]
                tok = val.tokens([val.words[i][j] for i, j in ids])
                inp, tgt = tok[:, :-1].to(dev), tok[:, 1:].to(dev)
                rows_b = torch.tensor([i for i, _ in ids], device=dev)
                f = val.get([i for i, _ in ids]).to(dev).float()
                forced = estar_t[inp]
                r = run_batch(model, f, inp, forced)
                if ck is None and a.check:
                    ck = check(model, f, inp, tgt, forced, r, a.check)
                    print("check", name, ck, flush=True)
                    if ck["loss_diff_single_position"] > 1e-3 or ck["logit_diff_orig"] > 1e-3:
                        raise SystemExit("single-position intervention does not match the full model run")
                ok = tgt != PAD
                for kk, lg in zip(("L0", "L1", "L2"), r["logits"]):
                    col[kk].append(F.cross_entropy(lg.flatten(0, 1), tgt.flatten(), reduction="none").view_as(tgt)[ok].cpu())
                for kk in ("e1", "e2", "top_p", "img", "p"):
                    col[kk].append(r[kk][ok].cpu())
                # class distribution of the image attention, only at the positions of Experiment 1
                lo = int(np.searchsorted(F_item, s))
                hi = int(np.searchsorted(F_item, s + len(ids)))
                fb = torch.from_numpy(flag[lo:hi]).to(dev)
                rb = rows_b[:, None].expand_as(inp)[ok][fb]
                pt = r["patch"][ok][fb]
                col["cat"].append(torch.zeros(len(pt), NC, device=dev).scatter_add_(1, lab_t[rb], pt).cpu())
            R = {k: torch.cat(v).numpy() for k, v in col.items()}
            assert len(R["e1"]) == len(F_pid), "positions do not line up with the caption table"

        # ---------------- Experiment 1
        fi = np.where(flag)[0]
        cat = R["cat"]
        e_f, pid_f = R["e1"][fi], F_pid[fi]
        raw = []
        for n, k in enumerate(fi):
            raw.append(mcols + [val.ids[F_row[k]], ptext(F_pid[k]), int(plen[F_pid[k]]), vocab[F_inp[k]], int(R["e1"][k])]
                       + [fmt(x) for x in R["p"][k]] + [fmt(R["top_p"][k]), fmt(R["img"][k])] + [fmt(x) for x in cat[n]])
        write_csv(f"{od}/prefix_routing_raw.csv.gz", MH + ["image_id", "prefix", "prefix_length", "input_word", "selected_expert"]
                  + [f"p_e{e}" for e in range(NE)] + ["selected_prob", "image_share"] + [f"cat_{c.replace(' ', '_')}" for c in names], raw)
        up = np.unique(pid_f)
        cnt = np.zeros((len(up), NE), np.int64)
        loc = np.searchsorted(up, pid_f)
        np.add.at(cnt, (loc, e_f), 1)
        Np = cnt.sum(1)
        D = np.array([gini(c) for c in cnt])
        byp = []
        for u, p in enumerate(up):
            te = int(cnt[u].argmax())
            byp.append(mcols + [ptext(p), int(plen[p]), int(Np[u]), fmt(D[u]), te, fmt(cnt[u, te] / Np[u]), int((cnt[u] > 0).sum())]
                       + cnt[u].tolist() + [fmt(x) for x in cnt[u] / Np[u]])
        write_csv(f"{od}/prefix_routing_by_prefix.csv", MH + ["prefix", "prefix_length", "n_images", "D", "top_expert", "top_share",
                  "n_experts_used"] + [f"n_e{e}" for e in range(NE)] + [f"share_e{e}" for e in range(NE)], byp)
        Lp = plen[up]
        summ = []
        for g in ["0"] + [str(x) for x in range(1, 6)] + ["6+", "1+"]:
            gs = (Lp >= 1) if g == "1+" else (Lp >= 6) if g == "6+" else (Lp == int(g))
            for th in RT:
                ss = gs & (Np >= th)
                if not ss.any():
                    summ.append(mcols + [g, th, 0, 0, "", "", ""])
                    continue
                summ.append(mcols + [g, th, int(ss.sum()), int(Np[ss].sum()), fmt(D[ss].mean()),
                                     fmt((D[ss] * Np[ss]).sum() / Np[ss].sum()), fmt((D[ss] == 0).mean())])
        write_csv(f"{od}/prefix_routing_summary.csv", MH + ["length_group", "min_images", "n_prefixes", "n_pairs", "mean_D",
                  "pair_weighted_D", "share_D0"], summ)
        # attention per expert within a prefix (prefixes that use at least two experts)
        att = []
        img_f = R["img"][fi]
        for u, p in enumerate(up):
            if (cnt[u] > 0).sum() < 2:
                continue
            m = loc == u
            pm = cat[m].mean(0)
            for e in np.where(cnt[u] > 0)[0]:
                me = m & (e_f == e)
                ce = cat[me].mean(0)
                top3 = np.argsort(-ce[1:])[:3] + 1
                att.append(mcols + [ptext(p), int(plen[p]), int(Np[u]), int(e), int(me.sum()), fmt(img_f[me].mean()),
                                    fmt(img_f[m].mean()), fmt(ce[0]), fmt(pm[0]), fmt(np.abs(ce - pm).sum())]
                           + sum([[names[c], fmt(ce[c])] for c in top3], []))
        write_csv(f"{od}/prefix_attention_by_expert.csv", MH + ["prefix", "prefix_length", "n_images", "expert", "n_expert",
                  "image_share_expert", "image_share_prefix", "background_expert", "background_prefix", "L1_to_prefix_mean",
                  "top1_class", "top1_share", "top2_class", "top2_share", "top3_class", "top3_share"], att)
        ex = []
        big = np.where((Lp >= 1) & (Np >= 30))[0]
        div = big[np.lexsort((-Np[big], -D[big]))][:5]
        one = big[D[big] == 0]
        one = one[np.argsort(-Np[one], kind="stable")][:5]
        for rule, us in (("diverse: length >= 1, >= 30 images, largest D (ties: more images)", div),
                         ("single expert: length >= 1, >= 30 images, D = 0, most images", one)):
            for u in us:
                ex.append(mcols + [rule, ptext(up[u]), int(Lp[u]), int(Np[u]), fmt(D[u]),
                                   " ".join(f"E{e}:{c}" for e, c in enumerate(cnt[u]) if c)])
        write_csv(f"{od}/prefix_examples.csv", MH + ["selection_rule", "prefix", "prefix_length", "n_images", "D", "expert_counts"], ex)

        # ---------------- Experiment 2
        es = estar[F_inp]
        elig = es >= 0
        chg = elig & (es != R["e1"])
        bn = binw[F_inp]
        L0, L1, L2 = R["L0"], R["L1"], R["L2"]
        ei = np.where(elig)[0]
        write_csv(f"{od}/forced_routing_raw.csv.gz", MH + ["image_id", "caption", "position", "input_word", "target_word", "bin", "C",
                  "e_orig", "e_star", "e_second", "changed", "L_orig", "L_forced", "L_second"],
                  [mcols + [val.ids[F_row[k]], items[F_item[k]][1], int(F_t[k]), vocab[F_inp[k]], vocab[F_tgt[k]], BINS[bn[k]],
                            fmt(Cw[F_inp[k]]), int(R["e1"][k]), int(es[k]), int(R["e2"][k]), int(chg[k]),
                            fmt(L0[k], 5), fmt(L1[k], 5), fmt(L2[k], 5)] for k in ei])

        def agg(m):
            """numbers over the eligible positions m."""
            c = m & chg
            nc = int(c.sum())
            mean = lambda x: float(x.mean()) if len(x) else float("nan")
            return [int(m.sum()), nc, fmt(nc / m.sum() if m.sum() else float("nan")), fmt(mean(L0[c])), fmt(mean(L1[c])),
                    fmt(mean(L2[c])), fmt(mean(L1[c] - L0[c])), fmt(mean(L2[c] - L0[c])),
                    fmt(float(np.where(c, L1 - L0, 0)[m].mean()) if m.sum() else float("nan")),
                    fmt(mean((es[c] == R["e2"][c]).astype(float)))]

        AH = ["eligible", "changed", "changed_frac", "L_orig_changed", "L_forced_changed", "L_second_changed", "dL_forced",
              "dL_second", "dL_forced_all_eligible", "frac_estar_is_second"]
        byw = []
        inp_e = F_inp[ei]
        for w in sel_w:
            m = np.zeros(len(F_pid), bool)
            m[ei[inp_e == w]] = True
            if m.any():
                byw.append(mcols + [vocab[w], BINS[binw[w]], fmt(Cw[w]), int(estar[w])] + agg(m))
        write_csv(f"{od}/forced_routing_by_word.csv", MH + ["word", "bin", "C", "e_star"] + AH, byw)
        byb = []
        for b, bname in list(enumerate(BINS)) + [(None, "Overall")]:
            m = elig if b is None else elig & (bn == b)
            words = len(sel_w) if b is None else int((binw[sel_w] == b).sum())
            byb.append(mcols + [bname, words, len(np.unique(F_inp[m]))] + agg(m))
        write_csv(f"{od}/forced_routing_by_bin.csv", MH + ["bin", "words_selected", "words_in_val"] + AH, byb)
        special = F_inp <= UNK
        types_dev = int((tot > 0).sum())
        write_csv(f"{od}/word_coverage.csv", MH + ["word_types_dev", "word_types_selected", "val_tokens", "val_tokens_eligible",
                  "val_token_coverage", "unk_tokens_val"] + [f"words_e{e}" for e in range(NE)] + [f"words_{b}" for b in BINS],
                  [mcols + [types_dev, len(sel_w), int((~special).sum()), int(elig.sum()), fmt(elig.sum() / (~special).sum()),
                            int((F_inp == UNK).sum())] + [int((estar[sel_w] == e).sum()) for e in range(NE)]
                   + [int((binw[sel_w] == b).sum()) for b in range(3)]])
        json.dump({"run": name, "minutes": (time.time() - t0) / 60, "check": ck, "ties": int(ties[sel_w].sum()),
                   "exp1_pairs": int(len(fi))}, open(f"{od}/done.json", "w"), indent=1)
        print("done %s  %.1f min" % (name, (time.time() - t0) / 60), flush=True)


# =========================================================== combined files and tables
runs = sorted(d for d in glob.glob(f"{a.out}/per_run/*") if os.path.exists(f"{d}/done.json"))
FILES = ["prefix_routing_by_prefix", "prefix_routing_summary", "prefix_attention_by_expert", "prefix_examples",
         "word_expert_mapping", "word_coverage", "forced_routing_by_word", "forced_routing_by_bin"]
for fn in FILES:
    head, rows = None, []
    for d in runs:
        with open(f"{d}/{fn}.csv", newline="") as fh:
            rd = csv.reader(fh)
            h = next(rd)
            head = head or h
            rows += list(rd)
    if head:
        write_csv(f"{a.out}/{fn}.csv", head, rows)
if not runs:
    raise SystemExit(0)

summ = read_csv(f"{a.out}/prefix_routing_summary.csv")
byb = read_csv(f"{a.out}/forced_routing_by_bin.csv")
cov = read_csv(f"{a.out}/word_coverage.csv")
conds = sorted({(int(r["moe_block"]), float(r["lambda"])) for r in byb})
num = lambda x: float(x) if x not in ("", None) else float("nan")


def ms(vals, f="%.3f"):
    v = np.array([x for x in vals if np.isfinite(x)])
    return "-" if not len(v) else (f % v.mean()) + "±" + (f % v.std()) if len(v) > 1 else f % v[0]


def seeds(rows, key, f="%.3f"):
    v = [num(r[key]) for r in sorted(rows, key=lambda r: int(r["seed"]))]
    return " / ".join(f % x if np.isfinite(x) else "-" for x in v), ms(v, f)


def table(title, head, rows):
    return ["", "### " + title, "", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


out = ["# Identical-prefix routing and word-based forced routing", "",
       "Per-seed values are s0 / s1 / s2; mean ± std over seeds (population std). lambda = 0.01 is the main comparison."]
av = read_csv(f"{a.out}/prefix_availability.csv")
out += table("Table 1. Prefix availability (val2017, first %d captions per image; pairs = (prefix, image) pairs)" % a.per_image,
             ["length", "unique prefixes"] + [f">= {t} img" for t in THRESH] + [f"pairs (>= {a.min_images})", f"images (>= {a.min_images})"],
             [[r["prefix_length"], r["unique_prefixes"]] + [r[f"prefixes_ge{t}"] for t in THRESH]
              + [r[f"pairs_ge{a.min_images}"], r[f"images_ge{a.min_images}"]] for r in av if r["prefix_length"] == "1+" or int(r["unique_prefixes"]) and
              (int(r[f"prefixes_ge{a.min_images}"]) or int(r["prefix_length"]) <= 8)])
rows = []
for b, lam in conds:
    for g in ["0", "1", "2", "3", "4", "5", "6+", "1+"]:
        rr = [r for r in summ if int(r["moe_block"]) == b and float(r["lambda"]) == lam and r["length_group"] == g and int(r["min_images"]) == a.min_images]
        if not rr or not any(int(r["n_prefixes"]) for r in rr):
            continue
        d1, d2 = seeds(rr, "mean_D"), seeds(rr, "pair_weighted_D")
        rows.append([b, lam, "<bos>" if g == "0" else g, rr[0]["n_prefixes"], rr[0]["n_pairs"], d1[0], d1[1], d2[0], d2[1]])
out += table(f"Table 2. Identical-prefix routing, prefixes with >= {a.min_images} images (counts do not depend on the model)",
             ["block", "lambda", "length", "#prefixes", "#pairs", "mean D (seeds)", "mean D", "pair-weighted D (seeds)", "pair-weighted D"], rows)
rows = []
for b, lam in conds:
    for th in RT:
        rr = [r for r in summ if int(r["moe_block"]) == b and float(r["lambda"]) == lam and r["length_group"] == "1+" and int(r["min_images"]) == th]
        if rr and int(rr[0]["n_prefixes"]):
            rows.append([b, lam, f">= {th}", rr[0]["n_prefixes"], rr[0]["n_pairs"], seeds(rr, "mean_D")[1], seeds(rr, "pair_weighted_D")[1],
                         seeds(rr, "share_D0")[1]])
out += table("Table 2b. Length >= 1 by image threshold", ["block", "lambda", "min images", "#prefixes", "#pairs", "mean D",
             "pair-weighted D", "share of prefixes with D = 0"], rows)
rows = []
for b, lam in conds:
    for bn in BINS + ["Overall"]:
        rr = [r for r in byb if int(r["moe_block"]) == b and float(r["lambda"]) == lam and r["bin"] == bn]
        rows.append([b, lam, bn, seeds(rr, "words_selected", "%.0f")[0], seeds(rr, "eligible", "%.0f")[0], seeds(rr, "changed", "%.0f")[0],
                     ms([100 * num(r["changed_frac"]) for r in rr], "%.1f"), ms([num(r["dL_forced"]) for r in rr]),
                     ms([num(r["dL_second"]) for r in rr]), ms([num(r["dL_forced_all_eligible"]) for r in rr]),
                     ms([num(r["frac_estar_is_second"]) for r in rr], "%.2f")])
out += table("Table 3. Word-based forced routing (dL in nats per token on the changed positions; words / eligible / changed per seed)",
             ["block", "lambda", "bin", "words", "eligible", "changed", "changed %", "dL forced", "dL second",
              "dL forced, all eligible", "e* = second"], rows)
rows = []
for lam in sorted({l for _, l in conds}):
    for b in (1, 2):
        rs = [r for r in summ if int(r["moe_block"]) == b and float(r["lambda"]) == lam and r["length_group"] == "1+" and int(r["min_images"]) == a.min_images]
        rb = [r for r in byb if int(r["moe_block"]) == b and float(r["lambda"]) == lam and r["bin"] == "Overall"]
        r0 = [r for r in summ if int(r["moe_block"]) == b and float(r["lambda"]) == lam and r["length_group"] == "0" and int(r["min_images"]) == a.min_images]
        if rs or rb:
            rows.append([lam, b, seeds(r0, "mean_D")[1], seeds(rs, "mean_D")[1], seeds(rs, "pair_weighted_D")[1],
                         ms([100 * num(r["changed_frac"]) for r in rb], "%.1f"), ms([num(r["dL_forced"]) for r in rb]),
                         ms([num(r["dL_second"]) for r in rb]), ms([num(r["dL_forced_all_eligible"]) for r in rb])])
out += table("Table 4. Block 1 vs block 2", ["lambda", "block", "D at <bos>", f"mean D (length >= 1, >= {a.min_images} img)",
             "pair-weighted D", "changed %", "dL forced", "dL second", "dL forced, all eligible"], rows)
rows = [[r["moe_block"], r["lambda"], r["seed"], r["word_types_dev"], r["word_types_selected"], r["val_tokens"], r["val_tokens_eligible"],
         "%.1f" % (100 * num(r["val_token_coverage"])), " ".join(r[f"words_e{e}"] for e in range(NE)),
         " / ".join(r[f"words_{b}"] for b in BINS)] for r in cov]
out += table("Word coverage (words seen >= %d times in the held-out training captions)" % a.min_count,
             ["block", "lambda", "seed", "word types (dev)", "selected", "val tokens", "eligible", "coverage %",
              "selected words per expert E0..E7", "Low / Medium / High"], rows)
ex = read_csv(f"{a.out}/prefix_examples.csv")
rows = [[r["moe_block"], r["selection_rule"].split(":")[0], r["prefix"], r["n_images"], r["D"], r["expert_counts"]]
        for r in ex if float(r["lambda"]) == 0.01 and int(r["seed"]) == 0]
out += table("Example prefixes (lambda = 0.01, seed 0; rules in prefix_examples.csv)", ["block", "kind", "prefix", "images", "D", "experts"], rows)
chk = [json.load(open(f"{d}/done.json")) for d in runs]
out += ["", "Check of the single-position intervention (largest |difference| in loss against one full model run per position): "
        + ", ".join("%s %.1e" % (c["run"], c["check"]["loss_diff_single_position"]) for c in chk if c.get("check"))]
open(f"{a.out}/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
