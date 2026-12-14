"""Q1-Q4 + caption-quality evaluation of trained runs.

usage (from ~/moe):
  python3 eval_models.py runs/lam1e-2_s0 runs/pooled1e-2_s0 --out results
  python3 eval_models.py runs_8ep/lam0_s0 --out results_8ep --parts q1,q2 --n-caption-images 500
parts: cap (BLEU-4/CIDEr/object recall), q1 (routing-object alignment), q2 (expert vs part of speech),
       q3 (swap loss), q4 (class-specific interventions)
"""
import argparse, json, os, time
import numpy as np, torch
from data import build_vocab, BOS, EOS, PAD, UNK
from model import N_IMG
import evalkit as K
from evalkit import (N_EXP, POS_LIST, POS_IDX, SPECIAL_POS, CLASS_WORDS, clean, joint, entropy, mutual_info, mi_pair)


# ================================================================ caption quality
@torch.no_grad()
def generate(model, data, device, max_len=20, bs=250):
    N = len(data.ids)
    out = []
    for s in range(0, N, bs):
        f = torch.from_numpy(np.asarray(data.feats[s:s + bs])).to(device).float()
        words = torch.full((len(f), 1), BOS, device=device)
        done = torch.zeros(len(f), dtype=torch.bool, device=device)
        for _ in range(max_len):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(f, words)[:, -1].float()
            logits[:, [PAD, BOS, UNK]] = -1e9
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            done = done | (nxt == EOS)
            words = torch.cat([words, nxt[:, None]], 1)
            if done.all():
                break
        for row in words[:, 1:].tolist():
            ws = []
            for t in row:
                if t in (EOS, PAD):
                    break
                ws.append(data.vocab[t])
            out.append(ws)
    return out


def eval_caption(gen, data, labels, present, names):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    res = {r: [" ".join(g) if g else "a"] for r, g in enumerate(gen)}
    gts = {r: data.refs[r] for r in range(len(gen))}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)
    out = {"bleu4": bleu[3], "bleu1": bleu[0], "cider": cider,
           "mean_len": float(np.mean([len(g) for g in gen])),
           "distinct_words": len({w for g in gen for w in g})}
    # object-word recall / hallucination (CHAIR-like), 37 classes with a word list
    hit = tot = ment = hall = 0
    per_class = {}
    gsets = [set(g) for g in gen]
    for k, name in enumerate(names):
        if name not in CLASS_WORDS:
            continue
        ws = CLASS_WORDS[name]
        big = (labels == k).sum(1) >= 4
        mentioned = np.array([bool(gs & ws) for gs in gsets])
        h, t = int((big & mentioned).sum()), int(big.sum())
        mn, hl = int(mentioned.sum()), int((mentioned & ~present[:, k]).sum())
        hit, tot, ment, hall = hit + h, tot + t, ment + mn, hall + hl
        per_class[name] = {"recall": h / t if t else None, "n_images": t}
    out["object_recall"] = hit / max(tot, 1)
    out["hallucination_rate"] = hall / max(ment, 1)
    out["per_class"] = per_class
    return out


# ================================================================ Q1
def q1_stats(assign, labels, with_iou=False):
    """assign, labels: (N,196). IoU(e,c) = sum_x |R_e & L_c| / sum_x |R_e | L_c| ; A = I(E;C)/H(C)."""
    Kc = 81  # background + 80 COCO classes
    J = joint(assign, labels, N_EXP, Kc)
    ne, nc = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
    iou = J / np.maximum(ne + nc - J, 1)
    active = (ne[:, 0] / J.sum()) >= 0.02
    out = {"A": mutual_info(J) / entropy(J.sum(0)),
           "A_obj": mutual_info(J[:, 1:]) / entropy(J[:, 1:].sum(0)),  # object patches only
           "mean_best_iou": float(iou[active][:, 1:].max(1).mean()) if active.any() else None,
           "expert_share": (ne[:, 0] / J.sum())}
    if with_iou:
        out["iou"] = iou
        out["top_classes"] = {int(e): [(int(c), float(iou[e, c])) for c in np.argsort(-iou[e])[:3]] for e in range(N_EXP)}
        out["joint"] = J
    return out, J


def eval_q1(route, hs, labels, base, rng):
    res, J = q1_stats(route, labels, with_iou=True)
    b = {"random": q1_stats(rng.permutation(route.ravel()).reshape(route.shape), labels)[0],
         "position": q1_stats(base["position"], labels)[0],
         "kmeans_encoder": q1_stats(base["kmeans_encoder"], labels)[0]}
    if hs is not None:
        b["kmeans_router_input"] = q1_stats(K.kmeans_labels(hs), labels)[0]
    res["baselines"] = b
    return res, J


# ================================================================ Q2
def eval_q2(model, data, sub, rng):
    _, _, routes = K.run(model, sub, collect_route=True)
    E, PI, PT, W, T = [], [], [], [], []
    for b, r in zip(sub.batches, routes):
        m = (b["tgt"] != PAD).cpu().numpy()
        t = np.broadcast_to(np.arange(m.shape[1]), m.shape)
        E.append(r[m]); PI.append(b["pin"].numpy()[m]); PT.append(b["ptg"].numpy()[m])
        W.append(b["inp"].cpu().numpy()[m]); T.append(t[m])
    E, PI, PT, W, T = map(np.concatenate, (E, PI, PT, W, T))
    share = np.bincount(E, minlength=N_EXP) / len(E)
    nP = len(POS_LIST)
    shuf = lambda f: float(np.mean([f(rng.permutation(E)) for _ in range(5)]))

    def A(pos, e, keep=None):
        k = np.ones(len(e), bool) if keep is None else keep
        i, _, hp = mi_pair(e[k], pos[k], N_EXP, nP)
        return i / hp

    content_in = ~np.isin(PI, list(SPECIAL_POS))
    content_tg = ~np.isin(PT, list(SPECIAL_POS))
    out = {"n_tokens": int(len(E)), "word_expert_share": share, "top_share": float(share.max()),
           "A_in": A(PI, E), "A_in_shuffled": shuf(lambda e: A(PI, e)),
           "A_tgt": A(PT, E), "A_tgt_shuffled": shuf(lambda e: A(PT, e)),
           "A_in_content": A(PI, E, content_in), "A_in_content_shuffled": shuf(lambda e: A(PI, e, content_in)),
           "A_tgt_content": A(PT, E, content_tg), "A_tgt_content_shuffled": shuf(lambda e: A(PT, e, content_tg))}
    hE = entropy(np.bincount(E, minlength=N_EXP))
    out["H_expert_nats"] = hE
    # how much of the expert choice is explained by the current word identity / by position (normalised by H(E))
    cnt = np.bincount(W, minlength=len(data.vocab))
    frequent = cnt[W] >= 20
    if hE > 0.05:
        i, _, _ = mi_pair(E[frequent], W[frequent], N_EXP, len(data.vocab))
        out["word_identity_frac"] = i / hE
        out["word_identity_frac_shuffled"] = shuf(lambda e: mi_pair(e[frequent], W[frequent], N_EXP, len(data.vocab))[0] / hE)
        i, _, _ = mi_pair(E, T, N_EXP, int(T.max()) + 1)
        out["position_frac"] = i / hE
        out["position_frac_shuffled"] = shuf(lambda e: mi_pair(e, T, N_EXP, int(T.max()) + 1)[0] / hE)
    Jp = joint(E, PI, N_EXP, nP)
    out["pos_by_expert_input"] = {POS_LIST[p]: (Jp[:, p] / max(Jp.sum(), 1)).tolist() for p in range(nP)}
    out["top_words_by_expert"] = {int(e): [(data.vocab[w], int(c)) for w, c in
                                           sorted(zip(*np.unique(W[E == e], return_counts=True)), key=lambda x: -x[1])[:6]]
                                  for e in range(N_EXP) if share[e] >= 0.02}
    return out


# ================================================================ Q3
def eval_q3(model, sub, img_share, word_share, min_share):
    base, _, _ = K.run(model, sub)
    out = {"base_nll": base}
    for scope, share in (("image", img_share), ("word", word_share)):
        act = [i for i in range(N_EXP) if share[i] >= min_share]
        zero_all = K.run(model, sub, {"scope": scope, "zero_all": True})[0] - base
        Dz, Ds = np.full(N_EXP, np.nan), np.full((N_EXP, N_EXP), np.nan)
        for i in act:
            Dz[i] = K.run(model, sub, {"scope": scope, "zero_expert": i})[0] - base
            for j in act:
                if j != i:
                    Ds[i, j] = K.run(model, sub, {"scope": scope, "swap": (i, j)})[0] - base
        S = None
        if len(act) >= 2 and np.nanmean(Dz) >= 0.005:  # ratio is unstable when removing an expert barely matters (threshold is a heuristic)
            S = float(np.nansum(Ds) / ((len(act) - 1) * np.nansum(Dz)))
        out[scope] = {"share": share, "active": act, "n_active": len(act), "delta_zero_all": zero_all,
                      "delta_zero": Dz, "delta_swap": Ds, "S": S,
                      "mean_swap": float(np.nanmean(Ds)) if len(act) >= 2 else None,
                      "mean_zero": float(np.nanmean(Dz)) if act else None}
    return out


# ================================================================ Q4
def sample_like(pool, counts, rng):
    m = np.zeros_like(pool)
    for r in range(len(pool)):
        idx = np.flatnonzero(pool[r])
        k = min(int(counts[r]), len(idx))
        if k:
            m[r, rng.choice(idx, k, replace=False)] = True
    return m


def eval_q4(model, data, device, labels, names, route, J, n_images, min_patches, seed):
    stoi = data.stoi
    res = {}
    for k, name in enumerate(names):
        if name not in CLASS_WORDS:
            continue
        words = CLASS_WORDS[name]
        wid = np.array([stoi[w] for w in words if w in stoi])
        cand = [int(r) for r in np.flatnonzero((labels == k).sum(1) >= min_patches) if data.img_words[int(r)] & words]
        if len(cand) < 20 or len(wid) == 0:
            continue
        cand = cand[:n_images]
        sub = K.Subset(data, cand, device)
        lab, rt = labels[sub.img_rows], route[sub.img_rows]
        e_star = int(J[:, k].argmax())
        purity = float(J[e_star, k] / J[:, k].sum())
        rng = np.random.default_rng(seed + k)
        m_cls = lab == k
        m_rnd = sample_like(~m_cls, m_cls.sum(1), rng)
        m_cls_e = m_cls & (rt == e_star)
        m_ctl_e = sample_like((~m_cls) & (rt == e_star), m_cls_e.sum(1), rng)
        masks = {n: torch.from_numpy(m).to(device) for n, m in
                 {"class": m_cls, "random": m_rnd, "class_expert": m_cls_e, "control_expert": m_ctl_e}.items()}
        _, per0, _ = K.run(model, sub, per_token=True)
        tgs = [b["tgt"].cpu().numpy() for b in sub.batches]
        nm = [np.isin(tg, wid) for tg in tgs]
        ot = [(b["ptg"].numpy() == POS_IDX["NOUN"]) & ~np.isin(tg, wid) & (tg != PAD) for b, tg in zip(sub.batches, tgs)]
        n_nm, n_ot = sum(int(m.sum()) for m in nm), sum(int(m.sum()) for m in ot)
        row = {"expert": e_star, "purity": purity, "n_images": len(cand), "n_name_positions": n_nm,
               "n_patches_class": int(m_cls.sum()), "n_patches_class_expert": int(m_cls_e.sum())}
        for cname, mk in masks.items():
            _, per1, _ = K.run(model, sub, iv=lambda b, mk=mk: {"zero_pos": mk[b["img"]]}, per_token=True)
            dn = sum(float(((p1 - p0) * m).sum()) for p1, p0, m in zip(per1, per0, nm))
            do = sum(float(((p1 - p0) * m).sum()) for p1, p0, m in zip(per1, per0, ot))
            row[cname] = {"delta_name": dn / max(n_nm, 1), "delta_other_nouns": do / max(n_ot, 1)}
        res[name] = row
    return res


def summarize_q4(res):
    cls = [r for r in res.values() if r.get("class")]
    if not cls:
        return {}
    spec_c = np.array([r["class"]["delta_name"] - r["random"]["delta_name"] for r in cls])
    spec_e = np.array([r["class_expert"]["delta_name"] - r["control_expert"]["delta_name"] for r in cls])
    pur = np.array([r["purity"] for r in cls])
    rank = lambda x: np.argsort(np.argsort(x))
    return {"n_classes": len(cls), "spec_class_mean": float(spec_c.mean()), "spec_class_pos": int((spec_c > 0).sum()),
            "spec_expert_mean": float(spec_e.mean()), "spec_expert_pos": int((spec_e > 0).sum()),
            "name_vs_other_class": float(np.mean([r["class"]["delta_name"] - r["class"]["delta_other_nouns"] for r in cls])),
            "purity_mean": float(pur.mean()),
            "purity_vs_spec_expert_rank_corr": float(np.corrcoef(rank(pur), rank(spec_e))[0, 1]) if len(cls) > 2 else None}


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--out", default="results")
    ap.add_argument("--parts", default="cap,q1,q2,q3,q4")
    ap.add_argument("--n-caption-images", type=int, default=1000, help="val images used for q2/q3")
    ap.add_argument("--q4-images", type=int, default=150)
    ap.add_argument("--q4-min-patches", type=int, default=4)
    ap.add_argument("--min-share", type=float, default=0.02, help="experts below this token share are ignored in swap loss")
    ap.add_argument("--viz", type=int, default=0, help="save routing figures for this many images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tagger", default="nltk", choices=["nltk", "stub"])
    ap.add_argument("--ckpt", default="last", choices=["last", "best"], help="last = ckpt.pt, best = best.pt (lowest dev NLL)")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    vocab = build_vocab(a.coco, a.feats)
    tagger = K.nltk_tagger if a.tagger == "nltk" else (lambda ws: [["NOUN" if w in {"dog", "person", "man", "sofa", "cat", "table"} else "X" for w in c] for c in ws])
    data = K.EvalData(a.coco, a.feats, vocab, tagger=tagger)
    labels, present, names = K.patch_labels(a.coco, data.ids)
    rng = np.random.default_rng(a.seed)
    N = len(data.ids)
    print("val images:", N, "| classes with word lists:", sum(n in CLASS_WORDS for n in names), flush=True)

    base = {"position": np.tile(K.position_zones(), (N, 1))}
    if "q1" in parts:
        print("k-means on encoder features ...", flush=True)
        base["kmeans_encoder"] = K.kmeans_labels(np.asarray(data.feats))
    sub = K.Subset(data, range(min(a.n_caption_images, N)), device) if parts & {"q2", "q3"} else None

    for run_dir in a.runs:
        name = os.path.basename(os.path.normpath(run_dir))
        t0 = time.time()
        model, targs = K.load_model(run_dir, len(vocab), device, a.ckpt)
        res = {"run": run_dir, "args": targs, "ckpt": a.ckpt}
        if "cap" in parts:
            gen = generate(model, data, device)
            res["caption"] = eval_caption(gen, data, labels, present, names)
            json.dump([" ".join(g) for g in gen[:300]], open(f"{a.out}/{name}_captions.json", "w"), indent=0)
        if model.moe is not None and parts & {"q1", "q2", "q3", "q4"}:
            route, probs, hs = K.image_pass(model, data, device, want_h="q1" in parts)
            res["image_load"] = np.bincount(route.ravel(), minlength=N_EXP) / route.size
            if "q1" in parts:
                q1, J = eval_q1(route, hs, labels, base, rng)
                q1["class_names"] = names
                res["q1"] = q1
            else:
                J = joint(route, labels, N_EXP, 81)
            if "q2" in parts:
                res["q2"] = eval_q2(model, data, sub, rng)
            if "q3" in parts:
                n = len(sub.img_rows)
                img_share = np.bincount(route[:n].ravel(), minlength=N_EXP) / route[:n].size
                word_share = np.asarray(res["q2"]["word_expert_share"]) if "q2" in res else word_load(model, sub)
                res["q3"] = eval_q3(model, sub, img_share, word_share, a.min_share)
            if "q4" in parts:
                q4 = eval_q4(model, data, device, labels, names, route, J, a.q4_images, a.q4_min_patches, a.seed)
                res["q4"] = {"per_class": q4, "summary": summarize_q4(q4)}
            if a.viz:
                import viz_routing
                viz_routing.make(data, route, probs, a.coco, a.out, name, a.viz)
        json.dump(clean(res), open(f"{a.out}/{name}.json", "w"), indent=1)
        print(f"{name}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


def word_load(model, sub):
    _, _, routes = K.run(model, sub, collect_route=True)
    e = np.concatenate([r[(b["tgt"] != PAD).cpu().numpy()] for b, r in zip(sub.batches, routes)])
    return np.bincount(e, minlength=N_EXP) / len(e)


if __name__ == "__main__":
    main()
