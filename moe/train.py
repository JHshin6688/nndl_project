import argparse, json, math, os, random, time
import numpy as np, torch, torch.nn.functional as F
from data import Split, build_vocab, read_through, PAD
from model import Captioner

@torch.no_grad()
def nll(model, split, device, batch=256):
    """Mean caption NLL per word (nats)."""
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(split), batch):
        f, inp, tgt = split.batch(np.arange(s, min(s + batch, len(split))), device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(f, inp)
        tot += F.cross_entropy(logits.flatten(0, 1).float(), tgt.flatten(), ignore_index=PAD, reduction="sum").item()
        n += (tgt != PAD).sum().item()
    return tot / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
    ap.add_argument("--feats", default="feats")
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--moe-layer", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--name", required=True)
    ap.add_argument("--balance", choices=["split", "pooled", "word"], default="split")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = f"runs/{a.name}"
    os.makedirs(out, exist_ok=True)

    vocab = build_vocab(a.coco, a.feats)
    print("reading features ...", flush=True)
    read_through(f"{a.feats}/train.npy")
    train = Split(a.coco, a.feats, vocab, "train")
    dev = Split(a.coco, a.feats, vocab, "dev", features=train.feats)
    model = Captioner(len(vocab), moe_layer=a.moe_layer).to(device)

    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=a.lr)
    steps = len(train) // a.batch
    total, warm = steps * a.epochs, min(1000, steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")  # T4: fp16 + loss scaling
    start, best = 0, float("inf")
    ckpt = f"{out}/ckpt.pt"
    if os.path.exists(ckpt):  # resume
        c = torch.load(ckpt, map_location=device)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"]); start = c["epoch"]
        best = c.get("best", best)
        print("resumed from epoch", start)

    for ep in range(start, a.epochs):
        model.train()
        order = np.random.default_rng(a.seed * 1000 + ep).permutation(len(train))
        t0 = time.time()
        for it in range(steps):
            f, inp, tgt = train.batch(order[it * a.batch:(it + 1) * a.batch], device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(f, inp)
            cap = F.cross_entropy(logits.flatten(0, 1).float(), tgt.flatten(), ignore_index=PAD)
            loss = cap
            if model.moe is not None:
                aux = {"split": model.moe.aux_split, "pooled": model.moe.aux, "word": model.moe.aux_word}[a.balance]
                loss = cap + a.lam * aux
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            if it % 100 == 0:
                print(f"ep{ep} {it}/{steps} cap={cap.item():.3f} {(time.time()-t0)/(it+1):.3f}s/it", flush=True)
        d = nll(model, dev, device)
        log = {"epoch": ep + 1, "dev_nll": d, "minutes": (time.time() - t0) / 60, "best": d < best}
        print(log, flush=True)
        open(f"{out}/log.jsonl", "a").write(json.dumps(log) + "\n")
        if d < best:  # best.pt = the epoch with the lowest dev NLL so far (model only)
            best = d
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "dev_nll": d, "args": vars(a)}, f"{out}/best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "best": best, "args": vars(a)}, ckpt)

if __name__ == "__main__":
    main()
