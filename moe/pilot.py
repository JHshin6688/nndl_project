"""Go/no-go: how much does dev caption NLL rise when the MoE output is zeroed at image vs word positions?"""
import argparse, os, torch
from data import Split, build_vocab, PAD
from model import Captioner, N_IMG
from train import nll

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
    ap.add_argument("--feats", default="feats")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = build_vocab(a.coco, a.feats)
    dev = Split(a.coco, a.feats, vocab, "dev")
    for run in a.runs:
        c = torch.load(f"{run}/ckpt.pt", map_location=device)
        model = Captioner(len(vocab), moe_layer=c["args"]["moe_layer"]).to(device).eval()
        model.load_state_dict(c["model"])
        scope = {"at": None}
        load = {"image": torch.zeros(8), "word": torch.zeros(8)}

        def pre(m, args):
            valid = args[1]
            z = torch.zeros_like(valid)
            if scope["at"] == "image":
                z[:, :N_IMG] = True
            elif scope["at"] == "word":
                z[:, N_IMG:] = True
            m.zero = z

        def post(m, args, out):
            if scope["at"] is None:
                v = args[1]
                load["image"] += torch.bincount(m.route[:, :N_IMG].flatten(), minlength=8).cpu()
                load["word"] += torch.bincount(m.route[:, N_IMG:][v[:, N_IMG:]], minlength=8).cpu()

        model.moe.register_forward_pre_hook(pre)
        model.moe.register_forward_hook(post)
        res = {}
        for at in [None, "image", "word"]:
            scope["at"] = at
            res[at] = nll(model, dev, device)
        print(f"\n{run}: layer={c['args']['moe_layer']}  dev NLL={res[None]:.4f}  "
              f"delta_image={res['image']-res[None]:+.4f}  delta_word={res['word']-res[None]:+.4f}")
        for k, v in load.items():
            print(f"  {k:5s} load per expert:", [round(x, 3) for x in (v / v.sum()).tolist()])

if __name__ == "__main__":
    main()
