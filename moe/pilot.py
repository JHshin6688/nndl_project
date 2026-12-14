"""Quick check of trained MoE runs on dev: how much does caption NLL rise when the MoE output is removed at the
word positions, or the image FFN output at the image positions, and how are the words spread over the experts?"""
import argparse, os, torch
from data import Split, build_vocab
from model import Captioner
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
        layer = c["args"]["moe_layer"]
        model = Captioner(len(vocab), moe_layer=layer).to(device).eval()
        model.load_state_dict(c["model"])
        scope = {"at": None}
        load = torch.zeros(model.moe.n)

        def pre(m, args):  # args = (h, valid) of the word positions
            m.zero = torch.ones_like(args[1]) if scope["at"] == "word" else None

        def post(m, args, out):
            if scope["at"] is None:
                load.add_(torch.bincount(m.route[args[1]], minlength=m.n).cpu())

        def image(m, args, out):
            return torch.zeros_like(out) if scope["at"] == "image" else out

        model.moe.register_forward_pre_hook(pre)
        model.moe.register_forward_hook(post)
        model.blocks[layer].img_ffn.register_forward_hook(image)
        res = {}
        for at in [None, "image", "word"]:
            scope["at"] = at
            res[at] = nll(model, dev, device)
        print(f"\n{run}: layer={layer}  dev NLL={res[None]:.4f}  "
              f"delta_image_ffn={res['image']-res[None]:+.4f}  delta_word_moe={res['word']-res[None]:+.4f}")
        print("  word load per expert:", [round(x, 3) for x in (load / load.sum()).tolist()])

if __name__ == "__main__":
    main()
