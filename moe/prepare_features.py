"""Extract frozen DINO ViT-S/16 patch features for COCO. Output: feats/{split}.npy [N,196,384] fp16."""
import argparse, json, os
import numpy as np, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader

class Images(Dataset):
    def __init__(self, root, files):
        self.root, self.files = root, files
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        # Squash to 224x224 (no crop): segmentation masks can be resized the same way later.
        img = Image.open(os.path.join(self.root, self.files[i])).convert("RGB").resize((224, 224), Image.BICUBIC)
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
        return (x - self.mean) / self.std

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=os.path.expanduser("~/coco"))
    ap.add_argument("--out", default="feats")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    vit = timm.create_model("vit_small_patch16_224.dino", pretrained=True).to(dev).eval()
    for split in ["val", "train"]:
        ann = json.load(open(f"{a.coco}/annotations/captions_{split}2017.json"))
        imgs = sorted(ann["images"], key=lambda d: d["id"])
        loader = DataLoader(Images(f"{a.coco}/{split}2017", [d["file_name"] for d in imgs]),
                            batch_size=128, num_workers=8, pin_memory=True)
        out = np.lib.format.open_memmap(f"{a.out}/{split}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(imgs), 196, 384))
        n = 0
        for step, x in enumerate(loader):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                f = vit.forward_features(x.to(dev, non_blocking=True))[:, 1:]  # drop CLS
            out[n:n + len(x)] = f.float().cpu().numpy().astype(np.float16)
            n += len(x)
            if step % 50 == 0:
                print(f"{split} {n}/{len(imgs)}", flush=True)
        assert n == len(imgs)
        out.flush()
        json.dump([d["id"] for d in imgs], open(f"{a.out}/{split}_ids.json", "w"))
    print("DONE")

if __name__ == "__main__":
    main()
