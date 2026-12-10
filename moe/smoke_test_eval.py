"""Synthetic end-to-end test of the evaluation code (CPU, fake COCO). Real NLTK tagging is replaced by a stub."""
import json, os, subprocess, sys, tempfile, shutil
import numpy as np, torch
from PIL import Image

code = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code)
d = tempfile.mkdtemp()
os.makedirs(f"{d}/coco/annotations"); os.makedirs(f"{d}/coco/val2017"); os.makedirs(f"{d}/feats"); os.makedirs(f"{d}/runs/moe_s0"); os.makedirs(f"{d}/runs/dense_s0")
rng = np.random.default_rng(0)
N = 60
cats = [(1, "person", ["man", "woman", "people"]), (18, "dog", ["dog", "puppy"]), (17, "cat", ["cat", "kitten"])]
imgs, caps, anns, cap_anns = [], [], [], []
for i in range(N):
    iid = 1000 + i
    imgs.append({"id": iid, "file_name": f"{iid}.jpg", "height": 48, "width": 64})
    Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(f"{d}/coco/val2017/{iid}.jpg")
    cid, _, ws = cats[i % 3]
    x1 = int(rng.integers(0, 20)); x2 = x1 + 30
    anns.append({"id": i + 1, "image_id": iid, "category_id": cid, "iscrowd": 0, "area": 30 * 40, "bbox": [x1, 4, 30, 40],
                 "segmentation": [[x1, 4, x2, 4, x2, 44, x1, 44]]})
    for _ in range(5):
        cap_anns.append({"image_id": iid, "id": len(cap_anns), "caption": f"A {rng.choice(ws)} on the sofa near a table."})
json.dump({"images": imgs, "annotations": cap_anns}, open(f"{d}/coco/annotations/captions_val2017.json", "w"))
json.dump({"images": imgs, "annotations": anns, "categories": [{"id": c, "name": n} for c, n, _ in cats]},
          open(f"{d}/coco/annotations/instances_val2017.json", "w"))
json.dump([im["id"] for im in imgs], open(f"{d}/feats/val_ids.json", "w"))
np.save(f"{d}/feats/val.npy", rng.standard_normal((N, 196, 384)).astype(np.float16))
vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "a", "on", "the", "sofa", "near", "table", "man", "woman", "people", "dog", "puppy", "cat", "kitten"]
json.dump(vocab, open(f"{d}/vocab.json", "w"))

from model import Captioner
import evalkit as K
torch.manual_seed(0)
for name, layer in [("moe_s0", 1), ("dense_s0", -1)]:
    m = Captioner(len(vocab), moe_layer=layer)
    torch.save({"model": m.state_dict(), "args": {"moe_layer": layer}}, f"{d}/runs/{name}/ckpt.pt")

# --- 1. patched forward == original forward; interventions behave as intended
ref = Captioner(len(vocab), moe_layer=1).eval()
ref.load_state_dict(torch.load(f"{d}/runs/moe_s0/ckpt.pt")["model"])
f, w = torch.randn(3, 196, 384), torch.randint(4, len(vocab), (3, 6))
with torch.no_grad():
    a = ref(f, w)
    model, _ = K.load_model(f"{d}/runs/moe_s0", len(vocab), "cpu")
    b = model(f, w)
    print("patched == original:", torch.allclose(a, b, atol=1e-6))
    route0 = model.moe.route.clone()
    model.moe._iv = {"scope": "image", "swap": (int(route0[0, 0]), (int(route0[0, 0]) + 1) % 8)}
    c = model(f, w)
    print("image-scope swap changes output:", not torch.allclose(a, c), "| word routes at the MoE layer unchanged:",
          bool((model.moe.route[:, 196:] == route0[:, 196:]).all()))
    model.moe._iv = {"scope": "word", "zero_all": True}
    c = model(f, w)
    print("word-scope zero changes output:", not torch.allclose(a, c))
    model.moe._iv = {"zero_pos": torch.zeros(3, 196, dtype=torch.bool)}
    print("empty zero_pos == baseline:", torch.allclose(a, model(f, w), atol=1e-6))
    # image routing from the one-word pass equals routing in a full pass
    model.moe._iv = None
    model(f, w)
    full = model.moe.route[:, :196].clone()
    model(f, w[:, :1])
    print("image routes independent of words:", bool((model.moe.route[:, :196] == full).all()))

# --- 2. full pipeline
env = dict(os.environ, PYTHONPATH=code)
cmd = [sys.executable, f"{code}/eval_models.py", "runs/moe_s0", "runs/dense_s0", "--coco", f"{d}/coco", "--feats", f"{d}/feats",
       "--out", "results", "--n-caption-images", "20", "--q4-images", "30", "--tagger", "stub", "--viz", "4"]
subprocess.run(cmd, cwd=d, env=env, check=True)
subprocess.run([sys.executable, f"{code}/summarize.py", "results"], cwd=d, env=env, check=True)
r = json.load(open(f"{d}/results/moe_s0.json"))
print("keys:", sorted(r))
print("figures:", sorted(f for f in os.listdir(f"{d}/results") if f.endswith(".png")))
shutil.rmtree(d)
print("EVAL SMOKE TEST OK")
