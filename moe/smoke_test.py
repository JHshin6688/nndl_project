import json, os, shutil, subprocess, sys, tempfile
import numpy as np
code = os.path.dirname(os.path.abspath(__file__))
d = tempfile.mkdtemp()
os.makedirs(f"{d}/coco/annotations"); os.makedirs(f"{d}/feats")
import data
n = data.N_DEV + 64
words = "a dog cat on the red sofa man riding horse".split()
rng = np.random.default_rng(0)
for split, m in [("train", n), ("val", 8)]:
    anns = [{"image_id": i, "caption": " ".join(rng.choice(words, rng.integers(4, 9)))} for i in range(m) for _ in range(1)]
    json.dump({"annotations": anns}, open(f"{d}/coco/annotations/captions_{split}2017.json", "w"))
    json.dump(list(range(m)), open(f"{d}/feats/{split}_ids.json", "w"))
    np.save(f"{d}/feats/{split}.npy", rng.standard_normal((m, 196, 384)).astype(np.float16))
env = dict(os.environ, PYTHONPATH=code)
def run(*args):
    subprocess.run([sys.executable, *args], cwd=d, env=env, check=True)
common = ["--coco", f"{d}/coco", "--feats", f"{d}/feats"]
for name, layer in [("moe", 1), ("dense", -1)]:
    run(f"{code}/train.py", *common, "--name", name, "--moe-layer", str(layer), "--epochs", "1", "--batch", "32")
for name, layer in [("moe_block1", 0), ("moe_nobal", 1)]:  # MoE in block 1; balance loss off
    run(f"{code}/train.py", *common, "--name", name, "--moe-layer", str(layer), "--lam", "0", "--epochs", "1", "--batch", "32")
run(f"{code}/train.py", *common, "--name", "moe", "--epochs", "2", "--batch", "32")  # resume
log = [json.loads(l) for l in open(f"{d}/runs/moe/log.jsonl")]
assert len(log) == 2 and log[0]["best"] and os.path.exists(f"{d}/runs/moe/best.pt")  # best.pt = lowest dev NLL so far
run(f"{code}/pilot.py", *common, "runs/moe")
shutil.rmtree(d)
print("SMOKE TEST OK")
