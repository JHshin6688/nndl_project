"""Synthetic end-to-end test of experiments.py (CPU, fake COCO, encoder without the DINO weights)."""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, torch
from PIL import Image

code = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code)
from data import tokenize
from model import Captioner
from objects import find_mentions, content_words
import experiments as X

# --- 1. caption words -> object classes, box geometry, choice of replacement images
m = find_mentions(tokenize("A man eats a hot dog while his dog watches the TV."))
assert m == {"person": [1], "hot dog": [4, 5], "dog": [8], "tv": [11]}
assert "dog" not in find_mentions(tokenize("two hot dogs on a plate")) and find_mentions(tokenize("the dog's bowl")) == {"dog": [1], "bowl": [2]}
assert content_words(tokenize("A dog on the grass.")) == {"dog", "grass"}
assert X.scale_boxes([[10, 10, 20, 20]], 448, 224).tolist() == [[5, 10, 15, 30]]  # rounded outwards
boxes = np.array([[10, 10, 60, 50], [80, 20, 110, 70]])
shifts, mask, rng = X.control_offsets(boxes), X.boxes_mask(boxes), np.random.default_rng(0)
for dx, dy in shifts[rng.choice(len(shifts), 200)]:
    moved = boxes + np.array([dx, dy, dx, dy])
    assert moved.min() >= 0 and moved.max() <= X.SIZE and not (X.boxes_mask(moved) & mask).any()
assert len(X.control_offsets(np.array([[0, 0, 150, 150]]))) == 0  # no room: the sample is dropped
words = [[tokenize(t)] for t in ["a dog on the grass", "a dog runs on grass", "a pizza on a plate", "a cat on a couch"]]
pick = X.choose_swaps(words, [(0, 0), (2, 0)], seed=0)
assert pick["similar"][0] == 1 and pick["similar_overlap"][0] == 2 and pick["unrelated"][0] in (2, 3) and pick["unrelated_overlap"][0] == 0
# the measures on labels with a known answer
e, img = rng.integers(0, 8, 4000), np.arange(4000)
A = X.alignment(e, np.array(["person", "animal", "vehicle", "food"])[e % 4], img, rng, shuffles=50)
assert abs(A["A"] - 1) < 1e-9 and A["shuffled_p95"] < 0.02  # the expert fixes the group
assert X.alignment(e, np.array(["person", "animal"])[rng.integers(0, 2, 4000)], img, rng, shuffles=50)["A"] < 0.02
# 5 captions of an image share the expert and the group, but expert and group are unrelated across images:
# A is above 0 by the repetition alone, and the shuffle across images shows the same level
e5, g5 = np.repeat(rng.integers(0, 8, 300), 5), np.repeat(np.array(["person", "animal", "vehicle"])[rng.integers(0, 3, 300)], 5)
A = X.alignment(e5, g5, np.repeat(np.arange(300), 5), rng, shuffles=200)
assert A["n_images"] == 300 and A["shuffled_mean"] > 0.01 and A["A"] < A["shuffled_max"]
sp = X.expert_spread(e + rng.normal(0, 1, 4000), e, img, rng, shuffles=50)  # expert i has mean i
assert abs(sp["range"] - 7) < 0.3 and sp["shuffled_range_p95"] < 1 and sp["n_experts"] == 8
assert sp["range_ci95"][0] < sp["range"] < sp["range_ci95"][1] and all(0.02 < v < 0.1 for v in sp["se"])
blobs = np.concatenate([rng.normal(10 * k, 1, (60, 5)) for k in range(8)]).astype(np.float16)
lab = X.nearest(blobs, X.kmeans(blobs, 8, 0, torch.device("cpu")))
assert len(set(lab)) == 8 and all(len(set(lab[60 * k:60 * k + 60])) == 1 for k in range(8))
print("words, boxes, replacement images and measures: ok")

# --- 2. full pipeline on fake data
d = tempfile.mkdtemp()
for p in ["coco/annotations", "coco/val2017", "feats", "runs/moe_s0", "runs/dense_s0"]:
    os.makedirs(f"{d}/{p}")
N = 40
cats = [(1, "person", "person", ["man", "woman"]), (18, "dog", "animal", ["dog", "puppy"]),
        (17, "cat", "animal", ["cat", "kitten"]), (3, "car", "vehicle", ["car", "taxi"])]
places = ["on the sofa", "near a table", "in the grass", "by a red wall"]
imgs, anns, cap_anns = [], [], []
for i in range(N):
    iid = 1000 + i
    imgs.append({"id": iid, "file_name": f"{iid}.jpg", "height": 96, "width": 128})
    Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(f"{d}/coco/val2017/{iid}.jpg")
    cid, _, _, ws = cats[i % 4]
    x1 = int(rng.integers(0, 40))
    anns.append({"id": i + 1, "image_id": iid, "category_id": cid, "iscrowd": 0, "area": 30 * 40, "bbox": [x1, 8, 30, 40]})
    for _ in range(5):
        cap_anns.append({"image_id": iid, "id": len(cap_anns), "caption": f"A {rng.choice(ws)} {rng.choice(places)}."})
json.dump({"images": imgs, "annotations": cap_anns}, open(f"{d}/coco/annotations/captions_val2017.json", "w"))
json.dump({"images": imgs, "annotations": anns, "categories": [{"id": c, "name": n, "supercategory": g} for c, n, g, _ in cats]},
          open(f"{d}/coco/annotations/instances_val2017.json", "w"))
json.dump([im["id"] for im in imgs], open(f"{d}/feats/val_ids.json", "w"))
np.save(f"{d}/feats/val.npy", rng.standard_normal((N, 196, 384)).astype(np.float16))
vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted({w for a in cap_anns for w in tokenize(a["caption"])})
json.dump(vocab, open(f"{d}/vocab.json", "w"))
torch.manual_seed(0)
for name, layer in [("moe_s0", 1), ("dense_s0", -1)]:
    torch.save({"model": Captioner(len(vocab), moe_layer=layer).state_dict(), "args": {"moe_layer": layer}}, f"{d}/runs/{name}/best.pt")
cmd = [sys.executable, f"{code}/experiments.py", "runs/moe_s0", "runs/dense_s0", "--coco", f"{d}/coco", "--feats", f"{d}/feats",
       "--out", "results_ab", "--batch", "16", "--random-encoder"]
env = dict(os.environ, PYTHONPATH=code)
subprocess.run(cmd, cwd=d, env=env, check=True)
subprocess.run(cmd, cwd=d, env=env, check=True)  # second call: replacement images and covered features come from eval_cache/
assert sorted(os.listdir(f"{d}/results_ab")) == [f"{n}_s0_{p}.{e}" for n in ("dense", "moe") for p in ("occlusion", "swap") for e in ("json", "npz")]
s, z = json.load(open(f"{d}/results_ab/moe_s0_swap.json")), np.load(f"{d}/results_ab/moe_s0_swap.npz")
assert s["n_captions"] == 5 * N and z["pos_expert"].shape == (s["n_word_positions"], 3) and z["pos_probs"].shape[1:] == (3, 8)
assert (z["item_similar_image_id"] != z["item_image_id"]).all() and (z["item_unrelated_image_id"] != z["item_image_id"]).all()
assert 0 <= s["similar"]["change_rate"] <= 1 and s["shared_words_mean"]["unrelated"] <= s["shared_words_mean"]["similar"]
# every fake caption is "a <object word> ...", so position 1 of every caption has read "<bos> a"
a = s["after_a"]
assert a["n_positions"] == 5 * N and a["groups"] == {"animal": 100, "person": 50, "vehicle": 50} and (z["item_object_group_after_a"] != "").all()
assert 0 <= a["all"]["A"] <= 1 and a["without_person"]["n"] == 150 and "shuffled_mean" in a["all"] and a["all"]["n_images"] == N
assert all(abs(sum(v) - 1) < 1e-6 and len(v) == 8 for v in a["expert_share_by_group"].values())
o, z = json.load(open(f"{d}/results_ab/moe_s0_occlusion.json")), np.load(f"{d}/results_ab/moe_s0_occlusion.npz")
assert o["samples"]["kept"] == N == len(z["sample_image_id"]) and len(o["per_expert"]) == 8
assert set(o["d_minus_c_between_experts"]) == {"all_words", "object_words"} and "d_minus_c_se" in o["per_expert"][0]
assert z["pos_target_is_mention"].sum() == o["n_captions"] and z["pos_loss"].shape == (o["n_word_positions"], 3)
# the word that names the object is word 1 of every fake caption: target of position 1, input of position 2
assert (z["pos_pos"][z["pos_target_is_mention"]] == 1).all() and (z["pos_pos"][z["pos_input_is_mention"]] == 2).all()
print("swap:", {k: round(s[k]["change_rate"], 3) for k in ("similar", "unrelated")}, "| occlusion samples:", o["samples"])
subprocess.run([sys.executable, f"{code}/summarize_ab.py", "results_ab"], cwd=d, env=env, check=True, stdout=subprocess.DEVNULL)
table = open(f"{d}/results_ab/summary.md").read()
assert "| moe | 1 |" in table and table.count("| moe_s0 |") == 8 + 3  # 8 experts, 3 object groups
# the dense run has the loss numbers and nothing about experts
s, o = (json.load(open(f"{d}/results_ab/dense_s0_{p}.json")) for p in ("swap", "occlusion"))
z = np.load(f"{d}/results_ab/dense_s0_swap.npz")
assert "loss_increase" in s["unrelated"] and "change_rate" not in s["unrelated"] and "pos_expert" not in z and z["pos_loss"].shape[1] == 3
# its reference for r: clusters of the word-position vectors of block 1 and of block 2
assert set(s["kmeans"]) == {"block1", "block2"} and all(0 <= s["kmeans"][b][k]["change_rate"] <= 1 for b in s["kmeans"] for k in ("similar", "unrelated"))
assert z["pos_cluster_block1"].shape == z["pos_cluster_block2"].shape == (s["n_word_positions"], 3) and "pos_hidden" not in z
assert s["after_a"]["n_positions"] == 5 * N and "all" not in s["after_a"]
assert o["target_is_object_word"]["d_object"] is not None and "per_expert" not in o
assert "| dense | 1 |" in table and "| dense_s0 |" not in table and "| dense k-means block1 | 1 |" in table
shutil.rmtree(d)
print("EXPERIMENTS SMOKE TEST OK")
