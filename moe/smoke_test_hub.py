"""hub.py without the network: a local folder stands in for the Hugging Face repository."""
import fnmatch, inspect, json, os, shutil, subprocess, sys, tempfile
import numpy as np, torch
code = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code)
import data, hub
from model import Captioner

class FakeApi:
    """The HfApi calls that hub.py makes, on folders under `root`."""
    def __init__(self, root):
        self.root, self.tags, self.private = root, [], {}
        try:  # when huggingface_hub is installed, every call is also checked against the real signature
            from huggingface_hub import HfApi
            self.real = HfApi
        except ImportError:
            self.real = None
    def _check(self, name, *args, **kw):
        if self.real is not None:
            inspect.signature(getattr(self.real, name)).bind(None, *args, **kw)
    def create_repo(self, repo, **kw):
        self._check("create_repo", repo, **kw)
        os.makedirs(f"{self.root}/{repo}", exist_ok=True); self.private[repo] = kw["private"]
    def file_exists(self, repo, filename, **kw):
        self._check("file_exists", repo, filename, **kw)
        return os.path.exists(f"{self.root}/{repo}/{filename}")
    def hf_hub_download(self, repo, filename, **kw):
        self._check("hf_hub_download", repo, filename, **kw)
        return shutil.copy(f"{self.root}/{repo}/{filename}", kw["local_dir"])
    def upload_folder(self, **kw):
        self._check("upload_folder", **kw)
        dst = f"{self.root}/{kw['repo_id']}/{kw['path_in_repo']}"
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(kw["folder_path"]):
            if any(fnmatch.fnmatch(f, p) for p in kw["allow_patterns"]):
                shutil.copy(f"{kw['folder_path']}/{f}", dst)
    def upload_file(self, **kw):
        self._check("upload_file", **kw)
        dst = f"{self.root}/{kw['repo_id']}/{kw['path_in_repo']}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        src = kw["path_or_fileobj"]
        open(dst, "wb").write(src if isinstance(src, bytes) else open(src, "rb").read())
    def create_tag(self, repo, **kw):
        self._check("create_tag", repo, **kw)
        self.tags.append(kw["tag"])
    def snapshot_download(self, repo, **kw):
        self._check("snapshot_download", repo, **kw)
        base = f"{self.root}/{repo}"
        for dp, _, fs in os.walk(base):
            for f in fs:
                rel = os.path.relpath(f"{dp}/{f}", base)
                if any(fnmatch.fnmatch(rel, p) for p in kw["allow_patterns"]):
                    os.makedirs(os.path.dirname(f"{kw['local_dir']}/{rel}"), exist_ok=True)
                    shutil.copy(f"{dp}/{f}", f"{kw['local_dir']}/{rel}")

d = tempfile.mkdtemp()
os.makedirs(f"{d}/coco/annotations"); os.makedirs(f"{d}/feats")
n = data.N_DEV + 64
words = "a dog cat on the red sofa man riding horse".split()
rng = np.random.default_rng(0)
anns = [{"image_id": i, "caption": " ".join(rng.choice(words, rng.integers(4, 9)))} for i in range(n)]
json.dump({"annotations": anns}, open(f"{d}/coco/annotations/captions_train2017.json", "w"))
json.dump(list(range(n)), open(f"{d}/feats/train_ids.json", "w"))
np.save(f"{d}/feats/train.npy", rng.standard_normal((n, 196, 384)).astype(np.float16))
os.makedirs(f"{d}/a"); os.makedirs(f"{d}/b")  # a = the machine that trained, b = a teammate's machine
for name, layer in [("moe", 1), ("dense", -1)]:
    subprocess.run([sys.executable, f"{code}/train.py", "--coco", f"{d}/coco", "--feats", f"{d}/feats", "--name", name,
                    "--moe-layer", str(layer), "--epochs", "2", "--batch", "32"], cwd=f"{d}/a", env=dict(os.environ, PYTHONPATH=code), check=True)

api, repo = FakeApi(f"{d}/hub"), "team/captioner"
os.chdir(f"{d}/a")
log = [json.loads(l) for l in open("runs/moe/log.jsonl")]
assert os.path.exists("runs/moe/best.pt") and log[0]["best"] and len(log) == 2
best = torch.load("runs/moe/best.pt", map_location="cpu")
assert best["dev_nll"] == min(r["dev_nll"] for r in log) and best["epoch"] == min(log, key=lambda r: r["dev_nll"])["epoch"]
assert torch.load("runs/moe/ckpt.pt", map_location="cpu")["best"] == best["dev_nll"]

hub.push(api, repo, ["runs/moe", "runs/dense", "runs/none"], tag="v1")
assert api.private[repo] is True and api.tags == ["v1"]
assert sorted(os.listdir(f"{d}/hub/{repo}/moe")) == ["best.pt", "ckpt.pt", "log.jsonl", "vocab.json"]
index = {e["run"]: e for e in hub.read_index(api, repo)}
assert set(index) == {"moe", "dense"} and index["dense"]["lam"] is None and index["moe"]["balance"] == "split"
assert index["moe"]["best_dev_nll"] == round(best["dev_nll"], 4) and index["moe"]["has_best"]
assert "`moe`" in open(f"{d}/hub/{repo}/README.md").read()
hub.push(api, repo, ["runs/moe"])  # pushing again keeps the other entries
assert {e["run"] for e in hub.read_index(api, repo)} == {"moe", "dense"}
hub.push(api, "team/small", ["runs/moe"], last=False)
assert "ckpt.pt" not in os.listdir(f"{d}/hub/team/small/moe")

os.chdir(f"{d}/b")
hub.pull(api, repo, ["moe", "dense", "none"])
assert json.load(open("vocab.json")) == json.load(open(f"{d}/a/vocab.json")) and not os.path.exists("runs/none")
vocab = json.load(open("vocab.json"))
sys.path.insert(0, code)
import evalkit as K
for which in ["last", "best"]:
    model, args = K.load_model("runs/moe", len(vocab), "cpu", which)
    want = torch.load(f"{d}/a/runs/moe/{'best.pt' if which == 'best' else 'ckpt.pt'}", map_location="cpu")["model"]
    assert all(torch.equal(v, want[k]) for k, v in model.state_dict().items()) and args["moe_layer"] == 1
json.dump(vocab + ["extra"], open("vocab.json", "w"))  # a different local vocabulary is kept, with a warning
hub.pull(api, repo, ["moe"])
assert json.load(open("vocab.json"))[-1] == "extra"
os.chdir(code); shutil.rmtree(d)
print("HUB SMOKE TEST OK")
