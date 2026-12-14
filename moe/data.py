"""Word-level tokenizer and caption/feature batches."""
import json, os, re
from collections import Counter
import numpy as np, torch

PAD, BOS, EOS, UNK = 0, 1, 2, 3
MAX_WORDS = 24
N_DEV = 2000  # last N_DEV train images are held out for pilot / model selection

def tokenize(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())

def load_captions(coco, split):
    ann = json.load(open(f"{coco}/annotations/captions_{split}2017.json"))
    caps = {}
    for c in ann["annotations"]:
        caps.setdefault(c["image_id"], []).append(tokenize(c["caption"]))
    return caps

def build_vocab(coco, feats, path="vocab.json", min_freq=5):
    if os.path.exists(path):
        return json.load(open(path))
    ids = json.load(open(f"{feats}/train_ids.json"))[:-N_DEV]
    caps = load_captions(coco, "train")
    cnt = Counter(w for i in ids for c in caps[i] for w in c)
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(w for w, n in cnt.items() if n >= min_freq)
    tmp = f"{path}.{os.getpid()}.tmp"  # written in one step, so runs started at the same time never read half a file
    json.dump(vocab, open(tmp, "w"))
    os.replace(tmp, path)
    return vocab

def read_through(path):
    """One sequential read of a feature file. It puts the file into the operating system's file cache, which
    the memory-mapped features of all training processes on the machine then share."""
    with open(path, "rb") as f:
        while f.read(1 << 26):
            pass

class Split:
    """name: 'train', 'dev' (held-out part of train2017) or 'val' (val2017, final test)."""
    def __init__(self, coco, feats, vocab, name, features=None):
        file = "val" if name == "val" else "train"
        ids = json.load(open(f"{feats}/{file}_ids.json"))
        # memory-mapped: several runs on one machine share a single copy instead of loading ~18 GB each
        self.feats = features if features is not None else np.load(f"{feats}/{file}.npy", mmap_mode="r")
        rows = range(len(ids))
        if name == "train":
            rows = range(len(ids) - N_DEV)
        elif name == "dev":
            rows = range(len(ids) - N_DEV, len(ids))
        caps = load_captions(coco, file)
        stoi = {w: i for i, w in enumerate(vocab)}
        pairs, toks = [], []
        for r in rows:
            for c in caps[ids[r]]:
                t = [BOS] + [stoi.get(w, UNK) for w in c[:MAX_WORDS]] + [EOS]
                toks.append(t + [PAD] * (MAX_WORDS + 2 - len(t)))
                pairs.append(r)
        self.rows = np.array(pairs)
        self.toks = torch.tensor(toks)

    def __len__(self):
        return len(self.rows)

    def batch(self, idx, device):
        f = torch.from_numpy(np.ascontiguousarray(self.feats[self.rows[idx]])).to(device).float()
        t = self.toks[torch.from_numpy(idx)]
        n = int((t != PAD).sum(1).max())
        t = t[:, :n].to(device)
        return f, t[:, :-1], t[:, 1:]  # features, input words, target words
