"""Share trained runs through one Hugging Face model repository.

    python3 hub.py push nndl-team-moe/captioning-moe runs/block2_bal_s0 runs/block2_nobal_s0     # or runs/*
    python3 hub.py pull nndl-team-moe/captioning-moe block2_bal_s0 block2_nobal_s0               # or --all
    python3 hub.py list nndl-team-moe/captioning-moe

Repository layout: one folder per run, holding the files of runs/<name>/ unchanged
(best.pt, ckpt.pt, log.jsonl) plus the vocab.json the run was trained with; runs.json and README.md
at the top list every uploaded run. A pulled run lands in runs/<name>/ and works with
eval_models.py and pilot.py as if it had been trained here.

The token comes from `hf auth login` or the HF_TOKEN environment variable; it is never stored by this script.
"""
import argparse, filecmp, glob, json, os, shutil, tempfile, time
import torch

RUN_FILES = ["best.pt", "ckpt.pt", "log.jsonl"]
INDEX = "runs.json"

def get_api():
    from huggingface_hub import HfApi
    return HfApi()

def describe(run):
    """Table entry of one run folder, read from its checkpoint arguments and its log."""
    name = os.path.basename(os.path.normpath(run))
    args = torch.load(f"{run}/ckpt.pt", map_location="cpu")["args"]
    dev = {}
    for line in open(f"{run}/log.jsonl"):
        r = json.loads(line)
        dev[r["epoch"]] = r["dev_nll"]  # a re-run of an epoch replaces the earlier line
    best_ep = min(dev, key=dev.get)
    moe = args["moe_layer"] >= 0
    return {"run": name, "moe_layer": args["moe_layer"], "lam": args["lam"] if moe else None,
            "balance": args.get("balance", "word") if moe else None, "seed": args["seed"],
            "epochs": max(dev), "last_dev_nll": round(dev[max(dev)], 4),
            "best_epoch": best_ep, "best_dev_nll": round(dev[best_ep], 4),
            "has_best": os.path.exists(f"{run}/best.pt"), "uploaded": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}

def readme(repo, entries):
    show = lambda v: "-" if v is None else str(v)
    rows = ["| run | MoE layer | lambda | balance | seed | epochs | last dev NLL | best epoch | best dev NLL | best.pt | uploaded |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in sorted(entries, key=lambda e: e["run"]):
        rows.append("| `%s` | %s |" % (e["run"], " | ".join(show(e[k]) for k in
                    ["moe_layer", "lam", "balance", "seed", "epochs", "last_dev_nll", "best_epoch", "best_dev_nll"]))
                    + f" {'yes' if e['has_best'] else 'no'} | {e['uploaded']} |")
    return "\n".join([
        "# Captioning MoE: trained runs", "",
        "Runs of the `nndl_project` captioning model. One folder per run:", "",
        "- `ckpt.pt`: the last epoch, with optimizer state (resumes training; what `eval_models.py` loads by default)",
        "- `best.pt`: the epoch with the lowest dev NLL (model only; `eval_models.py --ckpt best`)",
        "- `log.jsonl`: dev NLL per epoch",
        "- `vocab.json`: the vocabulary the run was trained with", "",
        "Fetch runs into `moe/runs/`:", "", "```", f"python3 hub.py pull {repo} <run> [<run> ...]    # or --all", "```", "",
        "MoE layer -1 is the dense baseline.", "", *rows, ""])

def read_index(api, repo, revision=None):
    if not api.file_exists(repo, INDEX, revision=revision):
        return []
    with tempfile.TemporaryDirectory() as tmp:
        return json.load(open(api.hf_hub_download(repo, INDEX, revision=revision, local_dir=tmp, force_download=True)))

def push(api, repo, runs, vocab="vocab.json", private=True, last=True, tag=None):
    api.create_repo(repo, private=private, repo_type="model", exist_ok=True)
    entries = {e["run"]: e for e in read_index(api, repo)}
    for run in runs:
        if not (os.path.exists(f"{run}/ckpt.pt") and os.path.exists(f"{run}/log.jsonl")):
            print("skipped (no ckpt.pt or log.jsonl):", run)
            continue
        e = describe(run)
        files = [f for f in RUN_FILES if os.path.exists(f"{run}/{f}") and (last or f != "ckpt.pt")]
        api.upload_folder(repo_id=repo, folder_path=run, path_in_repo=e["run"], allow_patterns=files,
                          commit_message=f"Upload {e['run']}")
        api.upload_file(path_or_fileobj=vocab, path_in_repo=f"{e['run']}/vocab.json", repo_id=repo,
                        commit_message=f"Upload vocabulary of {e['run']}")
        entries[e["run"]] = e
        print("uploaded:", e["run"], files)
    listing = list(entries.values())
    api.upload_file(path_or_fileobj=json.dumps(listing, indent=1).encode(), path_in_repo=INDEX, repo_id=repo,
                    commit_message="Update run list")
    api.upload_file(path_or_fileobj=readme(repo, listing).encode(), path_in_repo="README.md", repo_id=repo,
                    commit_message="Update run table")
    if tag:
        api.create_tag(repo, tag=tag, repo_type="model")
        print("tagged:", tag)

def pull(api, repo, names, runs_dir="runs", vocab="vocab.json", revision=None):
    for name in names:
        api.snapshot_download(repo, allow_patterns=[f"{name}/*"], local_dir=runs_dir, revision=revision)
        got = f"{runs_dir}/{name}/vocab.json"
        if not os.path.exists(got):
            print("not in the repository:", name)
            continue
        if not os.path.exists(vocab):
            shutil.copy(got, vocab)
        elif not filecmp.cmp(got, vocab, shallow=False):
            print(f"WARNING: {name} was trained with a different vocabulary than ./{vocab}. "
                  f"Evaluate it from a folder whose vocab.json is a copy of {got}.")
        print("downloaded:", f"{runs_dir}/{name}")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push"); p.add_argument("repo"); p.add_argument("runs", nargs="+")
    p.add_argument("--public", action="store_true", help="create the repository public (default: private)")
    p.add_argument("--no-last", action="store_true", help="skip ckpt.pt (the last epoch with optimizer state)")
    p.add_argument("--tag", help="tag the repository after the upload, e.g. v1, to pin this set of runs")
    q = sub.add_parser("pull"); q.add_argument("repo"); q.add_argument("names", nargs="*")
    q.add_argument("--all", action="store_true"); q.add_argument("--revision", help="tag or commit to download from")
    l = sub.add_parser("list"); l.add_argument("repo"); l.add_argument("--revision")
    a = ap.parse_args()
    api = get_api()
    if a.cmd == "push":
        runs = [r for pat in a.runs for r in (sorted(glob.glob(pat)) or [pat])]
        push(api, a.repo, runs, private=not a.public, last=not a.no_last, tag=a.tag)
    elif a.cmd == "pull":
        names = [e["run"] for e in read_index(api, a.repo, a.revision)] if a.all else a.names
        pull(api, a.repo, names, revision=a.revision)
    else:
        for e in sorted(read_index(api, a.repo, a.revision), key=lambda e: e["run"]):
            print(f"{e['run']:<18} epochs {e['epochs']}  last {e['last_dev_nll']}  best {e['best_dev_nll']} (epoch {e['best_epoch']})")

if __name__ == "__main__":
    main()
