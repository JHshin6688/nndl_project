#!/bin/bash
# The 15 runs of the experiment: MoE in block 1 or block 2  x  balance loss on / off  x  3 seeds,
# and the dense baseline (no MoE) with the same 3 seeds.
# usage: bash run_all.sh                 one run after another
#        JOBS=3 bash run_all.sh          three runs at a time (they share the GPU and one copy of the features)
#        SEEDS="0" bash run_all.sh       only the five runs of seed 0
# Re-running the same command resumes unfinished runs from their last epoch. Output of each run: logs/<name>.log
# Optional: HUB_REPO=nndl-team-moe/captioning-moe bash run_all.sh   uploads each run to Hugging Face when it finishes (see hub.py).
set -o pipefail
mkdir -p logs
run() {
  name=$1; shift
  echo "start $name"
  python3 train.py --name "$name" "$@" >> "logs/$name.log" 2>&1 || { echo "FAILED $name" | tee -a logs/failed.txt; return 0; }
  if [ -n "$HUB_REPO" ]; then  # one upload at a time: every push rewrites the run list of the repository
    lock=""; command -v flock > /dev/null && lock="flock logs/hub.lock"
    $lock python3 hub.py push "$HUB_REPO" "runs/$name" >> "logs/$name.log" 2>&1 || echo "UPLOAD FAILED $name" | tee -a logs/failed.txt
  fi
  echo "done  $name"
}
export -f run
for S in ${SEEDS:-0 1 2}; do
  for B in 1 2; do  # block B is --moe-layer B-1
    echo "block${B}_bal_s$S   --moe-layer $((B - 1)) --lam 0.01 --seed $S"
    echo "block${B}_nobal_s$S --moe-layer $((B - 1)) --lam 0    --seed $S"
  done
  echo "dense_s$S --moe-layer -1 --seed $S"
done | xargs -P "${JOBS:-1}" -L 1 bash -c 'run "$@"' _
echo ALL DONE
