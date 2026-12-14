#!/bin/bash
# usage: bash run_all.sh <moe_layer: 0 or 1>
# Re-running the same command resumes unfinished runs from their last epoch.
set -o pipefail
L=${1:?give the MoE layer}
mkdir -p logs
run() {
  name=$1; shift
  python3 train.py --name "$name" "$@" 2>&1 | tee -a "logs/$name.log" || echo "FAILED $name" | tee -a logs/failed.txt
}
for S in 0 1 2; do
  run dense_s$S      --moe-layer -1 --seed $S
  run lam0_s$S       --moe-layer $L --lam 0     --seed $S
  run lam1e-2_s$S    --moe-layer $L --lam 0.01  --seed $S
  run pooled1e-2_s$S --moe-layer $L --lam 0.01  --seed $S --balance pooled
  run lam1e-3_s$S    --moe-layer $L --lam 0.001 --seed $S
  run pooled1e-3_s$S --moe-layer $L --lam 0.001 --seed $S --balance pooled
  run word1e-2_s$S   --moe-layer $L --lam 0.01  --seed $S --balance word
  run word1e-3_s$S   --moe-layer $L --lam 0.001 --seed $S --balance word
done
echo ALL DONE