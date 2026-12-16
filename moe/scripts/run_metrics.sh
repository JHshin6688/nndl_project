#!/bin/bash
# Standard caption metrics for every run. Start from moe/:  bash scripts/run_metrics.sh
cd ~/nndl_project/moe && source ~/moe-env/bin/activate
# wait until the block 2 run (run_lam_block2.sh) has finished, so nothing competes with training
until grep -q "ALL DONE" logs/run_lam_block2.out 2>/dev/null; do sleep 60; done
for r in runs/block*_s* runs/dense_s*; do
  n=$(basename $r)
  [ -f $r/best.pt ] || { echo "no best.pt: $n"; continue; }
  [ -f results_cap5/$n.json ] && continue
  python3 caption_metrics.py $r --out results_cap5 || echo "FAILED $n"
done
echo METRICS DONE
