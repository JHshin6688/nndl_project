#!/bin/bash
# Balance loss strength: MoE in block 1, lambda 0.001 and 0.1, 3 seeds.
# lambda 0 and 0.01 already exist as block1_nobal_s* and block1_bal_s*.
# Start from moe/ with the environment active:  bash scripts/run_lam.sh
mkdir -p logs
for S in 0 1 2; do
  for LAM in 0.001 0.1; do
    name=block1_lam${LAM}_s$S
    echo "start $name  $(date +%H:%M)"
    python3 train.py --name "$name" --moe-layer 0 --lam $LAM --seed $S >> "logs/$name.log" 2>&1 || { echo "FAILED $name"; continue; }
    python3 hub.py push nndl-team-moe/captioning-moe "runs/$name" >> "logs/$name.log" 2>&1 || echo "UPLOAD FAILED $name"
    echo "done  $name  $(date +%H:%M)"
  done
done
echo TRAINING DONE
python3 experiments.py runs/block1_lam* --out results_ab && python3 summarize_ab.py results_ab
python3 eval_models.py runs/block1_lam* --out results_cap --parts cap --ckpt best && python3 summarize.py results_cap
echo ALL DONE
