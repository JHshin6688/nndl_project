#!/bin/bash
# Balance loss strength: MoE in block 2, lambda 0.001 and 0.1, 3 seeds. Start:  bash scripts/run_lam_block2.sh
cd ~/nndl_project/moe && source ~/moe-env/bin/activate
mkdir -p logs
# wait until the block 1 run (run_lam.sh) has finished
idle=0
until grep -q "ALL DONE" logs/run_lam.out 2>/dev/null || [ $idle -ge 5 ]; do
  if pgrep -f block1_lam >/dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 60
done
echo "block 1 run finished, starting block 2  $(date +%H:%M)"
for S in 0 1 2; do
  for LAM in 0.001 0.1; do
    name=block2_lam${LAM}_s$S
    echo "start $name  $(date +%H:%M)"
    python3 train.py --name "$name" --moe-layer 1 --lam $LAM --seed $S >> "logs/$name.log" 2>&1 || { echo "FAILED $name"; continue; }
    python3 hub.py push nndl-team-moe/captioning-moe "runs/$name" >> "logs/$name.log" 2>&1 || echo "UPLOAD FAILED $name"
    echo "done  $name  $(date +%H:%M)"
  done
done
echo TRAINING DONE
python3 experiments.py runs/block2_lam* --out results_ab && python3 summarize_ab.py results_ab
python3 eval_models.py runs/block2_lam* --out results_cap --parts cap --ckpt best && python3 summarize.py results_cap
echo ALL DONE
