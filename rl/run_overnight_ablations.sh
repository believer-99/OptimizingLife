#!/usr/bin/env bash
# Detached overnight controlled ablation pipeline (survives laptop sleep / SSH disconnect).
# Runs 3 one-factor-at-a-time ablations and auto-updates plots + PDF report after every evaluation.
set -euo pipefail

REPO="/home/ashutosh/code/OptimizingLife"
RL="$REPO/rl"
PY="$RL/.venv/bin/python"

update_report() {
  local tag="$1"
  echo "[$(date '+%F %T')] Regenerating plots and PDF report after: $tag"
  cd "$RL"
  "$PY" -u -m mtp_rl.plot_reallocation
  "$PY" -u -m mtp_rl.build_reallocation_report
  cd "$REPO"
  git add results/MATSP_Reallocation/*.png docs/MATSP_Shared_City_Reallocation_Report.pdf
  git commit -m "Update MATSP plots and PDF report with $tag evaluation results" || true
}

mkdir -p \
  "$RL/checkpoints/realloc_mlp_ppo_clustered" \
  "$RL/checkpoints/realloc_gat_reinforce_clustered" \
  "$RL/checkpoints/realloc_gat_ppo_clustered"

cd "$RL"

echo "[$(date '+%F %T')] [1/6] Finishing MLPReallocator (PPO + layout=mixed, +800 iters from iter-500 mixed best ckpt)..."
"$PY" -u -m mtp_rl.train_reallocator \
  --arch mlp --algo ppo --mode sweep --layout mixed \
  --init checkpoints/realloc_mlp_ppo_clustered/init_mid.pt \
  --router checkpoints/ppo_v2/model.pt \
  --eval-data data_matsp/d657 --hidden 128 \
  --max-steps 60 --n-lo 150 --n-hi 450 \
  --rollouts 8 --insts-per-iter 2 --lr 1.5e-4 --target-kl 0.01 \
  --iters 800 --eval-every 50 --seed 121 \
  --out checkpoints/realloc_mlp_ppo_clustered \
  > checkpoints/realloc_mlp_ppo_clustered/train.log 2>&1

echo "[$(date '+%F %T')] [2/6] Evaluating MLPReallocator Mixed-PPO (40 runs, max_steps=80)..."
"$PY" -u -m mtp_rl.eval_reallocator \
  --model checkpoints/realloc_mlp_ppo_clustered/best_model.pt \
  --router checkpoints/ppo_v2/model.pt --data data_matsp \
  --max-steps 80 --samples 8 --save routes_realloc_mlp_clustered.json \
  > checkpoints/realloc_mlp_ppo_clustered/eval_ms80.log 2>&1
update_report "MLP Mixed-PPO (ms=80)"

cd "$RL"
echo "[$(date '+%F %T')] [3/6] GATv2 Ablation A (Layout ONLY): REINFORCE + layout=mixed, FROM SCRATCH, 2500 iters..."
"$PY" -u -m mtp_rl.train_reallocator \
  --arch gat --algo reinforce --mode sweep --layout mixed \
  --router checkpoints/gat_ppo_gpu/best_model.pt \
  --eval-data data_matsp/d657 --hidden 128 --gat-layers 3 --gat-heads 4 \
  --max-steps 60 --n-lo 150 --n-hi 450 \
  --rollouts 8 --insts-per-iter 2 --lr 1e-4 \
  --iters 2500 --eval-every 100 --seed 201 \
  --out checkpoints/realloc_gat_reinforce_clustered \
  > checkpoints/realloc_gat_reinforce_clustered/train.log 2>&1

echo "[$(date '+%F %T')] [4/6] Evaluating GATv2 Mixed-REINFORCE (40 runs, max_steps=80)..."
"$PY" -u -m mtp_rl.eval_reallocator \
  --model checkpoints/realloc_gat_reinforce_clustered/best_model.pt \
  --router checkpoints/gat_ppo_gpu/best_model.pt --data data_matsp \
  --max-steps 80 --samples 8 --save routes_realloc_gat_reinf_clustered.json \
  > checkpoints/realloc_gat_reinforce_clustered/eval_ms80.log 2>&1
update_report "GATv2 Mixed-REINFORCE (ms=80)"

cd "$RL"
echo "[$(date '+%F %T')] [5/6] GATv2 Ablation B (PPO ONLY): PPO + layout=mixed, FROM SCRATCH, 1200 iters (up to 4800 PPO epochs)..."
"$PY" -u -m mtp_rl.train_reallocator \
  --arch gat --algo ppo --mode sweep --layout mixed \
  --router checkpoints/gat_ppo_gpu/best_model.pt \
  --eval-data data_matsp/d657 --hidden 128 --gat-layers 3 --gat-heads 4 \
  --max-steps 60 --n-lo 150 --n-hi 450 \
  --rollouts 8 --insts-per-iter 2 --lr 1e-4 --target-kl 0.005 \
  --iters 1200 --eval-every 50 --seed 202 \
  --out checkpoints/realloc_gat_ppo_clustered \
  > checkpoints/realloc_gat_ppo_clustered/train.log 2>&1

echo "[$(date '+%F %T')] [6/6] Evaluating GATv2 Mixed-PPO (40 runs, max_steps=80)..."
"$PY" -u -m mtp_rl.eval_reallocator \
  --model checkpoints/realloc_gat_ppo_clustered/best_model.pt \
  --router checkpoints/gat_ppo_gpu/best_model.pt --data data_matsp \
  --max-steps 80 --samples 8 --save routes_realloc_gat_ppo_clustered.json \
  > checkpoints/realloc_gat_ppo_clustered/eval_ms80.log 2>&1
update_report "GATv2 Mixed-PPO (ms=80)"

echo "[$(date '+%F %T')] ALL_OVERNIGHT_ABLATIONS_AND_REPORTS_COMPLETE"
