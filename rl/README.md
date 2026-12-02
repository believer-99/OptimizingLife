# rl/ — MATSP Intra-Cluster Routing & Shared-City Reallocation (Branch `DRL-MATSP`)

Go (this repo) clusters a TSP instance with FCM (10 agents) and computes shared boundary cities (`u >= 0.8 * max_u`); Python trains:
1. Intra-cluster MLP router (`mtp_rl.train`, PPO/A2C), and
2. Shared-city MLP reallocator (`mtp_rl.train_reallocator`, PPO/REINFORCE, modular `sweep` / `single_step` cadence) using any pluggable intra-cluster router (`nn`, `2opt`, or a trained `.pt` checkpoint).

## Data flow (10 runs per TSPLIB instance)
1. `go run ./cmd/export -instances d657,pr1002,rl1889,pcb3038 -agents 10 -runs 10 -out rl/data_matsp`
   writes `rl/data_matsp/<inst>/run<1..10>/meta.json` (with global `coords`, `centroids`, `shared_cities`, `shared_memberships`) + `cluster_<k>.bin`.
2. `mtp_rl.matsp_data.load_matsp_instance(...)` reads them into `MATSPInstance` objects.

## Setup
    cd rl && python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    pytest

## Training MLP Shared-City Reallocator (GPU-preferred, CPU fallback)
Sweep mode (Option 3, default — autoregressive sequential sweep + exact neural re-routing):

    python -m mtp_rl.train_reallocator --algo ppo --mode sweep --router checkpoints/ppo_v2/model.pt \
      --eval-data data_matsp/d657/run1 --hidden 128 --rollouts 8 --insts-per-iter 2 \
      --iters 1000 --out checkpoints/realloc_mlp_ppo

Fast proxy training with `--router nn` (then evaluate with PPO-MLP router):

    python -m mtp_rl.train_reallocator --algo reinforce --mode sweep --router nn \
      --eval-data data_matsp/d657/run1 --hidden 128 --rollouts 8 --insts-per-iter 2 \
      --iters 1000 --out checkpoints/realloc_mlp_reinforce

Option 1 (1 shared city per round): add `--mode single_step`.

## 10-Run Evaluation (d657, pr1002, rl1889, pcb3038)
    python -m mtp_rl.eval_reallocator --model checkpoints/realloc_mlp_ppo/best_model.pt \
      --router checkpoints/ppo_v2/model.pt --data data_matsp --samples 8 --save routes_realloc_mlp.json
