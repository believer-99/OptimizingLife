# rl/ — MATSP Intra-Cluster Routing & Multi-View GATv2 Shared-City Reallocation (`GAT-MATSP`)

Go (this repo) clusters a TSP instance with FCM (10 agents) and computes shared boundary cities (`u >= 0.8 * max_u`); Python trains:
1. Intra-cluster GATv2 router (`mtp_rl.train`, PPO / Greedy-Baseline REINFORCE), and
2. Multi-View GATv2 shared-city reallocator (`mtp_rl.train_reallocator`, adapted from Park et al., IEEE RA-L 2026: dual local/global sparse GATv2 + cluster supernode attention + Shared-Baseline REINFORCE / PPO, modular `sweep` / `single_step` cadence) using any pluggable intra-cluster router.

## Data flow (10 runs per TSPLIB instance)
All 40 `meta.json` benchmark runs (`d657`, `pr1002`, `rl1889`, `pcb3038`, 10 runs each) are already exported in `rl/data_matsp/`. To regenerate them:

    go run ./cmd/export -instances d657,pr1002,rl1889,pcb3038 -agents 10 -runs 10 -out rl/data_matsp

## Setup
    cd rl && python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    pytest

## Step 1 (GPU): Train Intra-Cluster GATv2 Router (Optional — or use existing checkpoint)
    python -m mtp_rl.train --arch gat --algo ppo --mode random --data data/d657/run1 \
      --hidden 128 --gat-layers 3 --gat-heads 4 --k-graph 16 --k 10 \
      --batch 16 --clusters-per-iter 4 --iters 10000 --out checkpoints/gat_ppo_gpu

## Step 2 (GPU): Train Multi-View GATv2 Shared-City Reallocator
Shared-Baseline REINFORCE (Park et al. Alg. 1, default) with `sweep` mode (Option 3):

    python -m mtp_rl.train_reallocator --algo reinforce --mode sweep \
      --router checkpoints/gat_ppo_gpu/best_model.pt \
      --eval-data data_matsp/d657/run1 --hidden 128 --gat-layers 3 --gat-heads 4 \
      --rollouts 8 --insts-per-iter 2 --iters 1000 --out checkpoints/realloc_gat_reinforce

Fast proxy training (`--router nn`) or PPO (`--algo ppo`) or Option 1 (`--mode single_step`):

    python -m mtp_rl.train_reallocator --algo ppo --mode sweep --router nn \
      --eval-data data_matsp/d657/run1 --hidden 128 --rollouts 8 --insts-per-iter 2 \
      --iters 1000 --out checkpoints/realloc_gat_ppo

## Step 3: 10-Run Evaluation (d657, pr1002, rl1889, pcb3038)
    python -m mtp_rl.eval_reallocator --model checkpoints/realloc_gat_reinforce/best_model.pt \
      --router checkpoints/gat_ppo_gpu/best_model.pt --data data_matsp \
      --samples 8 --save routes_realloc_gat.json

## Scripts & Report Generation (`rl/scripts/`)
All standalone plotting, PDF report building, and adaptive ablation scripts live in `rl/scripts/` (separate from the core `mtp_rl/` package and `tests/`):
- `python scripts/plot.py` — Stage 1 intra-cluster DRL plots
- `python scripts/plot_reallocation.py` — Stage 2 MATSP reallocation figures
- `python scripts/build_reallocation_report.py` — Rebuild `docs/MATSP_Shared_City_Reallocation_Report.pdf`
- `python scripts/plot_complete_deepdive.py` & `python scripts/build_complete_deepdive_pdf.py` — Rebuild `docs/MATSP_Complete_Technical_DeepDive.pdf`
- `scripts/run_overnight_ablations.sh` — Run `scripts/adaptive_runner.py` for adaptive controlled ablations

