# rl/ — intra-cluster routing with PPO/A2C (MLP & GAT)

Go (this repo) clusters a TSP instance with FCM; Python learns to route each cluster without reallocating cities or changing clusters.

## Data flow
1. `go run ./cmd/export -instances d657,pr1002 -runs 3` writes `rl/data/<inst>/run<R>/`
   (`meta.json` + `cluster_<k>.bin`, float64 n*n distance matrix, local indices).
2. `mtp_rl.data.load_instance(...)` reads them into `Cluster` objects.

## Setup
    cd rl && python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    pytest

GPU PC: install the CUDA build of torch from pytorch.org, then `python -c "import torch; print(torch.cuda.is_available())"`.
Copy `rl/data/` there (rsync) or re-run the Go export on that machine.

## Training (GPU-preferred, automatic CPU fallback)
GAT + PPO on random clusters (default `hidden=128`, `gat-layers=3`, `gat-heads=4`, `k-graph=16`, `k=10`, `lr=2e-4`):

    python -m mtp_rl.train --arch gat --algo ppo --mode random --data data/d657/run1 --iters 2000 --out checkpoints/gat_ppo_v2

Quick local CPU run (smaller width/batch):

    python -m mtp_rl.train --arch gat --algo ppo --mode single --data data/d657/run1 --cluster 0 --hidden 64 --batch 32 --iters 200 --out checkpoints/gat_cpu_test

MLP baseline (unchanged):

    python -m mtp_rl.train --arch mlp --algo ppo --mode random --data data/d657/run1 --iters 2000 --out checkpoints/ppo_v2

## Evaluation & Route Export
Auto-detects GAT vs MLP checkpoints (and stays compatible with legacy MLP `state_dict` files):

    python -m mtp_rl.evaluate --model checkpoints/gat_ppo_v2/model.pt --data data --k 10 --samples 32 --save routes_gat.json
