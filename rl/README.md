# rl/ — intra-cluster routing with PPO / A2C / REINFORCE (MLP & GATv2)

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
Recommended GPU run — GATv2 + PPO with critic encoder detach, residual `v2` skip, `gae_lambda=1.0`, annealed entropy (`0.005 -> 0.0005`), cosine LR decay, and 4-cluster gradient accumulation:

    python -m mtp_rl.train --arch gat --algo ppo --mode random --data data/d657/run1 \
      --hidden 128 --gat-layers 3 --gat-heads 4 --k-graph 16 --k 10 \
      --batch 16 --clusters-per-iter 4 --iters 10000 --out checkpoints/gat_ppo_gpu

Alternative — GATv2 + REINFORCE with deterministic greedy rollout baseline (zero critic variance):

    python -m mtp_rl.train --arch gat --algo reinforce --mode random --data data/d657/run1 \
      --hidden 128 --batch 16 --clusters-per-iter 4 --iters 10000 --out checkpoints/gat_reinforce_gpu

Quick local CPU run:

    python -m mtp_rl.train --arch gat --algo ppo --mode random --data data/d657/run1 \
      --hidden 64 --batch 16 --clusters-per-iter 2 --iters 1000 --out checkpoints/gat_cpu

MLP baseline (unchanged):

    python -m mtp_rl.train --arch mlp --algo ppo --mode random --data data/d657/run1 --iters 2000 --out checkpoints/ppo_v2

## Evaluation & Route Export
Auto-detects GATv2 vs MLP checkpoints (and stays compatible with legacy MLP and earlier GAT checkpoints):

    python -m mtp_rl.evaluate --model checkpoints/gat_ppo_gpu/model.pt --data data --k 10 --samples 32 --save routes_gat.json
