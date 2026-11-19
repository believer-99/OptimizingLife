# rl/ — intra-cluster routing with A2C (MLP)

Go (this repo) clusters a TSP instance with FCM; Python learns to route each cluster.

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
