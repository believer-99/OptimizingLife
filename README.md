# OptimizingLife

Multi-Agent Traveling Salesman Problem (MATSP) solver combining **Fuzzy C-Means (FCM) clustering**, **Master-Slave Ant Colony Optimization (ACO)** with direction-aware pheromone transfer & k-opt in Go, and a **two-stage Deep Reinforcement Learning / Multi-View GATv2** pipeline in Python for intra-cluster routing and shared-city boundary reallocation.

## Repository Layout

```text
OptimizingLife/
├── agent/                  # Go: agent state & pheromone structures
├── algorithm/              # Go: FCM clustering, ACO/MATSP solvers, route policies (+ Go unit tests)
├── cmd/                    # Go CLI entrypoints (main solver, compare, dataset exporter)
├── config/                 # Go: solver hyperparameters
├── dataset/                # Go: TSPLIB dataset parser
├── heuristics/             # Go: nearest-neighbor & k-opt local search (+ Go unit tests)
├── problem/                # Go: TSP & MATSP problem definitions
│
├── rl/                     # Python DRL / GATv2 package
│   ├── mtp_rl/             # Core ML library (envs, features, MLP & Multi-View GATv2 models, trainers, evaluators)
│   ├── scripts/            # Standalone plotting, PDF report generators, and adaptive ablation runners
│   ├── tests/              # Pytest unit & integration test suite
│   ├── data/               # Exported single-cluster benchmarks
│   ├── data_matsp/         # Exported 10-run MATSP meta.json benchmarks (d657, pr1002, rl1889, pcb3038)
│   └── checkpoints/        # Saved router checkpoints & training logs
│
├── docs/                   # Technical reports (PDF + LaTeX) & implementation guides
├── results/                # Benchmark plots, summaries, and Go plotting helpers
├── MTP_Final_Report/       # Full B.Tech/M.Tech Thesis LaTeX source, figures, and final compiled PDF
└── Presentation/           # Architecture & research evolution presentation diagrams
```

## Quick Start

### Go (Clustering, ACO Solver & Dataset Export)
```bash
go test ./...
go run ./cmd/export -instances d657,pr1002,rl1889,pcb3038 -agents 10 -runs 10 -out rl/data_matsp
```

### Python (DRL / GATv2 Routing & Shared-City Reallocation)
See [rl/README.md](rl/README.md) for full training, evaluation, and plotting commands.
```bash
cd rl
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest
```
