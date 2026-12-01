"""Evaluate a trained model (MLP or GAT) on exported runs and compare with the baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import nn_lengths
from .data import load_instance
from .env import TSPEnv
from .features import cluster_scale
from .gat import GATActorCritic
from .graph import build_cluster_graph
from .train import load_checkpoint, resolve_device, rollout


def evaluate_run(model, run_dir: Path, k: int, device, samples: int = 0, save: str | None = None):
    """Per run: sums over clusters. 'best' = min(greedy from every start, best of `samples` sampled tours)."""
    out = dict(nn_best=0.0, nn_mean=0.0, greedy_best=0.0, greedy_mean=0.0, best=0.0)
    routes = []
    is_gat = isinstance(model, GATActorCritic)
    for c in load_instance(run_dir):
        env = TSPEnv(c.dist, k=k)
        scale = cluster_scale(env)
        graph = (
            build_cluster_graph(
                c, scale=scale, k_graph=model.k_graph, augment=False, neigh=env.neigh
            ).to(device)
            if is_gat
            else None
        )
        nn = nn_lengths(c, k)
        _, g = rollout(env, scale, model, None, device, greedy=True, graph=graph)
        best_len, best_tour = g.min(), env.tours[g.argmin()].copy()
        if samples:
            starts = np.random.default_rng(0).integers(0, c.size, size=samples)
            _, sl = rollout(env, scale, model, starts, device, graph=graph)
            if sl.min() < best_len:
                best_len, best_tour = sl.min(), env.tours[sl.argmin()].copy()
        out["nn_best"] += nn.min(); out["nn_mean"] += nn.mean()
        out["greedy_best"] += g.min(); out["greedy_mean"] += g.mean()
        out["best"] += best_len
        routes.append(dict(cluster=c.cluster_id, length=float(best_len),
                           route=[int(c.cities[i]) for i in best_tour]))
    if save:
        (run_dir / save).write_text(json.dumps(dict(total=float(out["best"]), clusters=routes)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/random/model.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--hidden", type=int, default=64, help="fallback hidden dim for legacy MLP checkpoints")
    ap.add_argument("--version", type=int, default=1, help="fallback feature set for legacy MLP checkpoints")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--samples", type=int, default=0, help="extra sampled rollouts (best-of)")
    ap.add_argument("--save", default=None, help="write routes JSON with this filename into each run dir")
    a = ap.parse_args()
    device = resolve_device(a.device)
    model = load_checkpoint(a.model, device, hidden=a.hidden, version=a.version)
    model.eval()
    print(f"loaded arch={model.arch} version={model.version} hidden={model.hidden} on device={device}")
    print(f"{'run':<16}{'nn_best':>10}{'nn_mean':>10}{'greedy_best':>12}{'best(+samp)':>12}{'best/nn_best':>14}")
    per = {}
    for run in sorted(Path(a.data).glob("*/run*")):
        r = evaluate_run(model, run, a.k, device, a.samples, a.save)
        per.setdefault(run.parent.name, []).append(r)
        print(f"{run.parent.name+'/'+run.name:<16}{r['nn_best']:>10.0f}{r['nn_mean']:>10.0f}{r['greedy_best']:>12.0f}"
              f"{r['best']:>12.0f}{r['best']/r['nn_best']:>14.3f}", flush=True)
    print("\nper instance, mean +- std over runs of (RL / NN best):")
    for inst, rs in per.items():
        gr = np.array([x["greedy_best"] / x["nn_best"] for x in rs])
        br = np.array([x["best"] / x["nn_best"] for x in rs])
        print(f"{inst:<10} greedy {gr.mean():.3f} +- {gr.std():.3f} | best-of-N {br.mean():.3f} +- {br.std():.3f}  (runs={len(rs)})")


if __name__ == "__main__":
    main()
