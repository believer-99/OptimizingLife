"""Evaluate a trained model on exported runs and compare with the baselines."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .baselines import nn_lengths
from .data import load_instance
from .env import TSPEnv
from .features import cluster_scale
from .model import ActorCritic
from .train import rollout


def evaluate_run(model, run_dir: Path, k: int, device, samples: int = 0):
    out = dict(nn_best=0.0, nn_mean=0.0, greedy_best=0.0, greedy_mean=0.0, sample_best=0.0)
    for c in load_instance(run_dir):
        env = TSPEnv(c.dist, k=k)
        scale = cluster_scale(env)
        nn = nn_lengths(c, k)
        _, g = rollout(env, scale, model, None, device, greedy=True)
        out["nn_best"] += nn.min(); out["nn_mean"] += nn.mean()
        out["greedy_best"] += g.min(); out["greedy_mean"] += g.mean()
        if samples:
            starts = np.random.default_rng(0).integers(0, c.size, size=samples)
            _, s = rollout(env, scale, model, starts, device)
            out["sample_best"] += min(s.min(), g.min())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/random/model.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--samples", type=int, default=0, help="extra sampled rollouts (best-of)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(a.hidden).to(device)
    model.load_state_dict(torch.load(a.model, map_location=device))
    model.eval()
    print(f"{'run':<14}{'nn_best':>10}{'nn_mean':>10}{'rl_greedy_best':>16}{'rl_greedy_mean':>16}{'gb/nn_best':>12}{'gm/nn_mean':>12}")
    for run in sorted(Path(a.data).glob("*/run*")):
        r = evaluate_run(model, run, a.k, device, a.samples)
        print(f"{run.parent.name:<14}{r['nn_best']:>10.0f}{r['nn_mean']:>10.0f}{r['greedy_best']:>16.0f}"
              f"{r['greedy_mean']:>16.0f}{r['greedy_best']/r['nn_best']:>12.3f}{r['greedy_mean']/r['nn_mean']:>12.3f}")


if __name__ == "__main__":
    main()
