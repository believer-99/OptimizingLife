"""Reference policies to compare the learned model against."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import Cluster, load_instance
from .env import TSPEnv


def nn_lengths(cluster: Cluster, k: int = 10) -> np.ndarray:
    """Nearest-neighbor tour length from every start city (K irrelevant: slot 0 is the nearest)."""
    env = TSPEnv(cluster.dist, k=k).reset()
    zeros = np.zeros(env.b, dtype=np.int64)
    while not env.done:
        env.step(zeros)
    return env.tour_lengths()


def random_lengths(cluster: Cluster, samples: int = 100, seed: int = 0) -> np.ndarray:
    """Uniformly random permutations (a lower floor than any learned policy)."""
    rng = np.random.default_rng(seed)
    n, d = cluster.size, cluster.dist
    perms = np.argsort(rng.random((samples, n)), axis=1)
    return d[perms, np.roll(perms, -1, axis=1)].sum(axis=1)


def evaluate(run_dir: Path, samples: int = 100) -> dict:
    cl = load_instance(run_dir)
    nn = [nn_lengths(c) for c in cl]
    rnd = [random_lengths(c, samples) for c in cl]
    return {
        "nn_best": sum(x.min() for x in nn),       # what Go's BestNearestNeighbor reports
        "nn_mean": sum(x.mean() for x in nn),      # single random start
        "random_best": sum(x.min() for x in rnd),
        "random_mean": sum(x.mean() for x in rnd),
        "sizes": sorted(c.size for c in cl),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--samples", type=int, default=100)
    a = ap.parse_args()
    print(f"{'run':<16}{'nn_best':>12}{'nn_mean':>12}{'rand_best':>12}{'rand_mean':>12}")
    for run in sorted(Path(a.data).glob("*/run*")):
        r = evaluate(run, a.samples)
        print(f"{run.parent.name+'/'+run.name:<16}{r['nn_best']:>12.0f}{r['nn_mean']:>12.0f}"
              f"{r['random_best']:>12.0f}{r['random_mean']:>12.0f}")


if __name__ == "__main__":
    main()
