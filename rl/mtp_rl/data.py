"""Loader for clusters exported by `go run ./cmd/export`."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Cluster:
    instance: str
    cluster_id: int
    cities: np.ndarray   # (n,) global city ids; local index i -> cities[i]
    coords: np.ndarray   # (n, 2)
    dist: np.ndarray     # (n, n) float64, local indices

    @property
    def size(self) -> int:
        return len(self.cities)


def load_instance(run_dir: str | Path) -> list[Cluster]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    clusters = []
    for c in meta["clusters"]:
        n = c["size"]
        dist = np.fromfile(run_dir / c["file"], dtype="<f8")
        if dist.size != n * n:
            raise ValueError(f"{c['file']}: expected {n*n} values, got {dist.size}")
        clusters.append(Cluster(
            instance=meta["instance"],
            cluster_id=c["id"],
            cities=np.asarray(c["cities"], dtype=np.int64),
            coords=np.asarray(c["coords"], dtype=np.float64).reshape(n, 2),
            dist=dist.reshape(n, n),
        ))
    return clusters
