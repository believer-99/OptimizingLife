"""Scale-invariant sparse k-NN graph builder for intra-cluster GAT encoding.

Each cluster is represented as a sparse directed graph `(node_feats, edge_index, edge_attr)`
using PyTorch's standard `(2, E)` edge-index convention (`edge_index[0] = src`,
`edge_index[1] = dst`, so messages flow `src -> dst`). This sparse representation is
independent of fixed node degrees and scales directly to variable-degree or multi-cluster
city-reallocation graphs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import Cluster

NODE_FEATS = 6  # [x_norm, y_norm, r_centroid, d_nn1, d_nn3, local_density]
EDGE_FEATS = 5  # [d_ij / scale, dx_ij / scale, dy_ij / scale, rank, is_self]


@dataclass
class ClusterGraph:
    """Sparse graph tensors for a single cluster."""

    node_feats: torch.Tensor   # (N, NODE_FEATS) float32
    edge_index: torch.Tensor   # (2, E) int64: [src, dst]
    edge_attr: torch.Tensor    # (E, EDGE_FEATS) float32
    scale: float

    @property
    def num_nodes(self) -> int:
        return int(self.node_feats.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to(self, device: torch.device | str) -> ClusterGraph:
        return ClusterGraph(
            node_feats=self.node_feats.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            scale=self.scale,
        )


def _augment_coords(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random 2D rotation and optional horizontal reflection around the centroid."""
    centered = coords - coords.mean(axis=0, keepdims=True)
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    out = centered @ rot.T
    if rng.random() < 0.5:
        out[:, 0] = -out[:, 0]
    return out


def build_cluster_graph(
    cluster: Cluster,
    scale: float | None = None,
    k_graph: int = 16,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    neigh: np.ndarray | None = None,
) -> ClusterGraph:
    """Build a scale-invariant sparse k-NN ClusterGraph (with self-loops).

    Args:
        cluster: Cluster containing `coords (N, 2)` and `dist (N, N)`.
        scale: Distance normalization factor (typically `cluster_scale(env)`).
            If omitted, computed as the mean nearest-neighbor distance.
        k_graph: Number of nearest neighbors per node (clamped to `N - 1`).
        augment: If True, apply random 2D rotation + reflection to coordinates.
        rng: Random generator used when `augment=True`.
        neigh: Optional precomputed `(N, N-1)` sorted neighbor indices (self excluded).
    """
    n = cluster.size
    if n < 2:
        raise ValueError("cluster needs at least 2 cities")

    dist = np.asarray(cluster.dist, dtype=np.float64)
    if neigh is None:
        order = np.argsort(dist, axis=1, kind="stable")
        neigh = np.stack([row[row != i] for i, row in enumerate(order)])

    if scale is None:
        scale = float(dist[np.arange(n), neigh[:, 0]].mean()) or 1.0
    scale = float(scale) if scale > 0 else 1.0

    coords = np.asarray(cluster.coords, dtype=np.float64)
    if augment:
        coords = _augment_coords(coords, rng if rng is not None else np.random.default_rng())
    else:
        coords = coords - coords.mean(axis=0, keepdims=True)

    # ---- Node features (N, 6) ----
    radii = np.linalg.norm(coords, axis=1)
    max_r = float(radii.max()) or 1.0
    xy_norm = coords / max_r                                          # (N, 2) in [-1, 1]
    r_centroid = radii / scale                                        # (N,)

    d_nn1 = dist[np.arange(n), neigh[:, 0]] / scale                   # (N,)
    k3 = min(3, n - 1)
    d_nn3 = dist[np.arange(n)[:, None], neigh[:, :k3]].mean(axis=1) / scale

    # Count other cities within 2 * scale (excluding self)
    eye = np.eye(n, dtype=bool)
    density = np.minimum(((dist < 2.0 * scale) & ~eye).sum(axis=1), 20) / 20.0

    node_feats = np.column_stack([xy_norm, r_centroid, d_nn1, d_nn3, density]).astype(np.float32)

    # ---- Sparse k-NN edges (src -> dst) + self-loops ----
    k_eff = min(k_graph, n - 1)
    knn_src = neigh[:, :k_eff].reshape(-1)                            # (N * k_eff,)
    knn_dst = np.repeat(np.arange(n, dtype=np.int64), k_eff)          # (N * k_eff,)

    self_ids = np.arange(n, dtype=np.int64)
    src = np.concatenate([knn_src, self_ids])                         # (E,)
    dst = np.concatenate([knn_dst, self_ids])                         # (E,)
    edge_index = np.stack([src, dst], axis=0)                         # (2, E)

    # ---- Edge features (E, 5) ----
    d_edge = dist[dst, src] / scale
    delta = (coords[src] - coords[dst]) / scale                       # (E, 2)
    knn_ranks = np.tile(np.arange(1, k_eff + 1, dtype=np.float64) / max(k_eff, 1), n)
    ranks = np.concatenate([knn_ranks, np.zeros(n, dtype=np.float64)])
    is_self = np.concatenate([np.zeros(n * k_eff, dtype=np.float64), np.ones(n, dtype=np.float64)])

    edge_attr = np.column_stack([d_edge, delta[:, 0], delta[:, 1], ranks, is_self]).astype(np.float32)

    return ClusterGraph(
        node_feats=torch.from_numpy(node_feats),
        edge_index=torch.from_numpy(edge_index.astype(np.int64)),
        edge_attr=torch.from_numpy(edge_attr),
        scale=scale,
    )
