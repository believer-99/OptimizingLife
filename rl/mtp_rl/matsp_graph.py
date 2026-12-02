"""Sparse Multi-View (Local + Global) graph builder for MATSP shared-city reallocation.

Directly adapts Park, Choi, & Kim (IEEE RA-L 2026) to large-scale MATSP (up to pcb3038):
  - Local view: sparse intra-cluster k-NN graph (edges strictly within the same cluster).
  - Global view: sparse global k-NN graph across all N cities + self-loops, carrying binary
    same-cluster edge indicator b_ij and shared-city boundary indicator.
Supports exact 8-fold dihedral symmetry augmentation (Park et al. Table I).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .matsp_data import MATSPInstance, dihedral_transform

MV_NODE_FEATS = 7         # [x_norm, y_norm, r_centroid, d_nn1, d_nn3, local_density, is_shared]
MV_LOCAL_EDGE_FEATS = 5   # [d/s, dx/s, dy/s, rank, is_self]
MV_GLOBAL_EDGE_FEATS = 6  # [d/s, dx/s, dy/s, same_cluster, is_shared_edge, is_self]


@dataclass
class MultiViewGraph:
    """Dual sparse graph representation of a multi-cluster MATSP instance."""

    node_feats: torch.Tensor         # (N, 7)
    local_edge_index: torch.Tensor   # (2, E_loc)
    local_edge_attr: torch.Tensor    # (E_loc, 5)
    global_edge_index: torch.Tensor  # (2, E_glob)
    global_edge_attr: torch.Tensor   # (E_glob, 6)
    num_agents: int

    @property
    def num_nodes(self) -> int:
        return int(self.node_feats.shape[0])

    def to(self, device: torch.device | str) -> MultiViewGraph:
        return MultiViewGraph(
            node_feats=self.node_feats.to(device),
            local_edge_index=self.local_edge_index.to(device),
            local_edge_attr=self.local_edge_attr.to(device),
            global_edge_index=self.global_edge_index.to(device),
            global_edge_attr=self.global_edge_attr.to(device),
            num_agents=self.num_agents,
        )


def build_multiview_graph(
    inst: MATSPInstance,
    owner: np.ndarray | None = None,
    k_local: int = 12,
    k_global: int = 16,
    sym_idx: int | None = None,
) -> MultiViewGraph:
    """Build dual local (intra-cluster) and global (cross-cluster) sparse graphs."""
    n = inst.num_cities
    scale = inst.scale if inst.scale > 0 else 1.0
    dist = inst.dist

    if owner is None:
        owner = np.zeros(n, dtype=np.int64)
        for m, cl in enumerate(inst.clusters):
            for c in cl:
                owner[c] = m
    else:
        owner = np.asarray(owner, dtype=np.int64)

    if sym_idx is not None:
        coords = dihedral_transform(inst.coords, sym_idx)
    else:
        coords = inst.coords - inst.coords.mean(axis=0, keepdims=True)

    # ---- Global sorted neighbors (excluding self) ----
    d_no_self = dist.copy()
    np.fill_diagonal(d_no_self, np.inf)
    k_g = min(k_global, n - 1)
    # argpartition is O(N^2) vs O(N^2 log N) for argsort -> fast even on pcb3038
    part = np.argpartition(d_no_self, k_g - 1, axis=1)[:, :k_g]
    part_d = np.take_along_axis(d_no_self, part, axis=1)
    ord_g = np.argsort(part_d, axis=1, kind="stable")
    g_neigh = np.take_along_axis(part, ord_g, axis=1)             # (N, k_g)
    g_dists = np.take_along_axis(part_d, ord_g, axis=1)           # (N, k_g)

    # ---- Node features (N, 7) ----
    radii = np.linalg.norm(coords, axis=1)
    max_r = float(radii.max()) or 1.0
    xy_norm = coords / max_r
    r_cent = radii / scale
    d_nn1 = g_dists[:, 0] / scale
    k3 = min(3, k_g)
    d_nn3 = g_dists[:, :k3].mean(axis=1) / scale
    density = np.minimum((d_no_self < 2.0 * scale).sum(axis=1), 20) / 20.0
    is_shared = np.zeros(n, dtype=np.float64)
    for cid in inst.shared_cities:
        is_shared[cid] = 1.0

    node_feats = np.column_stack([xy_norm, r_cent, d_nn1, d_nn3, density, is_shared]).astype(np.float32)

    # ---- Global view sparse edges (src -> dst) + self-loops ----
    self_ids = np.arange(n, dtype=np.int64)
    g_src = np.concatenate([g_neigh.reshape(-1), self_ids])
    g_dst = np.concatenate([np.repeat(self_ids, k_g), self_ids])
    global_edge_index = np.stack([g_src, g_dst], axis=0)

    g_d_edge = dist[g_dst, g_src] / scale
    g_delta = (coords[g_src] - coords[g_dst]) / scale
    same_cluster = (owner[g_src] == owner[g_dst]).astype(np.float64)
    shared_edge = np.maximum(is_shared[g_src], is_shared[g_dst])
    g_is_self = np.concatenate([np.zeros(n * k_g, dtype=np.float64), np.ones(n, dtype=np.float64)])
    global_edge_attr = np.column_stack([
        g_d_edge, g_delta[:, 0], g_delta[:, 1], same_cluster, shared_edge, g_is_self
    ]).astype(np.float32)

    # ---- Local view sparse edges (strictly intra-cluster k-NN + self-loops) ----
    loc_srcs, loc_dsts, loc_ranks, loc_selfs = [], [], [], []
    for m in range(inst.num_agents):
        members = np.where(owner == m)[0]
        cnt = len(members)
        if cnt == 0:
            continue
        if cnt > 1:
            sub_d = dist[np.ix_(members, members)].copy()
            np.fill_diagonal(sub_d, np.inf)
            k_l = min(k_local, cnt - 1)
            lp = np.argpartition(sub_d, k_l - 1, axis=1)[:, :k_l]
            ld = np.take_along_axis(sub_d, lp, axis=1)
            lo = np.argsort(ld, axis=1, kind="stable")
            l_idx = np.take_along_axis(lp, lo, axis=1)            # (cnt, k_l) local indices
            l_src = members[l_idx].reshape(-1)
            l_dst = np.repeat(members, k_l)
            loc_srcs.append(l_src)
            loc_dsts.append(l_dst)
            loc_ranks.append(np.tile(np.arange(1, k_l + 1, dtype=np.float64) / max(k_l, 1), cnt))
            loc_selfs.append(np.zeros(cnt * k_l, dtype=np.float64))
        loc_srcs.append(members)
        loc_dsts.append(members)
        loc_ranks.append(np.zeros(cnt, dtype=np.float64))
        loc_selfs.append(np.ones(cnt, dtype=np.float64))

    l_src_all = np.concatenate(loc_srcs)
    l_dst_all = np.concatenate(loc_dsts)
    local_edge_index = np.stack([l_src_all, l_dst_all], axis=0)
    l_d_edge = dist[l_dst_all, l_src_all] / scale
    l_delta = (coords[l_src_all] - coords[l_dst_all]) / scale
    local_edge_attr = np.column_stack([
        l_d_edge, l_delta[:, 0], l_delta[:, 1], np.concatenate(loc_ranks), np.concatenate(loc_selfs)
    ]).astype(np.float32)

    return MultiViewGraph(
        node_feats=torch.from_numpy(node_feats),
        local_edge_index=torch.from_numpy(local_edge_index.astype(np.int64)),
        local_edge_attr=torch.from_numpy(local_edge_attr),
        global_edge_index=torch.from_numpy(global_edge_index.astype(np.int64)),
        global_edge_attr=torch.from_numpy(global_edge_attr),
        num_agents=inst.num_agents,
    )
