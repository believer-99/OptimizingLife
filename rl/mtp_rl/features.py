"""Turn the env state into network inputs (all scale-free: distances / cluster scale).

version 1: 4 candidate feats, 3 global  (original)
version 2: 9 candidate feats, 4 global  (richer: local density, gaps, candidate geometry, closing info)
"""
from __future__ import annotations

import numpy as np

from .env import TSPEnv

DIMS = {  # version -> (cand feats, global feats, critic feats)
    1: (4, 3, 6),
    2: (9, 4, 7),
}
CAND_FEATS, GLOBAL_FEATS, CRITIC_FEATS = DIMS[1]  # kept for backwards compatibility (v1)


def dims(version: int):
    return DIMS[version]


def cluster_scale(env: TSPEnv) -> float:
    """Mean nearest-neighbour edge length of the cluster; makes features size/unit independent."""
    return float(env.dist[np.arange(env.n)[:, None], env.neigh[:, :1]].mean()) or 1.0


def build_features(env: TSPEnv, scale: float, version: int = 1):
    """Returns (cand_feats (B,K,C), global_feats (B,G), critic_feats (B,CR), cand (B,K), valid (B,K))."""
    cand, valid = env.candidates()
    b, k = cand.shape
    d_cur = env.dist[env.cur[:, None], cand] / scale                      # (B,K)
    d_start = env.dist[env.start[:, None], cand] / scale                  # (B,K)
    rank = np.broadcast_to(np.arange(k) / max(k - 1, 1), (b, k))
    # distances from each candidate to every *other unvisited* city (inf elsewhere)
    dc = env.dist[cand]                                                   # (B,K,n)
    blocked = env.visited[:, None, :] | (np.arange(env.n)[None, None, :] == cand[:, :, None])
    masked = np.where(blocked, np.inf, dc)
    d_next = masked.min(axis=2)
    d_next = np.where(np.isfinite(d_next), d_next, 0.0) / scale           # (B,K)

    remaining = (env.n - env.t) / env.n
    glob = [np.full(b, remaining),
            env.dist[env.cur, env.start] / scale,
            env.length / (scale * env.n)]

    if version == 1:
        cand_f = np.stack([d_cur, d_start, rank, d_next], axis=2)
    else:
        # mean distance to the 3 nearest other unvisited cities (local structure after moving there)
        kk = min(3, env.n - 1)
        near = np.sort(np.partition(masked, kk - 1, axis=2)[:, :, :kk], axis=2)
        fin = np.isfinite(near)
        d_next3 = np.where(fin, near, 0.0).sum(2) / np.maximum(fin.sum(2), 1) / scale
        # how many unvisited cities lie within 2 scale units of the candidate (local density)
        density = np.minimum((masked < 2.0 * scale).sum(axis=2), 20) / 20.0
        # how much worse than the best candidate (regret) and distance from the best alternative
        d_min = np.where(valid, d_cur, np.inf).min(axis=1, keepdims=True)
        d_min = np.where(np.isfinite(d_min), d_min, 0.0)
        gap = np.where(valid, d_cur - d_min, 0.0)
        pair = env.dist[cand[:, :, None], cand[:, None, :]] / scale       # (B,K,K)
        vv = valid[:, :, None] & valid[:, None, :] & ~np.eye(k, dtype=bool)[None]
        cnt = np.maximum(vv.sum(2), 1)
        d_pair_mean = (np.where(vv, pair, 0.0)).sum(2) / cnt
        d_to_best = pair[:, :, 0]                                         # dist to nearest candidate
        d_to_best = np.where(valid, d_to_best, 0.0)
        cand_f = np.stack([d_cur, d_start, rank, d_next, d_next3, density, gap, d_to_best, d_pair_mean], axis=2)
        # how far is the start from the closest unvisited city (cost of closing the tour)
        sm = np.where(env.visited, np.inf, env.dist[env.start])
        sm = np.where(np.isfinite(sm.min(1)), sm.min(1), 0.0) / scale
        glob.append(sm)

    cand_f = np.where(valid[:, :, None], cand_f, 0.0)
    glob = np.stack(glob, axis=1)
    vm = valid.astype(float)
    cnt = np.maximum(vm.sum(1), 1)
    crit = np.concatenate([glob,
        np.stack([(d_cur * vm).sum(1) / cnt,
                  np.where(valid, d_cur, np.inf).min(1).clip(max=1e3),
                  (d_start * vm).sum(1) / cnt], axis=1)], axis=1)
    return (cand_f.astype(np.float32), glob.astype(np.float32),
            crit.astype(np.float32), cand, valid)
