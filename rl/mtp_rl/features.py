"""Turn the env state into network inputs (all scale-free: distances / cluster scale)."""
from __future__ import annotations

import numpy as np

from .env import TSPEnv

CAND_FEATS = 4    # per candidate
GLOBAL_FEATS = 3  # per state
CRITIC_FEATS = GLOBAL_FEATS + 3


def cluster_scale(env: TSPEnv) -> float:
    """Mean nearest-neighbour edge length of the cluster; makes features size/unit independent."""
    return float(env.dist[np.arange(env.n)[:, None], env.neigh[:, :1]].mean()) or 1.0


def build_features(env: TSPEnv, scale: float):
    """Returns (cand_feats (B,K,CAND_FEATS), global_feats (B,GLOBAL_FEATS),
    critic_feats (B,CRITIC_FEATS), cand (B,K), valid (B,K))."""
    cand, valid = env.candidates()
    b, k = cand.shape
    rows = np.arange(b)[:, None]
    d_cur = env.dist[env.cur[:, None], cand] / scale                      # (B,K)
    d_start = env.dist[env.start[:, None], cand] / scale                  # (B,K)
    rank = np.broadcast_to(np.arange(k) / max(k - 1, 1), (b, k))
    # distance from each candidate to its nearest *other* unvisited city
    dc = env.dist[cand]                                                   # (B,K,n)
    blocked = env.visited[:, None, :] | (np.arange(env.n)[None, None, :] == cand[:, :, None])
    d_next = np.where(blocked, np.inf, dc).min(axis=2)
    d_next = np.where(np.isfinite(d_next), d_next, 0.0) / scale           # (B,K)

    cand_f = np.stack([d_cur, d_start, rank, d_next], axis=2)
    cand_f = np.where(valid[:, :, None], cand_f, 0.0)

    remaining = (env.n - env.t) / env.n
    glob = np.stack([
        np.full(b, remaining),
        env.dist[env.cur, env.start] / scale,
        env.length / (scale * env.n),
    ], axis=1)
    vm = valid.astype(float)
    cnt = np.maximum(vm.sum(1), 1)
    crit = np.concatenate([glob,
        np.stack([(d_cur * vm).sum(1) / cnt,
                  np.where(valid, d_cur, np.inf).min(1).clip(max=1e3),
                  (d_start * vm).sum(1) / cnt], axis=1)], axis=1)
    return (cand_f.astype(np.float32), glob.astype(np.float32),
            crit.astype(np.float32), cand, valid)
