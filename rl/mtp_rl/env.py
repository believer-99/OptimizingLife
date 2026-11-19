"""Vectorised closed-tour TSP environment over one cluster.

B episodes run in lock-step on the same cluster (typically different start cities).
Actions are *slots* into the K nearest unvisited cities of the current city, so the
policy never sees (or can pick) a visited city.

Reward per step = -dist(prev, next); the final step also pays the closing edge
back to the start, so  sum(rewards) == -closed tour length.
"""
from __future__ import annotations

import numpy as np


class TSPEnv:
    def __init__(self, dist: np.ndarray, k: int = 10):
        n = dist.shape[0]
        if n < 2:
            raise ValueError("cluster needs at least 2 cities")
        self.dist = np.ascontiguousarray(dist, dtype=np.float64)
        self.n = n
        self.k = min(k, n - 1)
        # neighbours of every city sorted by distance, self excluded: (n, n-1)
        order = np.argsort(self.dist, axis=1, kind="stable")
        self.neigh = np.stack([row[row != i] for i, row in enumerate(order)])

    # ------------------------------------------------------------------ reset
    def reset(self, starts: np.ndarray | None = None, rng: np.random.Generator | None = None):
        """starts: (B,) start cities. Default: every city once (B = n)."""
        if starts is None:
            starts = np.arange(self.n)
        self.start = np.asarray(starts, dtype=np.int64)
        self.b = len(self.start)
        self.cur = self.start.copy()
        self.visited = np.zeros((self.b, self.n), dtype=bool)
        self.visited[np.arange(self.b), self.cur] = True
        self.tours = np.empty((self.b, self.n), dtype=np.int64)
        self.tours[:, 0] = self.cur
        self.t = 1  # cities placed so far
        self.length = np.zeros(self.b)
        return self

    @property
    def done(self) -> bool:
        return self.t == self.n

    # ------------------------------------------------------------- candidates
    def candidates(self):
        """(cand (B,K) city ids, valid (B,K) bool). Invalid slots are padding."""
        neigh = self.neigh[self.cur]                                  # (B, n-1)
        unv = ~np.take_along_axis(self.visited, neigh, axis=1)        # (B, n-1)
        idx = np.argsort(~unv, axis=1, kind="stable")[:, : self.k]    # unvisited first, nearest first
        cand = np.take_along_axis(neigh, idx, axis=1)
        valid = np.take_along_axis(unv, idx, axis=1)
        return cand, valid

    # ------------------------------------------------------------------- step
    def step(self, slot: np.ndarray):
        """slot: (B,) index into the candidate list. Returns (reward (B,), done)."""
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        cand, valid = self.candidates()
        slot = np.asarray(slot, dtype=np.int64)
        rows = np.arange(self.b)
        if not valid[rows, slot].all():
            raise ValueError("invalid action: slot points at a visited/padding city")
        nxt = cand[rows, slot]
        d = self.dist[self.cur, nxt]
        reward = -d
        self.length += d
        self.visited[rows, nxt] = True
        self.tours[:, self.t] = nxt
        self.cur = nxt
        self.t += 1
        if self.done:
            close = self.dist[self.cur, self.start]
            reward = reward - close
            self.length += close
        return reward, self.done

    # ----------------------------------------------------------------- utils
    def tour_lengths(self) -> np.ndarray:
        """Closed tour length of the finished episodes (recomputed from tours)."""
        t = self.tours
        return self.dist[t, np.roll(t, -1, axis=1)].sum(axis=1)
