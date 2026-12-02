"""Pluggable intra-cluster TSP routers used by the MATSP reallocation environment.

Supports fast heuristics (`nn`, `2opt`) and trained neural intra-cluster checkpoints
(either MLP `ActorCritic` on DRL-MATSP or `GATActorCritic` on GAT-MATSP).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import Cluster
from .env import TSPEnv
from .features import build_features, cluster_scale
from .model import ActorCritic


def closed_tour_length(route: list[int], full_dist: np.ndarray) -> float:
    """Exact closed tour length over global city IDs."""
    n = len(route)
    if n <= 1:
        return 0.0
    arr = np.asarray(route, dtype=np.int64)
    return float(full_dist[arr, np.roll(arr, -1)].sum())


class ClusterRouter:
    """Base interface: maps a list of global city IDs to (closed_route, length)."""

    name: str = "base"

    def route(
        self, cities: list[int], full_dist: np.ndarray, full_coords: np.ndarray
    ) -> tuple[list[int], float]:
        raise NotImplementedError


class NNRouter(ClusterRouter):
    """Best-start Nearest-Neighbor over a cluster (vectorized)."""

    name: str = "nn"

    def route(
        self, cities: list[int], full_dist: np.ndarray, full_coords: np.ndarray
    ) -> tuple[list[int], float]:
        n = len(cities)
        if n <= 1:
            return list(cities), 0.0
        if n == 2:
            return list(cities), float(2.0 * full_dist[cities[0], cities[1]])
        ids = np.asarray(cities, dtype=np.int64)
        sub_d = full_dist[np.ix_(ids, ids)]
        env = TSPEnv(sub_d, k=min(10, n - 1)).reset()
        zeros = np.zeros(env.b, dtype=np.int64)
        while not env.done:
            env.step(zeros)
        lens = env.tour_lengths()
        best_i = int(lens.argmin())
        tour = [int(ids[j]) for j in env.tours[best_i]]
        return tour, float(lens[best_i])


class TwoOptRouter(ClusterRouter):
    """Best-start Nearest-Neighbor followed by 2-opt local improvement."""

    name: str = "2opt"

    def __init__(self, max_passes: int = 50):
        self._nn = NNRouter()
        self.max_passes = max_passes

    def route(
        self, cities: list[int], full_dist: np.ndarray, full_coords: np.ndarray
    ) -> tuple[list[int], float]:
        tour, length = self._nn.route(cities, full_dist, full_coords)
        n = len(tour)
        if n < 4:
            return tour, length
        r = list(tour)
        for _ in range(self.max_passes):
            improved = False
            for i in range(n - 1):
                a, b = r[i], r[i + 1]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = r[j], r[(j + 1) % n]
                    gain = (full_dist[a, b] + full_dist[c, d]) - (full_dist[a, c] + full_dist[b, d])
                    if gain > 1e-9:
                        r[i + 1 : j + 1] = reversed(r[i + 1 : j + 1])
                        length -= gain
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return r, closed_tour_length(r, full_dist)


class NeuralRouter(ClusterRouter):
    """Routes any cluster using a trained MLP or GATv2 intra-cluster checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: torch.device | str = "cpu",
        hidden: int = 64,
        version: int = 2,
        k: int = 10,
        samples: int = 0,
    ):
        self.path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.k = k
        self.samples = samples
        self.model, self.is_gat = self._load(self.path, self.device, hidden, version)
        self.model.eval()
        self.name = f"neural:{self.path.parent.name}/{self.path.name}"

    @staticmethod
    def _load(path: Path, device: torch.device, hidden: int, version: int):
        payload = torch.load(path, map_location=device, weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload and "config" in payload:
            cfg = payload["config"]
            if cfg.get("arch") == "gat":
                from .gat import GATActorCritic  # optional on DRL-MATSP branch

                model = GATActorCritic(
                    hidden=cfg["hidden"],
                    version=cfg["version"],
                    gat_layers=cfg.get("gat_layers", 3),
                    gat_heads=cfg.get("gat_heads", 4),
                    k_graph=cfg.get("k_graph", 16),
                    logit_clip=cfg.get("logit_clip", 10.0),
                    use_skip=cfg.get("use_skip", False),
                    detach_critic=cfg.get("detach_critic", False),
                    qk_norm=cfg.get("qk_norm", False),
                    gat_scale=cfg.get("gat_scale", 2.0),
                )
                model.load_state_dict(payload["state_dict"])
                return model.to(device), True
            model = ActorCritic(cfg["hidden"], cfg["version"])
            model.load_state_dict(payload["state_dict"])
            return model.to(device), False
        model = ActorCritic(hidden, version)
        model.load_state_dict(payload)
        return model.to(device), False

    def _rollout_cluster(self, env: TSPEnv, scale: float, starts, graph, greedy: bool) -> np.ndarray:
        env.reset(starts)
        with torch.no_grad():
            node_emb = self.model.encode(graph) if self.is_gat else None
            start_t = (
                torch.as_tensor(env.start, dtype=torch.long, device=self.device)
                if self.is_gat
                else None
            )
            while not env.done:
                cf, gf, _, cand, valid = build_features(env, scale, self.model.version)
                cf_t = torch.as_tensor(cf, device=self.device)
                gf_t = torch.as_tensor(gf, device=self.device)
                valid_t = torch.as_tensor(valid, device=self.device)
                if self.is_gat:
                    cur_t = torch.as_tensor(env.cur, dtype=torch.long, device=self.device)
                    vis_t = torch.as_tensor(env.visited, dtype=torch.bool, device=self.device)
                    cand_t = torch.as_tensor(cand, dtype=torch.long, device=self.device)
                    logits = self.model.logits(
                        node_emb, cur_t, start_t, vis_t, cand_t, cf_t, gf_t, valid_t
                    )
                else:
                    logits = self.model.logits(cf_t, gf_t, valid_t)
                if greedy:
                    a = logits.argmax(dim=1)
                else:
                    a = torch.distributions.Categorical(logits=logits).sample()
                env.step(a.cpu().numpy())
        return env.tour_lengths()

    def route(
        self, cities: list[int], full_dist: np.ndarray, full_coords: np.ndarray
    ) -> tuple[list[int], float]:
        n = len(cities)
        if n <= 1:
            return list(cities), 0.0
        if n == 2:
            return list(cities), float(2.0 * full_dist[cities[0], cities[1]])
        ids = np.asarray(cities, dtype=np.int64)
        sub_d = full_dist[np.ix_(ids, ids)]
        sub_c = full_coords[ids]
        env = TSPEnv(sub_d, k=min(self.k, n - 1))
        scale = cluster_scale(env)
        graph = None
        if self.is_gat:
            from .graph import build_cluster_graph

            cl = Cluster("sub", 0, ids, sub_c, sub_d)
            graph = build_cluster_graph(
                cl, scale=scale, k_graph=self.model.k_graph, augment=False, neigh=env.neigh
            ).to(self.device)

        g_lens = self._rollout_cluster(env, scale, None, graph, greedy=True)
        best_idx = int(g_lens.argmin())
        best_len = float(g_lens[best_idx])
        best_local = env.tours[best_idx].copy()

        if self.samples > 0:
            starts = np.random.default_rng(0).integers(0, n, size=self.samples)
            s_lens = self._rollout_cluster(env, scale, starts, graph, greedy=False)
            s_idx = int(s_lens.argmin())
            if float(s_lens[s_idx]) < best_len:
                best_len = float(s_lens[s_idx])
                best_local = env.tours[s_idx].copy()

        tour = [int(ids[j]) for j in best_local]
        return tour, best_len


def make_router(
    spec: str,
    device: torch.device | str = "cpu",
    hidden: int = 64,
    version: int = 2,
    k: int = 10,
    samples: int = 0,
) -> ClusterRouter:
    """Factory: 'nn', '2opt', or path to a trained MLP/GATv2 checkpoint."""
    low = spec.lower()
    if low == "nn":
        return NNRouter()
    if low in ("2opt", "two_opt"):
        return TwoOptRouter()
    return NeuralRouter(spec, device=device, hidden=hidden, version=version, k=k, samples=samples)
