"""Modular MATSP shared-city reallocation environment (shared by DRL-MATSP and GAT-MATSP).

Supports two reallocation cadences via `mode`:
  - "sweep" (Option 3, default): autoregressive sequential sweep through shared boundary
    cities with live O(|V|) remove + cheapest-insertion updates after every move, followed
    by exact pluggable neural/heuristic re-routing on modified clusters at sweep end.
  - "single_step" (Option 1): 1 shared-city move per episode/round with immediate re-routing
    of the 2 affected clusters.

Rewards telescope cleanly so sum(rewards) == -(J_final_exact - J_init), where J defaults
to normalized total route length (with optional fairness/makespan weight).
"""
from __future__ import annotations

import numpy as np

from .matsp_data import MATSPInstance
from .routers import ClusterRouter, closed_tour_length

MOVE_FEATS = 16
GLOBAL_FEATS = 7
CLUSTER_FEATS = 5


def jain_fairness(lengths: np.ndarray) -> float:
    """Jain's fairness index in [1/M, 1]; 1.0 means perfectly balanced cluster route lengths."""
    s = float(lengths.sum())
    sq = float(np.square(lengths).sum())
    if sq <= 1e-12:
        return 1.0
    return (s * s) / (len(lengths) * sq)


def removal_delta(route: list[int], city: int, dist: np.ndarray) -> tuple[list[int], float, float]:
    """Exact O(|V|) removal of `city` from a closed tour -> (new_route, new_len, saving)."""
    n = len(route)
    idx = route.index(city)
    old_len = closed_tour_length(route, dist)
    new_route = route[:idx] + route[idx + 1 :]
    if n <= 2:
        new_len = 0.0
    elif n == 3:
        new_len = float(2.0 * dist[new_route[0], new_route[1]])
    else:
        prev_c = route[(idx - 1) % n]
        next_c = route[(idx + 1) % n]
        new_len = old_len - float(dist[prev_c, city] + dist[city, next_c] - dist[prev_c, next_c])
    return new_route, max(new_len, 0.0), old_len - max(new_len, 0.0)


def cheapest_insertion(route: list[int], city: int, dist: np.ndarray) -> tuple[list[int], float, float]:
    """Exact vectorized O(|V|) cheapest insertion of `city` into a closed tour."""
    n = len(route)
    if n == 0:
        return [city], 0.0, 0.0
    if n == 1:
        l = float(2.0 * dist[route[0], city])
        return [route[0], city], l, l
    arr = np.asarray(route, dtype=np.int64)
    nxt = np.roll(arr, -1)
    old_len = float(dist[arr, nxt].sum())
    # Cost of replacing edge (arr[i], nxt[i]) with (arr[i], city) + (city, nxt[i])
    add_costs = dist[arr, city] + dist[city, nxt] - dist[arr, nxt]
    best_i = int(add_costs.argmin())
    delta = float(add_costs[best_i])
    new_route = route[: best_i + 1] + [city] + route[best_i + 1 :]
    return new_route, old_len + delta, delta


def precompute_initial_routes(
    inst: MATSPInstance, router: ClusterRouter
) -> tuple[list[list[int]], np.ndarray]:
    """Route all M initial FCM clusters once so multiple rollouts can reuse the initial state."""
    routes: list[list[int]] = []
    lengths = np.zeros(inst.num_agents, dtype=np.float64)
    for m in range(inst.num_agents):
        r, l = router.route(inst.clusters[m], inst.dist, inst.coords)
        routes.append(r)
        lengths[m] = l
    return routes, lengths


class MATSPReallocEnv:
    """Shared-city reallocation MDP over an M-agent MATSPInstance."""

    def __init__(
        self,
        inst: MATSPInstance,
        router: ClusterRouter,
        mode: str = "sweep",
        max_steps: int | None = None,
        fairness_weight: float = 0.0,
        reroute_on_done: bool = True,
        min_cluster_size: int = 2,
    ):
        if mode not in ("sweep", "single_step"):
            raise ValueError(f"mode must be 'sweep' or 'single_step', got {mode!r}")
        self.inst = inst
        self.router = router
        self.mode = mode
        self.fairness_weight = float(fairness_weight)
        self.reroute_on_done = reroute_on_done
        self.min_cluster_size = min_cluster_size
        n_shared = len(inst.shared_cities)
        if mode == "single_step":
            self.max_steps = 1
        elif max_steps is None:
            self.max_steps = max(1, min(n_shared, 40))
        else:
            self.max_steps = max(1, min(max_steps, max(n_shared, 1)))

        self.routes: list[list[int]] = []
        self.lengths = np.zeros(inst.num_agents, dtype=np.float64)
        self.owner = np.zeros(inst.num_cities, dtype=np.int64)
        self.moved: set[int] = set()
        self.dirty: set[int] = set()
        self.t = 0
        self.done = False
        self.init_total = 1.0
        self.init_max = 1.0
        self.cur_obj = 1.0
        self._last_moves: list[tuple[int, int, int]] = []

    def _objective(self, lengths: np.ndarray) -> float:
        tot = float(lengths.sum()) / max(self.init_total, 1e-9)
        if self.fairness_weight <= 0.0:
            return tot
        mx = float(lengths.max()) / max(self.init_max, 1e-9)
        return (1.0 - self.fairness_weight) * tot + self.fairness_weight * mx

    def reset(
        self,
        initial_routes: list[list[int]] | None = None,
        initial_lengths: np.ndarray | None = None,
    ) -> dict:
        if initial_routes is not None and initial_lengths is not None:
            self.routes = [list(r) for r in initial_routes]
            self.lengths = np.asarray(initial_lengths, dtype=np.float64).copy()
        else:
            self.routes, self.lengths = precompute_initial_routes(self.inst, self.router)

        self.owner = np.zeros(self.inst.num_cities, dtype=np.int64)
        for m, r in enumerate(self.routes):
            for c in r:
                self.owner[c] = m

        self.moved = set()
        self.dirty = set()
        self.t = 0
        self.done = False
        self.init_total = float(self.lengths.sum()) or 1.0
        self.init_max = float(self.lengths.max()) or 1.0
        self.cur_obj = self._objective(self.lengths)
        return self.observe()

    @property
    def total_length(self) -> float:
        return float(self.lengths.sum())

    def observe(self) -> dict:
        """Build scale-free candidate move, global, and per-cluster feature tensors."""
        inst = self.inst
        m_agents = inst.num_agents
        scale = inst.scale
        lengths = self.lengths
        sizes = np.array([len(r) for r in self.routes], dtype=np.float64)
        mean_l = float(lengths.mean()) or 1.0
        mean_n = float(sizes.mean()) or 1.0
        max_l = float(lengths.max()) or 1.0
        std_l = float(lengths.std())
        jain = jain_fairness(lengths)
        bottleneck_ag = int(lengths.argmax())

        # Precompute current per-cluster centroids (updated dynamically as cities move)
        cur_centroids = np.zeros((m_agents, 2), dtype=np.float64)
        for m, r in enumerate(self.routes):
            cur_centroids[m] = inst.coords[r].mean(axis=0) if r else inst.centroids[m]

        moves: list[tuple[int, int, int]] = []
        feat_rows: list[list[float]] = []

        # Cache removal cost per shared city so each shared city is computed once
        for cid in sorted(inst.shared_cities.keys()):
            if cid in self.moved:
                continue
            from_ag = int(self.owner[cid])
            if len(self.routes[from_ag]) <= self.min_cluster_size:
                continue
            _, l_from_wo, d_rem = removal_delta(self.routes[from_ag], cid, inst.dist)
            u_map = inst.shared_memberships.get(cid, {})
            u_from = max(float(u_map.get(from_ag, 1e-6)), 1e-6)
            d_cent_from = float(np.linalg.norm(inst.coords[cid] - cur_centroids[from_ag]))
            other_from = [x for x in self.routes[from_ag] if x != cid]
            d_nn_from = float(inst.dist[cid, other_from].min()) if other_from else 0.0

            for to_ag in inst.shared_cities[cid]:
                if to_ag == from_ag:
                    continue
                _, l_to_w, d_ins = cheapest_insertion(self.routes[to_ag], cid, inst.dist)
                d_net = d_rem - d_ins  # positive => total route gets shorter!

                new_lens = lengths.copy()
                new_lens[from_ag] = l_from_wo
                new_lens[to_ag] = l_to_w
                d_makespan = float(new_lens.max()) - max_l
                d_std = float(new_lens.std()) - std_l

                u_to = float(u_map.get(to_ag, 0.0))
                d_cent_to = float(np.linalg.norm(inst.coords[cid] - cur_centroids[to_ag]))
                other_to = self.routes[to_ag]
                d_nn_to = float(inst.dist[cid, other_to].min()) if other_to else 0.0

                moves.append((cid, from_ag, to_ag))
                feat_rows.append([
                    d_rem / scale,
                    d_ins / scale,
                    d_net / scale,
                    d_net / mean_l,
                    lengths[from_ag] / mean_l,
                    lengths[to_ag] / mean_l,
                    (lengths[from_ag] - lengths[to_ag]) / mean_l,
                    sizes[from_ag] / mean_n,
                    sizes[to_ag] / mean_n,
                    (sizes[from_ag] - sizes[to_ag]) / mean_n,
                    d_makespan / mean_l,
                    d_std / mean_l,
                    1.0 if from_ag == bottleneck_ag else 0.0,
                    u_to / u_from,
                    (d_cent_from - d_cent_to) / scale,
                    (d_nn_from - d_nn_to) / scale,
                ])

        self._last_moves = moves
        p = len(moves)
        if p > 0:
            move_feats = np.asarray(feat_rows, dtype=np.float32)
            move_city = np.array([m[0] for m in moves], dtype=np.int64)
            move_from = np.array([m[1] for m in moves], dtype=np.int64)
            move_to = np.array([m[2] for m in moves], dtype=np.int64)
            best_pos_delta = float(max(move_feats[:, 2].max(), 0.0))
        else:
            move_feats = np.zeros((0, MOVE_FEATS), dtype=np.float32)
            move_city = np.zeros((0,), dtype=np.int64)
            move_from = np.zeros((0,), dtype=np.int64)
            move_to = np.zeros((0,), dtype=np.int64)
            best_pos_delta = 0.0

        n_shared = max(len(inst.shared_cities), 1)
        global_feats = np.array([
            float(lengths.sum()) / self.init_total,
            max_l / mean_l,
            std_l / mean_l,
            jain,
            len(self.moved) / n_shared,
            self.t / max(self.max_steps, 1),
            best_pos_delta,
        ], dtype=np.float32)

        # Per-cluster features (M, CLUSTER_FEATS) for Multi-View GATv2 supernodes
        shared_per_cluster = np.zeros(m_agents, dtype=np.float64)
        for cid in inst.shared_cities:
            shared_per_cluster[int(self.owner[cid])] += 1.0
        cluster_feats = np.column_stack([
            lengths / mean_l,
            sizes / mean_n,
            lengths / max_l,
            np.array([1.0 if m in self.dirty else 0.0 for m in range(m_agents)]),
            shared_per_cluster / np.maximum(sizes, 1.0),
        ]).astype(np.float32)

        return dict(
            move_feats=move_feats,
            global_feats=global_feats,
            cluster_feats=cluster_feats,
            moves=moves,
            move_city=move_city,
            move_from=move_from,
            move_to=move_to,
            owner=self.owner.copy(),
            num_moves=p,
        )

    def _finalize_dirty_clusters(self) -> float:
        """Re-route every modified cluster with the exact pluggable router; return reconciliation reward."""
        if not self.reroute_on_done or not self.dirty:
            return 0.0
        prev_obj = self.cur_obj
        for m in sorted(self.dirty):
            r, l = self.router.route(self.routes[m], self.inst.dist, self.inst.coords)
            self.routes[m] = r
            self.lengths[m] = l
        self.dirty.clear()
        self.cur_obj = self._objective(self.lengths)
        return -(self.cur_obj - prev_obj)

    def step(self, action: int) -> tuple[dict, float, bool, dict]:
        """Action 0 = STOP; action i in 1..P applies candidate move i-1."""
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        if action < 0 or action > len(self._last_moves):
            raise ValueError(f"invalid action {action} for {len(self._last_moves)} moves")

        reward = 0.0
        if action == 0:
            self.done = True
            reward += self._finalize_dirty_clusters()
            return self.observe(), float(reward), True, dict(
                total_length=self.total_length, init_total=self.init_total, moves_made=len(self.moved)
            )

        cid, from_ag, to_ag = self._last_moves[action - 1]
        prev_obj = self.cur_obj

        new_from_r, new_from_l, _ = removal_delta(self.routes[from_ag], cid, self.inst.dist)
        new_to_r, new_to_l, _ = cheapest_insertion(self.routes[to_ag], cid, self.inst.dist)
        self.routes[from_ag] = new_from_r
        self.lengths[from_ag] = new_from_l
        self.routes[to_ag] = new_to_r
        self.lengths[to_ag] = new_to_l
        self.owner[cid] = to_ag
        self.moved.add(cid)
        self.dirty.add(from_ag)
        self.dirty.add(to_ag)
        self.t += 1

        self.cur_obj = self._objective(self.lengths)
        reward += -(self.cur_obj - prev_obj)

        obs = self.observe()
        if self.t >= self.max_steps or obs["num_moves"] == 0:
            self.done = True
            reward += self._finalize_dirty_clusters()
            obs = self.observe()

        return obs, float(reward), self.done, dict(
            total_length=self.total_length, init_total=self.init_total, moves_made=len(self.moved)
        )


def greedy_reallocate(
    inst: MATSPInstance,
    router: ClusterRouter,
    mode: str = "sweep",
    max_steps: int | None = None,
    fairness_weight: float = 0.0,
    initial_routes: list[list[int]] | None = None,
    initial_lengths: np.ndarray | None = None,
) -> dict:
    """Strong greedy heuristic baseline: picks the move with largest positive net delta until none remain."""
    env = MATSPReallocEnv(
        inst, router, mode=mode, max_steps=max_steps, fairness_weight=fairness_weight
    )
    obs = env.reset(initial_routes=initial_routes, initial_lengths=initial_lengths)
    total_r = 0.0
    while not env.done:
        if obs["num_moves"] == 0:
            action = 0
        else:
            # Column 2 is delta_net / scale (positive = total tour gets shorter)
            net = obs["move_feats"][:, 2]
            best_idx = int(net.argmax())
            action = (best_idx + 1) if float(net[best_idx]) > 1e-6 else 0
        obs, r, _, _ = env.step(action)
        total_r += r
    return dict(
        init_total=env.init_total,
        final_total=env.total_length,
        ratio=env.total_length / env.init_total,
        moves_made=len(env.moved),
        total_reward=total_r,
        routes=[list(r) for r in env.routes],
    )
