"""MATSP multi-cluster instance loader, synthetic 10-agent FCM generator, and symmetry helpers.

Matches Go's `algorithm.ClusterFCM` (fuzzifier m=3.0) and `algorithm.CalculateSharedCities`
(80% of max membership threshold) so synthetic training instances mirror exported TSPLIB runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MATSPInstance:
    """Complete multi-agent TSP instance with FCM clusters and shared boundary cities."""

    name: str
    coords: np.ndarray                          # (N, 2) float64
    dist: np.ndarray                            # (N, N) float64 Euclidean
    num_agents: int                             # M (default 10)
    clusters: list[list[int]]                   # M lists of global city IDs
    centroids: np.ndarray                       # (M, 2) float64
    shared_cities: dict[int, list[int]]         # city_id -> eligible agent IDs
    shared_memberships: dict[int, dict[int, float]]  # city_id -> {agent_id: u}
    scale: float                                # mean global nearest-neighbor distance

    @property
    def num_cities(self) -> int:
        return int(self.coords.shape[0])


def compute_global_scale(dist: np.ndarray) -> float:
    """Mean nearest-neighbor distance across all N cities; makes features scale-free."""
    n = dist.shape[0]
    if n < 2:
        return 1.0
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    return float(d.min(axis=1).mean()) or 1.0


def calculate_shared_cities(
    mem_values: np.ndarray,
    owner: np.ndarray,
    threshold: float = 0.8,
) -> tuple[dict[int, list[int]], dict[int, dict[int, float]]]:
    """Port of Go's `CalculateSharedCities`: city i is shared by all agents k with u[k,i] >= 0.8 * max_u."""
    m, n = mem_values.shape
    shared_cities: dict[int, list[int]] = {}
    shared_memberships: dict[int, dict[int, float]] = {}
    for i in range(n):
        col = mem_values[:, i]
        order = np.argsort(-col, kind="stable")
        u_max = float(col[order[0]])
        if u_max <= 0.0:
            continue
        eligible = [int(order[0])]
        for r in range(1, m):
            ag = int(order[r])
            if float(col[ag]) >= threshold * u_max:
                eligible.append(ag)
            else:
                break
        if len(eligible) >= 2:
            cur_ag = int(owner[i])
            if cur_ag not in eligible:
                eligible.insert(0, cur_ag)
            shared_cities[i] = eligible
            shared_memberships[i] = {ag: float(col[ag]) for ag in eligible}
    return shared_cities, shared_memberships


def fcm_cluster(
    coords: np.ndarray,
    num_agents: int = 10,
    m_exp: float = 3.0,
    tol: float = 1e-5,
    max_iter: int = 120,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, list[list[int]], np.ndarray]:
    """Vectorized Fuzzy C-Means matching Go's `ClusterFCM` (fuzzifier m=3.0).

    Returns:
        (centroids (M,2), mem_values (M,N), clusters (list of M city lists), owner (N,))
    """
    rng = rng if rng is not None else np.random.default_rng()
    n = coords.shape[0]
    if n < num_agents:
        raise ValueError(f"need at least {num_agents} cities, got {n}")

    # k-means++ style centroid initialization for stable, well-spread clusters
    idx0 = int(rng.integers(0, n))
    chosen = [idx0]
    d2 = np.sum((coords - coords[idx0]) ** 2, axis=1)
    for _ in range(1, num_agents):
        total = float(d2.sum())
        if total <= 0.0:
            nxt = int(rng.integers(0, n))
        else:
            probs = d2 / total
            nxt = int(rng.choice(n, p=probs))
        chosen.append(nxt)
        d2 = np.minimum(d2, np.sum((coords - coords[nxt]) ** 2, axis=1))
    centroids = coords[chosen].astype(np.float64).copy()

    power = 2.0 / (m_exp - 1.0)
    mem = np.full((num_agents, n), 1.0 / num_agents, dtype=np.float64)

    for _ in range(max_iter):
        # dists: (M, N)
        dists = np.linalg.norm(centroids[:, None, :] - coords[None, :, :], axis=-1)
        zero_mask = dists < 1e-12
        safe_d = np.where(zero_mask, 1.0, dists)
        inv = safe_d ** (-power)
        new_mem = inv / np.maximum(inv.sum(axis=0, keepdims=True), 1e-15)
        # Exact zero-distance points get membership 1 on matching centroid(s)
        has_zero = zero_mask.any(axis=0)
        if has_zero.any():
            zm = zero_mask[:, has_zero].astype(np.float64)
            new_mem[:, has_zero] = zm / zm.sum(axis=0, keepdims=True)

        um = new_mem ** m_exp
        denom = np.maximum(um.sum(axis=1, keepdims=True), 1e-15)
        new_centroids = (um @ coords) / denom
        shift = float(np.linalg.norm(new_centroids - centroids, axis=-1).max())
        centroids, mem = new_centroids, new_mem
        if shift < tol:
            break

    # Hard assignment by nearest centroid (matches Go's ClusterCitiesByCentroid)
    dists = np.linalg.norm(centroids[:, None, :] - coords[None, :, :], axis=-1)
    owner = np.argmin(dists, axis=0).astype(np.int64)
    clusters: list[list[int]] = [[] for _ in range(num_agents)]
    for i, ag in enumerate(owner):
        clusters[int(ag)].append(i)
    return centroids, mem, clusters, owner


VALID_LAYOUTS = ("mixed", "clustered", "uniform", "gaussian", "grid", "anisotropic", "legacy")


def sample_layout_coords(
    rng: np.random.Generator,
    n: int,
    num_agents: int = 10,
    layout: str = "mixed",
) -> np.ndarray:
    """Sample 2D city coordinates from uniform, multi-scale Gaussian, grid-block, or anisotropic layouts.

    Layouts:
      - 'mixed': 15% uniform, 35% multi-scale Gaussian clusters, 25% perturbed grid blocks, 25% anisotropic bands
      - 'clustered': non-uniform only (40% Gaussian, 30% grid blocks, 30% anisotropic bands)
      - 'uniform' | 'gaussian' | 'grid' | 'anisotropic': single family
      - 'legacy': original 50% uniform + 50% isotropic Gaussian (sigma=75)
    """
    if layout not in VALID_LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; expected one of {VALID_LAYOUTS}")

    if layout == "legacy":
        if rng.random() < 0.5:
            return np.ascontiguousarray(rng.random((n, 2)) * 1000.0, dtype=np.float64)
        blobs = int(rng.integers(max(4, num_agents // 2), num_agents + 6))
        centers = rng.random((blobs, 2)) * 1000.0
        pts = centers[rng.integers(0, blobs, n)] + rng.normal(0.0, 75.0, (n, 2))
        return np.ascontiguousarray(pts, dtype=np.float64)

    kind = layout
    if layout == "mixed":
        kind = str(rng.choice(["uniform", "gaussian", "grid", "anisotropic"], p=[0.15, 0.35, 0.25, 0.25]))
    elif layout == "clustered":
        kind = str(rng.choice(["gaussian", "grid", "anisotropic"], p=[0.40, 0.30, 0.30]))

    if kind == "uniform":
        pts = rng.random((n, 2)) * 1000.0
    elif kind == "gaussian":
        blobs = int(rng.integers(max(4, num_agents // 2), num_agents + 7))
        centers = rng.random((blobs, 2)) * 1000.0
        weights = rng.dirichlet(np.full(blobs, 1.5))
        sigmas = rng.uniform(20.0, 95.0, size=blobs)
        assign = rng.choice(blobs, size=n, p=weights)
        pts = centers[assign] + rng.normal(0.0, 1.0, (n, 2)) * sigmas[assign, None]
    elif kind == "grid":
        n_blocks = int(rng.integers(2, 6))
        weights = rng.dirichlet(np.full(n_blocks, 2.0))
        counts = np.maximum(rng.multinomial(n, weights), 0)
        blocks = []
        for cnt in counts:
            if cnt <= 0:
                continue
            cols = max(1, int(round(np.sqrt(cnt * rng.uniform(0.5, 2.0)))))
            rows = max(1, int(np.ceil(cnt / cols)))
            w = float(rng.uniform(140.0, 420.0))
            h = float(rng.uniform(140.0, 420.0))
            x0 = float(rng.uniform(0.0, 1000.0 - w))
            y0 = float(rng.uniform(0.0, 1000.0 - h))
            xs = np.linspace(x0, x0 + w, cols)
            ys = np.linspace(y0, y0 + h, rows)
            gx, gy = np.meshgrid(xs, ys)
            grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
            sel = rng.choice(grid_pts.shape[0], size=cnt, replace=(cnt > grid_pts.shape[0]))
            step = max(w / max(cols, 1), h / max(rows, 1))
            jitter = rng.normal(0.0, 0.12 * step, (cnt, 2))
            blocks.append(grid_pts[sel] + jitter)
        pts = np.vstack(blocks)
    else:  # anisotropic corridors / elongated clusters
        blobs = int(rng.integers(max(4, num_agents // 2), num_agents + 4))
        centers = rng.random((blobs, 2)) * 1000.0
        weights = rng.dirichlet(np.full(blobs, 1.5))
        assign = rng.choice(blobs, size=n, p=weights)
        angles = rng.uniform(0.0, np.pi, size=blobs)
        major = rng.uniform(60.0, 170.0, size=blobs)
        minor = major / rng.uniform(4.0, 10.0, size=blobs)
        local = rng.normal(0.0, 1.0, (n, 2))
        lx = local[:, 0] * major[assign]
        ly = local[:, 1] * minor[assign]
        ca, sa = np.cos(angles[assign]), np.sin(angles[assign])
        pts = centers[assign] + np.column_stack([lx * ca - ly * sa, lx * sa + ly * ca])

    return np.ascontiguousarray(pts, dtype=np.float64)


def random_matsp_instance(
    rng: np.random.Generator,
    num_agents: int = 10,
    n_lo: int = 120,
    n_hi: int = 360,
    threshold: float = 0.8,
    layout: str = "mixed",
) -> MATSPInstance:
    """Generate a synthetic 10-agent MATSP instance with FCM clusters and shared boundary cities."""
    for _ in range(16):
        n = int(rng.integers(n_lo, n_hi + 1))
        pts = sample_layout_coords(rng, n, num_agents=num_agents, layout=layout)
        centroids, mem, clusters, owner = fcm_cluster(pts, num_agents=num_agents, rng=rng)
        if any(len(c) < 2 for c in clusters):
            continue
        shared, shared_mems = calculate_shared_cities(mem, owner, threshold=threshold)
        if not shared:
            continue
        dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        scale = compute_global_scale(dist)
        return MATSPInstance(
            name=f"synthetic:{layout}",
            coords=pts,
            dist=dist,
            num_agents=num_agents,
            clusters=clusters,
            centroids=centroids,
            shared_cities=shared,
            shared_memberships=shared_mems,
            scale=scale,
        )
    raise RuntimeError("failed to sample a valid synthetic MATSP instance with shared cities")


def load_matsp_instance(run_dir: str | Path) -> MATSPInstance:
    """Load an exported MATSP run (meta.json produced by extended `cmd/export`)."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    if "coords" not in meta or "shared_cities" not in meta:
        raise ValueError(
            f"{run_dir / 'meta.json'} is missing global coords/shared_cities; "
            "re-export with `go run ./cmd/export -out rl/data_matsp -runs 10`"
        )
    coords = np.asarray(meta["coords"], dtype=np.float64)
    centroids = np.asarray(meta["centroids"], dtype=np.float64)
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    num_agents = int(meta["num_agents"])
    clusters: list[list[int]] = [[] for _ in range(num_agents)]
    for c in meta["clusters"]:
        clusters[int(c["id"])] = [int(x) for x in c["cities"]]

    shared_cities: dict[int, list[int]] = {}
    shared_mems: dict[int, dict[int, float]] = {}
    raw_mems = meta.get("shared_memberships", {})
    for k_str, ag_list in meta["shared_cities"].items():
        cid = int(k_str)
        ags = [int(a) for a in ag_list]
        shared_cities[cid] = ags
        ms = raw_mems.get(k_str, [1.0 / len(ags)] * len(ags))
        shared_mems[cid] = {a: float(v) for a, v in zip(ags, ms)}

    return MATSPInstance(
        name=f"{meta['instance']}/run{meta['run']}",
        coords=coords,
        dist=dist,
        num_agents=num_agents,
        clusters=clusters,
        centroids=centroids,
        shared_cities=shared_cities,
        shared_memberships=shared_mems,
        scale=compute_global_scale(dist),
    )


def dihedral_transform(coords: np.ndarray, sym_idx: int) -> np.ndarray:
    """Apply one of the 8 dihedral coordinate symmetries (Park et al. 2026 Table I) around centroid."""
    c = coords - coords.mean(axis=0, keepdims=True)
    x, y = c[:, 0], c[:, 1]
    idx = sym_idx % 8
    if idx == 0:
        out = np.column_stack([x, y])
    elif idx == 1:
        out = np.column_stack([x, -y])
    elif idx == 2:
        out = np.column_stack([-x, y])
    elif idx == 3:
        out = np.column_stack([-x, -y])
    elif idx == 4:
        out = np.column_stack([y, x])
    elif idx == 5:
        out = np.column_stack([y, -x])
    elif idx == 6:
        out = np.column_stack([-y, x])
    else:
        out = np.column_stack([-y, -x])
    return out
