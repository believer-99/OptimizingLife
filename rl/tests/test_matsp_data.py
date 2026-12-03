import json
from pathlib import Path

import numpy as np
import torch

from mtp_rl.matsp_data import (
    VALID_LAYOUTS,
    dihedral_transform,
    load_matsp_instance,
    random_matsp_instance,
)
from mtp_rl.model import ActorCritic
from mtp_rl.routers import NNRouter, TwoOptRouter, closed_tour_length, make_router


def test_random_matsp_instance_all_layouts():
    rng = np.random.default_rng(7)
    for layout in VALID_LAYOUTS:
        inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=150, layout=layout)
        assert inst.num_agents == 10
        assert 120 <= inst.num_cities <= 150
        assert np.all(np.isfinite(inst.coords))
        assert len(inst.shared_cities) > 0
        assert all(len(c) >= 2 for c in inst.clusters)


def test_random_matsp_instance_10_agents_and_shared_cities():
    rng = np.random.default_rng(0)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=160)
    assert inst.num_agents == 10
    assert 120 <= inst.num_cities <= 160
    assert inst.dist.shape == (inst.num_cities, inst.num_cities)
    assert inst.centroids.shape == (10, 2)
    assert sum(len(c) for c in inst.clusters) == inst.num_cities
    assert len(inst.shared_cities) > 0
    for cid, ags in inst.shared_cities.items():
        assert len(ags) >= 2
        assert cid in inst.shared_memberships
        assert set(ags) == set(inst.shared_memberships[cid].keys())


def test_dihedral_transform_preserves_distances():
    pts = np.random.default_rng(1).random((25, 2)) * 500.0
    d0 = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    for s in range(8):
        t = dihedral_transform(pts, s)
        ds = np.linalg.norm(t[:, None] - t[None], axis=-1)
        assert np.allclose(d0, ds, atol=1e-9)


def test_load_matsp_instance_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    inst = random_matsp_instance(rng, num_agents=4, n_lo=40, n_hi=40)
    run_dir = tmp_path / "fake" / "run1"
    run_dir.mkdir(parents=True)
    meta = dict(
        instance="fake",
        edge_weight_type="EUC_2D",
        num_cities=inst.num_cities,
        num_agents=4,
        run=1,
        coords=inst.coords.tolist(),
        centroids=inst.centroids.tolist(),
        shared_cities={str(k): v for k, v in inst.shared_cities.items()},
        shared_memberships={
            str(k): [inst.shared_memberships[k][a] for a in v]
            for k, v in inst.shared_cities.items()
        },
        clusters=[
            dict(id=m, size=len(c), file=f"cluster_{m}.bin", cities=c, coords=inst.coords[c].tolist())
            for m, c in enumerate(inst.clusters)
        ],
    )
    (run_dir / "meta.json").write_text(json.dumps(meta))
    loaded = load_matsp_instance(run_dir)
    assert loaded.num_cities == inst.num_cities and loaded.num_agents == 4
    assert loaded.shared_cities == inst.shared_cities
    assert np.allclose(loaded.dist, inst.dist)


def test_pluggable_routers_nn_two_opt_and_neural(tmp_path):
    rng = np.random.default_rng(3)
    inst = random_matsp_instance(rng, num_agents=4, n_lo=40, n_hi=40)
    c0 = inst.clusters[0]

    r_nn = NNRouter()
    t_nn, l_nn = r_nn.route(c0, inst.dist, inst.coords)
    assert sorted(t_nn) == sorted(c0)
    assert np.isclose(l_nn, closed_tour_length(t_nn, inst.dist))

    r_2o = TwoOptRouter()
    t_2o, l_2o = r_2o.route(c0, inst.dist, inst.coords)
    assert sorted(t_2o) == sorted(c0)
    assert l_2o <= l_nn + 1e-6

    # Neural MLP checkpoint router
    m = ActorCritic(hidden=16, version=2)
    ckpt = tmp_path / "mlp.pt"
    torch.save(m.state_dict(), ckpt)
    r_mlp = make_router(str(ckpt), device="cpu", hidden=16, version=2, k=6)
    t_mlp, l_mlp = r_mlp.route(c0, inst.dist, inst.coords)
    assert sorted(t_mlp) == sorted(c0)
    assert np.isclose(l_mlp, closed_tour_length(t_mlp, inst.dist))
