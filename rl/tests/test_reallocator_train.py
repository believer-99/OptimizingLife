import json

import numpy as np
import pytest
import torch

from mtp_rl.eval_reallocator import evaluate_matsp_run
from mtp_rl.matsp_data import random_matsp_instance
from mtp_rl.reallocator_gat import load_reallocator
from mtp_rl.routers import NNRouter
from mtp_rl.train_reallocator import GATReallocConfig, train_gat_reallocator


@pytest.mark.parametrize("algo", ["reinforce", "ppo"])
def test_multiview_gat_reallocator_train_and_eval_smoke(algo, tmp_path):
    rng = np.random.default_rng(0)
    eval_inst = random_matsp_instance(rng, num_agents=10, n_lo=110, n_hi=125)
    out = tmp_path / f"gat_run_{algo}"
    cfg = GATReallocConfig(
        algo=algo, mode="sweep", max_steps=5, num_agents=10,
        n_lo=110, n_hi=125, hidden=32, gat_layers=2, gat_heads=4,
        k_local=8, k_global=10, rollouts_per_inst=2, insts_per_iter=1,
        lr=3e-4, iters=3, eval_every=3, device="cpu", seed=0,
    )
    train_gat_reallocator(cfg, NNRouter(), [eval_inst], out_dir=out, log=lambda *_: None)
    assert (out / "model.pt").exists()
    assert (out / "best_model.pt").exists()
    assert (out / "log.csv").exists()

    run_dir = tmp_path / "inst" / "run1"
    run_dir.mkdir(parents=True)
    meta = dict(
        instance="fake", edge_weight_type="EUC_2D",
        num_cities=eval_inst.num_cities, num_agents=10, run=1,
        coords=eval_inst.coords.tolist(), centroids=eval_inst.centroids.tolist(),
        shared_cities={str(k): v for k, v in eval_inst.shared_cities.items()},
        shared_memberships={
            str(k): [eval_inst.shared_memberships[k][a] for a in v]
            for k, v in eval_inst.shared_cities.items()
        },
        clusters=[
            dict(id=m, size=len(c), file=f"cluster_{m}.bin", cities=c, coords=eval_inst.coords[c].tolist())
            for m, c in enumerate(eval_inst.clusters)
        ],
    )
    (run_dir / "meta.json").write_text(json.dumps(meta))
    loaded = load_reallocator(out / "best_model.pt", torch.device("cpu"))
    res = evaluate_matsp_run(
        loaded, run_dir, NNRouter(), torch.device("cpu"), max_steps=5, samples=2, save="routes_gat_test.json"
    )
    assert res["rl_best"] <= res["rl_greedy"] + 1e-6
    assert (run_dir / "routes_gat_test.json").exists()
