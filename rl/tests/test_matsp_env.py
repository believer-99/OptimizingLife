import numpy as np

from mtp_rl.matsp_data import random_matsp_instance
from mtp_rl.matsp_env import (
    CLUSTER_FEATS,
    GLOBAL_FEATS,
    MOVE_FEATS,
    MATSPReallocEnv,
    cheapest_insertion,
    greedy_reallocate,
    precompute_initial_routes,
    removal_delta,
)
from mtp_rl.routers import NNRouter, closed_tour_length


def test_removal_and_cheapest_insertion_exact():
    rng = np.random.default_rng(0)
    pts = rng.random((12, 2)) * 100.0
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    route = list(range(10))

    r_wo, l_wo, saving = removal_delta(route, 4, dist)
    assert 4 not in r_wo and len(r_wo) == 9
    assert np.isclose(l_wo, closed_tour_length(r_wo, dist))
    assert np.isclose(saving, closed_tour_length(route, dist) - l_wo)

    r_w, l_w, ins_cost = cheapest_insertion(r_wo, 11, dist)
    assert len(r_w) == 10 and 11 in r_w
    assert np.isclose(l_w, closed_tour_length(r_w, dist))
    assert np.isclose(ins_cost, l_w - l_wo)


def test_env_sweep_telescoping_rewards_and_valid_partition():
    rng = np.random.default_rng(1)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=150)
    router = NNRouter()
    init_r, init_l = precompute_initial_routes(inst, router)

    env = MATSPReallocEnv(inst, router, mode="sweep", max_steps=10)
    obs = env.reset(initial_routes=init_r, initial_lengths=init_l)
    assert obs["global_feats"].shape == (GLOBAL_FEATS,)
    assert obs["cluster_feats"].shape == (10, CLUSTER_FEATS)
    assert obs["move_feats"].shape == (obs["num_moves"], MOVE_FEATS)
    assert np.isfinite(obs["move_feats"]).all() and np.isfinite(obs["global_feats"]).all()

    total_r = 0.0
    while not env.done:
        a = 1 if obs["num_moves"] > 0 else 0
        obs, r, _, _ = env.step(a)
        total_r += r

    # Every city must appear in exactly one agent's route
    all_cities = [c for route in env.routes for c in route]
    assert sorted(all_cities) == list(range(inst.num_cities))
    # Telescoping reward check: sum(rewards) == -(final_total/init_total - 1.0)
    expected_return = -(env.total_length / env.init_total - 1.0)
    assert np.isclose(total_r, expected_return, atol=1e-6)


def test_env_single_step_mode_stops_after_one_move():
    rng = np.random.default_rng(2)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=140)
    router = NNRouter()
    env = MATSPReallocEnv(inst, router, mode="single_step")
    obs = env.reset()
    assert obs["num_moves"] > 0
    _, _, done, info = env.step(1)
    assert done is True
    assert info["moves_made"] == 1


def test_greedy_reallocate_runs_and_preserves_all_cities():
    rng = np.random.default_rng(3)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=130, n_hi=160)
    router = NNRouter()
    res = greedy_reallocate(inst, router, mode="sweep", max_steps=15)
    assert res["final_total"] > 0 and np.isfinite(res["ratio"])
    all_cities = [c for r in res["routes"] for c in r]
    assert sorted(all_cities) == list(range(inst.num_cities))
