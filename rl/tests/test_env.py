from pathlib import Path

import numpy as np
import pytest

from mtp_rl.data import load_instance
from mtp_rl.env import TSPEnv

DATA = Path(__file__).resolve().parents[1] / "data"


def random_dist(n, seed=0):
    p = np.random.default_rng(seed).random((n, 2))
    return np.linalg.norm(p[:, None] - p[None], axis=-1)


def run_random(env, rng):
    total = np.zeros(env.b)
    while not env.done:
        _, valid = env.candidates()
        slot = np.array([rng.choice(np.flatnonzero(v)) for v in valid])
        r, _ = env.step(slot)
        total += r
    return total


def test_random_policy_gives_permutations_and_matching_reward():
    rng = np.random.default_rng(1)
    for n in (2, 3, 8, 40):
        env = TSPEnv(random_dist(n), k=5).reset(rng.integers(0, n, size=16))
        total = run_random(env, rng)
        for tour in env.tours:
            assert sorted(tour) == list(range(n))
        assert np.allclose(-total, env.tour_lengths())
        assert np.allclose(env.length, env.tour_lengths())


def test_candidates_are_k_nearest_unvisited():
    rng = np.random.default_rng(2)
    n, k = 30, 6
    d = random_dist(n, 3)
    env = TSPEnv(d, k=k).reset(np.array([0, 5, 9]))
    for _ in range(n - 1):
        cand, valid = env.candidates()
        for b in range(env.b):
            unv = [c for c in range(n) if not env.visited[b, c]]
            expect = sorted(unv, key=lambda c: (d[env.cur[b], c], c))[:k]
            got = list(cand[b][valid[b]])
            assert got == expect
        env.step(np.array([rng.choice(np.flatnonzero(v)) for v in valid]))


def test_invalid_action_rejected():
    env = TSPEnv(random_dist(6), k=4).reset(np.array([0]))
    for _ in range(4):
        env.step(np.array([0]))
    _, valid = env.candidates()
    assert not valid.all()  # only 1 unvisited city left -> padding slots exist
    with pytest.raises(ValueError):
        env.step(np.array([int(np.flatnonzero(~valid[0])[0])]))


def test_slot0_equals_nearest_neighbor():
    d = random_dist(25, 4)
    env = TSPEnv(d, k=4).reset()  # every city as a start
    while not env.done:
        env.step(np.zeros(env.b, dtype=np.int64))
    # independent NN
    def nn(s):
        tour, left = [s], set(range(25)) - {s}
        while left:
            c = min(left, key=lambda j: (d[tour[-1], j], j))
            tour.append(c); left.remove(c)
        return d[tour, np.roll(tour, -1)].sum()
    assert np.allclose(env.tour_lengths(), [nn(s) for s in range(25)])


@pytest.mark.skipif(not (DATA / "d657" / "run1").exists(), reason="run the Go export first")
def test_real_cluster_random_rollout():
    c = load_instance(DATA / "d657" / "run1")[0]
    rng = np.random.default_rng(0)
    env = TSPEnv(c.dist, k=10).reset(rng.integers(0, c.size, size=8))
    total = run_random(env, rng)
    assert np.allclose(-total, env.tour_lengths())
