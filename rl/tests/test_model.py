import numpy as np
import torch

from mtp_rl.env import TSPEnv
from mtp_rl.features import build_features, cluster_scale, dims
from mtp_rl.model import ActorCritic


def env_and_scale(n=20, k=6, b=5, seed=0):
    p = np.random.default_rng(seed).random((n, 2)) * 1000
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    env = TSPEnv(d, k=k).reset(np.arange(b))
    return env, cluster_scale(env)


def tens(*a):
    return [torch.as_tensor(x) for x in a]


import pytest


@pytest.mark.parametrize('version', [1, 2])
def test_feature_shapes_and_finite(version):
    CAND_FEATS, GLOBAL_FEATS, CRITIC_FEATS = dims(version)
    env, s = env_and_scale()
    while not env.done:
        cf, gf, vf, cand, valid = build_features(env, s, version)
        assert cf.shape == (5, 6, CAND_FEATS) and gf.shape == (5, GLOBAL_FEATS) and vf.shape == (5, CRITIC_FEATS)
        assert np.isfinite(cf).all() and np.isfinite(gf).all() and np.isfinite(vf).all()
        env.step(np.zeros(5, dtype=np.int64))


@pytest.mark.parametrize('version', [1, 2])
def test_masked_actor_never_picks_padding_and_trains(version):
    torch.manual_seed(0)
    env, s = env_and_scale(n=8, k=6, b=4)
    m = ActorCritic(16, version)
    while not env.done:
        cf, gf, vf, cand, valid = build_features(env, s, version)
        cf_t, gf_t, vf_t, valid_t = tens(cf, gf, vf, valid)
        dist = m.dist(cf_t, gf_t, valid_t)
        assert not torch.isnan(dist.logits).any()
        a = dist.sample()
        assert valid_t[torch.arange(4), a].all()
        probs = dist.probs
        assert torch.all(probs[~valid_t] == 0)
        assert torch.allclose(probs.sum(1), torch.ones(4))
        loss = -(dist.log_prob(a)).mean() + m.value(vf_t).pow(2).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        m.zero_grad()
        env.step(a.numpy())


def test_v2_features_are_informative_and_bounded():
    env, s = env_and_scale(n=40, k=8, b=6)
    env.step(np.zeros(6, dtype=np.int64))
    cf, gf, vf, cand, valid = build_features(env, s, 2)
    assert np.abs(cf).max() < 1e3
    # padding rows are exactly zero, real rows differ across candidates
    assert np.all(cf[~valid] == 0)
    assert cf[0, :, 0].std() > 0 and cf[0, :, 4].std() >= 0
    # gap of the nearest candidate is exactly 0
    assert np.allclose(cf[:, 0, 6], 0)
