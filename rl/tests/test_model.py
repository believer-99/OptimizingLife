import numpy as np
import torch

from mtp_rl.env import TSPEnv
from mtp_rl.features import build_features, cluster_scale, CAND_FEATS, GLOBAL_FEATS, CRITIC_FEATS
from mtp_rl.model import ActorCritic


def env_and_scale(n=20, k=6, b=5, seed=0):
    p = np.random.default_rng(seed).random((n, 2)) * 1000
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    env = TSPEnv(d, k=k).reset(np.arange(b))
    return env, cluster_scale(env)


def tens(*a):
    return [torch.as_tensor(x) for x in a]


def test_feature_shapes_and_finite():
    env, s = env_and_scale()
    while not env.done:
        cf, gf, vf, cand, valid = build_features(env, s)
        assert cf.shape == (5, 6, CAND_FEATS) and gf.shape == (5, GLOBAL_FEATS) and vf.shape == (5, CRITIC_FEATS)
        assert np.isfinite(cf).all() and np.isfinite(gf).all() and np.isfinite(vf).all()
        env.step(np.zeros(5, dtype=np.int64))


def test_masked_actor_never_picks_padding_and_trains():
    torch.manual_seed(0)
    env, s = env_and_scale(n=8, k=6, b=4)
    m = ActorCritic(16)
    while not env.done:
        cf, gf, vf, cand, valid = build_features(env, s)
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
