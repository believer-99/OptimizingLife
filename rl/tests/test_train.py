import numpy as np
import torch

from mtp_rl.train import (
    Config,
    compute_gae,
    evaluate,
    ppo_update,
    random_cluster,
    returns_from_rewards,
    rollout,
    train,
)
from mtp_rl.env import TSPEnv
from mtp_rl.features import cluster_scale
from mtp_rl.model import ActorCritic


def test_returns_reward_to_go():
    rew = torch.tensor([[-1.0], [-2.0], [-3.0]])
    assert returns_from_rewards(rew, 1.0).flatten().tolist() == [-6.0, -5.0, -3.0]
    assert torch.allclose(returns_from_rewards(rew, 0.5).flatten(), torch.tensor([-2.75, -3.5, -3.0]))


def test_compute_gae_extremes():
    rew = torch.tensor([[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]])
    val = torch.tensor([[-8.0, -10.0], [-7.0, -9.0], [-4.0, -5.0]])
    # lam=1.0 -> exact Monte Carlo returns
    adv1, ret1 = compute_gae(rew, val, gamma=1.0, lam=1.0)
    mc = returns_from_rewards(rew, 1.0)
    assert torch.allclose(ret1, mc)
    assert torch.allclose(adv1, mc - val)
    # lam=0.0 -> 1-step TD error
    adv0, ret0 = compute_gae(rew, val, gamma=0.9, lam=0.0)
    next_v = torch.cat([val[1:], torch.zeros_like(val[:1])], dim=0)
    td = rew + 0.9 * next_v - val
    assert torch.allclose(adv0, td)
    assert torch.allclose(ret0, td + val)


def test_random_cluster_shapes():
    c = random_cluster(np.random.default_rng(0), 20, 30)
    assert 20 <= c.size <= 30 and c.dist.shape == (c.size, c.size)
    assert np.allclose(c.dist, c.dist.T)


def test_ppo_update_runs_and_reports_metrics():
    rng = np.random.default_rng(0)
    c = random_cluster(rng, 15, 15)
    cfg = Config(algo="ppo", hidden=16, batch=8, lr=1e-3, k=6, version=2, ppo_epochs=3, num_minibatches=2)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    model = ActorCritic(cfg.hidden, cfg.version).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    env = TSPEnv(c.dist, k=cfg.k)
    scale = cluster_scale(env)
    batch, _ = rollout(env, scale, model, rng.integers(0, c.size, size=cfg.batch), dev)
    stats = ppo_update(model, opt, batch, scale, c.size, cfg)
    assert all(np.isfinite(v) for v in stats.values())
    assert 0.0 <= stats["clip_frac"] <= 1.0
    assert stats["entropy"] >= 0.0


def test_a2c_learns_on_small_cluster():
    rng = np.random.default_rng(0)
    c = random_cluster(rng, 25, 25)
    cfg = Config(algo="a2c", hidden=32, batch=32, lr=2e-3, iters=250, eval_every=250, k=8, version=2)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    before = evaluate(ActorCritic(32, cfg.version), c, cfg, dev)
    model = train(cfg, lambda r: c, [c], log=lambda *_: None)
    after = evaluate(model, c, cfg, dev)
    assert after["greedy_mean"] < before["greedy_mean"]
    assert after["greedy_mean"] <= 1.02 * after["nn_mean"]


def test_ppo_learns_on_small_cluster():
    rng = np.random.default_rng(0)
    c = random_cluster(rng, 25, 25)
    cfg = Config(algo="ppo", hidden=32, batch=32, lr=1e-3, iters=120, eval_every=120, k=8, version=2)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    before = evaluate(ActorCritic(32, cfg.version), c, cfg, dev)
    model = train(cfg, lambda r: c, [c], log=lambda *_: None)
    after = evaluate(model, c, cfg, dev)
    assert after["greedy_mean"] < before["greedy_mean"]
    assert after["greedy_mean"] <= 1.02 * after["nn_mean"]
