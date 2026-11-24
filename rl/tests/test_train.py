import numpy as np
import torch

from mtp_rl.train import Config, returns_from_rewards, random_cluster, train, evaluate
from mtp_rl.model import ActorCritic


def test_returns_reward_to_go():
    rew = torch.tensor([[-1.0], [-2.0], [-3.0]])
    assert returns_from_rewards(rew, 1.0).flatten().tolist() == [-6.0, -5.0, -3.0]
    assert torch.allclose(returns_from_rewards(rew, 0.5).flatten(), torch.tensor([-2.75, -3.5, -3.0]))


def test_random_cluster_shapes():
    c = random_cluster(np.random.default_rng(0), 20, 30)
    assert 20 <= c.size <= 30 and c.dist.shape == (c.size, c.size)
    assert np.allclose(c.dist, c.dist.T)


def test_a2c_learns_on_small_cluster():
    rng = np.random.default_rng(0)
    c = random_cluster(rng, 25, 25)
    cfg = Config(hidden=32, batch=32, lr=2e-3, iters=250, eval_every=250, k=8, version=2)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    before = evaluate(ActorCritic(32, cfg.version), c, cfg, dev)
    model = train(cfg, lambda r: c, [c], log=lambda *_: None)
    after = evaluate(model, c, cfg, dev)
    assert after["greedy_mean"] < before["greedy_mean"]
    assert after["greedy_mean"] <= 1.02 * after["nn_mean"]
