import numpy as np
import torch

from mtp_rl.train import (
    Config,
    compute_gae,
    evaluate,
    load_checkpoint,
    ppo_update,
    random_cluster,
    resolve_device,
    returns_from_rewards,
    rollout,
    save_checkpoint,
    scheduled_entropy_coef,
    train,
)
from mtp_rl.env import TSPEnv
from mtp_rl.features import cluster_scale
from mtp_rl.gat import GATActorCritic
from mtp_rl.graph import build_cluster_graph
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


def test_resolve_device_fallback():
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in ("cuda", "cpu")


def test_gat_ppo_update_and_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    c = random_cluster(rng, 16, 16)
    cfg = Config(
        arch="gat", algo="ppo", hidden=32, gat_layers=2, gat_heads=4,
        k_graph=8, batch=8, lr=1e-3, k=6, version=2, ppo_epochs=2, num_minibatches=2,
    )
    dev = torch.device("cpu")
    torch.manual_seed(0)
    model = GATActorCritic(
        hidden=cfg.hidden, version=cfg.version,
        gat_layers=cfg.gat_layers, gat_heads=cfg.gat_heads, k_graph=cfg.k_graph,
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    env = TSPEnv(c.dist, k=cfg.k)
    scale = cluster_scale(env)
    graph = build_cluster_graph(c, scale=scale, k_graph=cfg.k_graph, neigh=env.neigh).to(dev)

    batch, _ = rollout(env, scale, model, rng.integers(0, c.size, size=cfg.batch), dev, graph=graph)
    stats = ppo_update(model, opt, batch, scale, c.size, cfg)
    assert all(np.isfinite(v) for v in stats.values())
    assert 0.0 <= stats["clip_frac"] <= 1.0

    ckpt = tmp_path / "gat.pt"
    save_checkpoint(ckpt, model)
    loaded = load_checkpoint(ckpt, dev)
    assert isinstance(loaded, GATActorCritic)
    assert loaded.config_dict() == model.config_dict()
    ev_orig = evaluate(model, c, cfg, dev)
    ev_load = evaluate(loaded, c, cfg, dev)
    assert np.isclose(ev_orig["greedy_mean"], ev_load["greedy_mean"])


def test_gat_ppo_learns_on_small_cluster():
    rng = np.random.default_rng(0)
    c = random_cluster(rng, 20, 20)
    cfg = Config(
        arch="gat", algo="ppo", hidden=32, gat_layers=2, gat_heads=4, k_graph=8,
        batch=16, lr=1e-3, lr_decay=True, gae_lambda=1.0,
        entropy_coef=0.005, entropy_coef_end=0.0005,
        iters=50, eval_every=50, k=8, version=2, device="cpu",
    )
    dev = torch.device("cpu")
    torch.manual_seed(0)
    init_model = GATActorCritic(hidden=32, version=2, gat_layers=2, gat_heads=4, k_graph=8).to(dev)
    before = evaluate(init_model, c, cfg, dev)
    model = train(cfg, lambda r: c, [c], log=lambda *_: None)
    after = evaluate(model, c, cfg, dev)
    assert after["greedy_mean"] < before["greedy_mean"]


def test_scheduled_entropy_coef_and_legacy_gat_checkpoint(tmp_path):
    cfg = Config(entropy_coef=0.005, entropy_coef_end=0.0005, iters=11)
    assert np.isclose(scheduled_entropy_coef(cfg, 1), 0.005)
    assert np.isclose(scheduled_entropy_coef(cfg, 6), 0.00275)
    assert np.isclose(scheduled_entropy_coef(cfg, 11), 0.0005)

    # Simulate an older GAT checkpoint saved before use_skip/detach_critic/qk_norm existed
    dev = torch.device("cpu")
    old_m = GATActorCritic(
        hidden=16, version=2, gat_layers=2, gat_heads=4, k_graph=6,
        logit_clip=10.0, use_skip=False, detach_critic=False, qk_norm=False,
    ).to(dev)
    ckpt = tmp_path / "old_gat.pt"
    old_cfg = {
        k: v for k, v in old_m.config_dict().items()
        if k not in ("use_skip", "detach_critic", "qk_norm", "gat_scale")
    }
    torch.save({"config": old_cfg, "state_dict": old_m.state_dict()}, ckpt)
    loaded = load_checkpoint(ckpt, dev)
    assert isinstance(loaded, GATActorCritic)
    assert loaded.use_skip is False and loaded.detach_critic is False and loaded.qk_norm is False


def test_gat_multi_cluster_accumulation():
    rng = np.random.default_rng(1)
    clusters = [random_cluster(rng, 14, 18) for _ in range(3)]
    cfg = Config(
        arch="gat", algo="ppo", hidden=16, gat_layers=2, gat_heads=4, k_graph=6,
        batch=6, clusters_per_iter=2, lr=1e-3, gae_lambda=1.0,
        iters=3, eval_every=3, k=6, version=2, device="cpu",
    )
    model = train(cfg, lambda r: clusters[int(r.integers(0, len(clusters)))], [clusters[0]], log=lambda *_: None)
    ev = evaluate(model, clusters[0], cfg, torch.device("cpu"))
    assert np.isfinite(ev["greedy_mean"]) and ev["greedy_mean"] > 0


def test_gat_reinforce_learns_on_small_cluster():
    rng = np.random.default_rng(2)
    c = random_cluster(rng, 20, 20)
    cfg = Config(
        arch="gat", algo="reinforce", hidden=32, gat_layers=2, gat_heads=4, k_graph=8,
        batch=16, lr=1e-3, entropy_coef=0.002, entropy_coef_end=0.0002,
        iters=40, eval_every=40, k=8, version=2, device="cpu",
    )
    dev = torch.device("cpu")
    torch.manual_seed(0)
    init_model = GATActorCritic(hidden=32, version=2, gat_layers=2, gat_heads=4, k_graph=8).to(dev)
    before = evaluate(init_model, c, cfg, dev)
    model = train(cfg, lambda r: c, [c], log=lambda *_: None)
    after = evaluate(model, c, cfg, dev)
    assert after["greedy_mean"] < before["greedy_mean"]


def test_best_checkpoint_and_target_kl_early_stop(tmp_path):
    rng = np.random.default_rng(3)
    c = random_cluster(rng, 16, 16)
    cfg = Config(
        arch="gat", algo="ppo", hidden=16, gat_layers=2, gat_heads=4, k_graph=6,
        batch=8, lr=5e-4, gae_lambda=1.0, target_kl=0.005,
        iters=4, eval_every=2, k=6, version=2, device="cpu",
    )
    out = tmp_path / "run"
    train(cfg, lambda r: c, [c], out_dir=out, log=lambda *_: None)
    assert (out / "model.pt").exists()
    assert (out / "best_model.pt").exists()
    best_m = load_checkpoint(out / "best_model.pt", torch.device("cpu"))
    assert isinstance(best_m, GATActorCritic) and best_m.qk_norm is True
