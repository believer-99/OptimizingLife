"""A2C / PPO trainer (MLP actor-critic) for intra-cluster routing."""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import nn_lengths
from .data import Cluster, load_instance
from .env import TSPEnv
from .features import build_features, cluster_scale
from .model import ActorCritic


@dataclass
class Config:
    algo: str = "a2c"        # "a2c" or "ppo"
    hidden: int = 64
    k: int = 10
    batch: int = 64          # start cities per rollout
    lr: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    num_minibatches: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    iters: int = 2000
    eval_every: int = 100
    seed: int = 0
    version: int = 1         # feature set


def to_t(x, device):
    return torch.as_tensor(x).to(device)


def rollout(env: TSPEnv, scale: float, model: ActorCritic, starts, device, greedy=False, grad=False):
    """Run one batch of episodes. Returns tensors for the update and the tour lengths."""
    env.reset(starts)
    cfs, gfs, vfs, valids, acts, rews, logps, vals = [], [], [], [], [], [], [], []
    with torch.no_grad():
        while not env.done:
            cf, gf, vf, cand, valid = build_features(env, scale, model.version)
            cf_t, gf_t, valid_t = to_t(cf, device), to_t(gf, device), to_t(valid, device)
            logits = model.logits(cf_t, gf_t, valid_t)
            if greedy:
                a = logits.argmax(1)
            else:
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                vf_t = to_t(vf, device)
                cfs.append(cf_t); gfs.append(gf_t); vfs.append(vf_t)
                valids.append(valid_t); acts.append(a)
                logps.append(dist.log_prob(a)); vals.append(model.value(vf_t))
            r, _ = env.step(a.cpu().numpy())
            if not greedy:
                rews.append(r)
    lengths = env.tour_lengths()
    if greedy:
        return None, lengths
    return dict(cf=torch.stack(cfs), gf=torch.stack(gfs), vf=torch.stack(vfs),
                valid=torch.stack(valids), act=torch.stack(acts),
                logp=torch.stack(logps), val=torch.stack(vals),
                rew=torch.as_tensor(np.stack(rews), dtype=torch.float32, device=device)), lengths


def returns_from_rewards(rew: torch.Tensor, gamma: float) -> torch.Tensor:
    """rew (T,B) -> discounted reward-to-go (T,B)."""
    out = torch.zeros_like(rew)
    run = torch.zeros_like(rew[0])
    for t in range(rew.shape[0] - 1, -1, -1):
        run = rew[t] + gamma * run
        out[t] = run
    return out


def compute_gae(rew: torch.Tensor, val: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """rew (T,B), val (T,B) -> (advantages (T,B), value targets (T,B)). Terminal V(s_T) = 0."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    gae = torch.zeros_like(rew[0])
    for t in range(T - 1, -1, -1):
        next_v = val[t + 1] if t + 1 < T else torch.zeros_like(val[0])
        delta = rew[t] + gamma * next_v - val[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    return adv, adv + val


def a2c_update(model, opt, batch, scale, n, cfg: Config):
    T, B, K, C = batch["cf"].shape
    ret = returns_from_rewards(batch["rew"], cfg.gamma) / (scale * n)   # ~1 for a whole tour
    cf = batch["cf"].reshape(T * B, K, C)
    gf = batch["gf"].reshape(T * B, -1)
    vf = batch["vf"].reshape(T * B, -1)
    valid = batch["valid"].reshape(T * B, K)
    act = batch["act"].reshape(T * B)
    ret = ret.reshape(T * B)

    dist = model.dist(cf, gf, valid)
    value = model.value(vf)
    adv = (ret - value).detach()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    policy_loss = -(dist.log_prob(act) * adv).mean()
    value_loss = 0.5 * (ret - value).pow(2).mean()
    entropy = dist.entropy().mean()
    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return dict(policy=policy_loss.item(), value=value_loss.item(), entropy=entropy.item())


def ppo_update(model, opt, batch, scale, n, cfg: Config):
    T, B, K, C = batch["cf"].shape
    N = T * B
    scaled_rew = batch["rew"] / (scale * n)
    adv, ret = compute_gae(scaled_rew, batch["val"], cfg.gamma, cfg.gae_lambda)

    cf = batch["cf"].reshape(N, K, C)
    gf = batch["gf"].reshape(N, -1)
    vf = batch["vf"].reshape(N, -1)
    valid = batch["valid"].reshape(N, K)
    act = batch["act"].reshape(N)
    old_logp = batch["logp"].reshape(N)
    adv = adv.reshape(N)
    ret = ret.reshape(N)

    mb_size = max(1, N // cfg.num_minibatches)
    pol_sum = val_sum = ent_sum = kl_sum = clip_sum = 0.0
    updates = 0
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(N, device=cf.device)
        for start in range(0, N, mb_size):
            idx = perm[start : start + mb_size]
            dist = model.dist(cf[idx], gf[idx], valid[idx])
            new_logp = dist.log_prob(act[idx])
            log_ratio = new_logp - old_logp[idx]
            ratio = torch.exp(log_ratio)

            mb_adv = adv[idx]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.smooth_l1_loss(model.value(vf[idx]), ret[idx])
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
            pol_sum += policy_loss.item()
            val_sum += value_loss.item()
            ent_sum += entropy.item()
            kl_sum += approx_kl
            clip_sum += clip_frac
            updates += 1
    return dict(
        policy=pol_sum / updates,
        value=val_sum / updates,
        entropy=ent_sum / updates,
        approx_kl=kl_sum / updates,
        clip_frac=clip_sum / updates,
    )


# ---------------------------------------------------------------- instances
def random_cluster(rng: np.random.Generator, lo=50, hi=350) -> Cluster:
    n = int(rng.integers(lo, hi + 1))
    if rng.random() < 0.5:
        pts = rng.random((n, 2)) * 1000
    else:
        m = int(rng.integers(2, 8))
        centers = rng.random((m, 2)) * 1000
        pts = centers[rng.integers(0, m, n)] + rng.normal(0, 60, (n, 2))
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    return Cluster("random", 0, np.arange(n), pts, dist)


def evaluate(model, cluster: Cluster, cfg: Config, device) -> dict:
    env = TSPEnv(cluster.dist, k=cfg.k)
    scale = cluster_scale(env)
    _, g = rollout(env, scale, model, None, device, greedy=True)
    nn = nn_lengths(cluster, cfg.k)
    return dict(greedy_best=g.min(), greedy_mean=g.mean(), nn_best=nn.min(), nn_mean=nn.mean())


def train(cfg: Config, pick_cluster, eval_clusters, out_dir: Path | None = None, log=print):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = ActorCritic(cfg.hidden, cfg.version).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    writer = None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        f = open(out_dir / "log.csv", "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["iter", "mean_len_over_nn_mean", "policy", "value", "entropy", "approx_kl", "clip_frac", "eval_greedy_over_nn_best"])
    t0 = time.time()
    update_fn = ppo_update if cfg.algo == "ppo" else a2c_update
    for it in range(1, cfg.iters + 1):
        cluster = pick_cluster(rng)
        env = TSPEnv(cluster.dist, k=cfg.k)
        scale = cluster_scale(env)
        starts = rng.integers(0, cluster.size, size=cfg.batch)
        batch, lengths = rollout(env, scale, model, starts, device)
        stats = update_fn(model, opt, batch, scale, cluster.size, cfg)
        # normalise by NN so curves are comparable across cluster sizes
        rel = lengths.mean() / nn_lengths(cluster, cfg.k).mean() if it % cfg.eval_every == 0 else float("nan")
        ev = float("nan")
        if it % cfg.eval_every == 0:
            evs = [evaluate(model, c, cfg, device) for c in eval_clusters]
            ev = float(np.mean([e["greedy_best"] / e["nn_best"] for e in evs]))
            extra = f" | kl {stats['approx_kl']:.4f} | clip {stats['clip_frac']:.2f}" if cfg.algo == "ppo" else ""
            log(f"it {it:5d} | sampled/NNmean {rel:.3f} | eval greedy/NNbest {ev:.3f} | "
                f"ent {stats['entropy']:.2f}{extra} | {time.time()-t0:.0f}s")
        if writer and it % cfg.eval_every == 0:
            writer.writerow([it, rel, stats["policy"], stats["value"], stats["entropy"],
                             stats.get("approx_kl", float("nan")), stats.get("clip_frac", float("nan")), ev]); f.flush()
    if out_dir:
        torch.save(model.state_dict(), out_dir / "model.pt")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["a2c", "ppo"], default="ppo")
    ap.add_argument("--mode", choices=["single", "random"], default="single")
    ap.add_argument("--data", default="data/d657/run1", help="run dir (single: cluster source; eval clusters)")
    ap.add_argument("--cluster", type=int, default=0, help="cluster index for --mode single")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--out", default="checkpoints/run")
    ap.add_argument("--version", type=int, default=2, help="feature set")
    a = ap.parse_args()
    cfg = Config(algo=a.algo, iters=a.iters, batch=a.batch, lr=a.lr, version=a.version,
                 ppo_epochs=a.ppo_epochs, num_minibatches=a.minibatches,
                 clip_eps=a.clip_eps, gae_lambda=a.gae_lambda)
    real = load_instance(a.data)
    if a.mode == "single":
        c = real[a.cluster]
        pick, ev = (lambda rng: c), [c]
    else:
        pick, ev = (lambda rng: random_cluster(rng)), real
    train(cfg, pick, ev, Path(a.out))


if __name__ == "__main__":
    main()
