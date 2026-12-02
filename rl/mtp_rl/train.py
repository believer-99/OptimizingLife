"""A2C / PPO trainer (MLP or GAT actor-critic) for intra-cluster routing."""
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
from .gat import GATActorCritic
from .graph import ClusterGraph, build_cluster_graph
from .model import ActorCritic


@dataclass
class Config:
    arch: str = "mlp"        # "mlp" or "gat"
    algo: str = "a2c"        # "a2c", "ppo", or "reinforce"
    hidden: int = 64
    gat_layers: int = 3
    gat_heads: int = 4
    k_graph: int = 16
    logit_clip: float = 0.0
    use_skip: bool = True
    detach_critic: bool = True
    qk_norm: bool = True
    gat_scale: float = 2.0
    augment: bool = False
    device: str = "auto"     # "auto", "cuda", or "cpu"
    k: int = 10
    batch: int = 64          # start cities per cluster rollout
    clusters_per_iter: int = 1  # accumulate gradients across this many clusters per update
    lr: float = 3e-4
    lr_decay: bool = False   # cosine decay lr -> 0.1 * lr
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    target_kl: float = 0.0   # >0 enables PPO KL early stopping per epoch
    ppo_epochs: int = 4
    num_minibatches: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    entropy_coef_end: float | None = None
    max_grad_norm: float = 0.5
    iters: int = 2000
    eval_every: int = 100
    seed: int = 0
    version: int = 1         # feature set


def scheduled_entropy_coef(cfg: Config, it: int) -> float:
    """Linearly anneal entropy_coef -> entropy_coef_end over [1, cfg.iters] when configured."""
    if cfg.entropy_coef_end is None or cfg.iters <= 1:
        return cfg.entropy_coef
    frac = min(max((it - 1) / (cfg.iters - 1), 0.0), 1.0)
    return cfg.entropy_coef + frac * (cfg.entropy_coef_end - cfg.entropy_coef)


def resolve_device(device_pref: str = "auto", log=print) -> torch.device:
    """Prefer CUDA GPU when available; fall back cleanly to CPU."""
    if device_pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if device_pref == "cuda":
        log("CUDA requested but not available; falling back to CPU.")
    return torch.device("cpu")


def build_model(cfg: Config) -> ActorCritic | GATActorCritic:
    if cfg.arch == "gat":
        return GATActorCritic(
            hidden=cfg.hidden,
            version=cfg.version,
            gat_layers=cfg.gat_layers,
            gat_heads=cfg.gat_heads,
            k_graph=cfg.k_graph,
            logit_clip=cfg.logit_clip,
            use_skip=cfg.use_skip,
            detach_critic=cfg.detach_critic,
            qk_norm=cfg.qk_norm,
            gat_scale=cfg.gat_scale,
        )
    if cfg.arch == "mlp":
        return ActorCritic(cfg.hidden, cfg.version)
    raise ValueError(f"unknown arch: {cfg.arch!r}")


def save_checkpoint(path: Path, model: ActorCritic | GATActorCritic) -> None:
    torch.save({"config": model.config_dict(), "state_dict": model.state_dict()}, path)


def load_checkpoint(
    path: str | Path,
    device: torch.device,
    hidden: int = 64,
    version: int = 1,
) -> ActorCritic | GATActorCritic:
    """Load either a self-describing checkpoint or a legacy raw MLP state_dict."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload and "config" in payload:
        c = payload["config"]
        arch = c.get("arch", "mlp")
        if arch == "gat":
            model: ActorCritic | GATActorCritic = GATActorCritic(
                hidden=c["hidden"],
                version=c["version"],
                gat_layers=c.get("gat_layers", 3),
                gat_heads=c.get("gat_heads", 4),
                k_graph=c.get("k_graph", 16),
                logit_clip=c.get("logit_clip", 10.0),
                use_skip=c.get("use_skip", False),
                detach_critic=c.get("detach_critic", False),
                qk_norm=c.get("qk_norm", False),
                gat_scale=c.get("gat_scale", 2.0),
            )
        else:
            model = ActorCritic(c["hidden"], c["version"])
        model.load_state_dict(payload["state_dict"])
    else:
        model = ActorCritic(hidden, version)
        model.load_state_dict(payload)
    return model.to(device)


def to_t(x, device):
    return torch.as_tensor(x).to(device)


def rollout(
    env: TSPEnv,
    scale: float,
    model: ActorCritic | GATActorCritic,
    starts,
    device,
    greedy: bool = False,
    grad: bool = False,
    graph: ClusterGraph | None = None,
):
    """Run one batch of episodes. Returns tensors for the update and the tour lengths."""
    is_gat = isinstance(model, GATActorCritic)
    if is_gat and graph is None:
        raise ValueError("GATActorCritic requires a ClusterGraph in rollout()")

    env.reset(starts)
    cfs, gfs, vfs, valids, acts, rews, logps, vals = [], [], [], [], [], [], [], []
    curs, starts_l, vis_l, cands = [], [], [], []
    with torch.no_grad():
        node_emb = model.encode(graph) if is_gat else None
        start_t = torch.as_tensor(env.start, dtype=torch.long, device=device) if is_gat else None
        while not env.done:
            cf, gf, vf, cand, valid = build_features(env, scale, model.version)
            cf_t, gf_t, valid_t = to_t(cf, device), to_t(gf, device), to_t(valid, device)
            if is_gat:
                cur_t = torch.as_tensor(env.cur, dtype=torch.long, device=device)
                vis_t = torch.as_tensor(env.visited, dtype=torch.bool, device=device)
                cand_t = torch.as_tensor(cand, dtype=torch.long, device=device)
                logits = model.logits(node_emb, cur_t, start_t, vis_t, cand_t, cf_t, gf_t, valid_t)
            else:
                logits = model.logits(cf_t, gf_t, valid_t)

            if greedy:
                a = logits.argmax(1)
            else:
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                vf_t = to_t(vf, device)
                cfs.append(cf_t); gfs.append(gf_t); vfs.append(vf_t)
                valids.append(valid_t); acts.append(a)
                logps.append(dist.log_prob(a))
                if is_gat:
                    vals.append(model.value(node_emb, cur_t, start_t, vis_t, vf_t))
                    curs.append(cur_t); starts_l.append(start_t)
                    vis_l.append(vis_t); cands.append(cand_t)
                else:
                    vals.append(model.value(vf_t))
            r, _ = env.step(a.cpu().numpy())
            if not greedy:
                rews.append(r)
    lengths = env.tour_lengths()
    if greedy:
        return None, lengths
    batch = dict(
        cf=torch.stack(cfs), gf=torch.stack(gfs), vf=torch.stack(vfs),
        valid=torch.stack(valids), act=torch.stack(acts),
        logp=torch.stack(logps), val=torch.stack(vals),
        rew=torch.as_tensor(np.stack(rews), dtype=torch.float32, device=device),
    )
    if is_gat:
        batch["cur"] = torch.stack(curs)
        batch["start"] = torch.stack(starts_l)
        batch["visited"] = torch.stack(vis_l)
        batch["cand"] = torch.stack(cands)
        batch["graph"] = graph
    return batch, lengths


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


def _a2c_loss(model, batch, scale, n, cfg: Config, ent_c: float):
    is_gat = isinstance(model, GATActorCritic)
    T, B, K, C = batch["cf"].shape
    N = T * B
    ret = returns_from_rewards(batch["rew"], cfg.gamma) / (scale * n)   # ~1 for a whole tour
    cf = batch["cf"].reshape(N, K, C)
    gf = batch["gf"].reshape(N, -1)
    vf = batch["vf"].reshape(N, -1)
    valid = batch["valid"].reshape(N, K)
    act = batch["act"].reshape(N)
    ret = ret.reshape(N)

    if is_gat:
        cur = batch["cur"].reshape(N)
        start = batch["start"].reshape(N)
        vis = batch["visited"].reshape(N, -1)
        cand = batch["cand"].reshape(N, K)
        node_emb = model.encode(batch["graph"])
        dist = model.dist(node_emb, cur, start, vis, cand, cf, gf, valid)
        value = model.value(node_emb, cur, start, vis, vf)
    else:
        dist = model.dist(cf, gf, valid)
        value = model.value(vf)

    adv = (ret - value).detach()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    policy_loss = -(dist.log_prob(act) * adv).mean()
    value_loss = 0.5 * (ret - value).pow(2).mean()
    entropy = dist.entropy().mean()
    loss = policy_loss + cfg.value_coef * value_loss - ent_c * entropy
    return loss, dict(policy=policy_loss.item(), value=value_loss.item(), entropy=entropy.item())


def a2c_update(model, opt, batch, scale, n, cfg: Config, ent_coef: float | None = None):
    ent_c = cfg.entropy_coef if ent_coef is None else ent_coef
    loss, stats = _a2c_loss(model, batch, scale, n, cfg, ent_c)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return stats


def a2c_update_multi(model, opt, rollouts, cfg: Config, ent_coef: float | None = None):
    """Accumulate A2C gradients across multiple cluster rollouts before stepping."""
    if len(rollouts) == 1:
        b, sc, n = rollouts[0]
        return a2c_update(model, opt, b, sc, n, cfg, ent_coef=ent_coef)
    ent_c = cfg.entropy_coef if ent_coef is None else ent_coef
    m = len(rollouts)
    opt.zero_grad()
    agg = dict(policy=0.0, value=0.0, entropy=0.0)
    for batch, scale, n in rollouts:
        loss, stats = _a2c_loss(model, batch, scale, n, cfg, ent_c)
        (loss / m).backward()
        for k in agg:
            agg[k] += stats[k] / m
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return agg


def _prepare_ppo_flat(batch, scale, n, cfg: Config, is_gat: bool) -> dict:
    T, B, K, C = batch["cf"].shape
    N = T * B
    scaled_rew = batch["rew"] / (scale * n)
    adv, ret = compute_gae(scaled_rew, batch["val"], cfg.gamma, cfg.gae_lambda)
    flat = dict(
        N=N,
        cf=batch["cf"].reshape(N, K, C),
        gf=batch["gf"].reshape(N, -1),
        vf=batch["vf"].reshape(N, -1),
        valid=batch["valid"].reshape(N, K),
        act=batch["act"].reshape(N),
        old_logp=batch["logp"].reshape(N),
        adv=adv.reshape(N),
        ret=ret.reshape(N),
    )
    if is_gat:
        flat["cur"] = batch["cur"].reshape(N)
        flat["start"] = batch["start"].reshape(N)
        flat["vis"] = batch["visited"].reshape(N, -1)
        flat["cand"] = batch["cand"].reshape(N, K)
        flat["graph"] = batch["graph"]
    return flat


def _ppo_minibatch_loss(model, flat: dict, idx: torch.Tensor, cfg: Config, ent_c: float, is_gat: bool):
    if is_gat:
        node_emb = model.encode(flat["graph"])
        dist = model.dist(
            node_emb, flat["cur"][idx], flat["start"][idx], flat["vis"][idx], flat["cand"][idx],
            flat["cf"][idx], flat["gf"][idx], flat["valid"][idx],
        )
        pred_val = model.value(node_emb, flat["cur"][idx], flat["start"][idx], flat["vis"][idx], flat["vf"][idx])
    else:
        dist = model.dist(flat["cf"][idx], flat["gf"][idx], flat["valid"][idx])
        pred_val = model.value(flat["vf"][idx])

    new_logp = dist.log_prob(flat["act"][idx])
    log_ratio = new_logp - flat["old_logp"][idx]
    ratio = torch.exp(log_ratio)

    mb_adv = flat["adv"][idx]
    if mb_adv.numel() > 1:
        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

    surr1 = ratio * mb_adv
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.smooth_l1_loss(pred_val, flat["ret"][idx])
    entropy = dist.entropy().mean()
    loss = policy_loss + cfg.value_coef * value_loss - ent_c * entropy
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
        clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
    return loss, dict(
        policy=policy_loss.item(),
        value=value_loss.item(),
        entropy=entropy.item(),
        approx_kl=approx_kl,
        clip_frac=clip_frac,
    )


def reinforce_update_multi(model, opt, rollouts, cfg: Config, ent_coef: float | None = None):
    """REINFORCE with deterministic greedy rollout baseline (zero critic variance)."""
    ent_c = cfg.entropy_coef if ent_coef is None else ent_coef
    is_gat = isinstance(model, GATActorCritic)
    m = len(rollouts)
    opt.zero_grad()
    agg = dict(policy=0.0, value=0.0, entropy=0.0)
    for batch, scale, n in rollouts:
        T, B, K, C = batch["cf"].shape
        N = T * B
        cf = batch["cf"].reshape(N, K, C)
        gf = batch["gf"].reshape(N, -1)
        valid = batch["valid"].reshape(N, K)
        act = batch["act"].reshape(N)
        if is_gat:
            node_emb = model.encode(batch["graph"])
            dist = model.dist(
                node_emb,
                batch["cur"].reshape(N),
                batch["start"].reshape(N),
                batch["visited"].reshape(N, -1),
                batch["cand"].reshape(N, K),
                cf, gf, valid,
            )
        else:
            dist = model.dist(cf, gf, valid)

        # Positive advantage when sampled tour beats greedy baseline
        adv = -(batch["samp_len"] - batch["base_len"]) / (scale * n)  # (B,)
        if adv.numel() > 1 and adv.std() > 1e-8:
            adv = adv / (adv.std() + 1e-8)
        logp_ep = dist.log_prob(act).reshape(T, B).mean(dim=0)        # (B,)
        policy_loss = -(logp_ep * adv.detach()).mean()
        entropy = dist.entropy().mean()
        loss = policy_loss - ent_c * entropy
        (loss / m).backward()
        agg["policy"] += policy_loss.item() / m
        agg["entropy"] += entropy.item() / m
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return agg


def ppo_update(model, opt, batch, scale, n, cfg: Config, ent_coef: float | None = None):
    return ppo_update_multi(model, opt, [(batch, scale, n)], cfg, ent_coef=ent_coef)


def ppo_update_multi(model, opt, rollouts, cfg: Config, ent_coef: float | None = None):
    """PPO update supporting gradient accumulation across 1 or more cluster rollouts."""
    ent_c = cfg.entropy_coef if ent_coef is None else ent_coef
    is_gat = isinstance(model, GATActorCritic)
    flats = [_prepare_ppo_flat(b, sc, n, cfg, is_gat) for b, sc, n in rollouts]
    m = len(flats)
    device = flats[0]["cf"].device

    sums = dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)
    updates = 0
    for _ in range(cfg.ppo_epochs):
        perms = [torch.randperm(fl["N"], device=device) for fl in flats]
        chunks = [torch.chunk(p, cfg.num_minibatches) for p in perms]
        num_steps = min(len(c) for c in chunks)
        ep_kl = 0.0
        for step_i in range(num_steps):
            opt.zero_grad()
            step_kl = 0.0
            for fl, ch in zip(flats, chunks):
                loss, stats = _ppo_minibatch_loss(model, fl, ch[step_i], cfg, ent_c, is_gat)
                (loss / m).backward()
                for k in sums:
                    sums[k] += stats[k] / m
                step_kl += stats["approx_kl"] / m
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            updates += 1
            ep_kl += step_kl
        if cfg.target_kl > 0.0 and (ep_kl / max(num_steps, 1)) > cfg.target_kl:
            break
    return {k: v / updates for k, v in sums.items()}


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
    graph = None
    if isinstance(model, GATActorCritic):
        graph = build_cluster_graph(
            cluster, scale=scale, k_graph=model.k_graph, augment=False, neigh=env.neigh
        ).to(device)
    _, g = rollout(env, scale, model, None, device, greedy=True, graph=graph)
    nn = nn_lengths(cluster, cfg.k)
    return dict(greedy_best=g.min(), greedy_mean=g.mean(), nn_best=nn.min(), nn_mean=nn.mean())


def train(cfg: Config, pick_cluster, eval_clusters, out_dir: Path | None = None, log=print):
    device = resolve_device(cfg.device, log=log)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.iters, 1), eta_min=0.1 * cfg.lr)
        if cfg.lr_decay
        else None
    )
    is_gat = isinstance(model, GATActorCritic)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"training arch={cfg.arch} algo={cfg.algo} device={device} params={n_params:,}")

    writer = None
    f = None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        f = open(out_dir / "log.csv", "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["iter", "mean_len_over_nn_mean", "policy", "value", "entropy", "approx_kl", "clip_frac", "eval_greedy_over_nn_best"])
    t0 = time.time()
    best_ev = float("inf")
    if cfg.algo == "ppo":
        update_fn = ppo_update_multi
    elif cfg.algo == "reinforce":
        update_fn = reinforce_update_multi
    else:
        update_fn = a2c_update_multi
    try:
        for it in range(1, cfg.iters + 1):
            rollouts = []
            rel_list = []
            for _ in range(max(cfg.clusters_per_iter, 1)):
                cluster = pick_cluster(rng)
                env = TSPEnv(cluster.dist, k=cfg.k)
                scale = cluster_scale(env)
                graph = None
                if is_gat:
                    graph = build_cluster_graph(
                        cluster, scale=scale, k_graph=cfg.k_graph,
                        augment=cfg.augment, rng=rng, neigh=env.neigh,
                    ).to(device)
                starts = rng.integers(0, cluster.size, size=cfg.batch)
                batch, lengths = rollout(env, scale, model, starts, device, graph=graph)
                if cfg.algo == "reinforce":
                    _, base_lengths = rollout(env, scale, model, starts, device, greedy=True, graph=graph)
                    batch["base_len"] = torch.as_tensor(base_lengths, dtype=torch.float32, device=device)
                    batch["samp_len"] = torch.as_tensor(lengths, dtype=torch.float32, device=device)
                rollouts.append((batch, scale, cluster.size))
                if it % cfg.eval_every == 0:
                    rel_list.append(lengths.mean() / nn_lengths(cluster, cfg.k).mean())
            ent_c = scheduled_entropy_coef(cfg, it)
            stats = update_fn(model, opt, rollouts, cfg, ent_coef=ent_c)
            if sched is not None:
                sched.step()
            # normalise by NN so curves are comparable across cluster sizes
            rel = float(np.mean(rel_list)) if rel_list else float("nan")
            ev = float("nan")
            if it % cfg.eval_every == 0:
                evs = [evaluate(model, c, cfg, device) for c in eval_clusters]
                ev = float(np.mean([e["greedy_best"] / e["nn_best"] for e in evs]))
                best_tag = ""
                if ev < best_ev:
                    best_ev = ev
                    if out_dir:
                        save_checkpoint(out_dir / "best_model.pt", model)
                    best_tag = " *best*"
                extra = f" | kl {stats['approx_kl']:.4f} | clip {stats['clip_frac']:.2f}" if cfg.algo == "ppo" else ""
                log(f"it {it:5d} | sampled/NNmean {rel:.3f} | eval greedy/NNbest {ev:.3f}{best_tag} | "
                    f"ent {stats['entropy']:.2f}{extra} | {time.time()-t0:.0f}s")
            if writer and it % cfg.eval_every == 0:
                writer.writerow([it, rel, stats["policy"], stats["value"], stats["entropy"],
                                 stats.get("approx_kl", float("nan")), stats.get("clip_frac", float("nan")), ev]); f.flush()
    finally:
        if f is not None:
            f.close()
    if out_dir:
        save_checkpoint(out_dir / "model.pt", model)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mlp", "gat"], default="mlp")
    ap.add_argument("--algo", choices=["a2c", "ppo", "reinforce"], default="ppo")
    ap.add_argument("--mode", choices=["single", "random"], default="single")
    ap.add_argument("--data", default="data/d657/run1", help="run dir (single: cluster source; eval clusters)")
    ap.add_argument("--cluster", type=int, default=0, help="cluster index for --mode single")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--hidden", type=int, default=None, help="hidden dim (default: 64 for mlp, 128 for gat)")
    ap.add_argument("--gat-layers", type=int, default=3)
    ap.add_argument("--gat-heads", type=int, default=4)
    ap.add_argument("--k-graph", type=int, default=16)
    ap.add_argument("--logit-clip", type=float, default=0.0, help="tanh logit clip (0 disables)")
    ap.add_argument("--no-skip", action="store_true", help="disable residual v2-feature skip in GAT")
    ap.add_argument("--no-detach-critic", action="store_true", help="allow critic loss to backprop into GAT encoder")
    ap.add_argument("--no-augment", action="store_true", help="disable 2D rotation/flip augmentation in random mode")
    ap.add_argument("--no-lr-decay", action="store_true", help="disable cosine LR decay for GAT")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--clusters-per-iter", type=int, default=1, help="clusters accumulated per optimizer step")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default: 3e-4 for mlp, 1e-4 for gat)")
    ap.add_argument("--entropy-coef", type=float, default=None, help="initial entropy coef (default: 0.01 mlp, 0.005 gat)")
    ap.add_argument("--entropy-coef-end", type=float, default=None, help="final annealed entropy coef (default: 0.0005 for gat)")
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=None, help="PPO KL early stop threshold (default: 0.005 gat, 0 mlp)")
    ap.add_argument("--gae-lambda", type=float, default=None, help="GAE lambda (default: 0.95 mlp, 1.0 gat)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/run")
    ap.add_argument("--version", type=int, default=2, help="feature set")
    a = ap.parse_args()

    hidden = a.hidden if a.hidden is not None else (128 if a.arch == "gat" else 64)
    lr = a.lr if a.lr is not None else (1e-4 if a.arch == "gat" else 3e-4)
    gae_lambda = a.gae_lambda if a.gae_lambda is not None else (1.0 if a.arch == "gat" else 0.95)
    target_kl = a.target_kl if a.target_kl is not None else (0.005 if a.arch == "gat" else 0.0)
    entropy_coef = a.entropy_coef if a.entropy_coef is not None else (0.005 if a.arch == "gat" else 0.01)
    entropy_coef_end = a.entropy_coef_end if a.entropy_coef_end is not None else (0.0005 if a.arch == "gat" else None)
    augment = (a.arch == "gat") and (a.mode == "random") and (not a.no_augment)
    lr_decay = (a.arch == "gat") and (not a.no_lr_decay)

    cfg = Config(
        arch=a.arch, algo=a.algo, hidden=hidden,
        gat_layers=a.gat_layers, gat_heads=a.gat_heads,
        k_graph=a.k_graph, logit_clip=a.logit_clip,
        use_skip=not a.no_skip, detach_critic=not a.no_detach_critic,
        augment=augment, lr_decay=lr_decay,
        device=a.device, k=a.k, iters=a.iters, eval_every=a.eval_every,
        batch=a.batch, clusters_per_iter=a.clusters_per_iter, lr=lr, version=a.version, seed=a.seed,
        entropy_coef=entropy_coef, entropy_coef_end=entropy_coef_end,
        ppo_epochs=a.ppo_epochs, num_minibatches=a.minibatches,
        clip_eps=a.clip_eps, target_kl=target_kl, gae_lambda=gae_lambda,
    )
    real = load_instance(a.data)
    if a.mode == "single":
        c = real[a.cluster]
        pick, ev = (lambda rng: c), [c]
    else:
        pick, ev = (lambda rng: random_cluster(rng)), real
    train(cfg, pick, ev, Path(a.out))


if __name__ == "__main__":
    main()
