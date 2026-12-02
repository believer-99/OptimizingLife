"""PPO / Shared-Baseline REINFORCE trainer for MLP MATSP shared-city reallocation (DRL-MATSP)."""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .matsp_data import MATSPInstance, load_matsp_instance, random_matsp_instance
from .matsp_env import MATSPReallocEnv, greedy_reallocate, precompute_initial_routes
from .reallocator_mlp import MLPReallocator, save_reallocator
from .routers import ClusterRouter, make_router


@dataclass
class ReallocConfig:
    algo: str = "ppo"               # "ppo" or "reinforce"
    mode: str = "sweep"             # "sweep" (Option 3) or "single_step" (Option 1)
    max_steps: int | None = 30
    fairness_weight: float = 0.0    # 0.0 => minimize total route length
    num_agents: int = 10
    n_lo: int = 120
    n_hi: int = 320
    hidden: int = 128
    rollouts_per_inst: int = 8      # K rollouts per MATSP instance (reuses initial routes!)
    insts_per_iter: int = 2
    lr: float = 3e-4
    lr_decay: bool = True
    gamma: float = 1.0
    gae_lambda: float = 1.0
    clip_eps: float = 0.2
    target_kl: float = 0.01
    ppo_epochs: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.005
    entropy_coef_end: float = 0.0005
    max_grad_norm: float = 0.5
    iters: int = 1000
    eval_every: int = 50
    seed: int = 0
    device: str = "auto"


def resolve_device(pref: str = "auto", log=print) -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        log("CUDA requested but unavailable; falling back to CPU.")
    return torch.device("cpu")


def scheduled_entropy(cfg: ReallocConfig, it: int) -> float:
    if cfg.iters <= 1:
        return cfg.entropy_coef
    frac = min(max((it - 1) / (cfg.iters - 1), 0.0), 1.0)
    return cfg.entropy_coef + frac * (cfg.entropy_coef_end - cfg.entropy_coef)


def rollout_episode(
    inst: MATSPInstance,
    router: ClusterRouter,
    model: MLPReallocator,
    device: torch.device,
    cfg: ReallocConfig,
    greedy: bool = False,
    initial_routes=None,
    initial_lengths=None,
    reroute_on_done: bool = True,
) -> dict:
    """Run one shared-city reallocation episode and record transitions."""
    env = MATSPReallocEnv(
        inst,
        router,
        mode=cfg.mode,
        max_steps=cfg.max_steps,
        fairness_weight=cfg.fairness_weight,
        reroute_on_done=reroute_on_done,
    )
    obs = env.reset(initial_routes=initial_routes, initial_lengths=initial_lengths)
    mfs, gfs, acts, logps, vals, rews = [], [], [], [], [], []
    with torch.no_grad():
        while not env.done:
            mf = torch.as_tensor(obs["move_feats"], dtype=torch.float32, device=device)
            gf = torch.as_tensor(obs["global_feats"], dtype=torch.float32, device=device)
            logits = model.logits(mf, gf)
            if greedy:
                a = int(logits.argmax().item())
            else:
                dist = torch.distributions.Categorical(logits=logits)
                a_t = dist.sample()
                a = int(a_t.item())
                mfs.append(mf)
                gfs.append(gf)
                acts.append(a_t)
                logps.append(dist.log_prob(a_t))
                vals.append(model.value(mf, gf))
            obs, r, _, _ = env.step(a)
            if not greedy:
                rews.append(r)
    return dict(
        mfs=mfs,
        gfs=gfs,
        acts=acts,
        logps=logps,
        vals=vals,
        rews=rews,
        init_total=env.init_total,
        final_total=env.total_length,
        ratio=env.total_length / env.init_total,
        moves_made=len(env.moved),
        total_return=float(sum(rews)),
        routes=[list(r) for r in env.routes],
    )


def _compute_gae_1d(rews: list[float], vals: list[torch.Tensor], gamma: float, lam: float, device):
    T = len(rews)
    adv = torch.zeros(T, dtype=torch.float32, device=device)
    gae = torch.tensor(0.0, dtype=torch.float32, device=device)
    for t in range(T - 1, -1, -1):
        v_t = vals[t]
        next_v = vals[t + 1] if t + 1 < T else torch.tensor(0.0, device=device)
        delta = rews[t] + gamma * next_v - v_t
        gae = delta + gamma * lam * gae
        adv[t] = gae
    ret = adv + torch.stack(vals)
    return adv, ret


def ppo_update_realloc(
    model: MLPReallocator,
    opt: torch.optim.Optimizer,
    episodes: list[dict],
    cfg: ReallocConfig,
    ent_c: float,
    device: torch.device,
) -> dict:
    """PPO update over variable-move-count reallocation transitions."""
    all_mf, all_gf, all_act, all_old_lp, all_adv, all_ret = [], [], [], [], [], []
    for ep in episodes:
        if not ep["acts"]:
            continue
        adv, ret = _compute_gae_1d(ep["rews"], ep["vals"], cfg.gamma, cfg.gae_lambda, device)
        all_mf.extend(ep["mfs"])
        all_gf.extend(ep["gfs"])
        all_act.extend(ep["acts"])
        all_old_lp.extend(ep["logps"])
        all_adv.append(adv)
        all_ret.append(ret)

    if not all_act:
        return dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)

    adv_t = torch.cat(all_adv)
    ret_t = torch.cat(all_ret)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    N = len(all_act)
    sums = dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)
    epochs_run = 0
    for _ in range(cfg.ppo_epochs):
        opt.zero_grad()
        pol_l, val_l, ent_l, kl_l, clip_l = [], [], [], [], []
        for i in range(N):
            dist = model.dist(all_mf[i], all_gf[i])
            new_lp = dist.log_prob(all_act[i])
            log_ratio = new_lp - all_old_lp[i]
            ratio = torch.exp(log_ratio)
            s1 = ratio * adv_t[i]
            s2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[i]
            pol_l.append(-torch.min(s1, s2))
            val_l.append(F.smooth_l1_loss(model.value(all_mf[i], all_gf[i]), ret_t[i]))
            ent_l.append(dist.entropy())
            with torch.no_grad():
                kl_l.append(((ratio - 1.0) - log_ratio).item())
                clip_l.append(float((ratio - 1.0).abs().item() > cfg.clip_eps))

        policy_loss = torch.stack(pol_l).mean()
        value_loss = torch.stack(val_l).mean()
        entropy = torch.stack(ent_l).mean()
        loss = policy_loss + cfg.value_coef * value_loss - ent_c * entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()

        ep_kl = float(np.mean(kl_l))
        sums["policy"] += policy_loss.item()
        sums["value"] += value_loss.item()
        sums["entropy"] += entropy.item()
        sums["approx_kl"] += ep_kl
        sums["clip_frac"] += float(np.mean(clip_l))
        epochs_run += 1
        if cfg.target_kl > 0.0 and ep_kl > cfg.target_kl:
            break
    return {k: v / max(epochs_run, 1) for k, v in sums.items()}


def reinforce_update_realloc(
    model: MLPReallocator,
    opt: torch.optim.Optimizer,
    inst_groups: list[list[dict]],
    cfg: ReallocConfig,
    ent_c: float,
    device: torch.device,
) -> dict:
    """Shared-baseline REINFORCE (Park et al. Alg. 1): baseline b = mean return over K rollouts per instance."""
    opt.zero_grad()
    pol_terms, ent_terms = [], []
    for eps in inst_groups:
        rets = torch.tensor([e["total_return"] for e in eps], dtype=torch.float32, device=device)
        baseline = rets.mean()
        advs = rets - baseline
        if advs.numel() > 1 and advs.std() > 1e-8:
            advs = advs / (advs.std() + 1e-8)
        for ep, a_val in zip(eps, advs):
            if not ep["acts"]:
                continue
            step_lps, step_ents = [], []
            for mf, gf, act in zip(ep["mfs"], ep["gfs"], ep["acts"]):
                dist = model.dist(mf, gf)
                step_lps.append(dist.log_prob(act))
                step_ents.append(dist.entropy())
            pol_terms.append(-torch.stack(step_lps).sum() * a_val.detach())
            ent_terms.append(torch.stack(step_ents).mean())

    if not pol_terms:
        return dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=float("nan"), clip_frac=float("nan"))

    policy_loss = torch.stack(pol_terms).mean()
    entropy = torch.stack(ent_terms).mean()
    loss = policy_loss - ent_c * entropy
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return dict(
        policy=policy_loss.item(),
        value=0.0,
        entropy=entropy.item(),
        approx_kl=float("nan"),
        clip_frac=float("nan"),
    )


def evaluate_instances(
    model: MLPReallocator,
    eval_insts: list[tuple[MATSPInstance, list[list[int]], np.ndarray]],
    router: ClusterRouter,
    cfg: ReallocConfig,
    device: torch.device,
) -> dict:
    ratios, greedy_ratios, moves = [], [], []
    for inst, init_r, init_l in eval_insts:
        ep = rollout_episode(
            inst, router, model, device, cfg, greedy=True,
            initial_routes=init_r, initial_lengths=init_l,
        )
        gr = greedy_reallocate(
            inst, router, mode=cfg.mode, max_steps=cfg.max_steps,
            fairness_weight=cfg.fairness_weight,
            initial_routes=init_r, initial_lengths=init_l,
        )
        ratios.append(ep["ratio"])
        greedy_ratios.append(gr["ratio"])
        moves.append(ep["moves_made"])
    return dict(
        rl_over_init=float(np.mean(ratios)),
        greedy_over_init=float(np.mean(greedy_ratios)),
        mean_moves=float(np.mean(moves)),
    )


def train_reallocator(
    cfg: ReallocConfig,
    router: ClusterRouter,
    eval_instances: list[MATSPInstance],
    out_dir: Path | None = None,
    log=print,
) -> MLPReallocator:
    device = resolve_device(cfg.device, log=log)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    model = MLPReallocator(hidden=cfg.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.iters, 1), eta_min=0.1 * cfg.lr)
        if cfg.lr_decay
        else None
    )
    n_params = sum(p.numel() for p in model.parameters())
    log(
        f"training MLPReallocator algo={cfg.algo} mode={cfg.mode} router={router.name} "
        f"device={device} params={n_params:,}"
    )

    eval_cached = [(inst, *precompute_initial_routes(inst, router)) for inst in eval_instances]

    writer, f = None, None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        f = open(out_dir / "log.csv", "w", newline="")
        writer = csv.writer(f)
        writer.writerow([
            "iter", "train_ratio", "eval_rl_over_init", "eval_greedy_over_init",
            "mean_moves", "policy", "value", "entropy", "approx_kl", "clip_frac",
        ])

    t0 = time.time()
    best_eval = float("inf")
    try:
        for it in range(1, cfg.iters + 1):
            inst_groups: list[list[dict]] = []
            flat_eps: list[dict] = []
            for _ in range(cfg.insts_per_iter):
                inst = random_matsp_instance(rng, num_agents=cfg.num_agents, n_lo=cfg.n_lo, n_hi=cfg.n_hi)
                init_r, init_l = precompute_initial_routes(inst, router)
                grp = [
                    rollout_episode(
                        inst, router, model, device, cfg, greedy=False,
                        initial_routes=init_r, initial_lengths=init_l,
                    )
                    for _ in range(cfg.rollouts_per_inst)
                ]
                inst_groups.append(grp)
                flat_eps.extend(grp)

            ent_c = scheduled_entropy(cfg, it)
            if cfg.algo == "reinforce":
                stats = reinforce_update_realloc(model, opt, inst_groups, cfg, ent_c, device)
            else:
                stats = ppo_update_realloc(model, opt, flat_eps, cfg, ent_c, device)
            if sched is not None:
                sched.step()

            if it % cfg.eval_every == 0:
                tr_ratio = float(np.mean([e["ratio"] for e in flat_eps]))
                ev = evaluate_instances(model, eval_cached, router, cfg, device)
                tag = ""
                if ev["rl_over_init"] < best_eval:
                    best_eval = ev["rl_over_init"]
                    if out_dir:
                        save_reallocator(out_dir / "best_model.pt", model)
                    tag = " *best*"
                kl_s = f" | kl {stats['approx_kl']:.4f}" if cfg.algo == "ppo" else ""
                log(
                    f"it {it:4d} | train/init {tr_ratio:.4f} | eval RL/init {ev['rl_over_init']:.4f}{tag} "
                    f"(greedy {ev['greedy_over_init']:.4f}) | moves {ev['mean_moves']:.1f} "
                    f"| ent {stats['entropy']:.2f}{kl_s} | {time.time() - t0:.0f}s"
                )
                if writer:
                    writer.writerow([
                        it, tr_ratio, ev["rl_over_init"], ev["greedy_over_init"],
                        ev["mean_moves"], stats["policy"], stats["value"], stats["entropy"],
                        stats["approx_kl"], stats["clip_frac"],
                    ])
                    f.flush()
    finally:
        if f is not None:
            f.close()
    if out_dir:
        save_reallocator(out_dir / "model.pt", model)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "reinforce"], default="ppo")
    ap.add_argument("--mode", choices=["sweep", "single_step"], default="sweep")
    ap.add_argument("--router", default="nn", help="'nn', '2opt', or path to MLP intra-cluster .pt checkpoint")
    ap.add_argument("--router-hidden", type=int, default=64)
    ap.add_argument("--router-version", type=int, default=2)
    ap.add_argument("--eval-data", default="data_matsp/d657/run1", help="exported MATSP run dir for held-out eval")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--fairness-weight", type=float, default=0.0)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--insts-per-iter", type=int, default=2)
    ap.add_argument("--n-lo", type=int, default=120)
    ap.add_argument("--n-hi", type=int, default=320)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/realloc_mlp")
    a = ap.parse_args()

    dev = resolve_device(a.device)
    router = make_router(a.router, device=dev, hidden=a.router_hidden, version=a.router_version)
    eval_path = Path(a.eval_data)
    if (eval_path / "meta.json").exists():
        eval_insts = [load_matsp_instance(eval_path)]
    else:
        eval_insts = [load_matsp_instance(p) for p in sorted(eval_path.glob("run*"))[:3]]

    cfg = ReallocConfig(
        algo=a.algo, mode=a.mode, max_steps=a.max_steps, fairness_weight=a.fairness_weight,
        hidden=a.hidden, rollouts_per_inst=a.rollouts, insts_per_iter=a.insts_per_iter,
        n_lo=a.n_lo, n_hi=a.n_hi, lr=a.lr, iters=a.iters, eval_every=a.eval_every,
        device=a.device, seed=a.seed,
    )
    train_reallocator(cfg, router, eval_insts, Path(a.out))


if __name__ == "__main__":
    main()
