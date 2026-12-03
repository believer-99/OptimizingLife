"""Shared-Baseline REINFORCE / PPO trainer for Multi-View GATv2 MATSP reallocation (GAT-MATSP).

Follows Park, Choi, & Kim (IEEE RA-L 2026) Algorithm 1 (K-rollout shared baseline per instance
+ 8-fold dihedral coordinate augmentation) while also supporting PPO with target_kl early stop.
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .matsp_data import (
    VALID_LAYOUTS,
    MATSPInstance,
    load_matsp_instance,
    random_matsp_instance,
)
from .matsp_env import MATSPReallocEnv, greedy_reallocate, precompute_initial_routes
from .matsp_graph import MultiViewGraph, build_multiview_graph
from .reallocator_gat import MultiViewGATReallocator, load_reallocator, save_reallocator
from .reallocator_mlp import (
    MLPReallocator,
    load_reallocator as load_mlp_reallocator,
    save_reallocator as save_mlp_reallocator,
)
from .routers import ClusterRouter, make_router


@dataclass
class GATReallocConfig:
    arch: str = "gat"               # "gat" (MultiViewGATReallocator) or "mlp" (MLPReallocator)
    algo: str = "reinforce"         # "reinforce" (Park et al. Alg. 1) or "ppo"
    mode: str = "sweep"             # "sweep" (Option 3) or "single_step" (Option 1)
    layout: str = "mixed"           # synthetic coordinate layout family
    max_steps: int | None = 30
    fairness_weight: float = 0.0    # 0.0 => minimize total route length
    num_agents: int = 10
    n_lo: int = 120
    n_hi: int = 320
    hidden: int = 128
    gat_layers: int = 3
    gat_heads: int = 4
    k_local: int = 12
    k_global: int = 16
    gat_scale: float = 2.0
    augment_sym: bool = True        # 8-fold dihedral symmetry (Park et al. Table I)
    rollouts_per_inst: int = 8      # K rollouts per MATSP instance (shared baseline)
    insts_per_iter: int = 2
    lr: float = 1e-4
    lr_decay: bool = True
    gamma: float = 1.0
    gae_lambda: float = 1.0
    clip_eps: float = 0.2
    target_kl: float = 0.005
    ppo_epochs: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.003
    entropy_coef_end: float = 0.0003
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


def scheduled_entropy(cfg: GATReallocConfig, it: int) -> float:
    if cfg.iters <= 1:
        return cfg.entropy_coef
    frac = min(max((it - 1) / (cfg.iters - 1), 0.0), 1.0)
    return cfg.entropy_coef + frac * (cfg.entropy_coef_end - cfg.entropy_coef)


def rollout_gat_episode(
    inst: MATSPInstance,
    mv_graph: MultiViewGraph,
    node_emb: torch.Tensor,
    router: ClusterRouter,
    model: MultiViewGATReallocator,
    device: torch.device,
    cfg: GATReallocConfig,
    greedy: bool = False,
    initial_routes=None,
    initial_lengths=None,
    reroute_on_done: bool = True,
) -> dict:
    """Run one shared-city reallocation episode using pre-encoded Multi-View GATv2 node_emb."""
    env = MATSPReallocEnv(
        inst,
        router,
        mode=cfg.mode,
        max_steps=cfg.max_steps,
        fairness_weight=cfg.fairness_weight,
        reroute_on_done=reroute_on_done,
    )
    obs = env.reset(initial_routes=initial_routes, initial_lengths=initial_lengths)
    steps: list[dict] = []
    rews: list[float] = []
    with torch.no_grad():
        while not env.done:
            owner_t = torch.as_tensor(obs["owner"], dtype=torch.long, device=device)
            cf_t = torch.as_tensor(obs["cluster_feats"], dtype=torch.float32, device=device)
            mc_t = torch.as_tensor(obs["move_city"], dtype=torch.long, device=device)
            mf_ag = torch.as_tensor(obs["move_from"], dtype=torch.long, device=device)
            mt_ag = torch.as_tensor(obs["move_to"], dtype=torch.long, device=device)
            mfeat_t = torch.as_tensor(obs["move_feats"], dtype=torch.float32, device=device)
            gfeat_t = torch.as_tensor(obs["global_feats"], dtype=torch.float32, device=device)

            logits, val = model.logits_and_value(
                node_emb, owner_t, cf_t, mc_t, mf_ag, mt_ag, mfeat_t, gfeat_t
            )
            if greedy:
                a = int(logits.argmax().item())
            else:
                dist = torch.distributions.Categorical(logits=logits)
                a_t = dist.sample()
                a = int(a_t.item())
                steps.append(dict(
                    owner=owner_t, cf=cf_t, mc=mc_t, mf_ag=mf_ag, mt_ag=mt_ag,
                    mfeat=mfeat_t, gfeat=gfeat_t, act=a_t,
                    logp=dist.log_prob(a_t), val=val,
                ))
            obs, r, _, _ = env.step(a)
            if not greedy:
                rews.append(r)

    return dict(
        graph=mv_graph,
        steps=steps,
        rews=rews,
        init_total=env.init_total,
        final_total=env.total_length,
        ratio=env.total_length / env.init_total,
        moves_made=len(env.moved),
        total_return=float(sum(rews)),
        routes=[list(r) for r in env.routes],
    )


def reinforce_update_gat(
    model: MultiViewGATReallocator,
    opt: torch.optim.Optimizer,
    inst_groups: list[tuple[MultiViewGraph, list[dict]]],
    cfg: GATReallocConfig,
    ent_c: float,
    device: torch.device,
) -> dict:
    """Shared-baseline REINFORCE (Park et al. Alg. 1): encodes each instance's graph once."""
    opt.zero_grad()
    pol_terms, ent_terms = [], []
    m_insts = len(inst_groups)
    for mvg, eps in inst_groups:
        rets = torch.tensor([e["total_return"] for e in eps], dtype=torch.float32, device=device)
        advs = rets - rets.mean()
        if advs.numel() > 1 and advs.std() > 1e-8:
            advs = advs / (advs.std() + 1e-8)

        node_emb = model.encode(mvg)
        inst_pol, inst_ent = [], []
        for ep, a_val in zip(eps, advs):
            if not ep["steps"]:
                continue
            step_lps, step_ents = [], []
            for st in ep["steps"]:
                dist, _ = model.dist_and_value(
                    node_emb, st["owner"], st["cf"], st["mc"], st["mf_ag"],
                    st["mt_ag"], st["mfeat"], st["gfeat"],
                )
                step_lps.append(dist.log_prob(st["act"]))
                step_ents.append(dist.entropy())
            inst_pol.append(-torch.stack(step_lps).sum() * a_val.detach())
            inst_ent.append(torch.stack(step_ents).mean())

        if inst_pol:
            p_loss = torch.stack(inst_pol).mean()
            e_val = torch.stack(inst_ent).mean()
            ((p_loss - ent_c * e_val) / m_insts).backward()
            pol_terms.append(p_loss.item())
            ent_terms.append(e_val.item())

    if not pol_terms:
        return dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=float("nan"), clip_frac=float("nan"))

    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return dict(
        policy=float(np.mean(pol_terms)),
        value=0.0,
        entropy=float(np.mean(ent_terms)),
        approx_kl=float("nan"),
        clip_frac=float("nan"),
    )


def _compute_gae(rews: list[float], vals: list[torch.Tensor], gamma: float, lam: float, device):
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


def ppo_update_gat(
    model: MultiViewGATReallocator,
    opt: torch.optim.Optimizer,
    inst_groups: list[tuple[MultiViewGraph, list[dict]]],
    cfg: GATReallocConfig,
    ent_c: float,
    device: torch.device,
) -> dict:
    """PPO update encoding each instance's MultiViewGraph once per epoch with target_kl guard."""
    prepared = []
    all_advs = []
    for mvg, eps in inst_groups:
        ep_items = []
        for ep in eps:
            if not ep["steps"]:
                continue
            vals = [st["val"] for st in ep["steps"]]
            adv, ret = _compute_gae(ep["rews"], vals, cfg.gamma, cfg.gae_lambda, device)
            all_advs.append(adv)
            ep_items.append((ep["steps"], adv, ret))
        if ep_items:
            prepared.append((mvg, ep_items))

    if not prepared:
        return dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)

    cat_adv = torch.cat(all_advs)
    adv_mean = cat_adv.mean()
    adv_std = cat_adv.std() + 1e-8 if cat_adv.numel() > 1 else torch.tensor(1.0, device=device)

    m_insts = len(prepared)
    sums = dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)
    epochs_run = 0
    for _ in range(cfg.ppo_epochs):
        opt.zero_grad()
        pol_vals, val_vals, ent_vals, kl_vals, clip_vals = [], [], [], [], []
        for mvg, ep_items in prepared:
            node_emb = model.encode(mvg)
            pol_l, val_l, ent_l = [], [], []
            for steps, adv, ret in ep_items:
                norm_adv = (adv - adv_mean) / adv_std
                for st, a_i, r_i in zip(steps, norm_adv, ret):
                    dist, pred_v = model.dist_and_value(
                        node_emb, st["owner"], st["cf"], st["mc"], st["mf_ag"],
                        st["mt_ag"], st["mfeat"], st["gfeat"],
                    )
                    new_lp = dist.log_prob(st["act"])
                    log_ratio = new_lp - st["logp"]
                    ratio = torch.exp(log_ratio)
                    s1 = ratio * a_i
                    s2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * a_i
                    pol_l.append(-torch.min(s1, s2))
                    val_l.append(F.smooth_l1_loss(pred_v, r_i))
                    ent_l.append(dist.entropy())
                    with torch.no_grad():
                        kl_vals.append(((ratio - 1.0) - log_ratio).item())
                        clip_vals.append(float((ratio - 1.0).abs().item() > cfg.clip_eps))

            p_loss = torch.stack(pol_l).mean()
            v_loss = torch.stack(val_l).mean()
            e_val = torch.stack(ent_l).mean()
            loss = p_loss + cfg.value_coef * v_loss - ent_c * e_val
            (loss / m_insts).backward()
            pol_vals.append(p_loss.item())
            val_vals.append(v_loss.item())
            ent_vals.append(e_val.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()

        ep_kl = float(np.mean(kl_vals))
        sums["policy"] += float(np.mean(pol_vals))
        sums["value"] += float(np.mean(val_vals))
        sums["entropy"] += float(np.mean(ent_vals))
        sums["approx_kl"] += ep_kl
        sums["clip_frac"] += float(np.mean(clip_vals))
        epochs_run += 1
        if cfg.target_kl > 0.0 and ep_kl > cfg.target_kl:
            break
    return {k: v / max(epochs_run, 1) for k, v in sums.items()}


def evaluate_gat_instances(
    model: MultiViewGATReallocator,
    eval_cached: list[tuple[MATSPInstance, MultiViewGraph, list[list[int]], np.ndarray]],
    router: ClusterRouter,
    cfg: GATReallocConfig,
    device: torch.device,
) -> dict:
    ratios, greedy_ratios, moves = [], [], []
    with torch.no_grad():
        for inst, mvg, init_r, init_l in eval_cached:
            node_emb = model.encode(mvg)
            ep = rollout_gat_episode(
                inst, mvg, node_emb, router, model, device, cfg, greedy=True,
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


def train_gat_reallocator(
    cfg: GATReallocConfig,
    router: ClusterRouter,
    eval_instances: list[MATSPInstance],
    out_dir: Path | None = None,
    log=print,
    init_checkpoint: str | Path | None = None,
) -> MultiViewGATReallocator:
    device = resolve_device(cfg.device, log=log)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if init_checkpoint is not None:
        model = load_reallocator(init_checkpoint, device)
        log(f"warm-starting MultiViewGATReallocator from {init_checkpoint}")
    else:
        model = MultiViewGATReallocator(
            hidden=cfg.hidden,
            gat_layers=cfg.gat_layers,
            gat_heads=cfg.gat_heads,
            k_local=cfg.k_local,
            k_global=cfg.k_global,
            gat_scale=cfg.gat_scale,
        ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.iters, 1), eta_min=0.1 * cfg.lr)
        if cfg.lr_decay
        else None
    )
    n_params = sum(p.numel() for p in model.parameters())
    log(
        f"training MultiViewGATReallocator algo={cfg.algo} mode={cfg.mode} layout={cfg.layout} "
        f"router={router.name} device={device} params={n_params:,}"
    )

    eval_cached = []
    for inst in eval_instances:
        init_r, init_l = precompute_initial_routes(inst, router)
        mvg = build_multiview_graph(inst, k_local=cfg.k_local, k_global=cfg.k_global).to(device)
        eval_cached.append((inst, mvg, init_r, init_l))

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
            inst_groups: list[tuple[MultiViewGraph, list[dict]]] = []
            tr_ratios = []
            for _ in range(cfg.insts_per_iter):
                inst = random_matsp_instance(
                    rng, num_agents=cfg.num_agents, n_lo=cfg.n_lo, n_hi=cfg.n_hi, layout=cfg.layout
                )
                init_r, init_l = precompute_initial_routes(inst, router)
                sym = int(rng.integers(0, 8)) if cfg.augment_sym else None
                mvg = build_multiview_graph(
                    inst, k_local=cfg.k_local, k_global=cfg.k_global, sym_idx=sym
                ).to(device)
                with torch.no_grad():
                    node_emb = model.encode(mvg)
                eps = [
                    rollout_gat_episode(
                        inst, mvg, node_emb, router, model, device, cfg, greedy=False,
                        initial_routes=init_r, initial_lengths=init_l,
                    )
                    for _ in range(cfg.rollouts_per_inst)
                ]
                inst_groups.append((mvg, eps))
                tr_ratios.extend(e["ratio"] for e in eps)

            ent_c = scheduled_entropy(cfg, it)
            if cfg.algo == "ppo":
                stats = ppo_update_gat(model, opt, inst_groups, cfg, ent_c, device)
            else:
                stats = reinforce_update_gat(model, opt, inst_groups, cfg, ent_c, device)
            if sched is not None:
                sched.step()

            if it % cfg.eval_every == 0:
                tr_r = float(np.mean(tr_ratios))
                ev = evaluate_gat_instances(model, eval_cached, router, cfg, device)
                tag = ""
                if ev["rl_over_init"] < best_eval:
                    best_eval = ev["rl_over_init"]
                    if out_dir:
                        save_reallocator(out_dir / "best_model.pt", model)
                    tag = " *best*"
                kl_s = f" | kl {stats['approx_kl']:.4f}" if cfg.algo == "ppo" else ""
                log(
                    f"it {it:4d} | train/init {tr_r:.4f} | eval RL/init {ev['rl_over_init']:.4f}{tag} "
                    f"(greedy {ev['greedy_over_init']:.4f}) | moves {ev['mean_moves']:.1f} "
                    f"| ent {stats['entropy']:.2f}{kl_s} | {time.time() - t0:.0f}s"
                )
                if writer:
                    writer.writerow([
                        it, tr_r, ev["rl_over_init"], ev["greedy_over_init"],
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


def rollout_mlp_episode(
    inst: MATSPInstance,
    router: ClusterRouter,
    model: MLPReallocator,
    device: torch.device,
    cfg: GATReallocConfig,
    greedy: bool = False,
    initial_routes=None,
    initial_lengths=None,
    reroute_on_done: bool = True,
) -> dict:
    """Run one shared-city reallocation episode with MLPReallocator."""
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


def ppo_update_mlp(
    model: MLPReallocator,
    opt: torch.optim.Optimizer,
    episodes: list[dict],
    cfg: GATReallocConfig,
    ent_c: float,
    device: torch.device,
) -> dict:
    """PPO update with GAE and target-KL early stopping for MLPReallocator."""
    all_mfs, all_gfs, all_acts, all_old_lp, all_adv, all_ret = [], [], [], [], [], []
    for ep in episodes:
        if not ep["rews"]:
            continue
        adv, ret = _compute_gae(ep["rews"], ep["vals"], cfg.gamma, cfg.gae_lambda, device)
        all_mfs.extend(ep["mfs"])
        all_gfs.extend(ep["gfs"])
        all_acts.extend(ep["acts"])
        all_old_lp.extend(ep["logps"])
        all_adv.append(adv)
        all_ret.append(ret)

    if not all_mfs:
        return dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)

    adv_t = torch.cat(all_adv)
    ret_t = torch.cat(all_ret)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    sums = dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0)
    epochs_run = 0
    for _ in range(cfg.ppo_epochs):
        opt.zero_grad()
        pol_l, val_l, ent_l, kl_vals, clip_vals = [], [], [], [], []
        for mf, gf, act, old_lp, a_i, r_i in zip(
            all_mfs, all_gfs, all_acts, all_old_lp, adv_t, ret_t
        ):
            dist = model.dist(mf, gf)
            new_lp = dist.log_prob(act)
            log_ratio = new_lp - old_lp
            ratio = torch.exp(log_ratio)
            s1 = ratio * a_i
            s2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * a_i
            pol_l.append(-torch.min(s1, s2))
            val_l.append(F.smooth_l1_loss(model.value(mf, gf), r_i))
            ent_l.append(dist.entropy())
            with torch.no_grad():
                kl_vals.append(((ratio - 1.0) - log_ratio).item())
                clip_vals.append(float((ratio - 1.0).abs().item() > cfg.clip_eps))

        p_loss = torch.stack(pol_l).mean()
        v_loss = torch.stack(val_l).mean()
        e_val = torch.stack(ent_l).mean()
        loss = p_loss + cfg.value_coef * v_loss - ent_c * e_val
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()

        ep_kl = float(np.mean(kl_vals))
        sums["policy"] += p_loss.item()
        sums["value"] += v_loss.item()
        sums["entropy"] += e_val.item()
        sums["approx_kl"] += ep_kl
        sums["clip_frac"] += float(np.mean(clip_vals))
        epochs_run += 1
        if cfg.target_kl > 0.0 and ep_kl > cfg.target_kl:
            break
    return {k: v / max(epochs_run, 1) for k, v in sums.items()}


def reinforce_update_mlp(
    model: MLPReallocator,
    opt: torch.optim.Optimizer,
    inst_groups: list[list[dict]],
    cfg: GATReallocConfig,
    ent_c: float,
    device: torch.device,
) -> dict:
    """Shared-baseline REINFORCE update for MLPReallocator."""
    opt.zero_grad()
    pol_l, ent_l = [], []
    for grp in inst_groups:
        rets = torch.tensor([e["total_return"] for e in grp], dtype=torch.float32, device=device)
        advs = rets - rets.mean()
        if advs.numel() > 1 and advs.std() > 1e-8:
            advs = advs / (advs.std() + 1e-8)
        for ep, a_val in zip(grp, advs):
            if not ep["rews"]:
                continue
            lps, ents = [], []
            for mf, gf, act in zip(ep["mfs"], ep["gfs"], ep["acts"]):
                dist = model.dist(mf, gf)
                lps.append(dist.log_prob(act))
                ents.append(dist.entropy())
            pol_l.append(-a_val * torch.stack(lps).sum())
            ent_l.append(torch.stack(ents).mean())
    if not pol_l:
        return dict(policy=0.0, value=0.0, entropy=0.0, approx_kl=float("nan"), clip_frac=float("nan"))
    p_loss = torch.stack(pol_l).mean()
    e_val = torch.stack(ent_l).mean()
    (p_loss - ent_c * e_val).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return dict(
        policy=p_loss.item(), value=0.0, entropy=e_val.item(),
        approx_kl=float("nan"), clip_frac=float("nan"),
    )


def evaluate_mlp_instances(
    model: MLPReallocator,
    eval_cached: list[tuple[MATSPInstance, list[list[int]], np.ndarray]],
    router: ClusterRouter,
    cfg: GATReallocConfig,
    device: torch.device,
) -> dict:
    ratios, greedy_ratios, moves = [], [], []
    with torch.no_grad():
        for inst, init_r, init_l in eval_cached:
            ep = rollout_mlp_episode(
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


def train_mlp_reallocator(
    cfg: GATReallocConfig,
    router: ClusterRouter,
    eval_instances: list[MATSPInstance],
    out_dir: Path | None = None,
    log=print,
    init_checkpoint: str | Path | None = None,
) -> MLPReallocator:
    device = resolve_device(cfg.device, log=log)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if init_checkpoint is not None:
        model = load_mlp_reallocator(init_checkpoint, device)
        log(f"warm-starting MLPReallocator from {init_checkpoint}")
    else:
        model = MLPReallocator(hidden=cfg.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.iters, 1), eta_min=0.1 * cfg.lr)
        if cfg.lr_decay
        else None
    )
    n_params = sum(p.numel() for p in model.parameters())
    log(
        f"training MLPReallocator algo={cfg.algo} mode={cfg.mode} layout={cfg.layout} "
        f"router={router.name} device={device} params={n_params:,}"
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
                inst = random_matsp_instance(
                    rng, num_agents=cfg.num_agents, n_lo=cfg.n_lo, n_hi=cfg.n_hi, layout=cfg.layout
                )
                init_r, init_l = precompute_initial_routes(inst, router)
                grp = [
                    rollout_mlp_episode(
                        inst, router, model, device, cfg, greedy=False,
                        initial_routes=init_r, initial_lengths=init_l,
                    )
                    for _ in range(cfg.rollouts_per_inst)
                ]
                inst_groups.append(grp)
                flat_eps.extend(grp)

            ent_c = scheduled_entropy(cfg, it)
            if cfg.algo == "reinforce":
                stats = reinforce_update_mlp(model, opt, inst_groups, cfg, ent_c, device)
            else:
                stats = ppo_update_mlp(model, opt, flat_eps, cfg, ent_c, device)
            if sched is not None:
                sched.step()

            if it % cfg.eval_every == 0:
                tr_r = float(np.mean([e["ratio"] for e in flat_eps]))
                ev = evaluate_mlp_instances(model, eval_cached, router, cfg, device)
                tag = ""
                if ev["rl_over_init"] < best_eval:
                    best_eval = ev["rl_over_init"]
                    if out_dir:
                        save_mlp_reallocator(out_dir / "best_model.pt", model)
                    tag = " *best*"
                kl_s = f" | kl {stats['approx_kl']:.4f}" if cfg.algo == "ppo" else ""
                log(
                    f"it {it:4d} | train/init {tr_r:.4f} | eval RL/init {ev['rl_over_init']:.4f}{tag} "
                    f"(greedy {ev['greedy_over_init']:.4f}) | moves {ev['mean_moves']:.1f} "
                    f"| ent {stats['entropy']:.2f}{kl_s} | {time.time() - t0:.0f}s"
                )
                if writer:
                    writer.writerow([
                        it, tr_r, ev["rl_over_init"], ev["greedy_over_init"],
                        ev["mean_moves"], stats["policy"], stats["value"], stats["entropy"],
                        stats["approx_kl"], stats["clip_frac"],
                    ])
                    f.flush()
    finally:
        if f is not None:
            f.close()
    if out_dir:
        save_mlp_reallocator(out_dir / "model.pt", model)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["gat", "mlp"], default="gat")
    ap.add_argument("--algo", choices=["reinforce", "ppo"], default="ppo")
    ap.add_argument("--mode", choices=["sweep", "single_step"], default="sweep")
    ap.add_argument("--layout", choices=list(VALID_LAYOUTS), default="mixed")
    ap.add_argument("--router", default="nn", help="'nn', '2opt', or path to GATv2/MLP intra-cluster .pt")
    ap.add_argument("--eval-data", default="data_matsp/d657/run1")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--gat-layers", type=int, default=3)
    ap.add_argument("--gat-heads", type=int, default=4)
    ap.add_argument("--k-local", type=int, default=12)
    ap.add_argument("--k-global", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--fairness-weight", type=float, default=0.0)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--insts-per-iter", type=int, default=2)
    ap.add_argument("--n-lo", type=int, default=120)
    ap.add_argument("--n-hi", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--target-kl", type=float, default=0.005)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="optional checkpoint .pt to warm-start from")
    ap.add_argument("--out", default="checkpoints/realloc_gat")
    a = ap.parse_args()

    dev = resolve_device(a.device)
    router = make_router(a.router, device=dev)
    eval_path = Path(a.eval_data)
    if (eval_path / "meta.json").exists():
        eval_insts = [load_matsp_instance(eval_path)]
    else:
        eval_insts = [load_matsp_instance(p) for p in sorted(eval_path.glob("run*"))[:3]]

    cfg = GATReallocConfig(
        arch=a.arch, algo=a.algo, mode=a.mode, layout=a.layout,
        max_steps=a.max_steps, fairness_weight=a.fairness_weight,
        hidden=a.hidden, gat_layers=a.gat_layers, gat_heads=a.gat_heads,
        k_local=a.k_local, k_global=a.k_global,
        rollouts_per_inst=a.rollouts, insts_per_iter=a.insts_per_iter,
        n_lo=a.n_lo, n_hi=a.n_hi, lr=a.lr, target_kl=a.target_kl,
        iters=a.iters, eval_every=a.eval_every,
        device=a.device, seed=a.seed,
    )
    if a.arch == "mlp":
        train_mlp_reallocator(cfg, router, eval_insts, Path(a.out), init_checkpoint=a.init)
    else:
        train_gat_reallocator(cfg, router, eval_insts, Path(a.out), init_checkpoint=a.init)


if __name__ == "__main__":
    main()
