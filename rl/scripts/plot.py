"""Generate organised PNG graphs for all DRL experiments into ../results/DRL_*."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mtp_rl.baselines import nn_lengths
from mtp_rl.data import load_instance
from mtp_rl.env import TSPEnv


def _read_log(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(path.open()))
    out = {}
    for k in rows[0]:
        out[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows], dtype=float)
    return out


def plot_training_curve(log_csv: Path, out_png: Path, title: str):
    if not log_csv.exists():
        return
    d = _read_log(log_csv)
    it = d["iter"]
    has_kl = "approx_kl" in d and np.isfinite(d["approx_kl"]).any()
    fig, axes = plt.subplots(1, 3 if has_kl else 2, figsize=(13 if has_kl else 10, 4))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.plot(it, d["eval_greedy_over_nn_best"], "o-", ms=3, lw=1.8, label="Eval Greedy / NN-best")
    ax.plot(it, d["mean_len_over_nn_mean"], "--", alpha=0.7, lw=1.3, label="Train Sampled / NN-mean")
    ax.axhline(1.0, color="gray", ls=":", lw=1, label="NN baseline (1.0)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Tour Length Ratio (lower is better)")
    ax.set_title("Performance vs Nearest-Neighbor")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(it, d["entropy"], color="tab:orange", lw=1.8, label="Policy Entropy")
    ax2 = ax.twinx()
    ax2.plot(it, d["value"], color="tab:green", ls="--", alpha=0.8, lw=1.3, label="Value Loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Entropy", color="tab:orange")
    ax2.set_ylabel("Value Loss", color="tab:green")
    ax.set_title("Exploration & Critic Loss")
    ax.grid(alpha=0.3)

    if has_kl:
        ax = axes[2]
        ax.plot(it, d["approx_kl"], color="tab:purple", lw=1.5, label="Approx KL")
        ax2 = ax.twinx()
        ax2.plot(it, d["clip_frac"], color="tab:red", ls="--", alpha=0.8, lw=1.3, label="Clip Fraction")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Approx KL", color="tab:purple")
        ax2.set_ylabel("Clip Fraction", color="tab:red")
        ax.set_title("PPO Stability Diagnostics")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_overlay(curves: list[tuple[str, Path]], out_png: Path, title: str | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle(title or "Training Progression: A2C v1 vs A2C v2 vs PPO v2 (d657 held-out eval)", fontsize=12, fontweight="bold")
    for label, p in curves:
        if not p.exists():
            continue
        d = _read_log(p)
        axes[0].plot(d["iter"], d["eval_greedy_over_nn_best"], lw=2, label=label)
        axes[1].plot(d["iter"], d["entropy"], lw=1.8, label=label)
    axes[0].axhline(1.0, color="gray", ls=":", lw=1, label="NN-best (1.0)")
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Eval Greedy / NN-best")
    axes[0].set_title("Held-out Tour Ratio (lower is better)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Iteration"); axes[1].set_ylabel("Entropy")
    axes[1].set_title("Policy Entropy"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_comparison_bars(summary_json: Path, out_png: Path):
    if not summary_json.exists():
        return
    data = json.loads(summary_json.read_text())
    instances = data["instances"]
    methods = data["methods"]  # dict: method_name -> list of ratios (len = len(instances))
    x = np.arange(len(instances))
    m = len(methods)
    w = 0.8 / max(m, 1)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (name, vals) in enumerate(methods.items()):
        offset = (i - (m - 1) / 2) * w
        bars = ax.bar(x + offset, vals, width=w, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(instances)
    ax.set_ylabel("Total Tour Length / NN-best (lower is better)")
    ax.set_ylim(0.80, max(max(v) for v in methods.values()) + 0.07)
    ax.set_title("Intra-Cluster Routing Comparison Across TSPLIB Instances (Mean over 3 FCM Runs)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_sample_tour(run_dir: Path, routes_file: str, out_png: Path, cluster_idx: int = 0, label: str = "RL"):
    rf = run_dir / routes_file
    if not rf.exists():
        return
    cl = load_instance(run_dir)[cluster_idx]
    # NN best tour
    env = TSPEnv(cl.dist, k=10).reset()
    zeros = np.zeros(env.b, dtype=np.int64)
    while not env.done:
        env.step(zeros)
    nn_lens = env.tour_lengths()
    nn_tour = env.tours[nn_lens.argmin()]
    nn_len = float(nn_lens.min())

    # RL tour (global ids -> local indices)
    rj = json.loads(rf.read_text())["clusters"][cluster_idx]
    id_to_local = {int(g): i for i, g in enumerate(cl.cities)}
    rl_tour = np.array([id_to_local[g] for g in rj["route"]], dtype=int)
    rl_len = float(rj["length"])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    fig.suptitle(f"{cl.instance} — Cluster {cl.cluster_id} ({cl.size} cities): Nearest-Neighbor vs {label}", fontsize=12, fontweight="bold")
    for ax, tour, l, title, col in [
        (axes[0], nn_tour, nn_len, f"Nearest-Neighbor Best (len = {nn_len:.1f})", "tab:gray"),
        (axes[1], rl_tour, rl_len, f"{label} (len = {rl_len:.1f}, {100*(rl_len/nn_len - 1):+.1f}%)", "tab:blue"),
    ]:
        pts = cl.coords[np.append(tour, tour[0])]
        ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=1.4, alpha=0.85)
        ax.scatter(cl.coords[:, 0], cl.coords[:, 1], s=18, color="black", zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results", help="root results folder")
    ap.add_argument("--summary", default="checkpoints/comparison_summary.json")
    a = ap.parse_args()
    res = Path(a.results)
    plot_training_curve(Path("checkpoints/single/log.csv"), res / "DRL_A2C_MLP_v1/a2c_v1_single_cluster_overfit.png", "A2C + MLP (v1) — Single Cluster Overfit (d657 c0)")
    plot_training_curve(Path("checkpoints/random/log.csv"), res / "DRL_A2C_MLP_v1/a2c_v1_random_training_curves.png", "A2C + MLP (v1) — Random-Cluster Training (3,000 iters)")
    plot_training_curve(Path("checkpoints/random_v2/log.csv"), res / "DRL_A2C_MLP_v2/a2c_v2_random_training_curves.png", "A2C + MLP (v2 Richer Features) — Random-Cluster Training (3,000 iters)")
    plot_training_curve(Path("checkpoints/ppo_v2/log.csv"), res / "DRL_PPO_MLP_v2/ppo_v2_random_training_curves.png", "PPO + MLP (v2 Richer Features, λ=1.0) — Random-Cluster Training (3,000 iters)")
    plot_overlay([
        ("A2C v1 (4+3 feats)", Path("checkpoints/random/log.csv")),
        ("A2C v2 (9+4 feats)", Path("checkpoints/random_v2/log.csv")),
        ("PPO v2 (9+4 feats, λ=1.0)", Path("checkpoints/ppo_v2/log.csv")),
    ], res / "DRL_Comparisons/learning_curves_v1_vs_v2_vs_ppo.png")
    plot_comparison_bars(Path(a.summary), res / "DRL_Comparisons/instance_comparison_bars.png")
    if (Path("data/d657/run1/routes_ppo_mlp_v2.json")).exists():
        plot_sample_tour(Path("data/d657/run1"), "routes_ppo_mlp_v2.json", res / "DRL_Comparisons/sample_cluster_tour_d657_ppo_v2.png", 0, "PPO v2")
    elif (Path("data/d657/run1/routes_a2c_mlp_v2.json")).exists():
        plot_sample_tour(Path("data/d657/run1"), "routes_a2c_mlp_v2.json", res / "DRL_Comparisons/sample_cluster_tour_d657_a2c_v2.png", 0, "A2C v2")

    # GATv2 plots
    if Path("checkpoints/gat_ppo_v2/log.csv").exists():
        plot_training_curve(
            Path("checkpoints/gat_ppo_v2/log.csv"),
            res / "GAT_PPO_v2/gat_ppo_v2_random_training_curves.png",
            "PPO + GATv2 (h=128, L=3, H=4, k_g=16) — Random-Cluster Training (2,000 iters, CPU)",
        )
        plot_overlay(
            [
                ("A2C v1 (MLP)", Path("checkpoints/random/log.csv")),
                ("A2C v2 (MLP)", Path("checkpoints/random_v2/log.csv")),
                ("PPO v2 (MLP)", Path("checkpoints/ppo_v2/log.csv")),
                ("PPO GATv2 (h=128, 2k CPU)", Path("checkpoints/gat_ppo_v2/log.csv")),
                ("REINFORCE GATv2 (h=64, 600 it)", Path("checkpoints/gat_reinforce_h64/log.csv")),
            ],
            res / "GAT_PPO_v2/learning_curves_mlp_vs_gat.png",
            title="Training Progression: MLP Baselines vs GATv2 (PPO & REINFORCE, d657 held-out eval)",
        )
        plot_comparison_bars(Path(a.summary), res / "GAT_PPO_v2/instance_comparison_bars_gat.png")
    if Path("checkpoints/gat_reinforce_h64/log.csv").exists():
        plot_training_curve(
            Path("checkpoints/gat_reinforce_h64/log.csv"),
            res / "GAT_PPO_v2/gat_reinforce_h64_training_curves.png",
            "REINFORCE + GATv2 (h=64, Greedy Baseline, Stabilized) — 600 iters (12.8 min CPU)",
        )
    if (Path("data/d657/run1/routes_gat.json")).exists():
        plot_sample_tour(
            Path("data/d657/run1"),
            "routes_gat.json",
            res / "GAT_PPO_v2/sample_cluster_tour_d657_gat_v2.png",
            0,
            "PPO GATv2",
        )
    if (Path("data/d657/run1/routes_gat_reinforce.json")).exists():
        plot_sample_tour(
            Path("data/d657/run1"),
            "routes_gat_reinforce.json",
            res / "GAT_PPO_v2/sample_cluster_tour_d657_gat_reinforce.png",
            0,
            "REINFORCE GATv2",
        )


if __name__ == "__main__":
    main()
