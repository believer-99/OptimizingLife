"""Generate architecture diagrams, workflow diagrams, and benchmark figures for MATSP reallocation."""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from mtp_rl.matsp_data import load_matsp_instance, random_matsp_instance
from mtp_rl.matsp_env import precompute_initial_routes
from mtp_rl.routers import make_router


ROOT = Path(__file__).resolve().parents[2]
RL_DIR = ROOT / "rl"
OUT_DIR = ROOT / "results" / "MATSP_Reallocation"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "figure.dpi": 200,
    "savefig.dpi": 300,
})


def _box(ax, x, y, w, h, text, fc="#E8F0FE", ec="#1A73E8", lw=1.4, fontsize=9, bold_first=True, text_color="#1A202C", pad=0.006):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.014",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(
            x + w / 2, y + h * 0.67, lines[0],
            ha="center", va="center", fontsize=fontsize + 0.5,
            fontweight="bold", color=text_color, zorder=4,
        )
        ax.text(
            x + w / 2, y + h * 0.30, "\n".join(lines[1:]),
            ha="center", va="center", fontsize=fontsize - 0.6,
            color="#334155", zorder=4, linespacing=1.22,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold_first else "normal",
            color=text_color, zorder=4, linespacing=1.22,
        )


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.6, rad=0.0, label=None, lx=0.0, ly=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 + lx
        my = (y1 + y2) / 2 + ly
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=7.8,
            color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )


def plot_fig1_workflow():
    """End-to-end MATSP Shared-City Reallocation Workflow diagram."""
    fig, ax = plt.subplots(figsize=(13.0, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.955,
        "End-to-End MATSP Shared-City Reallocation Pipeline (Go FCM Export + Python DRL / GATv2)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#184480",
    )

    # Stage 1: Go / Synthetic FCM
    stage1 = FancyBboxPatch((0.015, 0.42), 0.21, 0.47, boxstyle="round,pad=0.01,rounding_size=0.02",
                            fc="#F0FDF4", ec="#2E7D32", lw=1.4, ls="--", zorder=1)
    ax.add_patch(stage1)
    ax.text(0.12, 0.865, "Stage 1: Partitioning", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#2E7D32")
    _box(ax, 0.03, 0.67, 0.18, 0.145, "TSPLIB / Synthetic Coords\nd657, pr1002, rl1889, pcb3038\n(or Clustered / Grid / Band)",
         fc="#DCFCE7", ec="#2E7D32", fontsize=8.3)
    _box(ax, 0.03, 0.45, 0.18, 0.165, "Fuzzy C-Means (m = 3.0)\nM = 10 Agents + Centroids\nShared Cities: u >= 0.8 * max(u)",
         fc="#BBF7D0", ec="#15803D", fontsize=8.3)
    _arrow(ax, 0.12, 0.67, 0.12, 0.618, color="#15803D")

    # Stage 2: Initial Neural Routing
    stage2 = FancyBboxPatch((0.25, 0.42), 0.20, 0.47, boxstyle="round,pad=0.01,rounding_size=0.02",
                            fc="#EFF6FF", ec="#1D4ED8", lw=1.4, ls="--", zorder=1)
    ax.add_patch(stage2)
    ax.text(0.35, 0.865, "Stage 2: Initial Routing", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1D4ED8")
    _box(ax, 0.265, 0.65, 0.17, 0.165, "Pluggable Intra-Cluster Router\nMLP PPO v2  |  GATv2 PPO\n(or NN / 2-opt Proxy)",
         fc="#DBEAFE", ec="#1D4ED8", fontsize=8.3)
    _box(ax, 0.265, 0.45, 0.17, 0.15, "Initial M = 10 Tours\nL_init = sum_m L(R_m)\nBaseline FCM Cost",
         fc="#BFDBFE", ec="#1E40AF", fontsize=8.3)
    _arrow(ax, 0.21, 0.53, 0.265, 0.72, color="#1E3A8A", rad=-0.12, label="meta.json", ly=0.04)
    _arrow(ax, 0.35, 0.65, 0.35, 0.602, color="#1D4ED8")

    # Stage 3: Sequential Shared-City Reallocation MDP
    stage3 = FancyBboxPatch((0.475, 0.14), 0.34, 0.75, boxstyle="round,pad=0.01,rounding_size=0.02",
                            fc="#FAF5FF", ec="#7E22CE", lw=1.5, ls="--", zorder=1)
    ax.add_patch(stage3)
    ax.text(0.645, 0.865, "Stage 3: Shared-City Reallocation Sweep (t = 1..max_steps)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#6B21A8")
    _box(ax, 0.495, 0.67, 0.30, 0.15, "Candidate Boundary Moves (P moves)\nFor each unmoved shared city c (a_from -> a_to):\nExact Removal d_rem & Cheapest Insertion d_ins\n16 Scale-Free Move Feats + 7 Global Feats",
         fc="#F3E8FF", ec="#7E22CE", fontsize=8.0)
    _box(ax, 0.495, 0.44, 0.30, 0.165, "Learned Reallocation Policy\nMLPReallocator (59k, PPO)  OR\nMultiViewGATReallocator (1.19M, PPO / REINFORCE)\nOutputs: P(STOP) and P(move_1 .. move_P)",
         fc="#E9D5FF", ec="#6B21A8", fontsize=8.0)
    _box(ax, 0.495, 0.175, 0.30, 0.17, "Fast Proxy Tour Update (O(n) / move)\nMove c from a_from to a_to via cheapest insertion\nMark {a_from, a_to} as DIRTY; lock c as MOVED\nReward r_t = -(Obj_t - Obj_{t-1})",
         fc="#FEF3C7", ec="#B45309", fontsize=8.0)

    _arrow(ax, 0.435, 0.525, 0.495, 0.74, color="#6B21A8", rad=-0.08)
    _arrow(ax, 0.645, 0.67, 0.645, 0.608, color="#6B21A8")
    _arrow(ax, 0.645, 0.44, 0.645, 0.348, color="#B45309", label="Action a_t in {1..P}", lx=0.075)
    _arrow(ax, 0.795, 0.255, 0.795, 0.74, color="#7E22CE", rad=0.18, label="Next step\nt < max", lx=0.012, ly=-0.12, ls="--")

    # Stage 4: Final Neural Re-routing & Output
    stage4 = FancyBboxPatch((0.835, 0.25), 0.15, 0.64, boxstyle="round,pad=0.01,rounding_size=0.02",
                            fc="#FFF1F2", ec="#BE123C", lw=1.4, ls="--", zorder=1)
    ax.add_patch(stage4)
    ax.text(0.91, 0.865, "Stage 4: Finalize", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#BE123C")
    _box(ax, 0.848, 0.61, 0.124, 0.20, "Re-Route Dirty\nClusters Once\nSame Neural\nRouter\n(No k-opt)",
         fc="#FFE4E6", ec="#BE123C", fontsize=8.1)
    _box(ax, 0.848, 0.30, 0.124, 0.22, "Final MATSP\nRoutes & Cost\nBest of Greedy\n+ 8 Sweeps\nSaved to JSON",
         fc="#FECDD3", ec="#9F1239", fontsize=8.1)

    _arrow(ax, 0.795, 0.52, 0.848, 0.71, color="#BE123C", rad=-0.12, label="STOP or\nt = max", lx=0.0, ly=0.045)
    _arrow(ax, 0.91, 0.61, 0.91, 0.522, color="#BE123C")

    # Bottom note banner
    _box(ax, 0.015, 0.025, 0.435, 0.28,
         "Why Sweep Mode Is Fast & Exact at Termination\n"
         "• During the sweep (t = 1..max_steps), exact removal + cheapest insertion\n"
         "  evaluates all P candidate moves in milliseconds (no neural re-routing per move).\n"
         "• Once the policy emits STOP (or hits max_steps), every modified cluster is\n"
         "  re-routed once with the true neural router, adding the true terminal delta\n"
         "  to the RL reward so the policy learns to account for true routing geometry.",
         fc="#F8FAFC", ec="#64748B", lw=1.0, fontsize=7.9, text_color="#1E293B")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig1_system_workflow.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_architectures():
    """Side-by-side architecture comparison: MLPReallocator vs MultiViewGATReallocator."""
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.965,
        "Core Reallocator Architectures: Tabular MLPReallocator vs. Multi-View GATv2 Reallocator",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#184480",
    )

    # LEFT PANEL: MLPReallocator
    left = FancyBboxPatch((0.015, 0.03), 0.34, 0.89, boxstyle="round,pad=0.01,rounding_size=0.02",
                          fc="#F0F9FF", ec="#0284C7", lw=1.6, zorder=1)
    ax.add_patch(left)
    ax.text(0.185, 0.89, "A. MLPReallocator (59,139 params)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#0369A1")
    ax.text(0.185, 0.855, "Fast per-move counterfactual feature scorer (DRL-MATSP)", ha="center", va="center",
            fontsize=8.2, color="#475569", style="italic")

    _box(ax, 0.032, 0.715, 0.305, 0.11, "Inputs (Scale-Free, asinh Compressed)\nMove Features M: (P, 16)  |  Global State g: (7,)\nd_rem, d_ins, d_net, load/size ratios, u_to/u_from",
         fc="#E0F2FE", ec="#0284C7", fontsize=7.8)
    _box(ax, 0.032, 0.515, 0.142, 0.145, "Move Actor MLP\nLinear(23->128)\nTanh -> 128 -> Tanh\nLinear(128->1)",
         fc="#BAE6FD", ec="#0369A1", fontsize=7.5)
    _box(ax, 0.195, 0.515, 0.142, 0.145, "Mean Pool(M)\n+ Global g (23,)\nShared Context\nfor STOP & V(s)",
         fc="#DBEAFE", ec="#1D4ED8", fontsize=7.5)
    _box(ax, 0.032, 0.31, 0.142, 0.14, "Move Logits\n(P,) scores\nIndependent per\ncandidate move",
         fc="#7DD3FC", ec="#0369A1", fontsize=7.6)
    _box(ax, 0.195, 0.355, 0.142, 0.105, "STOP Head MLP\n23->128->128->1\nLogit a_0 (1,)",
         fc="#FDE68A", ec="#B45309", fontsize=7.4)
    _box(ax, 0.195, 0.21, 0.142, 0.105, "Critic MLP V(s)\n23->128->128->1\nScalar Value",
         fc="#FECDD3", ec="#BE123C", fontsize=7.4)
    _box(ax, 0.032, 0.055, 0.305, 0.115, "Categorical Policy: Softmax([STOP, move_1..move_P])\nStrength: Compact, fast PPO convergence\nLimitation: No multi-hop graph / boundary context",
         fc="#FFFFFF", ec="#0284C7", fontsize=7.6)

    _arrow(ax, 0.103, 0.71, 0.103, 0.665, color="#0369A1")
    _arrow(ax, 0.266, 0.71, 0.266, 0.665, color="#1D4ED8")
    _arrow(ax, 0.103, 0.51, 0.103, 0.456, color="#0369A1")
    _arrow(ax, 0.266, 0.51, 0.266, 0.466, color="#B45309")
    _arrow(ax, 0.340, 0.54, 0.340, 0.265, color="#BE123C", rad=-0.22)
    _arrow(ax, 0.103, 0.304, 0.145, 0.176, color="#0369A1")
    _arrow(ax, 0.195, 0.385, 0.175, 0.176, color="#B45309", rad=0.15)

    # RIGHT PANEL: MultiViewGATReallocator
    right = FancyBboxPatch((0.375, 0.03), 0.61, 0.89, boxstyle="round,pad=0.01,rounding_size=0.02",
                           fc="#FAF5FF", ec="#7E22CE", lw=1.6, zorder=1)
    ax.add_patch(right)
    ax.text(0.68, 0.89, "B. MultiViewGATReallocator (1,189,764 params — Park et al. 2026 Inspired)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#6B21A8")
    ax.text(0.68, 0.855, "Sparse Dual-View GATv2 City Encoder + Cluster Supernode Transformer + QK-Norm Cross-Attention",
            ha="center", va="center", fontsize=8.2, color="#475569", style="italic")

    # Multi-view graph input
    _box(ax, 0.392, 0.72, 0.26, 0.105, "Multi-View Sparse Graph (Encoded ONCE)\nNode Feats (N, 7): coords, dist-to-cent, shared flag\nEdge Feats (E, 5): d/scale, dx, dy, same-cluster",
         fc="#F3E8FF", ec="#7E22CE", fontsize=7.45)
    _box(ax, 0.672, 0.72, 0.295, 0.105, "Dynamic Step State (Recomputed each step t)\nCluster Feats (M=10, 6) + Dynamic Owner Map\nCandidate Move Feats (P, 16) + Global Feats (7,)",
         fc="#FEF3C7", ec="#B45309", fontsize=7.45)

    # Dual GATv2 branches
    _box(ax, 0.392, 0.56, 0.122, 0.125, "Local GATv2\nIntra-Cluster\nk_local = 12\n3 Layers, 4 Heads",
         fc="#DCFCE7", ec="#15803D", fontsize=7.4)
    _box(ax, 0.530, 0.56, 0.122, 0.125, "Global GATv2\nCross-Boundary\nk_global = 16\n3 Layers, 4 Heads",
         fc="#DBEAFE", ec="#1D4ED8", fontsize=7.4)
    _box(ax, 0.392, 0.425, 0.26, 0.098, "Per-Layer Fusion + LayerNorm\nh_fused = Norm(Linear([h_loc, h_glob]) + h)\nRich City Embeddings H_city: (N, 128)",
         fc="#E9D5FF", ec="#6B21A8", fontsize=7.45)

    # Cluster supernodes
    _box(ax, 0.672, 0.535, 0.295, 0.145, "Cluster Supernode Self-Attention (M = 10)\nPool H_city per cluster -> Mean(H_m) + ClusterFeats\n2-Layer Multi-Head Self-Attention across all 10 Agents\nOutputs Global-Aware Agent Embeddings C: (10, 128)",
         fc="#FCE7F3", ec="#BE185D", fontsize=7.35)

    # Move scoring
    _box(ax, 0.392, 0.20, 0.365, 0.175, "QK-Norm Cross-Attention Move Scorer + Residual Skip\nQuery q = [C_from, C_to, g_emb]  |  Key k = [H_city[c], C_to - C_from, m_feat]\nattn_score = (LayerNorm(q) . LayerNorm(k)) / sqrt(d) * tanh_clip\nResidual Skip: skip_MLP([m_feat, g_feat]) -> Stabilizes Early Gradients\nMove Logit = attn_score + skip_logit   (P,)",
         fc="#EDE9FE", ec="#5B21B6", fontsize=7.35)

    _box(ax, 0.778, 0.315, 0.189, 0.105, "STOP Head\n[g_emb, Mean(C),\nMean(M)] -> 128 -> 1",
         fc="#FDE68A", ec="#B45309", fontsize=7.4)
    _box(ax, 0.778, 0.185, 0.189, 0.10, "Critic Head V(s)\nDetached Context\n-> Tanh MLP -> 1",
         fc="#FECDD3", ec="#BE123C", fontsize=7.4)

    _box(ax, 0.392, 0.055, 0.575, 0.095, "Categorical Policy: Softmax([STOP, move_1..move_P])  |  8-Fold Dihedral Symmetry Augmentation\nStrength: Captures 2-3 hop intra-cluster & cross-boundary topology + inter-agent load balance",
         fc="#FFFFFF", ec="#7E22CE", fontsize=7.6)

    _arrow(ax, 0.453, 0.715, 0.453, 0.692, color="#15803D")
    _arrow(ax, 0.591, 0.715, 0.591, 0.692, color="#1D4ED8")
    _arrow(ax, 0.453, 0.554, 0.485, 0.529, color="#15803D")
    _arrow(ax, 0.591, 0.554, 0.560, 0.529, color="#1D4ED8")
    _arrow(ax, 0.658, 0.48, 0.672, 0.585, color="#BE185D", rad=-0.12)
    _arrow(ax, 0.820, 0.715, 0.820, 0.686, color="#B45309")
    _arrow(ax, 0.522, 0.420, 0.522, 0.382, color="#5B21B6")
    _arrow(ax, 0.745, 0.530, 0.665, 0.382, color="#BE185D")
    _arrow(ax, 0.865, 0.530, 0.865, 0.426, color="#B45309")
    _arrow(ax, 0.968, 0.54, 0.968, 0.235, color="#BE123C", rad=-0.16)
    _arrow(ax, 0.575, 0.194, 0.575, 0.156, color="#5B21B6")
    _arrow(ax, 0.778, 0.355, 0.768, 0.156, color="#B45309", rad=0.14)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig2_architectures_mlp_vs_gatv2.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_synthetic_layouts():
    """4-panel showcase of synthetic coordinate geometries with FCM clusters and shared boundary cities."""
    layouts = [
        ("uniform", "Uniform Random\n(Legacy Baseline)"),
        ("gaussian", "Multi-Scale Dirichlet Gaussian\n(Mimics d657 / pr1002)"),
        ("grid", "Perturbed Multi-Block Grids\n(Mimics pcb3038 / VLSI)"),
        ("anisotropic", "Anisotropic Corridors & Bands\n(Mimics rl1889)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
    cmap = plt.get_cmap("tab10")
    for idx, (lay, title) in enumerate(layouts):
        ax = axes[idx]
        rng = np.random.default_rng(100 + idx)
        inst = random_matsp_instance(rng, num_agents=10, n_lo=260, n_hi=260, layout=lay)
        for m, cl in enumerate(inst.clusters):
            pts = inst.coords[cl]
            ax.scatter(pts[:, 0], pts[:, 1], s=14, color=cmap(m), alpha=0.72, edgecolors="none")
        sc_ids = list(inst.shared_cities.keys())
        sc_pts = inst.coords[sc_ids]
        ax.scatter(
            sc_pts[:, 0], sc_pts[:, 1], s=32, facecolors="none",
            edgecolors="#111111", linewidths=1.0, label=f"Shared ({len(sc_ids)})", zorder=5,
        )
        ax.scatter(
            inst.centroids[:, 0], inst.centroids[:, 1], s=55, marker="X",
            color="#DC2626", edgecolors="white", linewidths=0.6, zorder=6,
        )
        ax.set_title(f"{title}\n({len(sc_ids)} shared boundary cities)", fontsize=9.2, fontweight="bold", color="#184480")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markersize=6, label="Cluster Cities (10 FCM Agents)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=1.2, markersize=6.5, label="Shared Boundary Cities (u >= 0.8 max u)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#DC2626", markersize=8, label="FCM Cluster Centroids"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Synthetic Training Layout Diversity for Zero-Shot TSPLIB Generalization",
                 fontsize=11.8, fontweight="bold", color="#0F172A", y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(OUT_DIR / "fig3_synthetic_layouts.png", bbox_inches="tight")
    plt.close(fig)


def _read_csv_cols(path: Path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) if v not in ("nan", "") else np.nan for k, v in r.items()})
    return rows


def plot_fig4_training_curves():
    """Training progression & convergence curves across all reallocator variants."""
    mlp = _read_csv_cols(RL_DIR / "checkpoints/realloc_mlp_ppo/log.csv")
    gat1 = _read_csv_cols(RL_DIR / "checkpoints/realloc_gat_reinforce/log.csv")
    gat5 = _read_csv_cols(RL_DIR / "checkpoints/realloc_gat_reinforce_long/log.csv")

    # Optional controlled ablation logs (auto-included if present)
    def _opt_csv(rel: str):
        p = RL_DIR / "checkpoints" / rel
        return _read_csv_cols(p) if p.exists() and p.stat().st_size > 0 else []

    mlp_mix = _opt_csv("realloc_mlp_ppo_clustered/log.csv")
    gat_m_reinf = _opt_csv("realloc_gat_reinforce_clustered/log.csv")
    gat_m_reinf_ext = _opt_csv("realloc_gat_reinforce_clustered/ext_1/log.csv")
    gat_m_ppo = _opt_csv("realloc_gat_ppo_clustered/log.csv")

    # Concatenate GAT 1k + warm-started 4k onto a 0..5000 axis
    gat_it = [r["iter"] for r in gat1] + [1000.0 + r["iter"] for r in gat5]
    gat_ev = [r["eval_rl_over_init"] for r in gat1] + [r["eval_rl_over_init"] for r in gat5]
    gat_mv = [r["mean_moves"] for r in gat1] + [r["mean_moves"] for r in gat5]
    gat_ent = [r["entropy"] for r in gat1] + [r["entropy"] for r in gat5]

    mlp_it = [r["iter"] for r in mlp]
    mlp_ev = [r["eval_rl_over_init"] for r in mlp]
    mlp_mv = [r["mean_moves"] for r in mlp]
    mlp_ent = [r["entropy"] for r in mlp]

    series = [
        ("MLP Legacy PPO (1k)", mlp_it, mlp_ev, mlp_mv, mlp_ent, "#0284C7", "o", "--", 1.7),
        ("GATv2 Legacy REINF (1k+4k)", gat_it, gat_ev, gat_mv, gat_ent, "#7C3AED", "s", "-", 1.9),
    ]
    if mlp_mix:
        series.append((
            "MLP Mixed-PPO (800)",
            [r["iter"] for r in mlp_mix],
            [r["eval_rl_over_init"] for r in mlp_mix],
            [r["mean_moves"] for r in mlp_mix],
            [r["entropy"] for r in mlp_mix],
            "#0D9488", "^", "-", 1.8,
        ))
    if gat_m_reinf:
        base_off = gat_m_reinf[-1]["iter"]
        gmr_it = [r["iter"] for r in gat_m_reinf] + [base_off + r["iter"] for r in gat_m_reinf_ext]
        gmr_ev = [r["eval_rl_over_init"] for r in gat_m_reinf] + [r["eval_rl_over_init"] for r in gat_m_reinf_ext]
        gmr_mv = [r["mean_moves"] for r in gat_m_reinf] + [r["mean_moves"] for r in gat_m_reinf_ext]
        gmr_ent = [r["entropy"] for r in gat_m_reinf] + [r["entropy"] for r in gat_m_reinf_ext]
        series.append(("GATv2 Mixed-REINF (2.5k+0.5k)", gmr_it, gmr_ev, gmr_mv, gmr_ent, "#D97706", "D", "-", 1.9))
    if gat_m_ppo:
        series.append((
            "GATv2 Mixed-PPO (1.2k)",
            [r["iter"] for r in gat_m_ppo],
            [r["eval_rl_over_init"] for r in gat_m_ppo],
            [r["mean_moves"] for r in gat_m_ppo],
            [r["entropy"] for r in gat_m_ppo],
            "#15803D", "P", "-", 2.2,
        ))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel A: Eval RL/Init (Primary Convergence Metric)
    ax = axes[0]
    for label, xs, evs, _, _, col, mk, ls, lw in series:
        ax.plot(xs, evs, color=col, lw=lw, ls=ls, marker=mk, ms=2.8, markevery=max(1, len(xs) // 12), label=label)
    ax.axhline(0.9853, color="#64748B", ls="--", lw=1.0, alpha=0.65, label="Greedy-Heur (d657/run1: 0.9853)")
    ax.axhline(0.9806, color="#DC2626", ls=":", lw=1.2, alpha=0.85, label="Greedy-Heur (d657 3-run: 0.9806)")
    ax.set_ylim(0.970, 1.003)
    ax.set_title("Primary Metric: Held-Out Eval (RL / Init)", fontsize=9.8, fontweight="bold", color="#184480")
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Tour Length Ratio (lower = better)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=6.7, loc="upper right")

    # Panel B: Mean Moves
    ax = axes[1]
    for label, xs, _, mvs, _, col, mk, ls, lw in series:
        ax.plot(xs, mvs, color=col, lw=lw, ls=ls, marker=mk, ms=2.8, markevery=max(1, len(xs) // 12), label=label)
    ax.set_title("Eval Shared-City Moves Taken", fontsize=9.8, fontweight="bold", color="#184480")
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Mean Moves per Episode")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=6.9, loc="lower right")

    # Panel C: Policy Entropy
    ax = axes[2]
    for label, xs, _, _, ents, col, mk, ls, lw in series:
        ax.plot(xs, ents, color=col, lw=lw, ls=ls, marker=mk, ms=2.8, markevery=max(1, len(xs) // 12), label=label)
    ax.set_title("Policy Entropy Annealing", fontsize=9.8, fontweight="bold", color="#184480")
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Action Entropy (nats)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=6.9, loc="upper right")

    fig.suptitle("Reallocator Training & Convergence Dynamics Across All Variants (Legacy vs. Mixed Layouts, REINFORCE vs. PPO)",
                 fontsize=11.2, fontweight="bold", color="#0F172A", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def _load_aco_mean(folder: str, fname: str, insts: list[str]) -> dict[str, float]:
    out = {}
    with open(ROOT / "results/ACO_results" / folder / fname) as f:
        for r in csv.DictReader(f):
            k = r["InstanceName"].replace(".tsp", "")
            if k in insts:
                out[k] = float(r["BestRouteLength_Mean"])
    return out


def _load_rl_mean(path: Path, insts: list[str]) -> dict[str, float] | None:
    if not path.exists():
        return None
    d = defaultdict(list)
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+)/run(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line.strip())
            if m:
                d[m.group(1)].append(float(m.group(5)))
    if not all(len(d[k]) >= 10 for k in insts):
        return None
    return {k: float(np.mean(d[k])) for k in insts}


def plot_fig5_benchmark_comparison():
    """Full comparison bar chart normalized to DirectionAware+KOPt, auto-including completed ablations."""
    insts = ["d657", "pr1002", "rl1889", "pcb3038"]
    methods = [
        ("Orig ACO + SC", _load_aco_mean("OriginalPheromoneTransferWithSharedCities", "results_summary_Original.csv", insts), "#94A3B8"),
        ("ModPT + Corr tau0", _load_aco_mean("ModifiedPheromoneTransferWithCorrectedTaU0", "results_summary_ProposedPheromoneTransfer.csv", insts), "#CBD5E1"),
        ("DirAware Latest (ACO)", _load_aco_mean("DirectionAwareProposedPheromoneTransferLatest", "results_summary_ProposedPheromoneTransfer.csv", insts), "#F59E0B"),
        ("DirAware + K-opt", _load_aco_mean("DirectionAware+KOPt", "results_summary_ProposedPheromoneTransfer.csv", insts), "#DC2626"),
        ("MLP MATSP (ms=40)", _load_rl_mean(RL_DIR / "checkpoints/realloc_mlp_ppo/eval.log", insts), "#0284C7"),
        ("GATv2 1k (ms=40)", _load_rl_mean(RL_DIR / "checkpoints/realloc_gat_reinforce/eval.log", insts), "#A78BFA"),
        ("GATv2 5k (ms=80)", _load_rl_mean(RL_DIR / "checkpoints/realloc_gat_reinforce_long/eval_ms80.log", insts), "#6D28D9"),
    ]
    # Auto-append completed controlled ablation runs if present
    optional_runs = [
        ("MLP Mixed-PPO (ms=80)", RL_DIR / "checkpoints/realloc_mlp_ppo_clustered/eval_ms80.log", "#0D9488"),
        ("GATv2 Mixed-REINF (ms=80)", RL_DIR / "checkpoints/realloc_gat_reinforce_clustered/eval_ms80.log", "#9333EA"),
        ("GATv2 Mixed-PPO (ms=80)", RL_DIR / "checkpoints/realloc_gat_ppo_clustered/eval_ms80.log", "#15803D"),
    ]
    extra_zoom = []
    for label, path, col in optional_runs:
        vals = _load_rl_mean(path, insts)
        if vals is not None:
            methods.append((label, vals, col))
            extra_zoom.append((label, vals, col))

    ref = methods[3][1]  # DirectionAware + K-opt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9), gridspec_kw={"width_ratios": [1.55, 1.05]})

    x = np.arange(len(insts))
    n_m = len(methods)
    w = min(0.115, 0.84 / n_m)
    for idx, (label, vals, col) in enumerate(methods):
        ratios = [vals[i] / ref[i] for i in insts]
        offset = (idx - (n_m - 1) / 2) * w
        bars = ax1.bar(x + offset, ratios, width=w * 0.92, label=label, color=col, edgecolor="#1E293B", linewidth=0.4)
        if idx in (2, 4, n_m - 1):
            for b, r in zip(bars, ratios):
                ax1.text(b.get_x() + b.get_width() / 2, r + 0.004, f"{r:.3f}",
                         ha="center", va="bottom", fontsize=6.2, rotation=90, color="#1E293B", fontweight="bold")

    ax1.axhline(1.0, color="#DC2626", ls="--", lw=1.1, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["d657\n(657 cities)", "pr1002\n(1,002 cities)", "rl1889\n(1,889 cities)", "pcb3038\n(3,038 cities)"], fontsize=9)
    ax1.set_ylim(0.95, 1.22)
    ax1.set_ylabel("Mean Tour Length Relative to DirAware+K-opt (1.00 = tie)", fontsize=9)
    ax1.set_title(f"A. Full {n_m}-Method Comparison Across TSPLIB Benchmarks", fontsize=10.2, fontweight="bold", color="#184480")
    ax1.grid(axis="y", alpha=0.28)
    ax1.legend(fontsize=6.9, ncol=2, loc="upper left")

    # Panel B: Zoomed head-to-head (% vs DirAware+K-opt)
    zoom_methods = [
        ("MLP MATSP (ms=40)", methods[4][1], "#0284C7"),
        ("GATv2 5k (ms=80)", methods[6][1], "#6D28D9"),
    ] + extra_zoom
    if not extra_zoom:
        zoom_methods.insert(1, ("GATv2 1k (ms=40)", methods[5][1], "#A78BFA"))

    n_z = len(zoom_methods)
    wz = min(0.24, 0.80 / n_z)
    all_pcts = []
    for idx, (label, vals, col) in enumerate(zoom_methods):
        pct = [(vals[i] - ref[i]) / ref[i] * 100.0 for i in insts]
        all_pcts.extend(pct)
        offset = (idx - (n_z - 1) / 2) * wz
        bars = ax2.bar(x + offset, pct, width=wz * 0.90, label=label, color=col, edgecolor="#1E293B", linewidth=0.5)
        for b, p in zip(bars, pct):
            va = "top" if p < 0 else "bottom"
            dy = -0.04 if p < 0 else 0.03
            ax2.text(b.get_x() + b.get_width() / 2, p + dy, f"{p:+.2f}%",
                     ha="center", va=va, fontsize=6.4, fontweight="bold", color="#1E293B")

    ax2.axhline(0.0, color="#DC2626", ls="--", lw=1.2, label="DirAware + K-opt (0.00%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(insts, fontsize=9)
    lo_y = min(min(all_pcts) - 0.35, -1.35)
    hi_y = max(max(all_pcts) + 0.30, 0.55)
    ax2.set_ylim(lo_y, hi_y)
    ax2.set_ylabel("% Difference vs. DirAware + K-opt (negative = better)", fontsize=9)
    ax2.set_title("B. Zoom: Pure Neural MATSP vs. DirAware + K-opt", fontsize=10.2, fontweight="bold", color="#184480")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(fontsize=7.0, loc="lower right")

    fig.suptitle("Pure-Neural MATSP Reallocation (No K-opt) Matches & Beats ACO + Direction-Aware + K-opt",
                 fontsize=11.6, fontweight="bold", color="#0F172A", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_benchmark_comparison_6way.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_max_steps_ablation():
    """4-panel max_steps sensitivity plot (40/80/120/200) for MLP vs GATv2."""
    # Exact measurements from scratch/max_steps_ablation.log (run1 per instance)
    steps = [40, 80, 120, 200]
    data = {
        "d657": {
            "init_m": 54102, "mlp": [52931, 52931, 52931, 52931], "mlp_mv": [34, 34, 34, 34],
            "init_g": 54248, "gat": [53270, 53266, 53266, 53266], "gat_mv": [9, 10, 10, 10],
            "shared": 125,
        },
        "pr1002": {
            "init_m": 288053, "mlp": [284643, 284946, 284946, 285058], "mlp_mv": [17, 27, 27, 36],
            "init_g": 285966, "gat": [284212, 283608, 283608, 283608], "gat_mv": [11, 31, 31, 31],
            "shared": 147,
        },
        "rl1889": {
            "init_m": 367631, "mlp": [356992, 356821, 356980, 356944], "mlp_mv": [40, 46, 71, 51],
            "init_g": 367224, "gat": [356084, 356084, 355826, 355826], "gat_mv": [39, 39, 42, 42],
            "shared": 345,
        },
        "pcb3038": {
            "init_m": 151541, "mlp": [149551, 149332, 149189, 149186], "mlp_mv": [40, 80, 120, 104],
            "init_g": 151887, "gat": [149445, 149578, 149578, 149578], "gat_mv": [39, 41, 41, 41],
            "shared": 564,
        },
    }

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8))
    for ax, inst in zip(axes, ["d657", "pr1002", "rl1889", "pcb3038"]):
        d = data[inst]
        ax.plot(steps, d["mlp"], color="#0284C7", lw=2.2, marker="o", ms=6, label="MLP Reallocator")
        ax.plot(steps, d["gat"], color="#7C3AED", lw=2.2, marker="s", ms=6, label="GATv2 1k Reallocator")
        for s, y, mv in zip(steps, d["mlp"], d["mlp_mv"]):
            ax.annotate(f"{mv}m", (s, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7.0, color="#0369A1", fontweight="bold")
        for s, y, mv in zip(steps, d["gat"], d["gat_mv"]):
            ax.annotate(f"{mv}m", (s, y), textcoords="offset points", xytext=(0, -12),
                        ha="center", fontsize=7.0, color="#6D28D9", fontweight="bold")
        ax.set_title(f"{inst} (~{d['shared']} shared cities)", fontsize=9.8, fontweight="bold", color="#184480")
        ax.set_xticks(steps)
        ax.set_xlabel("max_steps Cap")
        if inst == "d657":
            ax.set_ylabel("Total Tour Length (run1)")
        ax.grid(alpha=0.28)
        lo = min(min(d["mlp"]), min(d["gat"]))
        hi = max(max(d["mlp"]), max(d["gat"]))
        pad = max((hi - lo) * 0.35, lo * 0.002)
        ax.set_ylim(lo - pad, hi + pad)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Effect of max_steps Budget on Tour Length & Executed Moves (run1 Ablation)",
                 fontsize=11.6, fontweight="bold", color="#0F172A", y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(OUT_DIR / "fig6_max_steps_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_before_after_d657():
    """Real before-vs-after spatial tour visualization on d657/run1 using saved extended GATv2 routes."""
    run_dir = RL_DIR / "data_matsp/d657/run1"
    inst = load_matsp_instance(run_dir)
    saved = json.loads((run_dir / "routes_realloc_gat_long.json").read_text())

    # Recompute initial GATv2 routes on CPU (fast for d657)
    router = make_router(str(RL_DIR / "checkpoints/gat_ppo_gpu/best_model.pt"), device="cpu")
    init_routes, init_lens = precompute_initial_routes(inst, router)
    final_routes = [c["route"] for c in sorted(saved["clusters"], key=lambda x: x["cluster"])]

    # Identify moved cities
    init_owner = {}
    for m, r in enumerate(init_routes):
        for c in r:
            init_owner[c] = m
    final_owner = {}
    for m, r in enumerate(final_routes):
        for c in r:
            final_owner[c] = m
    moved = [c for c in range(inst.num_cities) if init_owner[c] != final_owner[c]]

    cmap = plt.get_cmap("tab10")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8))

    for ax, routes, title, total in [
        (ax1, init_routes, "Before Reallocation: Initial FCM Clusters + GATv2 Router", float(init_lens.sum())),
        (ax2, final_routes, f"After Extended GATv2 Reallocation ({len(moved)} Shared Cities Moved)", float(saved["rl_total"])),
    ]:
        for m, r in enumerate(routes):
            pts = inst.coords[r + [r[0]]]
            ax.plot(pts[:, 0], pts[:, 1], color=cmap(m), lw=1.15, alpha=0.85, zorder=2)
            ax.scatter(inst.coords[r, 0], inst.coords[r, 1], s=10, color=cmap(m), alpha=0.8, zorder=3)
        # Highlight moved shared cities
        m_pts = inst.coords[moved]
        ax.scatter(
            m_pts[:, 0], m_pts[:, 1], s=58, facecolors="#FACC15", edgecolors="#111111",
            linewidths=1.1, marker="*", zorder=6, label=f"Reallocated Shared Cities ({len(moved)})",
        )
        ax.set_title(f"{title}\nTotal Tour Length = {total:,.0f}", fontsize=10.2, fontweight="bold", color="#184480")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")
        ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    diff = float(saved["rl_total"]) - float(init_lens.sum())
    pct = diff / float(init_lens.sum()) * 100.0
    fig.suptitle(
        f"Spatial Impact of Learned Shared-City Reallocation on d657/run1 (10 Agents): {diff:+,.0f} units ({pct:+.2f}%)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "fig7_d657_before_after_reallocation.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_workflow()
    print("saved fig1_system_workflow.png")
    plot_fig2_architectures()
    print("saved fig2_architectures_mlp_vs_gatv2.png")
    plot_fig3_synthetic_layouts()
    print("saved fig3_synthetic_layouts.png")
    plot_fig4_training_curves()
    print("saved fig4_training_curves.png")
    plot_fig5_benchmark_comparison()
    print("saved fig5_benchmark_comparison_6way.png")
    plot_fig6_max_steps_ablation()
    print("saved fig6_max_steps_ablation.png")
    plot_fig7_before_after_d657()
    print("saved fig7_d657_before_after_reallocation.png")


if __name__ == "__main__":
    main()
