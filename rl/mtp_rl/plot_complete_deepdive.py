"""Generate 5 custom deep-dive technical visualizations for MATSP_Complete_Technical_DeepDive.pdf."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "MATSP_Complete_Guide"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
})

PRIMARY = "#184480"
ACCENT = "#2D73B9"
GREEN = "#15803D"
AMBER = "#B45309"
RED = "#B91C1C"
PURPLE = "#6D28D9"
SLATE = "#475569"


def fig_a_fcm_geometry():
    """Visualize FCM m=3.0 vs m=2.0 membership decay and the 0.8 * u_max shared-city band."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)

    # Panel 1: 2D Voronoi & 1.25x shared band between 3 centroids
    rng = np.random.default_rng(7)
    centroids = np.array([[2.0, 2.2], [7.5, 2.5], [4.8, 7.2]])
    gx, gy = np.meshgrid(np.linspace(0, 10, 280), np.linspace(0, 9.5, 280))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    dists = np.linalg.norm(pts[:, None, :] - centroids[None, :, :], axis=-1)
    safe_d = np.maximum(dists, 1e-6)
    inv = safe_d ** (-1.0)  # m=3.0 => 2/(m-1) = 1.0
    u = inv / inv.sum(axis=1, keepdims=True)
    u_sorted = np.sort(u, axis=1)
    is_shared = (u_sorted[:, -2] >= 0.8 * u_sorted[:, -1]).reshape(gx.shape)
    owner = np.argmin(dists, axis=1).reshape(gx.shape)

    cmap_bg = np.zeros((*gx.shape, 3))
    palette = [np.array([0.87, 0.92, 0.98]), np.array([0.88, 0.96, 0.90]), np.array([0.95, 0.90, 0.98])]
    for k in range(3):
        cmap_bg[owner == k] = palette[k]
    cmap_bg[is_shared] = np.array([1.0, 0.93, 0.72])  # warm gold shared band

    ax1.imshow(cmap_bg, origin="lower", extent=[0, 10, 0, 9.5], aspect="auto")
    # Sample cities
    cities = rng.uniform([0.4, 0.4], [9.6, 9.0], size=(85, 2))
    cd = np.linalg.norm(cities[:, None, :] - centroids[None, :, :], axis=-1)
    cu = (np.maximum(cd, 1e-6) ** -1.0)
    cu /= cu.sum(axis=1, keepdims=True)
    cus = np.sort(cu, axis=1)
    c_sh = cus[:, -2] >= 0.8 * cus[:, -1]
    c_own = np.argmin(cd, axis=1)
    cols = [ACCENT, GREEN, PURPLE]
    for k in range(3):
        m = (c_own == k) & (~c_sh)
        ax1.scatter(cities[m, 0], cities[m, 1], s=26, color=cols[k], alpha=0.85, edgecolors="white", lw=0.4)
    ax1.scatter(cities[c_sh, 0], cities[c_sh, 1], s=52, color=AMBER, marker="D", edgecolors="black", lw=0.6,
                label=r"Shared cities ($u_k \geq 0.8\,u_{\max}$)")
    ax1.scatter(centroids[:, 0], centroids[:, 1], s=180, color=RED, marker="*", edgecolors="black", lw=0.8,
                zorder=5, label="FCM Centroids ($C_0, C_1, C_2$)")
    for k, (cx, cy) in enumerate(centroids):
        ax1.text(cx + 0.22, cy + 0.22, f"$C_{k}$", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.set_title("A. 2D Shared-City Band ($m=3.0 \\Leftrightarrow d_k \\leq 1.25\\,d_{\\min}$)", fontsize=10.5, fontweight="bold", color=PRIMARY)
    ax1.set_xlabel("X coordinate")
    ax1.set_ylabel("Y coordinate")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # Panel 2: Membership ratio u_k / u_max vs distance ratio d_k / d_min for m=2.0 vs m=3.0
    r = np.linspace(1.0, 2.2, 200)
    u_m3 = r ** (-1.0)
    u_m2 = r ** (-2.0)
    u_m4 = r ** (-2.0 / 3.0)
    ax2.plot(r, u_m3, color=PRIMARY, lw=2.5, label=r"$m=3.0$ (Ours): $u_k/u_{\max} = (d_k/d_{\min})^{-1}$")
    ax2.plot(r, u_m2, color=RED, lw=2.0, ls="--", label=r"$m=2.0$ (Std): $u_k/u_{\max} = (d_k/d_{\min})^{-2}$")
    ax2.plot(r, u_m4, color=GREEN, lw=1.6, ls=":", label=r"$m=4.0$ (Fuzzier): $(d_k/d_{\min})^{-2/3}$")
    ax2.axhline(0.8, color=AMBER, lw=1.6, ls="-.", label=r"Threshold $\tau = 0.8$")
    ax2.axvline(1.25, color=PRIMARY, lw=1.1, ls=":")
    ax2.axvline(np.sqrt(1.25), color=RED, lw=1.1, ls=":")
    ax2.scatter([1.25, np.sqrt(1.25)], [0.8, 0.8], color=[PRIMARY, RED], zorder=5, s=45)
    ax2.annotate(r"$d_k/d_{\min}=1.25$" + "\n(25% band)", xy=(1.25, 0.8), xytext=(1.42, 0.86),
                 arrowprops=dict(arrowstyle="->", color=PRIMARY, lw=1.1), fontsize=8.5, color=PRIMARY, fontweight="bold")
    ax2.annotate(r"$\sqrt{1.25}\approx 1.118$" + "\n(11.8% band)", xy=(np.sqrt(1.25), 0.8), xytext=(1.02, 0.56),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.1), fontsize=8.5, color=RED)
    ax2.set_title("B. Effect of Fuzzifier $m$ on Boundary Band Width", fontsize=10.5, fontweight="bold", color=PRIMARY)
    ax2.set_xlabel(r"Distance Ratio $d_k / d_{\min}$")
    ax2.set_ylabel(r"Relative Membership $u_k / u_{\max}$")
    ax2.set_ylim(0.2, 1.05)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT / "fig_a_fcm_geometry.png", dpi=220, bbox_inches="tight")
    plt.close()


def fig_b_mlp_dryrun():
    """Visual 4-panel end-to-end numerical dry run of one MLPReallocator episode + PPO telescoping."""
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), dpi=220)
    steps = [
        ("Step t = 0 (Initial)", "$L_0 = 1000.0$ ($J_0 = 1.000$)\n$P_0 = 4$ valid moves\n\nAction 1 sampled ($\\pi=0.48$):\ncity 42: Ag 2 $\\rightarrow$ Ag 5\n$\\Delta_{\\text{rem}}=18, \\Delta_{\\text{ins}}=11$\n$\\Delta_{\\text{net}} = +7.0$\n\n$r_0 = +0.007$\n$V(s_0) = +0.012$", "#EEF5FF", ACCENT),
        ("Step t = 1 (Proxy)", "$L_1 = 993.0$ ($J_1 = 0.993$)\nmoved={42}, dirty={2,5}\n\nRecomputed live deltas!\nAction 3 sampled:\ncity 81: Ag 5 $\\rightarrow$ Ag 2\n$\\Delta_{\\text{net}} = +5.0$\n\n$r_1 = +0.005$\n$V(s_1) = +0.006$", "#EEF5FF", ACCENT),
        ("Step t = 2 (STOP)", "$L_2 = 988.0$ ($J_2 = 0.988$)\nOnly negative moves left.\n\nAction 0 (STOP) sampled!\n\nFreeze sweep & invoke\nNeuralRouter on dirty={2,5}\n(8 other agents untouched)\n\n$V(s_2) = +0.001$", "#FFF8EB", AMBER),
        ("Finalization & PPO", "Exact Neural Re-route:\n$L_{\\text{exact}} = 985.0$ ($J = 0.985$)\n\nReconcile: $r_2 = +0.003$\nTotal Return: $\\sum r_t = +0.015$\n$= -(985 - 1000)/1000$\n\n$G_0=0.015 \\Rightarrow A_0=+0.003$\n$G_1=0.008 \\Rightarrow A_1=+0.002$\n$G_2=0.003 \\Rightarrow A_2=+0.002$", "#ECFDF5", GREEN),
    ]
    for i, (ax, (title, body, bg, ec)) in enumerate(zip(axes, steps)):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        box = FancyBboxPatch((0.03, 0.05), 0.94, 0.88, boxstyle="round,pad=0.03,rounding_size=0.04",
                             facecolor=bg, edgecolor=ec, linewidth=1.8)
        ax.add_patch(box)
        ax.text(0.5, 0.87, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=ec)
        ax.text(0.08, 0.76, body, ha="left", va="top", fontsize=8.4, color="#1E293B", linespacing=1.38)
        if i < 3:
            ax.annotate("", xy=(1.06, 0.5), xytext=(0.97, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color=PRIMARY, lw=2.0), annotation_clip=False)

    fig.suptitle("End-to-End Numerical Dry Run: Sequential Proxy Sweep, Exact Dirty Re-Routing & Telescoping PPO Update",
                 fontsize=11.5, fontweight="bold", color=PRIMARY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT / "fig_b_mlp_dryrun.png", dpi=220, bbox_inches="tight")
    plt.close()


def fig_c_gat_hops_supernodes():
    """Visualize 3-hop receptive field on small (n=25) vs large (n=300) cluster + ClusterContextAttention."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 4.2), dpi=220)

    # Panel 1: Small cluster n=25 (5x5 grid) -> 3 hops reaches everything
    gx, gy = np.meshgrid(np.arange(5), np.arange(5))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    src = 0  # corner boundary city
    d = np.linalg.norm(pts - pts[src], axis=1)
    hop = np.where(d == 0, 0, np.where(d <= 2.3, 1, np.where(d <= 4.3, 2, 3)))
    hcols = [RED, AMBER, ACCENT, "#93C5FD"]
    for h_i, lbl in enumerate(["City i (0-hop)", "1-hop (k=12)", "2-hop", "3-hop (100% covered)"]):
        m = hop == h_i
        ax1.scatter(pts[m, 0], pts[m, 1], s=110 if h_i == 0 else 75, color=hcols[h_i],
                    edgecolors="black", lw=0.6, label=lbl, zorder=4 - h_i)
    ax1.set_title("A. Training Cluster ($n=25$)\n3 Hops Covers 100% of Cluster", fontsize=9.8, fontweight="bold", color=PRIMARY)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.legend(loc="lower right", fontsize=7.3, framealpha=0.92)

    # Panel 2: Large cluster n=289 (17x17 grid) -> 3 hops stays local
    gx2, gy2 = np.meshgrid(np.arange(17), np.arange(17))
    pts2 = np.column_stack([gx2.ravel(), gy2.ravel()])
    d2 = np.linalg.norm(pts2 - pts2[0], axis=1)
    hop2 = np.where(d2 == 0, 0, np.where(d2 <= 2.3, 1, np.where(d2 <= 4.5, 2, np.where(d2 <= 6.7, 3, 4))))
    hcols2 = [RED, AMBER, ACCENT, "#93C5FD", "#CBD5E1"]
    lbls2 = ["City i (0-hop)", "1-hop (12-NN)", "2-hop", "3-hop limit", "Unseen (>3 hops)"]
    for h_i, lbl in enumerate(lbls2):
        m = hop2 == h_i
        ax2.scatter(pts2[m, 0], pts2[m, 1], s=40 if h_i == 0 else 18, color=hcols2[h_i],
                    edgecolors="black" if h_i == 0 else "none", lw=0.5, label=lbl)
    ax2.set_title("B. pcb3038 Cluster ($n\\approx 300$)\n3-Hop Receptive-Field Bottleneck", fontsize=9.8, fontweight="bold", color=RED)
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # Panel 3: ClusterContextAttention (10 Supernodes all-to-all in 1 hop)
    ax3.set_xlim(-1.45, 1.45)
    ax3.set_ylim(-1.45, 1.45)
    ax3.axis("off")
    angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    sx, sy = np.cos(angles) * 1.0, np.sin(angles) * 1.0
    for i in range(10):
        for j in range(i + 1, 10):
            lw = 1.6 if (i == 0 and j == 4) else 0.45
            col = RED if (i == 0 and j == 4) else "#94A3B8"
            alp = 0.9 if (i == 0 and j == 4) else 0.45
            ax3.plot([sx[i], sx[j]], [sy[i], sy[j]], color=col, lw=lw, alpha=alp, zorder=1)
    for i in range(10):
        fc = "#FEE2E2" if i in (0, 4) else "#EEF5FF"
        ec = RED if i in (0, 4) else PRIMARY
        c = Circle((sx[i], sy[i]), 0.19, facecolor=fc, edgecolor=ec, lw=1.6, zorder=3)
        ax3.add_patch(c)
        ax3.text(sx[i], sy[i], f"$V_{i}$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=ec, zorder=4)
    ax3.text(0, 0, "10x10 Dense\n2-Layer\nSelf-Attention\n(1 Hop Global)", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color=PRIMARY,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=ACCENT, alpha=0.95))
    ax3.set_title("C. ClusterContextAttention\n1-Hop Global Supernode Bridge", fontsize=9.8, fontweight="bold", color=GREEN)

    plt.tight_layout()
    plt.savefig(OUT / "fig_c_gat_hops_supernodes.png", dpi=220, bbox_inches="tight")
    plt.close()


def fig_d_full_ablation_matrix():
    """Plot complete 9-method benchmark comparison including latest Mixed-PPO and Mixed-REINFORCE ablations."""
    insts = ["d657", "pr1002", "rl1889", "pcb3038"]
    dir_kopt = np.array([53494.3, 283141.8, 354096.4, 149408.7])
    methods = {
        "DirAware ACO":        np.array([57775.4, 311470.1, 394402.9, 173796.6]),
        "MLP Legacy (ms=40)":  np.array([52917.0, 283380.1, 353468.3, 149300.2]),
        "MLP Mixed-PPO (80)":  np.array([52967.1, 283524.5, 353777.3, 149041.0]),
        "GATv2 1k (ms=40)":    np.array([53205.7, 283888.4, 354443.0, 149843.5]),
        "GATv2 5k (ms=80)":    np.array([52955.4, 282973.3, 353824.8, 149327.2]),
        "GATv2 Mixed-REINF":   np.array([53025.1, 282540.6, 353199.1, 149238.4]),
        "GATv2 Mixed-PPO":     np.array([52917.3, 282366.2, 353873.2, 149344.9]),
    }
    colors = ["#94A3B8", "#3B82F6", "#1D4ED8", "#F59E0B", "#EA580C", "#10B981", "#7C3AED"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=220, gridspec_kw={"width_ratios": [2.2, 1.0]})

    # Panel 1: % difference vs DirAware+K-opt (excluding DirAware ACO which is +8% to +16%, shown as note)
    neural_keys = [k for k in methods if k != "DirAware ACO"]
    x = np.arange(len(insts))
    w = 0.13
    for idx, k in enumerate(neural_keys):
        pct = 100.0 * (methods[k] - dir_kopt) / dir_kopt
        offset = (idx - (len(neural_keys) - 1) / 2) * w
        ax1.bar(x + offset, pct, width=w, color=colors[idx + 1], label=k, edgecolor="white", lw=0.4)
    ax1.axhline(0.0, color="black", lw=1.2, ls="--", label="DirAware + K-opt (0.0%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(insts, fontsize=10, fontweight="bold")
    ax1.set_ylabel("% Change vs. DirAware + K-opt\n(Lower / More Negative = Better)", fontsize=9.2)
    ax1.set_title("A. Pure-Neural MATSP vs. DirectionAware + K-opt (Zero Local Search)", fontsize=10.2, fontweight="bold", color=PRIMARY)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", ncol=2, fontsize=7.6, framealpha=0.94)
    ax1.set_ylim(-1.35, 0.55)

    # Panel 2: Win rate over Greedy-Heur across all 40 runs
    win_labels = ["GATv2 1k\n(legacy)", "MLP\nLegacy", "GATv2 5k\n(legacy)", "MLP\nMixed-PPO", "GATv2\nMixed-PPO", "GATv2\nMixed-REINF"]
    wins = [20, 29, 29, 30, 34, 35]
    wcols = ["#F59E0B", "#3B82F6", "#EA580C", "#1D4ED8", "#7C3AED", "#10B981"]
    bars = ax2.barh(win_labels, wins, color=wcols, edgecolor="white", lw=0.6)
    ax2.axvline(20, color=SLATE, ls=":", lw=1.1)
    for b, v in zip(bars, wins):
        ax2.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v}/40 ({100*v/40:.0f}%)",
                 va="center", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax2.set_xlim(0, 46)
    ax2.set_xlabel("Wins vs. Greedy-Heur (out of 40 runs)")
    ax2.set_title("B. RL Win Rate Over Greedy-Heur", fontsize=10.2, fontweight="bold", color=PRIMARY)
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT / "fig_d_full_ablation_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()


def fig_e_router_vs_reallocator():
    """Clear side-by-side hierarchical diagram of Stage 1 Router (k=10) vs Stage 2 Reallocator (STOP + P_t)."""
    fig, ax = plt.subplots(figsize=(12.6, 4.3), dpi=220)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, lw=1.7)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=ec)
        ax.text(x + 0.16, y + h - 0.52, body, ha="left", va="top", fontsize=8.0, color="#1E293B", linespacing=1.35)

    # Left: FCM Input
    box(0.2, 0.7, 2.3, 2.9, "0. Go FCM Export",
        "m = 3.0, M = 10\nHard clusters C_0..C_9\n\nShared boundary set:\nu_k >= 0.8 * u_max\n(d_k <= 1.25 * d_min)\n\nOutputs meta.json",
        "#F8FAFC", SLATE)

    # Top-middle: Stage 1 Router
    box(3.1, 2.25, 4.1, 1.85, "Stage 1: Intra-Cluster Router (FROZEN)",
        "Trainer: train.py  |  Env: TSPEnv (single cluster)\nAction Space: FIXED k = 10 nearest unvisited\nModels: ActorCritic (MLP v2) or GATActorCritic\nRole: Route C_0..C_9 at t=0 & re-route dirty at end",
        "#EEF5FF", ACCENT)

    # Bottom-middle: Stage 2 Reallocator
    box(3.1, 0.2, 4.1, 1.85, "Stage 2: MATSP Reallocator (TRAINED)",
        "Trainer: train_reallocator.py | Env: MATSPReallocEnv\nAction Space: DYNAMIC {STOP} U {1..P_t} moves\nModels: MLPReallocator (59k) or MultiViewGAT (1.19M)\nRole: Sequential proxy sweep + learn when to STOP",
        "#F5F3FF", PURPLE)

    # Right: Exact Reconciliation & Output
    box(7.9, 0.7, 4.4, 2.9, "Exact Finalization & Evaluation",
        "1. Sweep ends (STOP or t = max_steps)\n2. Frozen Stage 1 Router re-routes ONLY\n   dirty clusters (zero 2-opt / k-opt!)\n3. Telescoping Reward:\n   sum(r_t) = -(J_final_exact - J_init)\n4. Eval: Best-of-(1 greedy + 8 sampled)\n   across 40 zero-shot TSPLIB runs",
        "#ECFDF5", GREEN)

    # Arrows
    arrow = dict(arrowstyle="-|>", color=PRIMARY, lw=1.8)
    ax.annotate("", xy=(3.08, 3.15), xytext=(2.52, 2.45), arrowprops=arrow)
    ax.annotate("", xy=(3.08, 1.15), xytext=(2.52, 1.85), arrowprops=arrow)
    ax.annotate("", xy=(5.15, 2.08), xytext=(5.15, 2.24), arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.8))
    ax.annotate("", xy=(7.88, 2.55), xytext=(7.22, 3.10), arrowprops=arrow)
    ax.annotate("", xy=(7.88, 1.75), xytext=(7.22, 1.15), arrowprops=arrow)

    fig.suptitle("Decoupled Two-Stage Hierarchical MATSP Architecture: Intra-Cluster Router vs. Inter-Cluster Reallocator",
                 fontsize=11.2, fontweight="bold", color=PRIMARY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT / "fig_e_router_vs_reallocator.png", dpi=220, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig_a_fcm_geometry()
    fig_b_mlp_dryrun()
    fig_c_gat_hops_supernodes()
    fig_d_full_ablation_matrix()
    fig_e_router_vs_reallocator()
    print(f"Generated all 5 deep-dive figures in {OUT}")
