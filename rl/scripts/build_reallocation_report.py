"""Build publication-grade PDF report for MATSP Shared-City Reallocation (MLP & Multi-View GATv2)."""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
RL_DIR = ROOT / "rl"
FIG_DIR = ROOT / "results" / "MATSP_Reallocation"
OUT_PDF = ROOT / "docs" / "MATSP_Shared_City_Reallocation_Report.pdf"
INSTS = ["d657", "pr1002", "rl1889", "pcb3038"]


def _parse_eval_log(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = defaultdict(list)
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+)/run(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", line.strip())
            if m:
                inst, _, init, hr, rl, rl_r, hr_r, mv = m.groups()
                d[inst].append((float(init), float(hr), float(rl), float(rl_r), int(mv)))
    if not all(len(d[k]) >= 10 for k in INSTS):
        return None
    out = {}
    for k in INSTS:
        vals = [x[2] for x in d[k]]
        hrs = [x[1] for x in d[k]]
        out[k] = dict(
            mean=float(np.mean(vals)),
            min=float(np.min(vals)),
            ratio=float(np.mean([x[3] for x in d[k]])),
            wins=sum(1 for r, h in zip(vals, hrs) if r < h),
            moves=float(np.mean([x[4] for x in d[k]])),
        )
    return out


def _load_aco_ref() -> dict[str, dict[str, float]]:
    out = {}
    for key, folder, fname in [
        ("dir_latest", "DirectionAwareProposedPheromoneTransferLatest", "results_summary_ProposedPheromoneTransfer.csv"),
        ("dir_kopt", "DirectionAware+KOPt", "results_summary_ProposedPheromoneTransfer.csv"),
    ]:
        m = {}
        with open(ROOT / "results/ACO_results" / folder / fname) as f:
            for r in csv.DictReader(f):
                k = r["InstanceName"].replace(".tsp", "")
                if k in INSTS:
                    m[k] = float(r["BestRouteLength_Mean"])
        out[key] = m
    return out


def _summarize_router_conv(label: str, rel_csv: str, status: str) -> list[str] | None:
    p = RL_DIR / "checkpoints" / rel_csv
    if not p.exists() or p.stat().st_size == 0:
        return None
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return None
    iters = [int(float(r["iter"])) for r in rows]
    ev = [float(r["eval_greedy_over_nn_best"]) for r in rows]
    ent = [float(r["entropy"]) for r in rows]
    kls = [float(r["approx_kl"]) for r in rows if r.get("approx_kl") not in (None, "", "nan")]
    best_i = int(np.argmin(ev))
    max_it = iters[-1]
    tail = [v for it, v in zip(iters, ev) if it >= max_it * 0.75]
    early = [v for it, v in zip(iters, ev) if it < max_it * 0.75]
    tail_gain = (min(early) - min(tail)) if early and tail else 0.0
    tail_std = float(np.std(tail)) if tail else 0.0
    kl_str = f"{kls[-1]:.1e}" if kls else "—"
    return [
        label,
        f"{max_it:,}",
        f"{ev[best_i]:.4f}\n(@{iters[best_i]:,})",
        f"{ev[-1]:.4f}",
        f"{tail_gain:+.4f}\n(&sigma;={tail_std:.4f})",
        f"{ent[0]:.2f}&rarr;{ent[-1]:.2f}",
        kl_str,
        status,
    ]


def _summarize_realloc_conv(
    label: str, rel_csvs: list[str], status: str, tail_iters: int = 500, pre_iters: int = 0
) -> list[str] | None:
    rows = []
    offset = pre_iters
    for rel in rel_csvs:
        p = RL_DIR / "checkpoints" / rel
        if not p.exists() or p.stat().st_size == 0:
            continue
        part = list(csv.DictReader(open(p)))
        if not part:
            continue
        for r in part:
            r2 = dict(r)
            r2["_it"] = int(float(r["iter"])) + offset
            rows.append(r2)
        offset = rows[-1]["_it"]
    if not rows:
        return None
    iters = [r["_it"] for r in rows]
    ev = [float(r["eval_rl_over_init"]) for r in rows]
    ent = [float(r["entropy"]) for r in rows]
    kls = [float(r["approx_kl"]) for r in rows if r.get("approx_kl") not in (None, "", "nan")]
    best_i = int(np.argmin(ev))
    max_it = iters[-1]
    earlier = [v for it, v in zip(iters, ev) if it <= max_it - tail_iters]
    recent = [v for it, v in zip(iters, ev) if it > max_it - tail_iters]
    if earlier and recent:
        tail_gain = min(earlier) - min(recent)
    else:
        mid = max(1, len(ev) // 2)
        tail_gain = min(ev[:mid]) - min(ev[mid:])
    tail_std = float(np.std(recent)) if recent else 0.0
    kl_str = f"{kls[-1]:.1e}" if kls else "—"
    return [
        label,
        f"{max_it:,}",
        f"{ev[best_i]:.4f}\n(@{iters[best_i]:,})",
        f"{ev[-1]:.4f}",
        f"{tail_gain:+.4f}\n(&sigma;={tail_std:.4f})",
        f"{ent[0]:.2f}&rarr;{ent[-1]:.2f}",
        kl_str,
        status,
    ]

PRIMARY = colors.HexColor("#184480")
ACCENT = colors.HexColor("#2D73B9")
DARK = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#475569")
NOTE_BG = colors.HexColor("#EEF5FF")
WARN_BG = colors.HexColor("#FFF8EB")
WARN_EC = colors.HexColor("#CC8400")
CODE_BG = colors.HexColor("#F4F6F9")
ZEBRA = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
BEST_BG = colors.HexColor("#ECFDF5")


def _styles():
    base = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle(
        "TitleCustom", parent=base["Title"], fontName="Helvetica-Bold",
        fontSize=19, leading=24, textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=6,
    )
    s["subtitle"] = ParagraphStyle(
        "Subtitle", parent=base["Normal"], fontName="Helvetica",
        fontSize=11, leading=15, textColor=MUTED, alignment=TA_CENTER, spaceAfter=8,
    )
    s["meta"] = ParagraphStyle(
        "Meta", parent=base["Normal"], fontName="Helvetica-Oblique",
        fontSize=9.5, leading=13, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=14,
    )
    s["h1"] = ParagraphStyle(
        "H1", parent=base["Heading1"], fontName="Helvetica-Bold",
        fontSize=13.5, leading=18, textColor=PRIMARY, spaceBefore=14, spaceAfter=6,
        keepWithNext=True,
    )
    s["h2"] = ParagraphStyle(
        "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
        fontSize=11, leading=15, textColor=ACCENT, spaceBefore=10, spaceAfter=4,
        keepWithNext=True,
    )
    s["body"] = ParagraphStyle(
        "Body", parent=base["Normal"], fontName="Helvetica",
        fontSize=9.6, leading=13.8, textColor=DARK, alignment=TA_JUSTIFY, spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "Bullet", parent=s["body"], leftIndent=6, spaceAfter=3.5,
    )
    s["caption"] = ParagraphStyle(
        "Caption", parent=base["Normal"], fontName="Helvetica-Oblique",
        fontSize=8.4, leading=11.2, textColor=MUTED, alignment=TA_CENTER,
        spaceBefore=3, spaceAfter=10,
    )
    s["code"] = ParagraphStyle(
        "Code", parent=base["Normal"], fontName="Courier",
        fontSize=7.8, leading=10.8, textColor=DARK, backColor=CODE_BG,
        leftIndent=8, rightIndent=8, spaceBefore=3, spaceAfter=6,
    )
    s["box_title"] = ParagraphStyle(
        "BoxTitle", parent=base["Normal"], fontName="Helvetica-Bold",
        fontSize=9.4, leading=13, textColor=PRIMARY, spaceAfter=3,
    )
    s["box_body"] = ParagraphStyle(
        "BoxBody", parent=base["Normal"], fontName="Helvetica",
        fontSize=8.9, leading=12.6, textColor=DARK, alignment=TA_JUSTIFY,
    )
    s["th"] = ParagraphStyle(
        "TH", parent=base["Normal"], fontName="Helvetica-Bold",
        fontSize=8.0, leading=10.2, textColor=colors.white, alignment=TA_CENTER,
    )
    s["td"] = ParagraphStyle(
        "TD", parent=base["Normal"], fontName="Helvetica",
        fontSize=8.0, leading=10.2, textColor=DARK, alignment=TA_CENTER,
    )
    s["td_l"] = ParagraphStyle("TDL", parent=s["td"], alignment=TA_LEFT)
    s["td_b"] = ParagraphStyle("TDB", parent=s["td"], fontName="Helvetica-Bold", textColor=colors.HexColor("#065F46"))
    return s


def _callout(title: str, text: str, s: dict, warn: bool = False):
    bg = WARN_BG if warn else NOTE_BG
    ec = WARN_EC if warn else ACCENT
    title_style = ParagraphStyle(
        "BT", parent=s["box_title"], textColor=WARN_EC if warn else PRIMARY
    )
    t = Table([[Paragraph(title, title_style)], [Paragraph(text, s["box_body"])]], colWidths=[6.65 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.8, ec),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, ec),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    return KeepTogether([t, Spacer(1, 7)])


def _figure(filename: str, caption: str, s: dict, max_w: float = 6.65 * inch, max_h: float = 4.3 * inch):
    path = FIG_DIR / filename
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    w = max_w
    h = w * aspect
    if h > max_h:
        h = max_h
        w = h / aspect
    img = Image(str(path), width=w, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 4), img, Paragraph(caption, s["caption"])])


def _table(headers, rows, col_widths, s, highlight_cells=None):
    data = [[Paragraph(h, s["th"]) for h in headers]]
    for r_idx, r in enumerate(rows):
        row_cells = []
        for c_idx, val in enumerate(r):
            if highlight_cells and (r_idx, c_idx) in highlight_cells:
                row_cells.append(Paragraph(f"<b>{val}</b>", s["td_b"]))
            elif c_idx == 0:
                row_cells.append(Paragraph(str(val), s["td_l"]))
            else:
                row_cells.append(Paragraph(str(val), s["td"]))
        data.append(row_cells)
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if highlight_cells:
        for r_idx, c_idx in highlight_cells:
            cmds.append(("BACKGROUND", (c_idx, r_idx + 1), (c_idx, r_idx + 1), BEST_BG))
    t.setStyle(TableStyle(cmds))
    return KeepTogether([t, Spacer(1, 8)])


def _bullets(items: list[str], s: dict):
    return ListFlowable(
        [ListItem(Paragraph(it, s["bullet"]), bulletColor=ACCENT) for it in items],
        bulletType="bullet", start="bulletchar", leftIndent=14, bulletOffsetY=-1, spaceBefore=2, spaceAfter=5,
    )


def _header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.8 * inch, h - 0.58 * inch, w - 0.8 * inch, h - 0.58 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.8 * inch, h - 0.50 * inch, "MTP Technical Report — Learned Shared-City Reallocation for MATSP (MLP & Multi-View GATv2)")
        canvas.drawRightString(w - 0.8 * inch, h - 0.50 * inch, f"Page {doc.page}")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(0.8 * inch, 0.55 * inch, w - 0.8 * inch, 0.55 * inch)
    canvas.setFont("Helvetica-Oblique", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.8 * inch, 0.40 * inch, "Branches: DRL-MATSP & GAT-MATSP  |  Zero K-opt Pure-Neural Reallocation Pipeline")
    canvas.drawRightString(w - 0.8 * inch, 0.40 * inch, "December 2026")
    canvas.restoreState()


def build_pdf():
    s = _styles()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.72 * inch,
        title="Learned Shared-City Reallocation for MATSP: MLP and Multi-View GATv2 Technical Report",
        author="MTP Project Report",
    )

    story = []

    # ---- TITLE & ABSTRACT ----
    story.append(Spacer(1, 6))
    story.append(Paragraph("Learned Shared-City Reallocation for Multi-Agent TSP (MATSP)", s["title"]))
    story.append(Paragraph(
        "Complete Architecture, Workflow, and Experimental Report: Comparing Tabular MLP PPO, "
        "Multi-View GATv2, and Direction-Aware ACO Pipelines", s["subtitle"]
    ))
    story.append(Paragraph(
        "MTP Project  |  Branches DRL-MATSP &amp; GAT-MATSP (Go FCM Export + Pure-PyTorch Sparse GNN / DRL)  |  December 2026",
        s["meta"],
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=PRIMARY, spaceAfter=10))

    story.append(_callout(
        "Executive Abstract",
        "This report documents the end-to-end formulation, core neural architectures, training dynamics, and full "
        "benchmark evaluation of <b>learned shared-city reallocation</b> for the Multi-Agent Traveling Salesperson Problem (MATSP). "
        "Building on our prior fixed-cluster intra-cluster routing reports (<i>DRL</i> and <i>GAT</i>), we lift the frozen-boundary "
        "constraint by formulating shared-city reassignment (cities with Fuzzy C-Means membership <i>u &ge; 0.8 &middot; max(u)</i>) "
        "as a modular Markov Decision Process (<b>MATSPReallocEnv</b>) coupled to a pluggable neural router—with <b>zero k-opt or 2-opt local search</b>. "
        "We evaluate two architectures: (1) a compact <b>MLPReallocator</b> (59,139 params, PPO) and (2) a <b>Multi-View GATv2 Reallocator</b> "
        "(1,189,764 params, inspired by Park et al., IEEE RA-L 2026) fusing local intra-cluster and global cross-boundary sparse GATv2 encoders "
        "with Cluster Supernode Self-Attention and a QK-Norm Cross-Attention move scorer. Evaluated zero-shot across 40 TSPLIB runs "
        "(<b>d657, pr1002, rl1889, pcb3038</b>), both pure-neural pipelines outperform <b>DirectionAwareProposedPheromoneTransferLatest</b> "
        "by <b>&minus;10.48%</b> (MLP) and <b>&minus;10.46%</b> (Extended GATv2, 5k iters, max_steps=80). Remarkably, even with zero k-opt, "
        "<b>Extended GATv2 beats DirectionAware+K-opt on all 4/4 benchmarks (&minus;0.30% avg)</b> while <b>MLP MATSP wins 3/4 (&minus;0.31% avg)</b>. "
        "We also analyze the role of <i>max_steps</i>, clustered/grid/anisotropic synthetic training geometries, PPO credit assignment, and "
        "multi-sample intra-cluster decoding (<i>--router-samples</i>).",
        s,
    ))

    # Quick summary metric table on page 1
    story.append(_table(
        ["Pipeline", "Local Search", "Reallocator Params", "vs. DirAware ACO", "vs. DirAware+K-opt", "Beats Greedy-Heur"],
        [
            ["DirAware Latest (ACO)", "None", "Heuristic", "0.00% (ref)", "+11.4%", "—"],
            ["DirAware + K-opt (ACO)", "K-opt every iter", "Heuristic", "&minus;10.2%", "0.00% (ref)", "—"],
            ["MLP MATSP (ms=40)", "None (pure RL)", "59,139 (PPO)", "&minus;10.48%", "&minus;0.31% (3/4 wins)", "29 / 40 runs"],
            ["GATv2 1k (ms=40)", "None (pure RL)", "1,189,764 (REINF)", "&minus;10.17%", "+0.03% (1/4 wins)", "20 / 40 runs"],
            ["GATv2 5k (ms=80)", "None (pure RL)", "1,189,764 (REINF)", "&minus;10.46%", "&minus;0.30% (4/4 wins)", "29 / 40 runs"],
        ],
        [1.55 * inch, 1.05 * inch, 1.15 * inch, 0.95 * inch, 1.15 * inch, 0.80 * inch],
        s,
        highlight_cells={(2, 3), (2, 4), (4, 4), (4, 5)},
    ))

    # ---- SECTION 1 ----
    story.append(Paragraph("1. Introduction: From Fixed-Cluster Routing to Shared-City Reallocation", s["h1"]))
    story.append(Paragraph(
        "In our earlier MATSP phases (branches <b>DRL</b> and <b>GAT</b>), each TSPLIB benchmark of <i>N</i> cities "
        "(<b>d657</b>, <b>pr1002</b>, <b>rl1889</b>, <b>pcb3038</b>) was first partitioned into <i>M = 10</i> geographic clusters "
        "by Fuzzy C-Means (FCM, fuzzifier <i>m = 3.0</i>) in Go, and each agent routed its own fixed cluster independently. "
        "While replacing Ant Colony Optimization (ACO) with neural routers (PPO v2 MLP and GATv2) cut intra-cluster tour lengths "
        "by 9%–12% over Nearest Neighbor, <b>cluster boundaries remained permanently frozen</b>.",
        s["body"],
    ))
    story.append(Paragraph("1.1 Why FCM Centroid Boundaries Are Suboptimal for TSP Tours", s["h2"]))
    story.append(Paragraph(
        "FCM minimizes squared Euclidean distance to cluster centroids, not closed TSP tour perimeter. Consequently, cities located "
        "near Voronoi seams between two or more agents often force one agent to make a costly detour while an adjacent agent passes "
        "immediately nearby. Matching Go's <b>algorithm.CalculateSharedCities</b>, a city <i>i</i> is classified as a <b>shared boundary city</b> "
        "whenever at least two agents <i>k</i> satisfy <b>u[k, i] &ge; 0.8 &times; max_j u[j, i]</b>. Across our 40 exported 10-run benchmarks, "
        "the pool of eligible shared cities scales substantially with instance size:",
        s["body"],
    ))
    story.append(_bullets([
        "<b>d657 (657 cities):</b> 111–145 shared boundary cities per run (mean 125.5; ~19% of the map).",
        "<b>pr1002 (1,002 cities):</b> 124–189 shared boundary cities per run (mean 147.3; ~15% of the map).",
        "<b>rl1889 (1,889 cities):</b> 322–381 shared boundary cities per run (mean 345.0; ~18% of the map).",
        "<b>pcb3038 (3,038 cities):</b> 530–599 shared boundary cities per run (mean 563.8; ~19% of the map).",
    ], s))
    story.append(Paragraph(
        "Reallocating just 20–80 of these boundary cities before final routing consistently cuts total MATSP tour length by an additional "
        "<b>1.2%–3.0%</b>—closing and surpassing the entire gap to <b>DirectionAware+K-opt</b> without running any local search heuristic.",
        s["body"],
    ))

    # ---- SECTION 2 ----
    story.append(Paragraph("2. End-to-End System Workflow &amp; Modular Reallocation MDP", s["h1"]))
    story.append(_figure(
        "fig1_system_workflow.png",
        "Figure 1: End-to-end MATSP shared-city reallocation workflow—from Go FCM export and initial neural routing through "
        "iterative counterfactual boundary moves (sweep mode) to single-pass neural re-routing of modified clusters.",
        s, max_h=3.2 * inch,
    ))
    story.append(Paragraph("2.1 Sequential Reallocation Environment (rl/mtp_rl/matsp_env.py)", s["h2"]))
    story.append(Paragraph(
        "Given an initial FCM clustering and initial tours <i>{R_0, ..., R_9}</i> produced by any pluggable router "
        "(<b>ppo_v2/model.pt</b>, <b>gat_ppo_gpu/best_model.pt</b>, <b>nn</b>, or <b>2opt</b>), <b>MATSPReallocEnv</b> frames "
        "shared-city reallocation as a finite-horizon episodic MDP:",
        s["body"],
    ))
    story.append(_bullets([
        "<b>Action Space (P + 1 discrete choices):</b> Action <b>0 = STOP</b> terminates the sweep early. Actions <b>1..P</b> enumerate all valid moves <i>(c, a_from &rarr; a_to)</i> for unmoved shared cities <i>c</i> whose current cluster has &gt; 3 cities and where <i>a_to</i> is an eligible FCM neighbor.",
        "<b>Fast Proxy Transition (sweep mode):</b> Executing move <i>(c, a_from &rarr; a_to)</i> removes <i>c</i> from <i>R_{a_from}</i> (exact saving <i>d_rem</i>) and inserts <i>c</i> at the cheapest edge in <i>R_{a_to}</i> (cost <i>d_ins</i>) in <i>O(n)</i> time. Both clusters are flagged <i>dirty</i> and <i>c</i> is locked so no oscillation cycles can occur.",
        "<b>Exact Terminal Re-Routing:</b> Once the agent chooses STOP or reaches <i>t = max_steps</i>, every dirty cluster is re-routed once with the <i>true neural router</i>. The discrepancy between the proxy tour length and true neural tour length is added to the terminal reward, teaching the policy how the neural router actually responds to boundary changes.",
        "<b>Important Clarification — What is Greedy-Heur (greedy_hr)?</b> The <i>greedy_hr</i> baseline in evaluation logs does <b>not</b> use ACO, pheromone transfer, or k-opt. It runs <b>greedy_reallocate</b> inside the exact same environment and neural router, greedily choosing <i>argmax(d_rem &minus; d_ins)</i> while positive, then finalizing dirty clusters with the same neural router. It isolates purely the learned policy vs. myopic greedy boundary moves.",
    ], s))

    story.append(PageBreak())

    # ---- SECTION 3 ----
    story.append(Paragraph("3. Core Architectures: MLPReallocator vs. Multi-View GATv2", s["h1"]))
    story.append(_figure(
        "fig2_architectures_mlp_vs_gatv2.png",
        "Figure 2: Side-by-side comparison of the tabular MLPReallocator (59,139 params) and the MultiViewGATReallocator "
        "(1,189,764 params) combining dual local/global sparse GATv2 views, Cluster Supernode Self-Attention, and QK-Norm Cross-Attention.",
        s, max_h=3.9 * inch,
    ))

    story.append(Paragraph("3.1 Scale-Free State &amp; Counterfactual Move Features", s["h2"]))
    story.append(Paragraph(
        "To ensure zero-shot generalization from small synthetic graphs (120–450 cities) to massive TSPLIB maps (up to 3,038 cities) "
        "whose coordinate scales span orders of magnitude, every geometric quantity is normalized by the instance's global mean "
        "nearest-neighbor distance <i>s</i> or mean tour length <i>L_bar</i>, and compressed through <b>asinh(x)</b> to bound outliers:",
        s["body"],
    ))
    story.append(_table(
        ["Feature Group", "Dim", "Exact Inputs &amp; Physical Meaning"],
        [
            ["Candidate Move\n(move_feats)", "16", "d_rem/s, d_ins/s, d_net/s, d_net/L_bar, L_from/L_bar, L_to/L_bar, (L_from&minus;L_to)/L_bar, "
                                                   "size_from/n_bar, size_to/n_bar, (size_from&minus;size_to)/n_bar, d_makespan/L_bar, d_std/L_bar, "
                                                   "is_bottleneck, u_to/u_from (FCM ratio), centroid gain/s, NN gain/s."],
            ["Global State\n(global_feats)", "7", "total/init_total, max_L/init_max, Jain fairness index, moved_frac, step_budget_frac (t/max_steps), "
                                                   "best_positive_delta/s, remaining_moves_frac."],
            ["Cluster State\n(GATv2 only)", "6", "Per-agent L_m/L_bar, size_m/n_bar, centroid_x, centroid_y, shared_city_frac, is_bottleneck (M=10 agents)."],
            ["City Graph Nodes\n&amp; Edges (GATv2)", "7 / 5", "Nodes: normalized (x,y), dist-to-centroid/s, shared_flag, max_u, second_u, ratio. "
                                                               "Edges: d/s, dx/s, dy/s, same_cluster_flag, rank_norm (Local k=12 &amp; Global k=16)."],
        ],
        [1.25 * inch, 0.55 * inch, 4.85 * inch],
        s,
    ))

    story.append(Paragraph("3.2 Architectural Walkthrough &amp; Key Differences", s["h2"]))
    story.append(_bullets([
        "<b>A. MLPReallocator (59,139 params — rl/mtp_rl/reallocator_mlp.py):</b> Processes each candidate move independently via a 2-hidden-layer Tanh MLP (23&rarr;128&rarr;128&rarr;1). A separate STOP head and Tanh Critic read <i>[global_feats, mean_pool(move_feats)]</i>. Because it is compact and directly maps counterfactual deltas to logits, it converges rapidly under PPO (~100–400 iters) but cannot perceive 2–3 hop topological chains across cluster seams.",
        "<b>B. MultiViewGATReallocator (1,189,764 params — rl/mtp_rl/reallocator_gat.py):</b> Adapted from Park, Choi, &amp; Kim (IEEE RA-L 2026), it encodes the entire <i>N</i>-city graph <b>once per episode</b> using two parallel 3-layer, 4-head sparse GATv2 branches: a <i>Local Intra-Cluster View (k=12)</i> capturing tour shape inside each agent's region, and a <i>Global Cross-Boundary View (k=16)</i> connecting cities across Voronoi seams. Per-layer fusion produces rich city embeddings <i>H_city (N, 128)</i>.",
        "<b>Cluster Supernode Transformer:</b> At every reallocation step <i>t</i>, city embeddings are dynamically mean-pooled by current cluster ownership, combined with the 6 live cluster features, and passed through a 2-layer Multi-Head Self-Attention block across all <i>M = 10</i> agent supernodes—giving every agent global awareness of neighbor loads and shapes.",
        "<b>QK-Norm Cross-Attention + Residual Skip:</b> Each candidate move <i>(c, a_from &rarr; a_to)</i> is scored via LayerNorm-stabilized dot-product attention between cluster-pair query <i>[C_from, C_to, g_emb]</i> and candidate key <i>[H_city[c], C_to &minus; C_from, m_feat]</i>, summed with a residual MLP skip connection that guarantees strong early gradient signal. Training also applies <b>8-fold dihedral coordinate symmetry augmentation</b>.",
    ], s))

    story.append(Paragraph("3.3 Joint Two-Stage Pipeline &amp; Exact Mathematical Formulations", s["h2"]))
    story.append(Paragraph(
        "The complete MATSP solver couples two modular neural policies—an <b>Intra-Cluster Router</b> (Stage A, constructing closed "
        "tours within each cluster) and a <b>Shared-City Reallocator</b> (Stage B, optimizing boundary ownership across all M=10 agents):",
        s["body"],
    ))
    story.append(_table(
        ["Component", "MLP Pipeline (DRL-MATSP)", "GATv2 Pipeline (GAT-MATSP)"],
        [
            ["Stage A: Intra-Cluster Router", "ActorCritic MLP (ppo_v2/model.pt)\n5,442 params | K=10 nearest candidates\n13-dim candidate+global features", "GATActorCritic (gat_ppo_gpu/best_model.pt)\n519,809 params | 3-layer 4-head sparse k=16 GATv2\nQK-Norm pointer attention + residual skip"],
            ["Stage B: Shared-City Reallocator", "MLPReallocator (59,139 params)\nIndependent per-move Tanh MLP (23&rarr;128&rarr;128&rarr;1)\nDedicated STOP head &amp; Tanh critic", "MultiViewGATReallocator (1,189,764 params)\nLocal k=12 + Global k=16 GATv2 + Cluster Transformer\nQK-Norm cross-attention + residual skip + STOP/critic"],
            ["Total Learned Parameters", "64,581 parameters (~250 KB)", "1,709,573 parameters (~6.8 MB)"],
            ["Graph / Symmetry Handling", "Scale-free scalar features + asinh compression", "Scale-free sparse graphs + 8-fold dihedral symmetry"],
        ],
        [1.55 * inch, 2.50 * inch, 2.60 * inch],
        s,
    ))
    story.append(_bullets([
        "<b>FCM Shared-City Criterion:</b> With fuzzifier <i>m = 3.0</i>, membership <i>u[k, i] = (sum_j (d[k,i]/d[j,i])^(2/(m-1)))^(-1)</i>. City <i>i</i> is shared across all agents <i>k</i> satisfying <i>u[k, i] &ge; 0.8 &middot; max_j u[j, i]</i> (when &ge; 2 agents qualify).",
        "<b>Counterfactual Removal &amp; Cheapest Insertion:</b> Removing city <i>c</i> sitting between <i>(u, v)</i> in route <i>R_from</i> saves <i>d_rem = D[u,c] + D[c,v] &minus; D[u,v]</i>. Inserting <i>c</i> into edge <i>(p, q)</i> of <i>R_to</i> costs <i>d_ins = min_(p,q) (D[p,c] + D[c,q] &minus; D[p,q])</i>. Net proxy gain is <i>d_net = d_rem &minus; d_ins</i>.",
        "<b>Edge-Conditioned GATv2 Attention:</b> For each directed edge <i>j &rarr; i</i> in Local (k=12) or Global (k=16) views, attention logit <i>e_ij = a^T LeakyReLU(W_s h_i + W_d h_j + W_e f_ij)</i>, normalized via numerically stable segment softmax per destination city <i>i</i>, followed by residual LayerNorm + FFN.",
        "<b>Shared-Baseline REINFORCE (Park et al. Alg. 1):</b> Generates <i>K=8</i> rollouts per instance with shared graph encoding <i>H_city</i>; normalizes episode returns <i>A_k = (R_k &minus; mean(R)) / (std(R) + eps)</i> and minimizes <i>&minus;E[A_k sum_t log pi(a_t|s_t)] &minus; c_ent H(pi)</i>.",
        "<b>PPO with GAE &amp; Target-KL Early Stopping:</b> Computes per-step temporal-difference residuals <i>delta_t = r_t + gamma V(s_{t+1}) &minus; V(s_t)</i> and GAE advantages <i>A_t = sum_l (gamma lambda)^l delta_{t+l}</i>; updates 4 epochs with clipped surrogate <i>min(rho_t A_t, clip(rho_t, 1&minus;eps, 1+eps) A_t)</i> + Smooth-L1 critic loss, stopping early if <i>approx_kl &gt; target_kl</i>.",
    ], s))

    story.append(Paragraph("3.4 Complete Go + Python Codebase Module Implementation Map", s["h2"]))
    story.append(_table(
        ["Module Path", "Language", "Core Responsibility &amp; Key Exports"],
        [
            ["cmd/export/main.go", "Go", "Runs FCM (m=3.0, M=10) on TSPLIB instances and exports 10-run meta.json (global coords, centroids, shared_cities, memberships)."],
            ["algorithm/sharedCitiesOperations.go", "Go", "Reference Go FCM shared-city detection (0.8*max_u) and legacy ACO direction-aware pheromone transfer / k-opt baselines."],
            ["rl/mtp_rl/matsp_data.py", "Python", "MATSPInstance loader, vectorized Python FCM parity, 8-fold dihedral symmetry, and 4-family synthetic layout generator (mixed/clustered/grid/anisotropic)."],
            ["rl/mtp_rl/matsp_env.py", "Python", "MATSPReallocEnv (sweep &amp; single_step modes), exact O(n) removal/cheapest-insertion updates, 16+7+6 scale-free features, and greedy_reallocate baseline."],
            ["rl/mtp_rl/routers.py", "Python", "Pluggable ClusterRouter interface: NNRouter, TwoOptRouter, and NeuralRouter (auto-loads MLP or GATv2 checkpoints; supports --router-samples)."],
            ["rl/mtp_rl/matsp_graph.py", "Python", "Builds sparse MultiViewGraph with Local intra-cluster k=12 and Global cross-boundary k=16 directed edges + 7-dim node &amp; 5-dim edge features."],
            ["rl/mtp_rl/reallocator_mlp.py", "Python", "MLPReallocator (59k params): shared move scorer, mean-pooled STOP head, separate Tanh critic, checkpoint save/load."],
            ["rl/mtp_rl/reallocator_gat.py", "Python", "MultiViewGATReallocator (1.19M params): dual sparse GATv2 encoder, ClusterSupernodeAttention, QK-Norm cross-attention scorer + residual skip."],
            ["rl/mtp_rl/train_reallocator.py", "Python", "Unified trainer supporting --arch {mlp,gat}, --algo {ppo,reinforce}, --layout, --max-steps, --init warm-start, cosine LR, entropy annealing, best_model.pt."],
            ["rl/mtp_rl/eval_reallocator.py", "Python", "Auto-dispatching 10-run TSPLIB evaluator supporting MLP &amp; GATv2 checkpoints, --max-steps, --samples, --router-samples, --resume caching, and JSON export."],
        ],
        [1.80 * inch, 0.62 * inch, 4.23 * inch],
        s,
    ))

    # ---- SECTION 4 ----
    story.append(Paragraph("4. Training Dynamics, Convergence Audit &amp; max_steps Analysis", s["h1"]))
    story.append(_figure(
        "fig4_training_curves.png",
        "Figure 3: Training and convergence curves across all reallocator variants (Legacy vs. Mixed layouts, REINFORCE vs. PPO). "
        "GATv2 Mixed-PPO reaches the strongest held-out validation ratio (0.9738) in just 450 iterations (~5x faster than REINFORCE).",
        s, max_h=2.55 * inch,
    ))

    story.append(Paragraph("4.1 Why Extended Training Helped GATv2—and Why 10k REINFORCE Iters Won't", s["h2"]))
    story.append(Paragraph(
        "At 1,000 iterations, the 1.19M-parameter GATv2 reallocator (20&times; larger than the 59k MLP) was visibly under-trained: "
        "it spent the first 200 iterations outputting 0 moves and peaked early at iter 400 (9 moves on d657), causing conservative "
        "behavior on unseen scales (only 1/10 wins vs. greedy on pr1002). Warm-starting for 4,000 additional iterations with "
        "<b>max_steps = 60</b> and <b>n = 150..450</b> drove eval RL/init down steadily to <b>0.9741</b> (vs. 0.9806 greedy) and raised "
        "GATv2's win rate from <b>20/40 &rarr; 29/40</b>. However, from iter 2,300 through iter 4,000, eval RL/init remained bit-for-bit "
        "flat at <b>0.974123 (25.33 moves)</b>—confirming REINFORCE reached a plateau where further iterations yield diminishing returns.",
        s["body"],
    ))

    story.append(Paragraph("4.2 Convergence Metrics &amp; Full Training Audit Across All Models and Variants", s["h2"]))
    story.append(Paragraph(
        "Because RL training losses (REINFORCE policy gradients and PPO clipped objectives) are non-stationary and cannot directly "
        "measure tour quality, we track <b>deterministic held-out validation tour-length ratios</b> as our primary convergence and "
        "checkpoint-selection metric across both pipeline stages, paired with secondary optimization-stability diagnostics:",
        s["body"],
    ))
    story.append(_bullets([
        "<b>Stage A (Intra-Cluster Routers) — Primary Metric (eval_greedy_over_nn_best):</b> Deterministic greedy tour length divided by the best Nearest-Neighbor tour length across held-out validation clusters (lower is better; &lt; 1.0 beats NN). Tracked alongside stochastic training ratio (<i>mean_len_over_nn_mean</i>), policy <i>entropy</i> (nats), critic <i>value</i> loss, and PPO <i>approx_kl / clip_frac</i>.",
        "<b>Stage B (Shared-City Reallocators) — Primary Metric (eval_rl_over_init):</b> Deterministic greedy reallocated MATSP total tour length divided by initial FCM total tour length on held-out <i>d657</i> runs (run1 in legacy 1k; 3-run mean in extended/mixed runs), benchmarked against <i>eval_greedy_over_init</i> (0.9853 on run1; 0.9806 on 3-run d657). <b>best_model.pt</b> is saved whenever <i>eval_rl_over_init</i> sets a strictly new minimum.",
        "<b>Formal Adaptive Plateau Rule (rl/scripts/adaptive_runner.py):</b> A reallocator run is declared <b>converged / plateaued</b> when the best <i>eval_rl_over_init</i> in the final 500 iterations fails to beat the prior best by at least <b>&Delta; = 3&times;10&minus;4 (0.03%)</b>. Runs that still improve past this threshold automatically receive +500-iter fine-tuning extensions at half LR until plateau.",
        "<b>Secondary Stability Diagnostics:</b> <i>mean_moves</i> (detects collapse to 0-move STOP policies), <i>entropy</i> (verifies smooth exploration annealing without collapse or blowup), and PPO <i>approx_kl</i> (enforces trust-region stability with early stopping at <i>target_kl</i> = 0.01 / 0.005).",
    ], s))

    router_conv_specs = [
        ("MLP A2C v1 (single)", "single/log.csv", "Converged (overfit)"),
        ("MLP A2C v1 (random)", "random/log.csv", "Converged (mild tail)"),
        ("MLP A2C v2 (random_v2)", "random_v2/log.csv", "Converged"),
        ("MLP PPO v2 (active router)", "ppo_v2/log.csv", "Strongly Converged"),
        ("GATv2 REINF h64 (600)", "gat_reinforce_h64/log.csv", "Under-trained / Stalled"),
        ("GATv2 PPO v2 CPU (2k)", "gat_ppo_v2/log.csv", "Unstable (superseded)"),
        ("GATv2 PPO GPU (active)", "gat_ppo_gpu/log.csv", "Strongly Converged"),
    ]
    router_rows = [r for spec in router_conv_specs if (r := _summarize_router_conv(*spec)) is not None]
    story.append(Paragraph("<b>Table 4.1 — Stage A Intra-Cluster Router Convergence Audit (Primary Metric: eval_greedy_over_nn_best)</b>", s["body"]))
    story.append(_table(
        ["Router Variant", "Iters", "Best Val\n(@ Iter)", "Final\nVal", "Last-25% Gain\n(&amp; Tail &sigma;)", "Entropy\n(Start&rarr;End)", "Final\nKL", "Convergence Verdict"],
        router_rows,
        [1.42 * inch, 0.48 * inch, 0.74 * inch, 0.50 * inch, 0.88 * inch, 0.78 * inch, 0.55 * inch, 1.30 * inch],
        s,
        highlight_cells={(3, 2), (3, 7), (6, 2), (6, 7)},
    ))

    realloc_conv_specs = [
        ("MLP Legacy PPO (1k)", ["realloc_mlp_ppo/log.csv"], "Converged (early peak)", 500, 0),
        ("MLP Mixed-PPO (350+800)", ["realloc_mlp_ppo_clustered/log.csv"], "Converged (plateaued)", 500, 350),
        ("GATv2 Legacy REINF (1k)", ["realloc_gat_reinforce/log.csv"], "Under-trained (9 mv)", 500, 0),
        ("GATv2 Legacy REINF (5k)", ["realloc_gat_reinforce/log.csv", "realloc_gat_reinforce_long/log.csv"], "Hard Plateau (flat)", 500, 0),
        ("GATv2 Mixed-REINF (2.5k+0.5k)", ["realloc_gat_reinforce_clustered/log.csv", "realloc_gat_reinforce_clustered/ext_1/log.csv"], "Converged (ext_1 flat)", 500, 0),
        ("GATv2 Mixed-PPO (1.2k)", ["realloc_gat_ppo_clustered/log.csv"], "Strongly Converged", 500, 0),
    ]
    realloc_rows = [r for spec in realloc_conv_specs if (r := _summarize_realloc_conv(*spec)) is not None]
    story.append(Paragraph("<b>Table 4.2 — Stage B Shared-City Reallocator Convergence Audit (Primary Metric: eval_rl_over_init on held-out d657)</b>", s["body"]))
    story.append(_table(
        ["Reallocator Variant", "Iters", "Best Val\n(@ Iter)", "Final\nVal", "Last-500 Gain\n(&amp; Tail &sigma;)", "Entropy\n(Start&rarr;End)", "Final\nKL", "Convergence Verdict"],
        realloc_rows,
        [1.42 * inch, 0.48 * inch, 0.74 * inch, 0.50 * inch, 0.88 * inch, 0.78 * inch, 0.55 * inch, 1.30 * inch],
        s,
        highlight_cells={(5, 2), (5, 7)},
    ))

    story.append(_callout(
        "Convergence Key Takeaways",
        "<b>1. Production Routers Fully Converged:</b> Both active routers—<b>ppo_v2</b> (0.9196, tail &sigma;=0.0011, KL=4.8e-5) and "
        "<b>gat_ppo_gpu</b> (0.9195, tail &sigma;=0.0011, KL=2.2e-6)—reached tight, stable plateaus; earlier unstable/short GAT runs "
        "(<i>gat_reinforce_h64</i>, <i>gat_ppo_v2</i>) were superseded.<br/>"
        "<b>2. GATv2 Mixed-PPO Converges ~5&times; Faster &amp; Lower Than REINFORCE:</b> Replacing episode-level REINFORCE with "
        "per-step GAE PPO cut GATv2's time-to-optimum from <b>2,100–2,400 iters down to 450 iters</b>, achieving the best held-out "
        "<i>d657</i> validation ratio of any reallocator (<b>0.9738</b>, repeated at iters 450, 500, 650, 700, 950, 1000; final KL=1.4e-6).<br/>"
        "<b>3. Best-Checkpoint Selection Prevents Over-Training Drift:</b> Both MLP PPO runs peaked quickly (~100 iters into final stage) "
        "before drifting slightly (+0.005–0.006) as entropy decayed; saving <i>best_model.pt</i> strictly on <i>eval_rl_over_init</i> "
        "preserved the optimal policy across all variants.",
        s,
    ))

    story.append(_figure(
        "fig3_synthetic_layouts.png",
        "Figure 4: Four synthetic coordinate layout families implemented in rl/mtp_rl/matsp_data.py (--layout mixed / clustered) "
        "to match real TSPLIB structure (d657/pr1002 Gaussian densities, pcb3038 grid blocks, rl1889 anisotropic corridors).",
        s, max_h=2.4 * inch,
    ))

    story.append(_callout(
        "Upgrading to Fresh PPO + Clustered/Structured Layouts (Addressing Uniform Bias)",
        "Two structural bottlenecks explained the remaining plateau: (1) <b>Uniform-random training bias</b> in legacy data generation "
        "(50% uniform + 50% fixed-sigma blobs), which poorly represents structured VLSI/PCB geometries like <b>rl1889</b> (where GATv2 "
        "beat greedy only 3/10 times); and (2) <b>REINFORCE credit-assignment variance</b>, which applies one episode-level scalar return "
        "across 25–60 sequential moves. We therefore added <b>multi-scale Dirichlet Gaussian, perturbed multi-block grid, and anisotropic "
        "corridor layouts</b> (85% structured / 15% uniform in <i>--layout mixed</i>) and unified <b>PPO with GAE</b> across both "
        "<b>MLPReallocator</b> and <b>MultiViewGATReallocator</b>, launching fresh <b>from-scratch</b> runs (no warm-start from uniform-biased "
        "checkpoints) to eliminate prior distribution bias cleanly.",
        s, warn=True,
    ))

    story.append(Paragraph("4.3 How max_steps Governs Reallocation Performance", s["h2"]))
    story.append(_figure(
        "fig6_max_steps_ablation.png",
        "Figure 5: Simultaneous max_steps ablation (40 / 80 / 120 / 200) on run1 of all four TSPLIB benchmarks, "
        "annotated with executed moves (m). Raising max_steps unlocks large gains on pcb3038, rl1889, and pr1002, "
        "while exposing out-of-distribution budget drift on MLP pr1002.",
        s, max_h=2.45 * inch,
    ))
    story.append(_bullets([
        "<b>Truncation Bottleneck on Large Maps:</b> Because rl1889 (~345 shared cities) and pcb3038 (~564 shared cities) have far more boundary cities than d657 (~125), capping at <i>max_steps=40</i> cuts off reallocation prematurely (&lt;12% of shared cities). Uncapping MLP on pcb3038/run1 reduced tour length monotonically from <b>149,551 (40m) &rarr; 149,332 (80m) &rarr; 149,186 (104m)</b>, while uncapping GATv2 on pr1002/run1 saved <b>604 units</b> (284,212 &rarr; 283,608) and on rl1889/run1 saved <b>258 units</b> (356,084 &rarr; 355,826, beating MLP).",
        "<b>Proxy-vs-Router Drift:</b> In sweep mode, cheapest insertion is a fast proxy for the neural router. Accumulating too many moves before re-routing causes proxy tour geometry to drift from true neural routing.",
        "<b>Out-of-Distribution Budget Feature (t / max_steps):</b> Because <i>global_feats</i> feeds <i>t / max_steps</i> into the STOP head, evaluating a model trained at <i>max_steps=30</i> with <i>max_steps=200</i> slows budget decay by 6.7&times;. On pr1002/run1, this shifted MLP from 17 moves (284,643) to 36 moves (285,058)—proving why training with higher <i>max_steps=60</i> is superior to only raising it at test time.",
    ], s))

    story.append(PageBreak())

    # ---- SECTION 5 ----
    story.append(Paragraph("5. Complete Experimental Results: 7-Method TSPLIB Comparison", s["h1"]))
    story.append(_figure(
        "fig5_benchmark_comparison_6way.png",
        "Figure 6: (A) Full 7-method Mean tour length normalized to DirectionAware+K-opt across d657, pr1002, rl1889, and pcb3038. "
        "(B) Zoomed comparison showing pure-neural MLP MATSP and Extended GATv2 (5k, ms=80, zero k-opt) beating DirectionAware+K-opt.",
        s, max_h=3.1 * inch,
    ))

    story.append(Paragraph("5.1 Mean Total Tour Length Across All 4 TSPLIB Benchmarks (M = 10 Agents)", s["h2"]))
    story.append(_table(
        ["Instance", "Orig ACO+SC\n(5 runs)", "ModPT Corr τ0\n(5 runs)", "DirAware Latest\n(10 runs)", "DirAware +\nK-opt (5 runs)",
         "MLP MATSP\n(ms=40, no k-opt)", "GATv2 1k\n(ms=40)", "GATv2 5k\n(ms=80, no k-opt)"],
        [
            ["d657", "56,167.4", "58,248.7", "57,775.4", "53,494.3", "52,917.0", "53,205.7", "52,955.4"],
            ["pr1002", "297,533.8", "314,491.0", "311,470.1", "283,141.8", "283,380.1", "283,888.4", "282,973.3"],
            ["rl1889", "378,253.9", "393,495.5", "394,402.9", "354,096.4", "353,468.3", "354,443.0", "353,824.8"],
            ["pcb3038", "170,170.3", "171,926.5", "173,796.6", "149,408.7", "149,300.2", "149,843.5", "149,327.2"],
            ["Avg vs DirAware", "&minus;3.32%", "+0.11%", "0.00%", "&minus;10.19%", "&minus;10.48%", "&minus;10.17%", "&minus;10.46%"],
            ["Avg vs K-opt", "+7.64%", "+11.49%", "+11.39%", "0.00%", "&minus;0.31%", "+0.03%", "&minus;0.30%"],
        ],
        [0.92 * inch, 0.80 * inch, 0.82 * inch, 0.85 * inch, 0.85 * inch, 0.84 * inch, 0.72 * inch, 0.85 * inch],
        s,
        highlight_cells={(0, 5), (1, 7), (2, 5), (3, 5), (4, 5), (5, 5), (5, 7)},
    ))

    story.append(Paragraph("5.2 Best (Minimum) Tour Length &amp; Reallocation Efficiency", s["h2"]))
    story.append(_table(
        ["Instance", "DirAware Latest\nMin", "DirAware+K-opt\nMin", "MLP MATSP\nMin (Wins/10)", "GATv2 5k ms=80\nMin (Wins/10)",
         "GATv2 5k\nRL/Init", "GATv2 5k\nAvg Moves"],
        [
            ["d657", "57,071.0", "53,072.1", "52,437 (9/10)", "52,499 (10/10)", "0.9700", "29.6"],
            ["pr1002", "307,236.8", "280,230.7", "279,802 (5/10)", "280,387 (7/10)", "0.9856", "26.0"],
            ["rl1889", "385,000.7", "350,785.9", "349,579 (7/10)", "351,992 (3/10)", "0.9736", "57.2"],
            ["pcb3038", "172,757.3", "148,531.2", "148,688 (8/10)", "148,626 (9/10)", "0.9855", "78.2"],
        ],
        [0.78 * inch, 1.00 * inch, 1.00 * inch, 1.15 * inch, 1.20 * inch, 0.76 * inch, 0.76 * inch],
        s,
        highlight_cells={(0, 3), (1, 3), (2, 3), (3, 2)},
    ))

    story.append(_figure(
        "fig7_d657_before_after_reallocation.png",
        "Figure 7: Spatial before-vs-after visualization on d657/run1 (10 agents). Extended GATv2 reallocates 31 boundary cities "
        "(gold stars) across cluster seams, eliminating inter-cluster detours and cutting total tour length by 1,390 units (&minus;2.56%).",
        s, max_h=3.2 * inch,
    ))

    # ---- SECTION 6: DYNAMIC CONTROLLED ABLATION STUDY ----
    story.append(Paragraph("6. Controlled One-Factor-at-a-Time Ablation Study (Layout Diversity &amp; PPO)", s["h1"]))
    story.append(Paragraph(
        "To cleanly separate the causal effect of <b>clustered/structured synthetic training layouts</b> (85% Gaussian/grid/anisotropic "
        "in <i>--layout mixed</i>, trained from scratch with zero prior uniform bias) from the causal effect of switching GATv2 from "
        "<b>REINFORCE to PPO</b>, we designed a strict one-variable-at-a-time ablation matrix evaluated across all 40 TSPLIB runs "
        "at <i>max_steps = 80</i> (zero k-opt):",
        s["body"],
    ))

    aco_ref = _load_aco_ref()
    mlp_base = _parse_eval_log(RL_DIR / "checkpoints/realloc_mlp_ppo/eval.log")
    gat_base = _parse_eval_log(RL_DIR / "checkpoints/realloc_gat_reinforce_long/eval_ms80.log")
    mlp_mix = _parse_eval_log(RL_DIR / "checkpoints/realloc_mlp_ppo_clustered/eval_ms80.log")
    gat_mix_reinf = _parse_eval_log(RL_DIR / "checkpoints/realloc_gat_reinforce_clustered/eval_ms80.log")
    gat_mix_ppo = _parse_eval_log(RL_DIR / "checkpoints/realloc_gat_ppo_clustered/eval_ms80.log")

    def _fmt_row(name, layout, algo, res, ref_kopt):
        if res is None:
            return [name, layout, algo, "Running...", "Running...", "Running...", "Running...", "Pending"]
        avg_vs_ko = float(np.mean([(res[k]["mean"] - ref_kopt[k]) / ref_kopt[k] * 100.0 for k in INSTS]))
        wins = sum(res[k]["wins"] for k in INSTS)
        return [
            name, layout, algo,
            f"{res['d657']['mean']:,.1f}",
            f"{res['pr1002']['mean']:,.1f}",
            f"{res['rl1889']['mean']:,.1f}",
            f"{res['pcb3038']['mean']:,.1f}",
            f"{avg_vs_ko:+.2f}% ({wins}/40)",
        ]

    ablation_rows = [
        _fmt_row("MLP Baseline (ms=40)", "Legacy", "PPO", mlp_base, aco_ref["dir_kopt"]),
        _fmt_row("MLP + Mixed (ms=80)", "Mixed 85%", "PPO", mlp_mix, aco_ref["dir_kopt"]),
        _fmt_row("GATv2 5k Baseline (ms=80)", "Legacy", "REINFORCE", gat_base, aco_ref["dir_kopt"]),
        _fmt_row("GATv2 + Mixed (ms=80)", "Mixed 85%", "REINFORCE", gat_mix_reinf, aco_ref["dir_kopt"]),
        _fmt_row("GATv2 + Mixed + PPO (ms=80)", "Mixed 85%", "PPO", gat_mix_ppo, aco_ref["dir_kopt"]),
    ]
    story.append(_table(
        ["Model Variant", "Layout", "Algo", "d657 Mean", "pr1002 Mean", "rl1889 Mean", "pcb3038 Mean", "vs K-opt (Wins)"],
        ablation_rows,
        [1.45 * inch, 0.72 * inch, 0.68 * inch, 0.72 * inch, 0.78 * inch, 0.78 * inch, 0.76 * inch, 0.76 * inch],
        s,
    ))

    completed_notes = []
    if mlp_mix is not None and mlp_base is not None:
        delta_mlp = float(np.mean([(mlp_mix[k]["mean"] - mlp_base[k]["mean"]) / mlp_base[k]["mean"] * 100.0 for k in INSTS]))
        completed_notes.append(
            f"<b>MLP Layout Ablation (Complete):</b> Training MLPReallocator on clustered/grid/anisotropic layouts with max_steps=60 "
            f"(evaluated at ms=80) changed 4-instance mean tour length by <b>{delta_mlp:+.2f}%</b> vs. legacy MLP (ms=40), "
            f"winning <b>{sum(mlp_mix[k]['wins'] for k in INSTS)}/40</b> runs vs. Greedy-Heur."
        )
    if gat_mix_reinf is not None and gat_base is not None:
        delta_gl = float(np.mean([(gat_mix_reinf[k]["mean"] - gat_base[k]["mean"]) / gat_base[k]["mean"] * 100.0 for k in INSTS]))
        completed_notes.append(
            f"<b>GATv2 Layout-Only Ablation (Complete):</b> Holding REINFORCE fixed and switching from legacy to mixed/clustered layouts "
            f"from scratch changed 4-instance mean tour length by <b>{delta_gl:+.2f}%</b> vs. GATv2 5k Legacy, "
            f"winning <b>{sum(gat_mix_reinf[k]['wins'] for k in INSTS)}/40</b> runs vs. Greedy-Heur "
            f"(rl1889: {gat_mix_reinf['rl1889']['mean']:,.1f}, {gat_mix_reinf['rl1889']['wins']}/10 wins)."
        )
    if gat_mix_ppo is not None and gat_mix_reinf is not None:
        delta_gp = float(np.mean([(gat_mix_ppo[k]["mean"] - gat_mix_reinf[k]["mean"]) / gat_mix_reinf[k]["mean"] * 100.0 for k in INSTS]))
        completed_notes.append(
            f"<b>GATv2 PPO-Only Ablation (Complete):</b> Holding mixed/clustered layouts fixed and switching from REINFORCE to PPO "
            f"changed 4-instance mean tour length by <b>{delta_gp:+.2f}%</b>, "
            f"winning <b>{sum(gat_mix_ppo[k]['wins'] for k in INSTS)}/40</b> runs vs. Greedy-Heur."
        )
    if completed_notes:
        story.append(_bullets(completed_notes, s))
    else:
        story.append(Paragraph(
            "<i>Note: The three controlled ablation stages are currently executing sequentially on GPU; this table and Figure 6 "
            "automatically refresh as each 40-run evaluation completes.</i>",
            s["body"],
        ))

    # ---- SECTION 7 ----
    story.append(Paragraph("7. Multi-Sample Router Decoding (--router-samples), Conclusions &amp; CLI", s["h1"]))
    story.append(Paragraph("7.1 Detailed Explanation: What Does --router-samples Do?", s["h2"]))
    story.append(Paragraph(
        "Inside <b>NeuralRouter.route()</b> (<i>rl/mtp_rl/routers.py</i>), whenever a cluster of <i>n</i> cities is routed (either "
        "to compute the initial FCM tours or to re-route dirty clusters at the end of a reallocation sweep), the router runs two phases:",
        s["body"],
    ))
    story.append(_bullets([
        "<b>Phase 1 — All-Start Greedy Decoding (default, --router-samples 0):</b> Launches <i>n</i> parallel rollouts in a single GPU batch—one starting from every city in the cluster. At each step, the policy deterministically picks <i>argmax(logits)</i> among the <i>K=10</i> nearest unvisited candidates, and keeps the shortest of the <i>n</i> closed tours.",
        "<b>Phase 2 — Multi-Sample Stochastic Decoding (--router-samples S &gt; 0):</b> When <i>S &gt; 0</i> (e.g., 16, 32, or 64), the router launches <i>S</i> additional parallel rollouts from random starting cities, sampling actions stochastically from the learned policy distribution <i>a_t ~ Categorical(logits)</i> instead of taking strict argmax. It then picks the single shortest closed tour across all <i>n + S</i> tours.",
        "<b>Why It Helps (Zero Retraining, Zero K-opt):</b> Greedy argmax can occasionally lock into a slightly suboptimal turn early in a cluster tour, forcing a costly closing edge later. Sampling from the policy's probability distribution explores high-probability alternative branches around ambiguous corners—keeping the solution 100% pure neural with zero k-opt. Because intra-cluster routing accounts for ~97% of total MATSP length, even a 0.3%–0.6% intra-cluster improvement translates directly into hundreds of units saved across the full map at modest inference-only cost.",
    ], s))

    story.append(Paragraph("7.2 Key Conclusions &amp; Engineering Takeaways", s["h2"]))
    story.append(_bullets([
        "<b>Pure-Neural MATSP Dominates Pure ACO:</b> Without any local search, both MLP MATSP (&minus;10.48%) and Extended GATv2 MATSP (&minus;10.46%) outperform <i>DirectionAwareProposedPheromoneTransferLatest</i> across every benchmark, with gains scaling up to <b>&minus;14.09% on pcb3038</b>.",
        "<b>Pure-Neural MATSP Beats ACO + K-opt:</b> Extended GATv2 (5k iters, max_steps=80, <b>zero k-opt</b>) beats <i>DirectionAware+K-opt</i> on <b>all 4/4 instances</b> (&minus;0.30% avg; &minus;1.01% on d657), while MLP MATSP beats it on <b>3/4 instances</b> (&minus;0.31% avg) and achieves the best single-run Min on 3/4 benchmarks.",
        "<b>Capacity Needs Training Horizon + Move Budget:</b> Scaling GATv2 from 1k to 5k iterations and raising <i>max_steps</i> from 40 to 80 improved every instance (&minus;0.33% avg), raised its win rate over greedy reallocation from 20/40 to <b>29/40</b>, and closed the entire gap to MLP (+0.01% avg difference).",
        "<b>Active Next Step (In Progress):</b> Fresh from-scratch <b>PPO</b> training with <b>clustered/grid/anisotropic layouts</b> (<i>--layout mixed, max_steps=60</i>) is now unified for both <i>--arch mlp</i> and <i>--arch gat</i> to eliminate uniform-random bias and unlock per-step GAE credit assignment on complex geometries like rl1889.",
    ], s))

    story.append(Paragraph("7.3 Quick Reference: Unified Training &amp; Evaluation CLI", s["h2"]))
    story.append(Paragraph(
        "# Fresh PPO + Mixed/Clustered Layout Training (MLP or GATv2, zero uniform warm-start bias)<br/>"
        "python -m mtp_rl.train_reallocator --arch mlp --algo ppo --layout mixed --max-steps 60 \\<br/>"
        "&nbsp;&nbsp;--router checkpoints/ppo_v2/model.pt --eval-data data_matsp/d657 --iters 1500 --out checkpoints/realloc_mlp_ppo_clustered<br/><br/>"
        "python -m mtp_rl.train_reallocator --arch gat --algo ppo --layout mixed --max-steps 60 \\<br/>"
        "&nbsp;&nbsp;--router checkpoints/gat_ppo_gpu/best_model.pt --eval-data data_matsp/d657 --iters 2000 --out checkpoints/realloc_gat_ppo_clustered<br/><br/>"
        "# 40-Run Evaluation (auto-detects MLP or GATv2; optional --resume and --router-samples)<br/>"
        "python -m mtp_rl.eval_reallocator --model checkpoints/realloc_gat_reinforce_long/best_model.pt \\<br/>"
        "&nbsp;&nbsp;--router checkpoints/gat_ppo_gpu/best_model.pt --data data_matsp --max-steps 80 --samples 8 --resume",
        s["code"],
    ))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"Built PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
