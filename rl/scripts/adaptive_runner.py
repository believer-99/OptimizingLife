"""Adaptive training orchestrator with automatic +500-iter plateau extension and report updates."""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RL_DIR = REPO / "rl"
SCRIPTS_DIR = Path(__file__).resolve().parent
PY = str(RL_DIR / ".venv/bin/python")
MIN_IMPROVEMENT = 3e-4  # 0.03% improvement threshold to justify another +500 iters


def log_msg(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_eval_series(log_csv: Path) -> list[tuple[int, float]]:
    if not log_csv.exists():
        return []
    out: list[tuple[int, float]] = []
    with open(log_csv) as f:
        for r in csv.DictReader(f):
            try:
                out.append((int(float(r["iter"])), float(r["eval_rl_over_init"])))
            except (KeyError, ValueError):
                continue
    return out


def improved_in_tail(series: list[tuple[int, float]], tail_iters: int = 500) -> bool:
    """Return True if a strictly new best (> MIN_IMPROVEMENT) occurred in the final `tail_iters`."""
    if len(series) < 2:
        return False
    max_it = series[-1][0]
    earlier = [v for it, v in series if it <= max_it - tail_iters]
    recent = [v for it, v in series if it > max_it - tail_iters]
    if not recent:
        return False
    if not earlier:
        # Entire run <= tail_iters: check if final half beat first half
        mid = max(1, len(series) // 2)
        return min(v for _, v in series[mid:]) < min(v for _, v in series[:mid]) - MIN_IMPROVEMENT
    return min(recent) < min(earlier) - MIN_IMPROVEMENT


def run_cmd(cmd: list[str], cwd: Path, log_path: Path | None = None) -> None:
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as lf:
            subprocess.run(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, cwd=str(cwd), check=True)


def train_with_adaptive_extensions(
    name: str,
    out_dir: Path,
    base_args: list[str],
    initial_iters: int,
    ext_lr: float,
    eval_every_ext: int = 50,
    max_extensions: int = 4,
    ext_iters: int = 500,
    deadline_ts: float | None = None,
) -> None:
    """Train initial budget, then automatically extend +500 iters while eval continues improving."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_msg(f"=== Starting {name} (initial {initial_iters} iters) -> {out_dir.name} ===")
    cmd = [PY, "-u", "-m", "mtp_rl.train_reallocator", *base_args, "--iters", str(initial_iters), "--out", str(out_dir)]
    run_cmd(cmd, cwd=RL_DIR, log_path=out_dir / "train.log")

    series = parse_eval_series(out_dir / "log.csv")
    best_val = min(v for _, v in series) if series else float("inf")
    keep_going = improved_in_tail(series, tail_iters=500)
    log_msg(
        f"{name} initial run done: best eval RL/init={best_val:.4f} | "
        f"improved_in_last_500={keep_going}"
    )

    ext_idx = 0
    while keep_going and ext_idx < max_extensions:
        if deadline_ts is not None and time.time() >= deadline_ts:
            log_msg(f"{name}: reached pre-lunch time guard; stopping extensions to run evaluation.")
            break
        ext_idx += 1
        ext_dir = out_dir / f"ext_{ext_idx}"
        ext_dir.mkdir(parents=True, exist_ok=True)
        init_ckpt = out_dir / "best_model.pt"

        # Strip any previous --init / --lr / --eval-every from base_args for clean extension
        clean_args: list[str] = []
        skip_next = False
        for a in base_args:
            if skip_next:
                skip_next = False
                continue
            if a in ("--init", "--lr", "--eval-every"):
                skip_next = True
                continue
            clean_args.append(a)

        ext_cmd = [
            PY, "-u", "-m", "mtp_rl.train_reallocator",
            *clean_args,
            "--init", str(init_ckpt),
            "--lr", str(ext_lr),
            "--eval-every", str(eval_every_ext),
            "--iters", str(ext_iters),
            "--seed", str(500 + ext_idx * 17),
            "--out", str(ext_dir),
        ]
        log_msg(f"{name}: extending +{ext_iters} iters (ext_{ext_idx}/{max_extensions}, lr={ext_lr})...")
        run_cmd(ext_cmd, cwd=RL_DIR, log_path=ext_dir / "train.log")

        ext_series = parse_eval_series(ext_dir / "log.csv")
        ext_best = min(v for _, v in ext_series) if ext_series else float("inf")
        gain = best_val - ext_best
        if ext_best < best_val - MIN_IMPROVEMENT:
            shutil.copy2(ext_dir / "best_model.pt", out_dir / "best_model.pt")
            log_msg(
                f"{name} ext_{ext_idx} IMPROVED: {best_val:.4f} -> {ext_best:.4f} (gain {gain:.4f}); "
                f"promoted best_model.pt and continuing!"
            )
            best_val = ext_best
            keep_going = True
        else:
            log_msg(
                f"{name} ext_{ext_idx} plateaued (ext_best={ext_best:.4f} vs prev_best={best_val:.4f}, "
                f"gain={gain:+.4f} < {MIN_IMPROVEMENT}); stopping extensions."
            )
            keep_going = False


def eval_and_update_report(
    tag: str,
    model_path: Path,
    router_path: str,
    save_name: str,
    eval_log: Path,
) -> None:
    log_msg(f"Evaluating {tag} across 40 TSPLIB runs (max_steps=80, samples=8)...")
    cmd = [
        PY, "-u", "-m", "mtp_rl.eval_reallocator",
        "--model", str(model_path),
        "--router", router_path,
        "--data", "data_matsp",
        "--max-steps", "80",
        "--samples", "8",
        "--save", save_name,
    ]
    run_cmd(cmd, cwd=RL_DIR, log_path=eval_log)

    log_msg(f"Regenerating all plots and PDF report after {tag}...")
    run_cmd([PY, "-u", str(SCRIPTS_DIR / "plot_reallocation.py")], cwd=RL_DIR)
    run_cmd([PY, "-u", str(SCRIPTS_DIR / "build_reallocation_report.py")], cwd=RL_DIR)

    subprocess.run(
        ["git", "add", "results/MATSP_Reallocation", "docs/MATSP_Shared_City_Reallocation_Report.pdf"],
        cwd=str(REPO), check=False,
    )
    subprocess.run(
        ["git", "commit", "-m", f"Update MATSP plots and PDF report with {tag} evaluation results"],
        cwd=str(REPO), check=False,
    )
    log_msg(f"Report & git commit updated for {tag}!")


def main() -> None:
    # Soft time guards so all 3 evaluations + report finish before lunch (~12:45 PM IST)
    now = datetime.now()
    # Target 12:10 PM today (same calendar date since it is ~04:40 AM)
    lunch_guard = now.replace(hour=12, minute=10, second=0, microsecond=0).timestamp()
    if lunch_guard < time.time():
        lunch_guard += 86400

    # 1. MLP Mixed-PPO (layout ablation on MLP)
    mlp_dir = RL_DIR / "checkpoints/realloc_mlp_ppo_clustered"
    train_with_adaptive_extensions(
        name="MLP Mixed-PPO",
        out_dir=mlp_dir,
        base_args=[
            "--arch", "mlp", "--algo", "ppo", "--mode", "sweep", "--layout", "mixed",
            "--init", "checkpoints/realloc_mlp_ppo_clustered/init_mid.pt",
            "--router", "checkpoints/ppo_v2/model.pt",
            "--eval-data", "data_matsp/d657", "--hidden", "128",
            "--max-steps", "60", "--n-lo", "150", "--n-hi", "450",
            "--rollouts", "8", "--insts-per-iter", "2", "--lr", "1.5e-4",
            "--target-kl", "0.01", "--eval-every", "50", "--seed", "121",
        ],
        initial_iters=800,
        ext_lr=8e-5,
        eval_every_ext=50,
        max_extensions=3,
        ext_iters=500,
        deadline_ts=now.replace(hour=6, minute=30, second=0, microsecond=0).timestamp(),
    )
    eval_and_update_report(
        tag="MLP Mixed-PPO (ms=80)",
        model_path=mlp_dir / "best_model.pt",
        router_path="checkpoints/ppo_v2/model.pt",
        save_name="routes_realloc_mlp_clustered.json",
        eval_log=mlp_dir / "eval_ms80.log",
    )

    # 2. GATv2 Ablation A: REINFORCE + Mixed Layout (isolates layout ONLY)
    gat_reinf_dir = RL_DIR / "checkpoints/realloc_gat_reinforce_clustered"
    train_with_adaptive_extensions(
        name="GATv2 Mixed-REINFORCE",
        out_dir=gat_reinf_dir,
        base_args=[
            "--arch", "gat", "--algo", "reinforce", "--mode", "sweep", "--layout", "mixed",
            "--router", "checkpoints/gat_ppo_gpu/best_model.pt",
            "--eval-data", "data_matsp/d657", "--hidden", "128",
            "--gat-layers", "3", "--gat-heads", "4",
            "--max-steps", "60", "--n-lo", "150", "--n-hi", "450",
            "--rollouts", "8", "--insts-per-iter", "2", "--lr", "1e-4",
            "--eval-every", "100", "--seed", "201",
        ],
        initial_iters=2500,
        ext_lr=5e-5,
        eval_every_ext=100,
        max_extensions=4,
        ext_iters=500,
        deadline_ts=now.replace(hour=9, minute=50, second=0, microsecond=0).timestamp(),
    )
    eval_and_update_report(
        tag="GATv2 Mixed-REINFORCE (ms=80)",
        model_path=gat_reinf_dir / "best_model.pt",
        router_path="checkpoints/gat_ppo_gpu/best_model.pt",
        save_name="routes_realloc_gat_reinf_clustered.json",
        eval_log=gat_reinf_dir / "eval_ms80.log",
    )

    # 3. GATv2 Ablation B: PPO + Mixed Layout (isolates PPO vs REINFORCE ONLY)
    gat_ppo_dir = RL_DIR / "checkpoints/realloc_gat_ppo_clustered"
    train_with_adaptive_extensions(
        name="GATv2 Mixed-PPO",
        out_dir=gat_ppo_dir,
        base_args=[
            "--arch", "gat", "--algo", "ppo", "--mode", "sweep", "--layout", "mixed",
            "--router", "checkpoints/gat_ppo_gpu/best_model.pt",
            "--eval-data", "data_matsp/d657", "--hidden", "128",
            "--gat-layers", "3", "--gat-heads", "4",
            "--max-steps", "60", "--n-lo", "150", "--n-hi", "450",
            "--rollouts", "8", "--insts-per-iter", "2", "--lr", "1e-4",
            "--target-kl", "0.005", "--eval-every", "50", "--seed", "202",
        ],
        initial_iters=1200,
        ext_lr=5e-5,
        eval_every_ext=50,
        max_extensions=4,
        ext_iters=500,
        deadline_ts=lunch_guard,
    )
    eval_and_update_report(
        tag="GATv2 Mixed-PPO (ms=80)",
        model_path=gat_ppo_dir / "best_model.pt",
        router_path="checkpoints/gat_ppo_gpu/best_model.pt",
        save_name="routes_realloc_gat_ppo_clustered.json",
        eval_log=gat_ppo_dir / "eval_ms80.log",
    )

    log_msg("ALL_ADAPTIVE_ABLATIONS_AND_REPORTS_COMPLETE")


if __name__ == "__main__":
    main()
