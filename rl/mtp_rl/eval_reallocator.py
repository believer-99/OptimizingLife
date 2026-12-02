"""Evaluate MLP MATSP reallocator across exported 10-run TSPLIB benchmarks (DRL-MATSP)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .matsp_data import load_matsp_instance
from .matsp_env import greedy_reallocate, precompute_initial_routes
from .reallocator_mlp import load_reallocator
from .routers import make_router
from .train_reallocator import ReallocConfig, resolve_device, rollout_episode


def evaluate_matsp_run(
    model,
    run_dir: Path,
    router,
    device,
    mode: str = "sweep",
    max_steps: int | None = 40,
    samples: int = 8,
    save: str | None = None,
) -> dict:
    inst = load_matsp_instance(run_dir)
    init_r, init_l = precompute_initial_routes(inst, router)
    init_total = float(init_l.sum())

    gr = greedy_reallocate(
        inst, router, mode=mode, max_steps=max_steps,
        initial_routes=init_r, initial_lengths=init_l,
    )
    cfg = ReallocConfig(mode=mode, max_steps=max_steps)
    best_ep = rollout_episode(
        inst, router, model, device, cfg, greedy=True,
        initial_routes=init_r, initial_lengths=init_l,
    )
    greedy_rl_total = best_ep["final_total"]
    for _ in range(samples):
        ep = rollout_episode(
            inst, router, model, device, cfg, greedy=False,
            initial_routes=init_r, initial_lengths=init_l,
        )
        if ep["final_total"] < best_ep["final_total"]:
            best_ep = ep

    if save:
        clusters_out = [
            dict(cluster=m, route=[int(x) for x in r])
            for m, r in enumerate(best_ep["routes"])
        ]
        (run_dir / save).write_text(json.dumps(dict(
            init_total=init_total,
            greedy_realloc_total=gr["final_total"],
            rl_total=best_ep["final_total"],
            moves_made=best_ep["moves_made"],
            clusters=clusters_out,
        )))

    return dict(
        init=init_total,
        greedy_heur=gr["final_total"],
        rl_greedy=greedy_rl_total,
        rl_best=best_ep["final_total"],
        moves=best_ep["moves_made"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to trained MLPReallocator .pt checkpoint")
    ap.add_argument("--router", default="checkpoints/ppo_v2/model.pt", help="'nn', '2opt', or intra-cluster .pt")
    ap.add_argument("--router-hidden", type=int, default=64)
    ap.add_argument("--router-version", type=int, default=2)
    ap.add_argument("--router-samples", type=int, default=0)
    ap.add_argument("--data", default="data_matsp")
    ap.add_argument("--mode", choices=["sweep", "single_step"], default="sweep")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--samples", type=int, default=8, help="extra sampled reallocation sweeps (best-of)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--save", default=None, help="optional routes JSON filename inside each run dir")
    a = ap.parse_args()

    device = resolve_device(a.device)
    model = load_reallocator(a.model, device)
    model.eval()
    router = make_router(
        a.router, device=device, hidden=a.router_hidden,
        version=a.router_version, samples=a.router_samples,
    )
    print(f"loaded MLPReallocator (hidden={model.hidden}) | router={router.name} | device={device}")
    print(f"{'run':<16}{'init_FCM':>10}{'greedy_hr':>10}{'rl_best':>10}{'rl/init':>9}{'hr/init':>9}{'moves':>7}")

    per: dict[str, list[dict]] = {}
    root = Path(a.data)
    if (root / "meta.json").exists():
        run_dirs = [root]
    else:
        run_dirs = sorted(root.glob("*/run*")) or sorted(root.glob("run*"))
    for run in run_dirs:
        r = evaluate_matsp_run(model, run, router, device, a.mode, a.max_steps, a.samples, a.save)
        per.setdefault(run.parent.name, []).append(r)
        print(
            f"{run.parent.name + '/' + run.name:<16}{r['init']:>10.0f}{r['greedy_heur']:>10.0f}"
            f"{r['rl_best']:>10.0f}{r['rl_best']/r['init']:>9.4f}{r['greedy_heur']/r['init']:>9.4f}"
            f"{r['moves']:>7d}",
            flush=True,
        )

    print("\nper instance, mean +- std over runs of (Reallocated / Initial FCM):")
    for inst, rs in per.items():
        rl_r = np.array([x["rl_best"] / x["init"] for x in rs])
        hr_r = np.array([x["greedy_heur"] / x["init"] for x in rs])
        print(
            f"{inst:<10} RL {rl_r.mean():.4f} +- {rl_r.std():.4f} | "
            f"Greedy-Heur {hr_r.mean():.4f} +- {hr_r.std():.4f}  (runs={len(rs)})"
        )


if __name__ == "__main__":
    main()
