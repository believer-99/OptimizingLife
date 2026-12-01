import json
from pathlib import Path

import numpy as np
import torch

from mtp_rl.evaluate import evaluate_run
from mtp_rl.gat import GATActorCritic
from mtp_rl.model import ActorCritic
from mtp_rl.train import load_checkpoint, save_checkpoint


def _write_fake_run(run_dir: Path, sizes=(10, 12)):
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    clusters_meta = []
    offset = 0
    for cid, n in enumerate(sizes):
        pts = rng.random((n, 2)) * 500.0
        dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1).astype("<f8")
        fname = f"cluster_{cid}.bin"
        dist.tofile(run_dir / fname)
        clusters_meta.append(
            dict(
                id=cid,
                size=n,
                cities=list(range(offset, offset + n)),
                coords=pts.reshape(-1).tolist(),
                file=fname,
            )
        )
        offset += n
    (run_dir / "meta.json").write_text(json.dumps(dict(instance="fake", clusters=clusters_meta)))


def test_evaluate_run_with_gat_and_route_export(tmp_path):
    run_dir = tmp_path / "fake" / "run1"
    _write_fake_run(run_dir, sizes=(10, 12))

    dev = torch.device("cpu")
    torch.manual_seed(0)
    model = GATActorCritic(hidden=32, version=2, gat_layers=2, gat_heads=4, k_graph=6).to(dev)
    ckpt = tmp_path / "gat.pt"
    save_checkpoint(ckpt, model)

    loaded = load_checkpoint(ckpt, dev)
    loaded.eval()
    res = evaluate_run(loaded, run_dir, k=6, device=dev, samples=4, save="routes_gat.json")
    assert res["best"] <= res["greedy_best"] + 1e-6
    assert res["greedy_best"] > 0

    exported = json.loads((run_dir / "routes_gat.json").read_text())
    assert len(exported["clusters"]) == 2
    assert sorted(exported["clusters"][0]["route"]) == list(range(10))
    assert sorted(exported["clusters"][1]["route"]) == list(range(10, 22))


def test_load_checkpoint_supports_legacy_mlp_state_dict(tmp_path):
    dev = torch.device("cpu")
    model = ActorCritic(hidden=16, version=2).to(dev)
    legacy_path = tmp_path / "legacy_mlp.pt"
    torch.save(model.state_dict(), legacy_path)

    loaded = load_checkpoint(legacy_path, dev, hidden=16, version=2)
    assert isinstance(loaded, ActorCritic)
    assert loaded.hidden == 16 and loaded.version == 2
