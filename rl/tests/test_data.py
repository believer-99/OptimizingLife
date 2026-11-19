import json
from pathlib import Path

import numpy as np
import pytest

from mtp_rl.data import load_instance

DATA = Path(__file__).resolve().parents[1] / "data"


def _fake_run(tmp_path):
    d = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype="<f8")
    d.tofile(tmp_path / "cluster_0.bin")
    meta = {"instance": "x", "clusters": [{"id": 0, "size": 3, "file": "cluster_0.bin",
            "cities": [4, 7, 9], "coords": [[0, 0], [1, 0], [2, 0]]}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return d


def test_load_fake(tmp_path):
    d = _fake_run(tmp_path)
    (c,) = load_instance(tmp_path)
    assert c.size == 3 and list(c.cities) == [4, 7, 9]
    assert np.array_equal(c.dist, d)


def test_bad_size(tmp_path):
    _fake_run(tmp_path)
    np.zeros(5, dtype="<f8").tofile(tmp_path / "cluster_0.bin")
    with pytest.raises(ValueError):
        load_instance(tmp_path)


@pytest.mark.skipif(not (DATA / "d657" / "run1").exists(), reason="run the Go export first")
def test_real_clusters_are_symmetric():
    for c in load_instance(DATA / "d657" / "run1"):
        assert np.allclose(c.dist, c.dist.T)
        assert np.all(np.diag(c.dist) == 0)
        assert c.dist.shape == (c.size, c.size) == (len(c.cities),) * 2
