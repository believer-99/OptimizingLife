import numpy as np
import torch

from mtp_rl.data import Cluster
from mtp_rl.env import TSPEnv
from mtp_rl.features import cluster_scale
from mtp_rl.graph import EDGE_FEATS, NODE_FEATS, build_cluster_graph


def _make_cluster(n=25, seed=0, shift=(0.0, 0.0), mult=1.0) -> Cluster:
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2)) * 1000.0 * mult + np.asarray(shift, dtype=np.float64)
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    return Cluster("test", 0, np.arange(n), pts, dist)


def test_graph_shapes_and_finite():
    c = _make_cluster(n=25, seed=1)
    env = TSPEnv(c.dist, k=10)
    scale = cluster_scale(env)
    g = build_cluster_graph(c, scale=scale, k_graph=12, neigh=env.neigh)

    assert g.num_nodes == 25
    assert g.num_edges == 25 * (12 + 1)  # k_graph neighbors + self-loop per node
    assert g.node_feats.shape == (25, NODE_FEATS)
    assert g.edge_index.shape == (2, 25 * 13)
    assert g.edge_attr.shape == (25 * 13, EDGE_FEATS)
    assert torch.isfinite(g.node_feats).all()
    assert torch.isfinite(g.edge_attr).all()
    # Last N edges are self-loops with distance 0 and is_self == 1
    assert torch.all(g.edge_index[0, -25:] == g.edge_index[1, -25:])
    assert torch.allclose(g.edge_attr[-25:, 0], torch.zeros(25))
    assert torch.allclose(g.edge_attr[-25:, 4], torch.ones(25))


def test_graph_clamps_k_graph_on_small_cluster():
    c = _make_cluster(n=5, seed=2)
    g = build_cluster_graph(c, k_graph=16)
    # Max neighbors without self is n - 1 = 4, plus 1 self-loop = 5 edges per node
    assert g.num_edges == 5 * 5


def test_graph_translation_and_scale_invariance():
    c1 = _make_cluster(n=20, seed=3, shift=(0.0, 0.0), mult=1.0)
    c2 = _make_cluster(n=20, seed=3, shift=(5000.0, -3000.0), mult=7.5)
    g1 = build_cluster_graph(c1, k_graph=10)
    g2 = build_cluster_graph(c2, k_graph=10)

    assert torch.equal(g1.edge_index, g2.edge_index)
    assert torch.allclose(g1.node_feats, g2.node_feats, atol=1e-5)
    assert torch.allclose(g1.edge_attr, g2.edge_attr, atol=1e-5)


def test_graph_augmentation_preserves_distances_and_topology():
    c = _make_cluster(n=20, seed=4)
    g_raw = build_cluster_graph(c, k_graph=8, augment=False)
    g_aug = build_cluster_graph(c, k_graph=8, augment=True, rng=np.random.default_rng(42))

    # Topology and scalar distances are invariant under rigid 2D rotation/reflection
    assert torch.equal(g_raw.edge_index, g_aug.edge_index)
    assert torch.allclose(g_raw.node_feats[:, 2:], g_aug.node_feats[:, 2:], atol=1e-5)
    assert torch.allclose(g_raw.edge_attr[:, 0], g_aug.edge_attr[:, 0], atol=1e-5)
    assert torch.allclose(g_raw.edge_attr[:, 3:], g_aug.edge_attr[:, 3:], atol=1e-5)
    # Coordinates themselves should have rotated/reflected
    assert not torch.allclose(g_raw.node_feats[:, :2], g_aug.node_feats[:, :2], atol=1e-3)
