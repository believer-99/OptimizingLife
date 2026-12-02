import numpy as np
import pytest
import torch

from mtp_rl.data import Cluster
from mtp_rl.env import TSPEnv
from mtp_rl.features import build_features, cluster_scale
from mtp_rl.gat import GATActorCritic, GATEncoder, GATv2Layer, _edge_softmax
from mtp_rl.graph import EDGE_FEATS, NODE_FEATS, build_cluster_graph


def _make_cluster(n=15, seed=0) -> Cluster:
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2)) * 1000.0
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    return Cluster("test", 0, np.arange(n), pts, dist)


def test_edge_softmax_sums_to_one_and_handles_isolated_nodes():
    # Node 0 has 2 incoming edges, node 1 has 1, node 2 has 0 (isolated)
    dst = torch.tensor([0, 0, 1], dtype=torch.long)
    scores = torch.tensor([[10.0, -5.0], [12.0, -3.0], [0.5, 0.5]])
    alpha = _edge_softmax(scores, dst, num_nodes=3)
    assert torch.isfinite(alpha).all()
    assert torch.allclose(alpha[:2].sum(dim=0), torch.ones(2))
    assert torch.allclose(alpha[2], torch.ones(2))


def test_gatv2_layer_variable_degree_graph():
    # Arbitrary sparse graph with varying in-degrees (future reallocation scalability)
    h = torch.randn(6, 32)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 1, 2], [0, 0, 0, 3, 4, 5, 3, 4]], dtype=torch.long)
    edge_attr = torch.randn(edge_index.shape[1], EDGE_FEATS)
    layer = GATv2Layer(d_model=32, num_heads=4, edge_dim=EDGE_FEATS)
    out = layer(h, edge_index, edge_attr)
    assert out.shape == (6, 32)
    assert torch.isfinite(out).all()


def test_gat_encoder_output_shape():
    c = _make_cluster(n=18, seed=1)
    g = build_cluster_graph(c, k_graph=8)
    enc = GATEncoder(NODE_FEATS, EDGE_FEATS, d_model=32, num_layers=2, num_heads=4)
    emb = enc(g)
    assert emb.shape == (18, 32)
    assert torch.isfinite(emb).all()


@pytest.mark.parametrize("version", [1, 2])
def test_gat_actor_critic_masks_padding_and_backprops(version):
    torch.manual_seed(0)
    c = _make_cluster(n=10, seed=2)
    env = TSPEnv(c.dist, k=6).reset(np.arange(4))
    scale = cluster_scale(env)
    graph = build_cluster_graph(c, scale=scale, k_graph=6, neigh=env.neigh)

    model = GATActorCritic(hidden=32, version=version, gat_layers=2, gat_heads=4, k_graph=6)
    while not env.done:
        cf, gf, vf, cand, valid = build_features(env, scale, version)
        node_emb = model.encode(graph)
        cur_t = torch.as_tensor(env.cur, dtype=torch.long)
        start_t = torch.as_tensor(env.start, dtype=torch.long)
        vis_t = torch.as_tensor(env.visited, dtype=torch.bool)
        cand_t = torch.as_tensor(cand, dtype=torch.long)
        cf_t = torch.as_tensor(cf)
        gf_t = torch.as_tensor(gf)
        vf_t = torch.as_tensor(vf)
        valid_t = torch.as_tensor(valid, dtype=torch.bool)

        dist = model.dist(node_emb, cur_t, start_t, vis_t, cand_t, cf_t, gf_t, valid_t)
        assert not torch.isnan(dist.logits).any()
        a = dist.sample()
        assert valid_t[torch.arange(4), a].all()
        probs = dist.probs
        assert torch.all(probs[~valid_t] == 0)
        assert torch.allclose(probs.sum(1), torch.ones(4))

        val = model.value(node_emb, cur_t, start_t, vis_t, vf_t)
        loss = -dist.log_prob(a).mean() + val.pow(2).mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.zero_grad()
        env.step(a.numpy())


def test_gat_detach_critic_isolates_encoder_gradients():
    torch.manual_seed(0)
    c = _make_cluster(n=10, seed=3)
    env = TSPEnv(c.dist, k=6).reset(np.arange(4))
    scale = cluster_scale(env)
    graph = build_cluster_graph(c, scale=scale, k_graph=6, neigh=env.neigh)
    cf, gf, vf, cand, valid = build_features(env, scale, 2)

    model = GATActorCritic(
        hidden=32, version=2, gat_layers=2, gat_heads=4, k_graph=6,
        use_skip=True, detach_critic=True,
    )
    node_emb = model.encode(graph)
    cur_t = torch.as_tensor(env.cur, dtype=torch.long)
    start_t = torch.as_tensor(env.start, dtype=torch.long)
    vis_t = torch.as_tensor(env.visited, dtype=torch.bool)
    vf_t = torch.as_tensor(vf)

    # Pure value loss must NOT backpropagate into the GAT encoder
    val_loss = model.value(node_emb, cur_t, start_t, vis_t, vf_t).pow(2).mean()
    val_loss.backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.critic_net.parameters())

    # Actor loss MUST backpropagate into both encoder and skip_net
    model.zero_grad()
    node_emb = model.encode(graph)
    dist = model.dist(
        node_emb, cur_t, start_t, vis_t,
        torch.as_tensor(cand, dtype=torch.long),
        torch.as_tensor(cf), torch.as_tensor(gf), torch.as_tensor(valid, dtype=torch.bool),
    )
    a = dist.sample()
    (-dist.log_prob(a).mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.encoder.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.skip_net.parameters())


def test_gat_bounded_on_extreme_multiblob_outliers():
    """Simulate a multi-blob cluster where inter-blob d/scale ~ 100; logits & grads must stay bounded."""
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    # Two tight blobs separated by 2000 units -> inter-blob distance ~ 100x intra-blob scale
    pts = np.vstack([rng.normal(0, 5, (8, 2)), rng.normal([2000, 0], 5, (8, 2))])
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    c = Cluster("blobs", 0, np.arange(16), pts, dist)
    env = TSPEnv(c.dist, k=6).reset(np.arange(4))
    scale = cluster_scale(env)
    graph = build_cluster_graph(c, scale=scale, k_graph=10, neigh=env.neigh)
    cf, gf, vf, cand, valid = build_features(env, scale, 2)

    model = GATActorCritic(hidden=32, version=2, gat_layers=2, gat_heads=4, k_graph=10, qk_norm=True)
    # Inflate gat_gate to verify bounded tanh residual prevents explosion even when gate grows large
    with torch.no_grad():
        model.gat_gate.fill_(50.0)
    node_emb = model.encode(graph)
    logits = model.logits(
        node_emb,
        torch.as_tensor(env.cur, dtype=torch.long),
        torch.as_tensor(env.start, dtype=torch.long),
        torch.as_tensor(env.visited, dtype=torch.bool),
        torch.as_tensor(cand, dtype=torch.long),
        torch.as_tensor(cf), torch.as_tensor(gf), torch.as_tensor(valid, dtype=torch.bool),
    )
    assert torch.isfinite(logits).all()
    assert logits[torch.as_tensor(valid, dtype=torch.bool)].abs().max() < 20.0
