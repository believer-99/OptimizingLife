import numpy as np
import torch

from mtp_rl.matsp_data import random_matsp_instance
from mtp_rl.matsp_env import MATSPReallocEnv
from mtp_rl.matsp_graph import (
    MV_GLOBAL_EDGE_FEATS,
    MV_LOCAL_EDGE_FEATS,
    MV_NODE_FEATS,
    build_multiview_graph,
)
from mtp_rl.reallocator_gat import MultiViewGATReallocator, load_reallocator, save_reallocator
from mtp_rl.routers import NNRouter


def test_multiview_graph_shapes_and_symmetries():
    rng = np.random.default_rng(0)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=140)
    g0 = build_multiview_graph(inst, k_local=8, k_global=12, sym_idx=0)
    g3 = build_multiview_graph(inst, k_local=8, k_global=12, sym_idx=3)

    assert g0.node_feats.shape == (inst.num_cities, MV_NODE_FEATS)
    assert g0.local_edge_attr.shape[1] == MV_LOCAL_EDGE_FEATS
    assert g0.global_edge_attr.shape[1] == MV_GLOBAL_EDGE_FEATS
    assert torch.isfinite(g0.node_feats).all()
    assert torch.isfinite(g0.local_edge_attr).all()
    assert torch.isfinite(g0.global_edge_attr).all()
    # Same topology and scalar distances under dihedral symmetry
    assert torch.equal(g0.global_edge_index, g3.global_edge_index)
    assert torch.allclose(g0.global_edge_attr[:, 0], g3.global_edge_attr[:, 0], atol=1e-5)


def test_multiview_gat_reallocator_forward_backward_and_detach():
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=135)
    env = MATSPReallocEnv(inst, NNRouter(), mode="sweep", max_steps=5)
    obs = env.reset()
    mvg = build_multiview_graph(inst, owner=obs["owner"], k_local=8, k_global=10)

    model = MultiViewGATReallocator(hidden=32, gat_layers=2, gat_heads=4, k_local=8, k_global=10)
    node_emb = model.encode(mvg)
    assert node_emb.shape == (inst.num_cities, 32)

    owner_t = torch.as_tensor(obs["owner"], dtype=torch.long)
    cf_t = torch.as_tensor(obs["cluster_feats"])
    mc_t = torch.as_tensor(obs["move_city"], dtype=torch.long)
    mf_ag = torch.as_tensor(obs["move_from"], dtype=torch.long)
    mt_ag = torch.as_tensor(obs["move_to"], dtype=torch.long)
    mfeat_t = torch.as_tensor(obs["move_feats"])
    gfeat_t = torch.as_tensor(obs["global_feats"])

    # Pure value loss must NOT backprop into MultiViewGATEncoder when detach_critic=True
    _, val = model.logits_and_value(node_emb, owner_t, cf_t, mc_t, mf_ag, mt_ag, mfeat_t, gfeat_t)
    val.pow(2).backward()
    assert all(p.grad is None for p in model.encoder.parameters())

    # Actor loss MUST backprop cleanly through encoder, cluster_attn, and skip_net
    model.zero_grad()
    node_emb = model.encode(mvg)
    dist, val = model.dist_and_value(node_emb, owner_t, cf_t, mc_t, mf_ag, mt_ag, mfeat_t, gfeat_t)
    assert dist.logits.shape == (obs["num_moves"] + 1,)
    assert torch.isfinite(dist.logits).all()
    a = dist.sample()
    (-dist.log_prob(a) + val.pow(2)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_multiview_gat_reallocator_checkpoint_roundtrip(tmp_path):
    m = MultiViewGATReallocator(hidden=32, gat_layers=2, gat_heads=4, k_local=8, k_global=12)
    p = tmp_path / "gat_realloc.pt"
    save_reallocator(p, m)
    loaded = load_reallocator(p, torch.device("cpu"))
    assert loaded.config_dict() == m.config_dict()
    for p1, p2 in zip(m.parameters(), loaded.parameters()):
        assert torch.allclose(p1, p2)
