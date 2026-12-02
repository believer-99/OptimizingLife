import numpy as np
import torch

from mtp_rl.matsp_data import random_matsp_instance
from mtp_rl.matsp_env import MATSPReallocEnv
from mtp_rl.reallocator_mlp import MLPReallocator, load_reallocator, save_reallocator
from mtp_rl.routers import NNRouter


def test_mlp_reallocator_forward_backward_and_empty_moves():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    inst = random_matsp_instance(rng, num_agents=10, n_lo=120, n_hi=140)
    env = MATSPReallocEnv(inst, NNRouter(), mode="sweep", max_steps=5)
    obs = env.reset()

    model = MLPReallocator(hidden=32)
    mf = torch.as_tensor(obs["move_feats"])
    gf = torch.as_tensor(obs["global_feats"])
    dist = model.dist(mf, gf)
    assert dist.logits.shape == (obs["num_moves"] + 1,)
    assert torch.isfinite(dist.logits).all()

    a = dist.sample()
    val = model.value(mf, gf)
    loss = -dist.log_prob(a) + val.pow(2)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Empty move list -> only STOP action (index 0)
    empty_dist = model.dist(torch.zeros((0, mf.shape[1])), gf)
    assert empty_dist.logits.shape == (1,) and int(empty_dist.sample().item()) == 0


def test_mlp_reallocator_checkpoint_roundtrip(tmp_path):
    m = MLPReallocator(hidden=48)
    p = tmp_path / "mlp_realloc.pt"
    save_reallocator(p, m)
    loaded = load_reallocator(p, torch.device("cpu"))
    assert loaded.hidden == 48
    for p1, p2 in zip(m.parameters(), loaded.parameters()):
        assert torch.allclose(p1, p2)
