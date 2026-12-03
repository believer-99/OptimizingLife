"""MLP Actor-Critic for MATSP shared-city reallocation (branch DRL-MATSP).

Scores every candidate move (city, from_agent -> to_agent) using a shared Tanh MLP over
scale-free counterfactual route-length, cluster-load, fairness, and FCM features, plus a
dedicated STOP logit (action 0) and a separate Tanh critic.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .matsp_env import GLOBAL_FEATS, MOVE_FEATS


def _tanh_mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class MLPReallocator(nn.Module):
    """Slot-scoring MLP actor-critic with action 0 = STOP and actions 1..P = candidate moves."""

    arch: str = "mlp_realloc"

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.hidden = hidden
        self.move_actor = _tanh_mlp(MOVE_FEATS + GLOBAL_FEATS, hidden, 1)
        # STOP head & critic see global state + pooled move summary (mean move_feats)
        self.stop_head = _tanh_mlp(GLOBAL_FEATS + MOVE_FEATS, hidden, 1)
        self.critic = _tanh_mlp(GLOBAL_FEATS + MOVE_FEATS, hidden, 1)

    def config_dict(self) -> dict:
        return dict(arch=self.arch, hidden=self.hidden)

    @staticmethod
    def _pool_moves(move_feats: torch.Tensor) -> torch.Tensor:
        if move_feats.shape[0] == 0:
            return torch.zeros(MOVE_FEATS, dtype=move_feats.dtype, device=move_feats.device)
        return torch.asinh(move_feats).mean(dim=0)

    def logits(self, move_feats: torch.Tensor, global_feats: torch.Tensor) -> torch.Tensor:
        """move_feats (P, F_m), global_feats (F_g,) -> logits (P + 1,) with index 0 = STOP."""
        g_in = torch.asinh(global_feats)
        pooled = self._pool_moves(move_feats)
        stop_logit = self.stop_head(torch.cat([g_in, pooled], dim=-1))  # (1,)
        if move_feats.shape[0] == 0:
            return stop_logit
        m_in = torch.asinh(move_feats)
        g_rep = g_in.unsqueeze(0).expand(m_in.shape[0], -1)
        move_logits = self.move_actor(torch.cat([m_in, g_rep], dim=-1)).squeeze(-1)  # (P,)
        return torch.cat([stop_logit, move_logits], dim=0)

    def value(self, move_feats: torch.Tensor, global_feats: torch.Tensor) -> torch.Tensor:
        g_in = torch.asinh(global_feats)
        pooled = self._pool_moves(move_feats)
        return self.critic(torch.cat([g_in, pooled], dim=-1)).squeeze(-1)

    def dist(self, move_feats: torch.Tensor, global_feats: torch.Tensor) -> Categorical:
        return Categorical(logits=self.logits(move_feats, global_feats))


def save_reallocator(path: Path, model: MLPReallocator) -> None:
    torch.save({"config": model.config_dict(), "state_dict": model.state_dict()}, path)


def load_reallocator(path: str | Path, device: torch.device) -> MLPReallocator:
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = MLPReallocator(hidden=cfg.get("hidden", 128))
    model.load_state_dict(payload["state_dict"])
    return model.to(device)
