"""MLP actor-critic. The actor is one shared MLP applied to every candidate slot."""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from .features import dims

NEG = -1e9  # finite on purpose: -inf can give NaN gradients


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class ActorCritic(nn.Module):
    arch: str = "mlp"

    def __init__(self, hidden: int = 64, version: int = 1):
        super().__init__()
        c, g, cr = dims(version)
        self.hidden = hidden
        self.version = version
        self.actor = mlp(c + g, hidden, 1)
        self.critic = mlp(cr, hidden, 1)

    def config_dict(self) -> dict:
        return dict(arch=self.arch, hidden=self.hidden, version=self.version)

    def logits(self, cand_f, glob_f, valid):
        """cand_f (B,K,C), glob_f (B,G), valid (B,K) bool -> masked logits (B,K)."""
        g = glob_f[:, None, :].expand(-1, cand_f.shape[1], -1)
        raw = self.actor(torch.cat([cand_f, g], dim=2)).squeeze(-1)
        return raw.masked_fill(~valid, NEG)

    def value(self, crit_f):
        return self.critic(crit_f).squeeze(-1)

    def dist(self, cand_f, glob_f, valid) -> Categorical:
        return Categorical(logits=self.logits(cand_f, glob_f, valid))
