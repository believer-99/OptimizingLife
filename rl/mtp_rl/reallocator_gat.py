"""Multi-View GATv2 Actor-Critic for MATSP shared-city reallocation (branch GAT-MATSP).

Architecture adapted from Park, Choi, & Kim (IEEE RA-L 2026) and built on our stabilized
pure-PyTorch `GATv2Layer`:
  1. Dual Multi-View GATv2 Encoder: parallel local (intra-cluster) and global (cross-cluster)
     sparse GATv2 stacks fused at every layer (Park et al. Eq. 3-10).
  2. Global Cluster Supernodes + Inter-Cluster Self-Attention (GGM-analog, Eq. 11-13):
     pools node embeddings per cluster, fuses global MATSP route-length/load/fairness
     features, and attends across all M=10 clusters.
  3. Stabilized Move Pointer Decoder: QK-Norm attention between (city, source cluster, global)
     and (target cluster, move counterfactuals) + bounded GAT residual + Tanh local skip +
     learned STOP head, with detached Tanh critic for PPO and zero-critic support for REINFORCE.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .gat import GATv2Layer
from .matsp_env import CLUSTER_FEATS, GLOBAL_FEATS, MOVE_FEATS
from .matsp_graph import (
    MV_GLOBAL_EDGE_FEATS,
    MV_LOCAL_EDGE_FEATS,
    MV_NODE_FEATS,
    MultiViewGraph,
)


class MultiViewGATEncoder(nn.Module):
    """Dual local/global sparse GATv2 encoder with layer-wise fusion (Park et al. Eq. 10)."""

    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(MV_NODE_FEATS, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.local_layers = nn.ModuleList([
            GATv2Layer(d_model, num_heads=num_heads, edge_dim=MV_LOCAL_EDGE_FEATS)
            for _ in range(num_layers)
        ])
        self.global_layers = nn.ModuleList([
            GATv2Layer(d_model, num_heads=num_heads, edge_dim=MV_GLOBAL_EDGE_FEATS)
            for _ in range(num_layers)
        ])
        self.fuse_projs = nn.ModuleList([nn.Linear(2 * d_model, d_model) for _ in range(num_layers)])
        self.fuse_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(self, graph: MultiViewGraph) -> torch.Tensor:
        nf = torch.asinh(graph.node_feats)
        loc_ea = torch.asinh(graph.local_edge_attr)
        glob_ea = torch.asinh(graph.global_edge_attr)
        h = self.in_proj(nf)
        for loc_l, glob_l, f_proj, f_norm in zip(
            self.local_layers, self.global_layers, self.fuse_projs, self.fuse_norms
        ):
            h_loc = loc_l(h, graph.local_edge_index, loc_ea)
            h_glob = glob_l(h, graph.global_edge_index, glob_ea)
            h = f_norm(h + f_proj(torch.cat([h_loc, h_glob], dim=-1)))
        return h


class ClusterContextAttention(nn.Module):
    """Global Guiding Module (GGM-analog): pools cluster tokens and runs M x M self-attention."""

    def __init__(self, d_model: int = 128, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.feat_proj = nn.Linear(CLUSTER_FEATS, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))
            for _ in range(num_layers)
        ])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(
        self, node_emb: torch.Tensor, owner: torch.Tensor, cluster_feats: torch.Tensor
    ) -> torch.Tensor:
        """node_emb (N, D), owner (N,), cluster_feats (M, F_c) -> refined cluster tokens (M, D)."""
        m = cluster_feats.shape[0]
        d = node_emb.shape[1]
        pooled = torch.zeros((m, d), dtype=node_emb.dtype, device=node_emb.device)
        counts = torch.zeros((m, 1), dtype=node_emb.dtype, device=node_emb.device)
        pooled.index_add_(0, owner, node_emb)
        counts.index_add_(0, owner, torch.ones((owner.shape[0], 1), dtype=node_emb.dtype, device=node_emb.device))
        pooled = pooled / counts.clamp_min(1.0)

        h_c = self.in_norm(pooled + self.feat_proj(torch.asinh(cluster_feats)))  # (M, D)
        x = h_c.unsqueeze(0)  # (1, M, D)
        for mha, n1, ffn, n2 in zip(self.attn_layers, self.norms1, self.ffns, self.norms2):
            attn_out, _ = mha(x, x, x, need_weights=False)
            x = n1(x + attn_out)
            x = n2(x + ffn(x))
        return x.squeeze(0)  # (M, D)


class MultiViewGATReallocator(nn.Module):
    """Multi-View GATv2 + Cluster-Attention actor-critic for MATSP shared-city reallocation."""

    arch: str = "gat_realloc"

    def __init__(
        self,
        hidden: int = 128,
        gat_layers: int = 3,
        gat_heads: int = 4,
        k_local: int = 12,
        k_global: int = 16,
        gat_scale: float = 2.0,
        detach_critic: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.gat_layers = gat_layers
        self.gat_heads = gat_heads
        self.k_local = k_local
        self.k_global = k_global
        self.gat_scale = gat_scale
        self.detach_critic = detach_critic
        self._scale = 1.0 / math.sqrt(hidden)

        self.encoder = MultiViewGATEncoder(d_model=hidden, num_layers=gat_layers, num_heads=gat_heads)
        self.cluster_attn = ClusterContextAttention(d_model=hidden, num_heads=gat_heads, num_layers=2)

        # Query for move (c, from -> to): [h_c, h_V[from], asinh(global_feats)]
        self.query_net = nn.Sequential(
            nn.Linear(2 * hidden + GLOBAL_FEATS, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Key for move (c, from -> to): [h_V[to], asinh(move_feats)]
        self.key_net = nn.Sequential(
            nn.Linear(hidden + MOVE_FEATS, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.q_norm = nn.LayerNorm(hidden)
        self.k_norm = nn.LayerNorm(hidden)

        # Local counterfactual residual skip + learnable bounded GAT gate
        skip_h = min(hidden, 64)
        self.skip_net = nn.Sequential(
            nn.Linear(MOVE_FEATS + GLOBAL_FEATS, skip_h),
            nn.Tanh(),
            nn.Linear(skip_h, skip_h),
            nn.Tanh(),
            nn.Linear(skip_h, 1),
        )
        self.gat_gate = nn.Parameter(torch.tensor(0.05))

        # STOP head (action 0) reads global cluster summary + global state + pooled moves
        self.stop_head = nn.Sequential(
            nn.Linear(hidden + GLOBAL_FEATS + MOVE_FEATS, skip_h),
            nn.Tanh(),
            nn.Linear(skip_h, skip_h),
            nn.Tanh(),
            nn.Linear(skip_h, 1),
        )

        # Detached Tanh critic (for PPO; unused by Shared-Baseline REINFORCE)
        self.critic_net = nn.Sequential(
            nn.Linear(hidden + GLOBAL_FEATS + MOVE_FEATS, skip_h),
            nn.Tanh(),
            nn.Linear(skip_h, skip_h),
            nn.Tanh(),
            nn.Linear(skip_h, 1),
        )

    def config_dict(self) -> dict:
        return dict(
            arch=self.arch,
            hidden=self.hidden,
            gat_layers=self.gat_layers,
            gat_heads=self.gat_heads,
            k_local=self.k_local,
            k_global=self.k_global,
            gat_scale=self.gat_scale,
            detach_critic=self.detach_critic,
        )

    def encode(self, graph: MultiViewGraph) -> torch.Tensor:
        """Encode all N cities with dual local+global GATv2 once per instance -> (N, D)."""
        return self.encoder(graph)

    @staticmethod
    def _pool_moves(move_feats: torch.Tensor) -> torch.Tensor:
        if move_feats.shape[0] == 0:
            return torch.zeros(MOVE_FEATS, dtype=move_feats.dtype, device=move_feats.device)
        return torch.asinh(move_feats).mean(dim=0)

    def logits_and_value(
        self,
        node_emb: torch.Tensor,
        owner: torch.Tensor,
        cluster_feats: torch.Tensor,
        move_city: torch.Tensor,
        move_from: torch.Tensor,
        move_to: torch.Tensor,
        move_feats: torch.Tensor,
        global_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute action logits (P + 1,) [index 0 = STOP] and scalar value estimate."""
        h_v = self.cluster_attn(node_emb, owner, cluster_feats)     # (M, D)
        g_cluster = h_v.mean(dim=0)                                 # (D,)
        g_in = torch.asinh(global_feats)                            # (F_g,)
        pooled_m = self._pool_moves(move_feats)                     # (F_m,)

        stop_logit = self.stop_head(torch.cat([g_cluster, g_in, pooled_m], dim=-1))  # (1,)

        g_crit = g_cluster.detach() if self.detach_critic else g_cluster
        val = self.critic_net(torch.cat([g_crit, g_in, pooled_m], dim=-1)).squeeze(-1)

        p = move_feats.shape[0]
        if p == 0:
            return stop_logit, val

        h_c = node_emb[move_city]                                   # (P, D)
        h_from = h_v[move_from]                                     # (P, D)
        h_to = h_v[move_to]                                         # (P, D)
        g_rep = g_in.unsqueeze(0).expand(p, -1)                     # (P, F_g)
        m_in = torch.asinh(move_feats)                              # (P, F_m)

        q = self.q_norm(self.query_net(torch.cat([h_c, h_from, g_rep], dim=-1)))
        k = self.k_norm(self.key_net(torch.cat([h_to, m_in], dim=-1)))
        gat_score = (q * k).sum(dim=-1) * self._scale
        gat_delta = self.gat_scale * torch.tanh(self.gat_gate) * torch.tanh(gat_score)

        raw_g_rep = global_feats.unsqueeze(0).expand(p, -1)
        skip_score = self.skip_net(torch.cat([move_feats, raw_g_rep], dim=-1)).squeeze(-1)
        move_logits = skip_score + gat_delta
        return torch.cat([stop_logit, move_logits], dim=0), val

    def dist_and_value(
        self,
        node_emb: torch.Tensor,
        owner: torch.Tensor,
        cluster_feats: torch.Tensor,
        move_city: torch.Tensor,
        move_from: torch.Tensor,
        move_to: torch.Tensor,
        move_feats: torch.Tensor,
        global_feats: torch.Tensor,
    ) -> tuple[Categorical, torch.Tensor]:
        logits, val = self.logits_and_value(
            node_emb, owner, cluster_feats, move_city, move_from, move_to, move_feats, global_feats
        )
        return Categorical(logits=logits), val


def save_reallocator(path: Path, model: MultiViewGATReallocator) -> None:
    torch.save({"config": model.config_dict(), "state_dict": model.state_dict()}, path)


def load_reallocator(path: str | Path, device: torch.device) -> MultiViewGATReallocator:
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = MultiViewGATReallocator(
        hidden=cfg.get("hidden", 128),
        gat_layers=cfg.get("gat_layers", 3),
        gat_heads=cfg.get("gat_heads", 4),
        k_local=cfg.get("k_local", 12),
        k_global=cfg.get("k_global", 16),
        gat_scale=cfg.get("gat_scale", 2.0),
        detach_critic=cfg.get("detach_critic", True),
    )
    model.load_state_dict(payload["state_dict"])
    return model.to(device)
