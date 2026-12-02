"""Pure-PyTorch sparse GATv2 encoder and attention actor-critic for intra-cluster routing.

Message passing operates on general sparse `(edge_index, edge_attr)` graphs so the same
`GATv2Layer` and `GATEncoder` scale directly to variable-degree and multi-cluster graphs
(e.g., future city-reallocation tasks) without requiring external GNN libraries.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from .features import dims
from .graph import EDGE_FEATS, NODE_FEATS, ClusterGraph
from .model import NEG


def _edge_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable segment softmax over incoming edges grouped by `dst`.

    Args:
        scores: (E, H) raw attention logits per edge and head.
        dst: (E,) destination node indices in `[0, num_nodes)`.
        num_nodes: total number of nodes `N`.
    Returns:
        (E, H) attention weights summing to 1 over each destination node's incoming edges.
    """
    num_heads = scores.shape[1]
    dst_exp = dst.unsqueeze(-1).expand(-1, num_heads)

    max_per_node = torch.full(
        (num_nodes, num_heads), -1e30, dtype=scores.dtype, device=scores.device
    )
    max_per_node.scatter_reduce_(0, dst_exp, scores, reduce="amax", include_self=True)

    exp_scores = torch.exp(scores - max_per_node[dst])
    denom = torch.zeros((num_nodes, num_heads), dtype=scores.dtype, device=scores.device)
    denom.index_add_(0, dst, exp_scores)
    return exp_scores / denom[dst].clamp_min(1e-12)


class GATv2Layer(nn.Module):
    """Multi-head edge-conditioned GATv2 layer with residual + LayerNorm + FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        edge_dim: int = EDGE_FEATS,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.negative_slope = negative_slope

        self.w_src = nn.Linear(d_model, d_model, bias=False)
        self.w_dst = nn.Linear(d_model, d_model, bias=False)
        self.w_edge = nn.Linear(edge_dim, d_model, bias=False)
        self.w_edge_val = nn.Linear(edge_dim, d_model, bias=False)
        self.attn = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn)

        self.w_out = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        """h: (N, D), edge_index: (2, E) [src, dst], edge_attr: (E, F_e) -> (N, D)."""
        n = h.shape[0]
        src, dst = edge_index[0], edge_index[1]
        H, Dh = self.num_heads, self.head_dim

        h_src = self.w_src(h).view(n, H, Dh)
        h_dst = self.w_dst(h).view(n, H, Dh)
        e_attn = self.w_edge(edge_attr).view(-1, H, Dh)
        e_val = self.w_edge_val(edge_attr).view(-1, H, Dh)

        # GATv2 dynamic attention: a^T LeakyReLU(W_s h_src + W_t h_dst + W_e e_ij)
        act = F.leaky_relu(h_src[src] + h_dst[dst] + e_attn, negative_slope=self.negative_slope)
        scores = (act * self.attn).sum(dim=-1)                        # (E, H)
        alpha = _edge_softmax(scores, dst, n)                         # (E, H)

        msg = (h_src[src] + e_val) * alpha.unsqueeze(-1)              # (E, H, Dh)
        agg = torch.zeros((n, H, Dh), dtype=h.dtype, device=h.device)
        agg.index_add_(0, dst, msg)
        agg = agg.reshape(n, self.d_model)

        h = self.norm1(h + self.w_out(agg))
        h = self.norm2(h + self.ffn(h))
        return h


class GATEncoder(nn.Module):
    """Stack of edge-conditioned GATv2 layers mapping a ClusterGraph to node embeddings."""

    def __init__(
        self,
        node_dim: int = NODE_FEATS,
        edge_dim: int = EDGE_FEATS,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(node_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [GATv2Layer(d_model, num_heads=num_heads, edge_dim=edge_dim) for _ in range(num_layers)]
        )

    def forward(self, graph: ClusterGraph) -> torch.Tensor:
        # Smoothly compress extreme multi-blob outlier ratios (e.g. d/scale ~ 80) while staying ~linear near 0
        nf = torch.asinh(graph.node_feats)
        ea = torch.asinh(graph.edge_attr)
        h = self.in_proj(nf)
        for layer in self.layers:
            h = layer(h, graph.edge_index, ea)
        return h


class GATActorCritic(nn.Module):
    """Cluster-graph GATv2 encoder + step-wise context/candidate attention actor-critic."""

    arch: str = "gat"

    def __init__(
        self,
        hidden: int = 128,
        version: int = 2,
        gat_layers: int = 3,
        gat_heads: int = 4,
        k_graph: int = 16,
        logit_clip: float = 0.0,
        use_skip: bool = True,
        detach_critic: bool = True,
        qk_norm: bool = True,
        gat_scale: float = 2.0,
    ):
        super().__init__()
        c, g, cr = dims(version)
        self.hidden = hidden
        self.version = version
        self.gat_layers = gat_layers
        self.gat_heads = gat_heads
        self.k_graph = k_graph
        self.logit_clip = logit_clip
        self.use_skip = use_skip
        self.detach_critic = detach_critic
        self.qk_norm = qk_norm
        self.gat_scale = gat_scale
        self._scale = 1.0 / math.sqrt(hidden)

        self.encoder = GATEncoder(
            node_dim=NODE_FEATS,
            edge_dim=EDGE_FEATS,
            d_model=hidden,
            num_layers=gat_layers,
            num_heads=gat_heads,
        )

        # Context query: [h_cur, h_start, h_unv_mean, glob_f] -> (M, D)
        self.query_net = nn.Sequential(
            nn.Linear(3 * hidden + g, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Candidate key: [h_cand, cand_f] -> (M, K, D)
        self.cand_net = nn.Sequential(
            nn.Linear(hidden + c, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.q_norm = nn.LayerNorm(hidden) if qk_norm else None
        self.k_norm = nn.LayerNorm(hidden) if qk_norm else None
        # Optional residual local-feature skip so untrained GAT dims don't drown out v2 features
        if use_skip:
            skip_h = min(hidden, 64)
            self.skip_net = nn.Sequential(
                nn.Linear(c + g, skip_h),
                nn.Tanh(),
                nn.Linear(skip_h, skip_h),
                nn.Tanh(),
                nn.Linear(skip_h, 1),
            )
            self.gat_gate = nn.Parameter(torch.tensor(0.05))
        else:
            self.skip_net = None
            self.gat_gate = None

        # Graph-aware critic: [h_cur, h_start, h_unv_mean, crit_f] -> (M, 1)
        self.critic_net = nn.Sequential(
            nn.Linear(3 * hidden + cr, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def config_dict(self) -> dict:
        return dict(
            arch=self.arch,
            hidden=self.hidden,
            version=self.version,
            gat_layers=self.gat_layers,
            gat_heads=self.gat_heads,
            k_graph=self.k_graph,
            logit_clip=self.logit_clip,
            use_skip=self.use_skip,
            detach_critic=self.detach_critic,
            qk_norm=self.qk_norm,
            gat_scale=self.gat_scale,
        )

    def encode(self, graph: ClusterGraph) -> torch.Tensor:
        """Encode all N cities in a cluster once -> (N, D)."""
        return self.encoder(graph)

    @staticmethod
    def unvisited_mean(node_emb: torch.Tensor, visited: torch.Tensor) -> torch.Tensor:
        """Mean embedding of unvisited cities for each state.

        Args:
            node_emb: (N, D)
            visited: (M, N) bool
        Returns:
            (M, D)
        """
        unv = (~visited).to(node_emb.dtype)
        cnt = unv.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return (unv @ node_emb) / cnt

    def logits(
        self,
        node_emb: torch.Tensor,
        cur: torch.Tensor,
        start: torch.Tensor,
        visited: torch.Tensor,
        cand: torch.Tensor,
        cand_f: torch.Tensor,
        glob_f: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked candidate logits (M, K)."""
        h_cur = node_emb[cur]                                         # (M, D)
        h_start = node_emb[start]                                     # (M, D)
        h_unv = self.unvisited_mean(node_emb, visited)                # (M, D)
        h_cand = node_emb[cand]                                       # (M, K, D)

        cf_in = torch.asinh(cand_f) if self.qk_norm else cand_f
        gf_in = torch.asinh(glob_f) if self.qk_norm else glob_f
        q = self.query_net(torch.cat([h_cur, h_start, h_unv, gf_in], dim=-1))         # (M, D)
        k = self.cand_net(torch.cat([h_cand, cf_in], dim=-1))                         # (M, K, D)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        gat_score = (q.unsqueeze(1) * k).sum(dim=-1) * self._scale                    # (M, K)
        if self.skip_net is not None:
            g_exp = glob_f.unsqueeze(1).expand(-1, cand_f.shape[1], -1)
            skip_score = self.skip_net(torch.cat([cand_f, g_exp], dim=-1)).squeeze(-1)
            if self.qk_norm:
                # Bounded GAT residual in [-gat_scale, +gat_scale] prevents logit/KL explosions
                gat_delta = self.gat_scale * torch.tanh(self.gat_gate) * torch.tanh(gat_score)
            else:
                gat_delta = self.gat_gate * gat_score
            raw = skip_score + gat_delta
        else:
            raw = gat_score
        if self.logit_clip > 0:
            raw = self.logit_clip * torch.tanh(raw)
        return raw.masked_fill(~valid, NEG)

    def value(
        self,
        node_emb: torch.Tensor,
        cur: torch.Tensor,
        start: torch.Tensor,
        visited: torch.Tensor,
        crit_f: torch.Tensor,
    ) -> torch.Tensor:
        """Compute state value estimate (M,). Detaches encoder gradients when detach_critic=True."""
        emb = node_emb.detach() if self.detach_critic else node_emb
        h_cur = emb[cur]
        h_start = emb[start]
        h_unv = self.unvisited_mean(emb, visited)
        vf_in = torch.asinh(crit_f) if self.qk_norm else crit_f
        return self.critic_net(torch.cat([h_cur, h_start, h_unv, vf_in], dim=-1)).squeeze(-1)

    def dist(
        self,
        node_emb: torch.Tensor,
        cur: torch.Tensor,
        start: torch.Tensor,
        visited: torch.Tensor,
        cand: torch.Tensor,
        cand_f: torch.Tensor,
        glob_f: torch.Tensor,
        valid: torch.Tensor,
    ) -> Categorical:
        return Categorical(logits=self.logits(node_emb, cur, start, visited, cand, cand_f, glob_f, valid))
