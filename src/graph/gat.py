"""Batched multi-head graph attention with weighted edges."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class WeightedGAT(nn.Module):
    """Aggregate sender projections using softmax(score + log(edge weight)).

    Adjacency is indexed by receiver then sender and contains positive weights.
    Each head learns additive sender and receiver scores. Attention dropout
    applies to the aggregation coefficients, and head outputs are concatenated.
    """

    def __init__(self, input_dim: int, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if heads < 1 or hidden_dim < 1 or hidden_dim % heads:
            raise ValueError("Graph hidden dimension must be a positive multiple of GAT heads")
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.projection = nn.Linear(input_dim, hidden_dim, bias=False)
        self.receiver_attention = nn.Parameter(torch.empty(heads, self.head_dim))
        self.sender_attention = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.receiver_attention)
        nn.init.xavier_uniform_(self.sender_attention)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: Tensor, adjacency: Tensor) -> Tensor:
        """Map [B, T, N, D] nodes and [B, T, N, N] weights to [B, T, N, H]."""
        projected = self.projection(nodes).unflatten(-1, (self.heads, self.head_dim))
        projected = projected.transpose(-3, -2)  # [B, T, heads, N, head_dim]
        receiver = torch.einsum("...hnd,hd->...hn", projected, self.receiver_attention)
        sender = torch.einsum("...hnd,hd->...hn", projected, self.sender_attention)
        scores = F.leaky_relu(receiver.unsqueeze(-1) + sender.unsqueeze(-2), 0.2)
        log_prior = adjacency.clamp_min(torch.finfo(adjacency.dtype).tiny).log()
        attention = self.dropout((scores + log_prior.unsqueeze(-3)).softmax(dim=-1))
        updated = attention.to(projected.dtype) @ projected
        return F.elu(updated.transpose(-3, -2).flatten(-2))
