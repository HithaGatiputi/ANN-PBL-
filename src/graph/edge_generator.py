"""Trainable adjacency priors for ordered pairs of assets."""

import torch
from torch import Tensor, nn


class EdgeGenerator(nn.Module):
    """Produce A[..., receiver, sender] with row sums of one.

    Dynamic scores come from an MLP on ordered pairs of node embeddings and
    the current event context. Static scores are learned once across all
    samples and bars. Both modes reserve half the weight for the self-loop,
    with the remaining half assigned by a softmax over all senders.
    """

    def __init__(
        self, node_dim: int, event_dim: int, hidden_dim: int,
        num_assets: int, dynamic: bool = True,
    ) -> None:
        super().__init__()
        self.dynamic = dynamic
        self.register_buffer("identity", torch.eye(num_assets), persistent=False)
        if dynamic:
            self.edge_mlp = nn.Sequential(
                nn.Linear(2 * node_dim + event_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.static_scores = nn.Parameter(torch.zeros(num_assets, num_assets))

    def forward(self, nodes: Tensor, event: Tensor | None) -> Tensor:
        """Accept [B, T, N, D] nodes and optional [B, T, E] context."""
        batch, steps, assets, _ = nodes.shape
        if self.dynamic:
            receivers = nodes.unsqueeze(-2).expand(-1, -1, -1, assets, -1)
            senders = nodes.unsqueeze(-3).expand(-1, -1, assets, -1, -1)
            pair_features = [receivers, senders]
            if event is not None:
                pair_features.append(event[:, :, None, None, :].expand(
                    -1, -1, assets, assets, -1
                ))
            scores = self.edge_mlp(torch.cat(pair_features, dim=-1)).squeeze(-1)
        else:
            scores = self.static_scores.expand(batch, steps, -1, -1)
        return 0.5 * (scores.softmax(dim=-1) + self.identity.to(dtype=scores.dtype))
