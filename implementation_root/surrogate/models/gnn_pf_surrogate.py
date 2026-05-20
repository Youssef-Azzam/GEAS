"""Minimal PyTorch GNN PF surrogate used for Fix1 smoke testing.

This module deliberately avoids PyTorch Geometric as a hard dependency.  The
message passing layer accepts concatenated batch tensors:

- ``x``: node features, shape ``[num_nodes, node_feature_dim]``
- ``edge_index``: directed edges, shape ``[2, num_edges]``
- ``edge_attr``: edge features, shape ``[num_edges, edge_feature_dim]``
- ``batch``: graph index per node, shape ``[num_nodes]``

The model is intentionally small and CPU-friendly; it is for dataset usability
smoke tests only, not serious PF-surrogate training.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Small ReLU MLP with optional dropout."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleMessagePassingLayer(nn.Module):
    """Mean-aggregate neighbor messages with optional encoded edge attributes."""

    def __init__(self, hidden_dim: int, edge_hidden_dim: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        message_input_dim = hidden_dim + edge_hidden_dim
        self.message_mlp = nn.Sequential(
            nn.Linear(message_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_h: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            aggregate = torch.zeros_like(h)
        else:
            src = edge_index[0]
            dst = edge_index[1]
            source_h = h[src]
            if edge_h is not None and edge_h.numel() > 0:
                message_input = torch.cat([source_h, edge_h], dim=-1)
            else:
                message_input = source_h
            messages = self.message_mlp(message_input)
            aggregate = torch.zeros_like(h)
            aggregate.index_add_(0, dst, messages)
            degree = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)
            degree.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
            aggregate = aggregate / degree.clamp_min(1.0).unsqueeze(-1)
        return self.update_mlp(torch.cat([h, aggregate], dim=-1))


class GNNPFSurrogate(nn.Module):
    """Tiny graph-level PF surrogate with class and regression heads."""

    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        hidden_dim: int = 64,
        message_passing_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if message_passing_layers < 1:
            raise ValueError("message_passing_layers must be >= 1")
        self.edge_feature_dim = edge_feature_dim
        self.node_encoder = MLP(node_feature_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.edge_encoder = (
            MLP(edge_feature_dim, hidden_dim, hidden_dim, dropout=dropout)
            if edge_feature_dim > 0
            else None
        )
        edge_hidden_dim = hidden_dim if edge_feature_dim > 0 else 0
        self.layers = nn.ModuleList(
            [SimpleMessagePassingLayer(hidden_dim, edge_hidden_dim=edge_hidden_dim, dropout=dropout) for _ in range(message_passing_layers)]
        )
        self.class_head = nn.Linear(hidden_dim, num_classes)
        self.sigma_head = nn.Linear(hidden_dim, 1)
        self.v_min_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h = self.node_encoder(x)
        edge_h = self.edge_encoder(edge_attr) if self.edge_encoder is not None and edge_attr.numel() > 0 else None
        for layer in self.layers:
            h = layer(h, edge_index, edge_h=edge_h)
        pooled = mean_pool(h, batch)
        return {
            "class_logits": self.class_head(pooled),
            "sigma": self.sigma_head(pooled).squeeze(-1),
            "v_min_pu": self.v_min_head(pooled).squeeze(-1),
        }


def mean_pool(h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Mean-pool nodes into graph embeddings."""

    if h.numel() == 0:
        raise ValueError("Cannot pool an empty node tensor")
    graph_count = int(batch.max().item()) + 1 if batch.numel() else 1
    pooled = torch.zeros(graph_count, h.shape[1], dtype=h.dtype, device=h.device)
    pooled.index_add_(0, batch, h)
    counts = torch.zeros(graph_count, dtype=h.dtype, device=h.device)
    counts.index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
    return pooled / counts.clamp_min(1.0).unsqueeze(-1)
