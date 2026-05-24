from __future__ import annotations

from typing import Any


MODEL_ARCHITECTURE_REGISTRY: list[dict[str, Any]] = [
    {
        "model_name": "GraphMLPBaseline",
        "family": "baseline",
        "memory_tier": "low",
        "recommended_8gb": True,
        "uses_message_passing": False,
        "requires_degree_histogram": False,
        "description": "No-message-passing baseline used to prove whether topology-aware GNNs add value.",
    },
    {
        "model_name": "EdgeMPNN_MultiTask",
        "family": "edge_conditioned_mpnn",
        "memory_tier": "medium",
        "recommended_8gb": True,
        "uses_message_passing": True,
        "requires_degree_histogram": False,
        "description": "Edge-conditioned NNConv model using electrical edge attributes in the message kernel.",
    },
    {
        "model_name": "GINE_MultiTask",
        "family": "edge_aware_gnn",
        "memory_tier": "medium",
        "recommended_8gb": True,
        "uses_message_passing": True,
        "requires_degree_histogram": False,
        "description": "GINE edge-aware graph model; good default after the MPNN baseline is stable.",
    },
    {
        "model_name": "GraphSAGE_MultiTask",
        "family": "neighborhood_gnn",
        "memory_tier": "medium",
        "recommended_8gb": True,
        "uses_message_passing": True,
        "requires_degree_histogram": False,
        "description": "GraphSAGE topology baseline; edge attributes are consumed by the output edge head.",
    },
    {
        "model_name": "GATv2_MultiTask",
        "family": "attention_gnn",
        "memory_tier": "high",
        "recommended_8gb": False,
        "uses_message_passing": True,
        "requires_degree_histogram": False,
        "description": "Attention baseline. Useful for research comparison, but usually not the first 8GB run.",
    },
    {
        "model_name": "PNA_MultiTask_PFNet",
        "family": "physics_inspired_gnn",
        "memory_tier": "high",
        "recommended_8gb": False,
        "uses_message_passing": True,
        "requires_degree_histogram": True,
        "description": "PNA PF surrogate with multiple aggregators/scalers; stronger but heavier.",
    },
    {
        "model_name": "RadialTypedPNA_PFNet",
        "family": "physics_inspired_gnn",
        "memory_tier": "high",
        "recommended_8gb": False,
        "uses_message_passing": True,
        "requires_degree_histogram": True,
        "description": "Radial typed PNA reporting variant using radial/depth/role features already in the tensors.",
    },
    {
        "model_name": "GraphGPS_PFNet_Fallback",
        "family": "global_attention_gnn",
        "memory_tier": "very_high",
        "recommended_8gb": False,
        "uses_message_passing": True,
        "requires_degree_histogram": False,
        "description": "GPS-style transformer fallback. Keep for final comparison after smaller models behave.",
    },
    {
        "model_name": "EVFlexOPFProxyNet",
        "family": "opf_proxy",
        "memory_tier": "medium",
        "recommended_8gb": False,
        "uses_message_passing": True,
        "requires_degree_histogram": False,
        "description": "EV demand-response OPF proxy head; use only when OPF-proxy labels are present.",
    },
]


def architecture_registry() -> list[dict[str, Any]]:
    """Return a serialisable registry for notebooks and docs."""

    return [dict(row) for row in MODEL_ARCHITECTURE_REGISTRY]


def architecture_names(*, recommended_8gb_only: bool = False) -> list[str]:
    """Return known model names, optionally restricted to the 8GB-safe preset."""

    rows = MODEL_ARCHITECTURE_REGISTRY
    if recommended_8gb_only:
        rows = [row for row in rows if bool(row.get("recommended_8gb"))]
    return [str(row["model_name"]) for row in rows]


def torch_available() -> tuple[bool, str | None]:
    try:
        import torch  # noqa: F401

        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:250]}"


def pyg_available() -> tuple[bool, str | None]:
    try:
        import torch_geometric  # noqa: F401

        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:250]}"


try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = object
    F = None


if torch is not None:

    class MultiHeadReadout(nn.Module):
        """Shared node, edge, and graph heads for every PF GNN candidate."""

        def __init__(self, hidden_dim: int, edge_dim: int, class_count: int = 4) -> None:
            super().__init__()
            self.node_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.edge_head = nn.Sequential(
                nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.graph_reg_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 3),
            )
            self.graph_class_head = nn.Linear(hidden_dim * 2, class_count)

        def forward_heads(self, h, edge_index, edge_attr, batch) -> dict[str, Any]:
            from torch_geometric.nn import global_max_pool, global_mean_pool

            src, dst = edge_index
            node_pred = self.node_head(h)
            edge_input = torch.cat([h[src], h[dst], edge_attr], dim=-1)
            edge_pred = self.edge_head(edge_input)
            pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
            graph_reg = self.graph_reg_head(pooled)
            graph_class = self.graph_class_head(pooled)
            return {
                "node_vm_pu": node_pred,
                "edge_loading_percent": edge_pred,
                "graph_regression": graph_reg,
                "graph_class_logits": graph_class,
            }


    class ResidualNodeBlock(nn.Module):
        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(hidden_dim)

        def finish(self, h, update):
            return self.norm(F.relu(update) + h)


    class GraphMLPBaseline(nn.Module):
        """No message passing: checks how far node/edge summary alone can go."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, layers: int = 2, **_: Any) -> None:
            super().__init__()
            modules: list[nn.Module] = [nn.Linear(node_dim, hidden_dim), nn.ReLU()]
            for _layer in range(max(int(layers) - 1, 0)):
                modules.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
            self.node_encoder = nn.Sequential(*modules)
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = self.node_encoder(data.x)
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class EdgeMPNN_MultiTask(nn.Module):
        """Edge-conditioned MPNN using electrical edge features in NNConv kernels."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, layers: int = 3, **_: Any) -> None:
            super().__init__()
            from torch_geometric.nn import NNConv

            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList()
            self.blocks = nn.ModuleList()
            for _layer in range(layers):
                edge_mlp = nn.Sequential(
                    nn.Linear(edge_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim * hidden_dim),
                )
                self.convs.append(NNConv(hidden_dim, hidden_dim, edge_mlp, aggr="mean"))
                self.blocks.append(ResidualNodeBlock(hidden_dim))
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            for conv, block in zip(self.convs, self.blocks):
                h = block.finish(h, conv(h, data.edge_index, data.edge_attr))
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class GINE_MultiTask(nn.Module):
        """GINE-style edge-aware graph network."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, layers: int = 3, **_: Any) -> None:
            super().__init__()
            from torch_geometric.nn import GINEConv

            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList()
            self.blocks = nn.ModuleList()
            for _layer in range(layers):
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINEConv(mlp, edge_dim=edge_dim))
                self.blocks.append(ResidualNodeBlock(hidden_dim))
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            for conv, block in zip(self.convs, self.blocks):
                h = block.finish(h, conv(h, data.edge_index, data.edge_attr))
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class GraphSAGE_MultiTask(nn.Module):
        """GraphSAGE baseline; edge attributes are used by the edge head."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, layers: int = 3, **_: Any) -> None:
            super().__init__()
            from torch_geometric.nn import SAGEConv

            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList(SAGEConv(hidden_dim, hidden_dim) for _layer in range(layers))
            self.blocks = nn.ModuleList(ResidualNodeBlock(hidden_dim) for _layer in range(layers))
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            for conv, block in zip(self.convs, self.blocks):
                h = block.finish(h, conv(h, data.edge_index))
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class GATv2_MultiTask(nn.Module):
        """GATv2 attention baseline using edge attributes when supported by PyG."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, layers: int = 3, heads: int = 4, **_: Any) -> None:
            super().__init__()
            from torch_geometric.nn import GATv2Conv

            out_per_head = max(hidden_dim // heads, 1)
            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList()
            self.projections = nn.ModuleList()
            self.blocks = nn.ModuleList()
            for _layer in range(layers):
                self.convs.append(
                    GATv2Conv(
                        hidden_dim,
                        out_per_head,
                        heads=heads,
                        concat=True,
                        edge_dim=edge_dim,
                        dropout=0.05,
                    )
                )
                conv_out = out_per_head * heads
                self.projections.append(nn.Linear(conv_out, hidden_dim) if conv_out != hidden_dim else nn.Identity())
                self.blocks.append(ResidualNodeBlock(hidden_dim))
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            for conv, proj, block in zip(self.convs, self.projections, self.blocks):
                h = block.finish(h, proj(conv(h, data.edge_index, edge_attr=data.edge_attr)))
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class PNA_MultiTask_PFNet(nn.Module):
        """PNA PF surrogate with multi-aggregator message passing."""

        def __init__(self, node_dim: int, edge_dim: int, deg, hidden_dim: int = 64, layers: int = 3, **_: Any) -> None:
            super().__init__()
            from torch_geometric.nn import PNAConv

            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList()
            self.blocks = nn.ModuleList()
            for _layer in range(layers):
                self.convs.append(
                    PNAConv(
                        hidden_dim,
                        hidden_dim,
                        aggregators=["mean", "min", "max", "std"],
                        scalers=["identity", "amplification", "attenuation"],
                        deg=deg,
                        edge_dim=edge_dim,
                    )
                )
                self.blocks.append(ResidualNodeBlock(hidden_dim))
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            for conv, block in zip(self.convs, self.blocks):
                h = block.finish(h, conv(h, data.edge_index, data.edge_attr))
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class RadialTypedPNA_PFNet(PNA_MultiTask_PFNet):
        """Radial typed PNA interface.

        The current data already carries radial/depth/role features in
        ``edge_attr`` and ``x``. This class keeps a distinct model name for
        thesis reporting while using the same PNA kernel until a custom typed
        edge-basis layer is added.
        """


    class GraphGPS_PFNet_Fallback(nn.Module):
        """GPS-style fallback: edge-aware MPNN blocks plus transformer encoder."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, layers: int = 3, heads: int = 4, **_: Any) -> None:
            super().__init__()
            from torch_geometric.nn import NNConv

            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList()
            self.transformers = nn.ModuleList()
            self.blocks = nn.ModuleList()
            for _layer in range(layers):
                edge_mlp = nn.Sequential(
                    nn.Linear(edge_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim * hidden_dim),
                )
                self.convs.append(NNConv(hidden_dim, hidden_dim, edge_mlp, aggr="mean"))
                self.transformers.append(
                    nn.TransformerEncoderLayer(
                        d_model=hidden_dim,
                        nhead=heads,
                        dim_feedforward=hidden_dim * 2,
                        batch_first=True,
                        dropout=0.05,
                    )
                )
                self.blocks.append(ResidualNodeBlock(hidden_dim))
            self.readout = MultiHeadReadout(hidden_dim, edge_dim)

        def forward(self, data):
            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            # Per-graph transformer attention without padding all graphs together.
            for conv, transformer, block in zip(self.convs, self.transformers, self.blocks):
                local = conv(h, data.edge_index, data.edge_attr)
                transformed = []
                for graph_idx in batch.unique(sorted=True):
                    mask = batch == graph_idx
                    if int(mask.sum()) == 0:
                        continue
                    part = transformer(local[mask].unsqueeze(0)).squeeze(0)
                    transformed.append((mask, part))
                update = local.clone()
                for mask, part in transformed:
                    update[mask] = part
                h = block.finish(h, update)
            return self.readout.forward_heads(h, data.edge_index, data.edge_attr, batch)


    class EVFlexOPFProxyNet(nn.Module):
        """Edge-aware OPF proxy model for EV served-fraction/curtailment labels.

        This is deliberately separate from the PF multi-head readout.  The OPF
        proxy task predicts demand-response controls and feasibility labels,
        not raw PF node voltage or edge loading labels.
        """

        def __init__(
            self,
            node_dim: int,
            edge_dim: int,
            hidden_dim: int = 64,
            layers: int = 3,
            status_count: int = 4,
            **_: Any,
        ) -> None:
            super().__init__()
            from torch_geometric.nn import NNConv

            self.node_encoder = nn.Linear(node_dim, hidden_dim)
            self.convs = nn.ModuleList()
            self.blocks = nn.ModuleList()
            for _layer in range(layers):
                edge_mlp = nn.Sequential(
                    nn.Linear(edge_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim * hidden_dim),
                )
                self.convs.append(NNConv(hidden_dim, hidden_dim, edge_mlp, aggr="mean"))
                self.blocks.append(ResidualNodeBlock(hidden_dim))
            self.node_control_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.graph_reg_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 3),
            )
            self.status_head = nn.Linear(hidden_dim * 2, status_count)
            self.constraint_head = nn.Linear(hidden_dim * 2, 3)

        def forward(self, data):
            from torch_geometric.nn import global_max_pool, global_mean_pool

            batch = getattr(data, "batch", torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device))
            h = F.relu(self.node_encoder(data.x))
            for conv, block in zip(self.convs, self.blocks):
                h = block.finish(h, conv(h, data.edge_index, data.edge_attr))
            pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
            raw_graph = self.graph_reg_head(pooled)
            served_fraction = torch.sigmoid(raw_graph[:, 0:1])
            curtailment_fraction = torch.sigmoid(raw_graph[:, 1:2])
            curtailed_kw = F.softplus(raw_graph[:, 2:3])
            return {
                "node_served_fraction": torch.sigmoid(self.node_control_head(h)),
                "graph_regression": torch.cat([served_fraction, curtailment_fraction, curtailed_kw], dim=-1),
                "status_logits": self.status_head(pooled),
                "constraint_logits": self.constraint_head(pooled),
            }

else:

    class _TorchDependencyRequired:
        """Import-safe placeholder used when the optional ML stack is absent."""

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError(
                "PF/OPF neural architectures require the optional PyTorch and "
                "PyTorch Geometric dependencies. Install the project ML extra "
                "before constructing a model."
            )


    MultiHeadReadout = _TorchDependencyRequired
    ResidualNodeBlock = _TorchDependencyRequired
    GraphMLPBaseline = _TorchDependencyRequired
    EdgeMPNN_MultiTask = _TorchDependencyRequired
    GINE_MultiTask = _TorchDependencyRequired
    GraphSAGE_MultiTask = _TorchDependencyRequired
    GATv2_MultiTask = _TorchDependencyRequired
    PNA_MultiTask_PFNet = _TorchDependencyRequired
    RadialTypedPNA_PFNet = _TorchDependencyRequired
    GraphGPS_PFNet_Fallback = _TorchDependencyRequired
    EVFlexOPFProxyNet = _TorchDependencyRequired
