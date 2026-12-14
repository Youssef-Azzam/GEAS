from __future__ import annotations

from typing import Any


MODEL_RESEARCH_TABLE: list[dict[str, Any]] = [
    {
        "model_name": "persistence_last_value",
        "family": "non_graph_baseline",
        "paper_or_source": "standard time-series baseline",
        "benchmark_domain": "time-series forecasting",
        "implementation_priority": 1,
        "implemented": True,
    },
    {
        "model_name": "time_index_mean",
        "family": "non_graph_baseline",
        "paper_or_source": "seasonal/profile mean baseline",
        "benchmark_domain": "time-series forecasting",
        "implementation_priority": 1,
        "implemented": True,
    },
    {
        "model_name": "ridge_sequence",
        "family": "tabular_temporal_baseline",
        "paper_or_source": "linear supervised baseline",
        "benchmark_domain": "multivariate regression",
        "implementation_priority": 1,
        "implemented": True,
    },
    {
        "model_name": "hist_gradient_boosting_sequence",
        "family": "tabular_temporal_baseline",
        "paper_or_source": "sklearn HistGradientBoosting",
        "benchmark_domain": "tabular regression",
        "implementation_priority": 2,
        "implemented": True,
    },
    {
        "model_name": "mlp_flattened_sequence",
        "family": "neural_temporal_baseline",
        "paper_or_source": "feed-forward baseline",
        "benchmark_domain": "sequence regression",
        "implementation_priority": 2,
        "implemented": True,
    },
    {
        "model_name": "gru_seq2seq",
        "family": "neural_temporal_baseline",
        "paper_or_source": "GRU seq2seq baseline",
        "benchmark_domain": "sequence regression",
        "implementation_priority": 2,
        "implemented": True,
    },
    {
        "model_name": "lstm_seq2seq",
        "family": "neural_temporal_baseline",
        "paper_or_source": "LSTM seq2seq baseline",
        "benchmark_domain": "sequence regression",
        "implementation_priority": 2,
        "implemented": True,
    },
    {
        "model_name": "temporal_cnn_tcn",
        "family": "neural_temporal_baseline",
        "paper_or_source": "TCN-style temporal convolution",
        "benchmark_domain": "sequence regression",
        "implementation_priority": 3,
        "implemented": True,
    },
    {
        "model_name": "gconv_gru_tgcn",
        "family": "temporal_gnn",
        "paper_or_source": "PyTorch Geometric Temporal GConvGRU/T-GCN",
        "benchmark_domain": "spatio-temporal graph signal",
        "implementation_priority": 3,
        "implemented": True,
    },
    {
        "model_name": "gconv_lstm_gclstm",
        "family": "temporal_gnn",
        "paper_or_source": "GConvLSTM/GCLSTM",
        "benchmark_domain": "spatio-temporal graph signal",
        "implementation_priority": 4,
        "implemented": True,
    },
    {
        "model_name": "dcrnn",
        "family": "temporal_gnn",
        "paper_or_source": "DCRNN, ICLR 2018",
        "benchmark_domain": "traffic forecasting",
        "implementation_priority": 4,
        "implemented": True,
    },
    {
        "model_name": "stgcn",
        "family": "temporal_gnn",
        "paper_or_source": "STGCN, IJCAI 2018",
        "benchmark_domain": "traffic forecasting",
        "implementation_priority": 4,
        "implemented": True,
    },
    {
        "model_name": "graph_wavenet_style",
        "family": "adaptive_temporal_gnn",
        "paper_or_source": "Graph WaveNet, IJCAI 2019",
        "benchmark_domain": "traffic forecasting",
        "implementation_priority": 5,
        "implemented": True,
    },
    {
        "model_name": "agcrn_style",
        "family": "adaptive_temporal_gnn",
        "paper_or_source": "AGCRN, NeurIPS 2020",
        "benchmark_domain": "traffic forecasting",
        "implementation_priority": 5,
        "implemented": True,
    },
    {
        "model_name": "edge_temporal_pfnet",
        "family": "temporal_gnn",
        "paper_or_source": "project EdgeTemporalPFNet",
        "benchmark_domain": "power-flow temporal graph surrogate",
        "implementation_priority": 3,
        "implemented": True,
    },
    {
        "model_name": "circuit_resistance_pfnet",
        "family": "circuit_inspired_temporal_gnn",
        "paper_or_source": "Circuit-GNN + artificial impedance message passing",
        "benchmark_domain": "power-flow temporal graph surrogate",
        "implementation_priority": 3,
        "implemented": True,
    },
    {
        "model_name": "resistance_attention_pfnet",
        "family": "physics_biased_attention_temporal_gnn",
        "paper_or_source": "Circuit-GNN + DCRNN/STGCN/Graph WaveNet style temporal graph learning",
        "benchmark_domain": "power-flow temporal graph surrogate",
        "implementation_priority": 3,
        "implemented": True,
    },
    {
        "model_name": "mtgnn_style",
        "family": "adaptive_temporal_gnn",
        "paper_or_source": "MTGNN, KDD 2020",
        "benchmark_domain": "multivariate time-series forecasting",
        "implementation_priority": 5,
        "implemented": False,
        "skip_reason": "research table only in v1; implement after smoke/canary proves cache scale",
    },
    {
        "model_name": "gman_graph_transformer",
        "family": "attention_temporal_gnn",
        "paper_or_source": "GMAN, AAAI 2020",
        "benchmark_domain": "traffic forecasting",
        "implementation_priority": 6,
        "implemented": False,
        "skip_reason": "heavy optional model; implement after EdgeTemporalPFNet baseline",
    },
]


def registered_temporal_model_names() -> list[str]:
    return [row["model_name"] for row in MODEL_RESEARCH_TABLE]


def temporal_research_table() -> list[dict[str, Any]]:
    return [dict(row) for row in MODEL_RESEARCH_TABLE]


def pyg_temporal_status() -> dict[str, Any]:
    try:
        import torch_geometric_temporal  # noqa: F401

        return {"installed": True, "importable": True, "reason": None}
    except Exception as exc:
        try:
            import importlib.metadata as metadata

            version = metadata.version("torch-geometric-temporal")
            installed = True
        except Exception:
            version = None
            installed = False
        return {
            "installed": installed,
            "version": version,
            "importable": False,
            "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
        }


def torch_model_factory(name: str, *, input_dim: int, node_dim: int, edge_dim: int, hidden_dim: int = 64):
    if name == "mlp_flattened_sequence":
        return GraphSequenceMLP(input_dim=input_dim, hidden_dim=hidden_dim)
    if name == "gru_seq2seq":
        return GraphSequenceRNN(input_dim=input_dim, hidden_dim=hidden_dim, cell="gru")
    if name == "lstm_seq2seq":
        return GraphSequenceRNN(input_dim=input_dim, hidden_dim=hidden_dim, cell="lstm")
    if name == "temporal_cnn_tcn":
        return TemporalCNN(input_dim=input_dim, hidden_dim=hidden_dim)
    if name == "gconv_gru_tgcn":
        return GraphRecurrentPFNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim, cell="gru")
    if name == "gconv_lstm_gclstm":
        return GraphRecurrentPFNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim, cell="lstm")
    if name == "dcrnn":
        return DiffusionRecurrentPFNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    if name == "stgcn":
        return SpatioTemporalGraphConvNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    if name == "graph_wavenet_style":
        return GraphWaveNetStylePFNet(input_dim=input_dim, node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    if name == "agcrn_style":
        return AdaptiveGraphRecurrentPFNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    if name == "edge_temporal_pfnet":
        return EdgeTemporalPFNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    if name == "circuit_resistance_pfnet":
        return CircuitResistancePFNet(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    if name == "resistance_attention_pfnet":
        return ResistanceAttentionPFNet(input_dim=input_dim, node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim)
    raise KeyError(f"Unknown or unimplemented temporal model: {name}")


class GraphSequenceMLP:
    def __new__(cls, input_dim: int, hidden_dim: int = 64):
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 4),
                )

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["injection_summary"]
                return {"graph": self.net(x)}

        return _Model()


class GraphSequenceRNN:
    def __new__(cls, input_dim: int, hidden_dim: int = 64, cell: str = "gru"):
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
                self.rnn = rnn_cls(input_dim, hidden_dim, batch_first=True)
                self.head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["injection_summary"]
                h, _state = self.rnn(x)
                return {"graph": self.head(h)}

        return _Model()


class TemporalCNN:
    def __new__(cls, input_dim: int, hidden_dim: int = 64):
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2, padding=2),
                    nn.ReLU(),
                    nn.Conv1d(hidden_dim, 4, kernel_size=1),
                )

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["injection_summary"].transpose(1, 2)
                return {"graph": self.net(x).transpose(1, 2)}

        return _Model()


def _aggregate_messages(num_nodes: int, dst: Any, msg: Any) -> Any:
    import torch

    agg = torch.zeros(num_nodes, msg.size(-1), dtype=msg.dtype, device=msg.device)
    agg.index_add_(0, dst, msg)
    deg = torch.zeros(num_nodes, dtype=msg.dtype, device=msg.device)
    deg.index_add_(0, dst, torch.ones(dst.size(0), dtype=msg.dtype, device=msg.device))
    return agg / deg.clamp_min(1.0).unsqueeze(-1)


def _edge_physics_features(edge_attr: Any) -> Any:
    import torch
    import torch.nn.functional as F

    if edge_attr.size(-1) < 4:
        pad = torch.zeros(edge_attr.size(0), 4 - edge_attr.size(-1), dtype=edge_attr.dtype, device=edge_attr.device)
        physical = torch.cat([edge_attr, pad], dim=-1)
    else:
        physical = edge_attr[:, :4]
    physical = torch.nan_to_num(physical, nan=0.0, posinf=0.0, neginf=0.0)
    length = F.softplus(physical[:, 0])
    resistance = F.softplus(physical[:, 1])
    reactance = F.softplus(physical[:, 2])
    current_limit = F.softplus(physical[:, 3]).clamp_min(1e-3)
    impedance = length * torch.sqrt(resistance.square() + reactance.square())
    artificial_resistance = torch.log1p(impedance / current_limit)
    return torch.stack([length, resistance, reactance, current_limit, impedance, artificial_resistance], dim=-1)


def _node_physics_features(x_t: Any) -> Any:
    import torch

    if x_t.size(-1) < 9:
        pad = torch.zeros(x_t.size(0), 9 - x_t.size(-1), dtype=x_t.dtype, device=x_t.device)
        node = torch.cat([x_t, pad], dim=-1)
    else:
        node = x_t[:, :9]
    node = torch.nan_to_num(node, nan=0.0, posinf=0.0, neginf=0.0)
    total_p = node[:, 4]
    total_q = node[:, 5]
    depth = node[:, 6]
    path_r = node[:, 7]
    path_x = node[:, 8]
    apparent_power = torch.sqrt(total_p.square() + total_q.square() + 1e-6)
    path_impedance = torch.sqrt(path_r.square() + path_x.square() + 1e-6)
    return torch.stack([total_p, total_q, apparent_power, depth, path_r, path_impedance], dim=-1)


def _edge_attention_softmax(logits: Any, dst: Any) -> Any:
    import torch

    weights = torch.zeros_like(logits)
    for node_idx in torch.unique(dst):
        mask = dst.eq(node_idx)
        weights[mask] = torch.softmax(logits[mask], dim=0)
    return weights


class GraphRecurrentPFNet:
    def __new__(cls, node_dim: int, edge_dim: int, hidden_dim: int = 64, cell: str = "gru"):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.message = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.update_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
                rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
                self.temporal = rnn_cls(hidden_dim * 2, hidden_dim, batch_first=True)
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_h = self.edge_encoder(batch["edge_attr"])
                graph_states = []
                for t in range(x.shape[1]):
                    h = self.node_encoder(x[:, t].squeeze(0))
                    msg = self.message(torch.cat([h[src], h[dst], edge_h], dim=-1))
                    agg = _aggregate_messages(h.size(0), dst, msg)
                    gate = self.update_gate(torch.cat([h, agg], dim=-1))
                    h = h + gate * agg
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1))
                temporal_h, _ = self.temporal(torch.stack(graph_states, dim=0).unsqueeze(0))
                return {"graph": self.graph_head(temporal_h)}

        return _Model()


class DiffusionRecurrentPFNet:
    def __new__(cls, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.forward_message = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU())
                self.reverse_message = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU())
                self.diffusion_mix = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.temporal = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_h = self.edge_encoder(batch["edge_attr"])
                graph_states = []
                for t in range(x.shape[1]):
                    h = self.node_encoder(x[:, t].squeeze(0))
                    f_msg = self.forward_message(torch.cat([h[src], h[dst], edge_h], dim=-1))
                    r_msg = self.reverse_message(torch.cat([h[dst], h[src], edge_h], dim=-1))
                    f_agg = _aggregate_messages(h.size(0), dst, f_msg)
                    r_agg = _aggregate_messages(h.size(0), src, r_msg)
                    h = h + self.diffusion_mix(torch.cat([h, f_agg, r_agg], dim=-1))
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1))
                temporal_h, _ = self.temporal(torch.stack(graph_states, dim=0).unsqueeze(0))
                return {"graph": self.graph_head(temporal_h)}

        return _Model()


class SpatioTemporalGraphConvNet:
    def __new__(cls, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.spatial_filter = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.temporal = nn.Sequential(
                    nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.GELU(),
                )
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_h = self.edge_encoder(batch["edge_attr"])
                graph_states = []
                for t in range(x.shape[1]):
                    h = self.node_encoder(x[:, t].squeeze(0))
                    msg = self.spatial_filter(torch.cat([h[src], h[dst], edge_h], dim=-1))
                    h = h + _aggregate_messages(h.size(0), dst, msg)
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1))
                graph_seq = torch.stack(graph_states, dim=0).unsqueeze(0).transpose(1, 2)
                temporal_h = self.temporal(graph_seq).transpose(1, 2)
                return {"graph": self.graph_head(temporal_h)}

        return _Model()


class GraphWaveNetStylePFNet:
    def __new__(cls, input_dim: int, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.message = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU())
                self.context_gate = nn.Sequential(nn.Linear(input_dim, hidden_dim * 2), nn.Sigmoid())
                self.dilated_1 = nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=3, dilation=1, padding=1)
                self.dilated_2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2, padding=2)
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_h = self.edge_encoder(batch["edge_attr"])
                graph_states = []
                for t in range(x.shape[1]):
                    h = self.node_encoder(x[:, t].squeeze(0))
                    msg = self.message(torch.cat([h[src], h[dst], edge_h], dim=-1))
                    h = h + _aggregate_messages(h.size(0), dst, msg)
                    state = torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)
                    state = state * self.context_gate(batch["injection_summary"][:, t].squeeze(0))
                    graph_states.append(state)
                graph_seq = torch.stack(graph_states, dim=0).unsqueeze(0).transpose(1, 2)
                h = torch.relu(self.dilated_1(graph_seq))
                h = torch.relu(self.dilated_2(h))[:, :, : x.shape[1]]
                return {"graph": self.graph_head(h.transpose(1, 2))}

        return _Model()


class AdaptiveGraphRecurrentPFNet:
    def __new__(cls, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.node_adapter = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.Sigmoid())
                self.message = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.temporal = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_h = self.edge_encoder(batch["edge_attr"])
                graph_states = []
                for t in range(x.shape[1]):
                    x_t = x[:, t].squeeze(0)
                    h = self.node_encoder(x_t) * (1.0 + self.node_adapter(x_t))
                    msg = self.message(torch.cat([h[src], h[dst], edge_h], dim=-1))
                    h = h + _aggregate_messages(h.size(0), dst, msg)
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1))
                temporal_h, _ = self.temporal(torch.stack(graph_states, dim=0).unsqueeze(0))
                return {"graph": self.graph_head(temporal_h)}

        return _Model()


class CircuitResistancePFNet:
    def __new__(cls, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.node_physics = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_physics = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.resistance_gate = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())
                self.message = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.update = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.norm = nn.LayerNorm(hidden_dim)
                self.temporal = nn.GRU(hidden_dim * 3, hidden_dim, batch_first=True)
                self.node_head = nn.Linear(hidden_dim, 1)
                self.edge_head = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_attr = batch["edge_attr"]
                edge_physics = _edge_physics_features(edge_attr)
                edge_h = self.edge_encoder(edge_attr) + self.edge_physics(edge_physics)
                resistance_gate = self.resistance_gate(edge_physics)
                graph_states = []
                node_preds = []
                edge_preds = []
                for t in range(x.shape[1]):
                    x_t = x[:, t].squeeze(0)
                    h = self.node_encoder(x_t) + self.node_physics(_node_physics_features(x_t))
                    msg = self.message(torch.cat([h[src], h[dst], edge_h], dim=-1)) * resistance_gate
                    agg = _aggregate_messages(h.size(0), dst, msg)
                    h = self.norm(h + self.update(torch.cat([h, agg], dim=-1)))
                    node_preds.append(self.node_head(h))
                    edge_preds.append(self.edge_head(torch.cat([h[src], h[dst], edge_h], dim=-1)))
                    artificial_r = edge_physics[:, -1:].clamp_min(0.0)
                    edge_stress = _aggregate_messages(h.size(0), dst, msg.abs() * artificial_r)
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values, edge_stress.mean(dim=0)], dim=-1))
                graph_seq = torch.stack(graph_states, dim=0).unsqueeze(0)
                temporal_h, _ = self.temporal(graph_seq)
                return {
                    "node": torch.stack(node_preds, dim=0).unsqueeze(0),
                    "edge": torch.stack(edge_preds, dim=0).unsqueeze(0),
                    "graph": self.graph_head(temporal_h),
                }

        return _Model()


class ResistanceAttentionPFNet:
    def __new__(cls, input_dim: int, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.node_physics = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_physics = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.query = nn.Linear(hidden_dim, hidden_dim)
                self.key = nn.Linear(hidden_dim, hidden_dim)
                self.value = nn.Linear(hidden_dim, hidden_dim)
                self.resistance_bias = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
                self.context_bias = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
                self.update = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
                self.norm1 = nn.LayerNorm(hidden_dim)
                self.norm2 = nn.LayerNorm(hidden_dim)
                self.temporal = nn.GRU(hidden_dim * 3, hidden_dim, batch_first=True)
                self.node_head = nn.Linear(hidden_dim, 1)
                self.edge_head = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
                self.graph_head = nn.Linear(hidden_dim, 4)

            def _attention_block(self, h: Any, edge_h: Any, edge_physics: Any, context: Any, src: Any, dst: Any) -> Any:
                q = self.query(h)
                k = self.key(h)
                v = self.value(h)
                logits = (q[dst] * k[src]).sum(dim=-1, keepdim=True) / max(float(h.size(-1)) ** 0.5, 1.0)
                logits = logits - self.resistance_bias(edge_physics) + self.context_bias(context).view(1, 1)
                weights = _edge_attention_softmax(logits, dst)
                msg = (v[src] + edge_h) * weights
                agg = torch.zeros_like(h)
                agg.index_add_(0, dst, msg)
                return self.norm1(h + self.update(torch.cat([h, agg], dim=-1)))

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                src, dst = batch["edge_index"]
                edge_attr = batch["edge_attr"]
                edge_physics = _edge_physics_features(edge_attr)
                edge_h = self.edge_encoder(edge_attr) + self.edge_physics(edge_physics)
                graph_states = []
                node_preds = []
                edge_preds = []
                for t in range(x.shape[1]):
                    x_t = x[:, t].squeeze(0)
                    context = batch["injection_summary"][:, t].squeeze(0)
                    h = self.node_encoder(x_t) + self.node_physics(_node_physics_features(x_t))
                    h = self._attention_block(h, edge_h, edge_physics, context, src, dst)
                    h = self.norm2(self._attention_block(h, edge_h, edge_physics, context, src, dst))
                    node_preds.append(self.node_head(h))
                    edge_preds.append(self.edge_head(torch.cat([h[src], h[dst], edge_h], dim=-1)))
                    attention_stress = _aggregate_messages(h.size(0), dst, (h[src] - h[dst]).abs() * edge_physics[:, -1:].clamp_min(0.0))
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values, attention_stress.mean(dim=0)], dim=-1))
                graph_seq = torch.stack(graph_states, dim=0).unsqueeze(0)
                temporal_h, _ = self.temporal(graph_seq)
                return {
                    "node": torch.stack(node_preds, dim=0).unsqueeze(0),
                    "edge": torch.stack(edge_preds, dim=0).unsqueeze(0),
                    "graph": self.graph_head(temporal_h),
                }

        return _Model()


class EdgeTemporalPFNet:
    def __new__(cls, node_dim: int, edge_dim: int, hidden_dim: int = 64):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.message = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.update = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                self.temporal = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
                self.node_head = nn.Linear(hidden_dim, 1)
                self.edge_head = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
                self.graph_head = nn.Linear(hidden_dim, 4)

            def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
                x = batch["x"]
                edge_index = batch["edge_index"]
                edge_attr = batch["edge_attr"]
                batch_size, steps, _nodes, _features = x.shape
                # Current cache/trainer uses batch size 1 for variable graph sizes.
                edge_h = self.edge_encoder(edge_attr)
                src, dst = edge_index
                graph_states = []
                node_preds = []
                edge_preds = []
                for t in range(steps):
                    h = self.node_encoder(x[:, t].squeeze(0))
                    msg = self.message(torch.cat([h[src], edge_h], dim=-1))
                    agg = torch.zeros_like(h)
                    agg.index_add_(0, dst, msg)
                    deg = torch.zeros(h.size(0), dtype=h.dtype, device=h.device)
                    deg.index_add_(0, dst, torch.ones(dst.size(0), dtype=h.dtype, device=h.device))
                    agg = agg / deg.clamp_min(1.0).unsqueeze(-1)
                    h = h + self.update(torch.cat([h, agg], dim=-1))
                    node_preds.append(self.node_head(h))
                    edge_preds.append(self.edge_head(torch.cat([h[src], h[dst], edge_h], dim=-1)))
                    graph_states.append(torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1))
                graph_seq = torch.stack(graph_states, dim=0).unsqueeze(0)
                temporal_h, _ = self.temporal(graph_seq)
                return {
                    "node": torch.stack(node_preds, dim=0).unsqueeze(0),
                    "edge": torch.stack(edge_preds, dim=0).unsqueeze(0),
                    "graph": self.graph_head(temporal_h),
                }

        return _Model()
