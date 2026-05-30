from __future__ import annotations

import pandas as pd
import pytest

from implementation_root.surrogate.pf_opf_v2.features import (
    build_edge_feature_matrix,
    build_node_feature_matrix,
)
from implementation_root.surrogate.pf_opf_v2.graph_disk import assert_graph_feature_schema_consistent


def _nodes(node_types: list[str], feeders: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "graph_id": ["g"] * len(node_types),
            "node_id": [f"n{idx}" for idx in range(len(node_types))],
            "base_p_kw": [10.0] * len(node_types),
            "base_q_kvar": [2.0] * len(node_types),
            "ev_p_kw": [0.0] * len(node_types),
            "ev_q_kvar": [0.0] * len(node_types),
            "total_p_kw": [10.0] * len(node_types),
            "total_q_kvar": [2.0] * len(node_types),
            "depth_to_root": list(range(len(node_types))),
            "path_r_ohm_to_root": [0.01] * len(node_types),
            "path_x_ohm_to_root": [0.02] * len(node_types),
            "node_type": node_types,
            "feeder_id": feeders,
        }
    )


def _edges(edge_types: list[str], feeders: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "graph_id": ["g"] * len(edge_types),
            "edge_id": [f"e{idx}" for idx in range(len(edge_types))],
            "from_node_id": [f"n{idx}" for idx in range(len(edge_types))],
            "to_node_id": [f"n{idx + 1}" for idx in range(len(edge_types))],
            "length_km": [0.1] * len(edge_types),
            "r_ohm_per_km": [0.2] * len(edge_types),
            "x_ohm_per_km": [0.05] * len(edge_types),
            "max_i_ka": [0.3] * len(edge_types),
            "edge_type": edge_types,
            "feeder_id": feeders,
        }
    )


def test_public_ev_and_no_public_ev_graphs_emit_identical_feature_columns() -> None:
    public_nodes, public_node_cols = build_node_feature_matrix(
        _nodes(["transformer", "public_ev", "service_terminal"], ["source", "feeder_01", "feeder_01"])
    )
    plain_nodes, plain_node_cols = build_node_feature_matrix(
        _nodes(["transformer", "service_terminal"], ["source", "feeder_13"])
    )
    public_edges, public_edge_cols = build_edge_feature_matrix(
        _edges(["transformer_link", "public_ev_lateral"], ["source", "feeder_01"])
    )
    plain_edges, plain_edge_cols = build_edge_feature_matrix(
        _edges(["transformer_link", "service_lateral"], ["source", "feeder_13"])
    )

    assert public_node_cols == plain_node_cols
    assert public_edge_cols == plain_edge_cols
    assert "node_node_type_public_ev" in public_node_cols
    assert "edge_edge_type_public_ev_lateral" in public_edge_cols
    assert public_nodes["node_node_type_public_ev"].sum() == 1.0
    assert plain_nodes["node_node_type_public_ev"].sum() == 0.0
    assert public_edges["edge_edge_type_public_ev_lateral"].sum() == 1.0
    assert plain_edges["edge_edge_type_public_ev_lateral"].sum() == 0.0


def test_unexpected_feeder_ids_do_not_create_extra_one_hot_columns() -> None:
    nodes, node_cols = build_node_feature_matrix(
        _nodes(["unexpected_node_kind"], ["feeder_99"])
    )
    edges, edge_cols = build_edge_feature_matrix(
        _edges(["unexpected_edge_kind"], ["feeder_99"])
    )

    assert "node_feeder_id_feeder_99" not in node_cols
    assert "edge_feeder_id_feeder_99" not in edge_cols
    assert nodes["node_feeder_id_other"].sum() == 1.0
    assert nodes["node_node_type_other"].sum() == 1.0
    assert edges["edge_feeder_id_other"].sum() == 1.0
    assert edges["edge_edge_type_other"].sum() == 1.0


def test_pyg_dataloader_batches_mixed_public_ev_and_plain_graphs() -> None:
    torch = pytest.importorskip("torch")
    data_module = pytest.importorskip("torch_geometric.data")
    loader_module = pytest.importorskip("torch_geometric.loader")

    public_x, _ = build_node_feature_matrix(
        _nodes(["transformer", "public_ev", "service_terminal"], ["source", "feeder_01", "feeder_01"])
    )
    plain_x, _ = build_node_feature_matrix(
        _nodes(["transformer", "service_terminal"], ["source", "feeder_02"])
    )
    public_edge_attr, _ = build_edge_feature_matrix(
        _edges(["transformer_link", "public_ev_lateral"], ["source", "feeder_01"])
    )
    plain_edge_attr, _ = build_edge_feature_matrix(
        _edges(["transformer_link"], ["source"])
    )

    graphs = [
        data_module.Data(
            x=torch.tensor(public_x.to_numpy(), dtype=torch.float32),
            edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
            edge_attr=torch.tensor(public_edge_attr.to_numpy(), dtype=torch.float32),
        ),
        data_module.Data(
            x=torch.tensor(plain_x.to_numpy(), dtype=torch.float32),
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            edge_attr=torch.tensor(plain_edge_attr.to_numpy(), dtype=torch.float32),
        ),
    ]

    report = assert_graph_feature_schema_consistent(graphs)
    batch = next(iter(loader_module.DataLoader(graphs, batch_size=2)))

    assert report["schema_consistent"] is True
    assert batch.x.size(-1) == graphs[0].x.size(-1)
    assert batch.edge_attr.size(-1) == graphs[0].edge_attr.size(-1)


def test_graph_schema_guard_rejects_mixed_tensor_widths() -> None:
    torch = pytest.importorskip("torch")
    data_module = pytest.importorskip("torch_geometric.data")

    graphs = [
        data_module.Data(
            x=torch.zeros((2, 28)),
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            edge_attr=torch.zeros((1, 23)),
        ),
        data_module.Data(
            x=torch.zeros((2, 27)),
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            edge_attr=torch.zeros((1, 22)),
        ),
    ]

    with pytest.raises(ValueError, match="Inconsistent PyG graph feature schema"):
        assert_graph_feature_schema_consistent(graphs)
