from __future__ import annotations

import pandas as pd
import pytest

from implementation_root.surrogate.pf_opf_v2.opf_proxy import (
    build_opf_proxy_graphs_from_root,
    generate_ev_shift_candidate_labels,
)
from implementation_root.surrogate.pf_opf_v2.training import train_opf_proxy_graphs


def _node_rows(graph_id: str) -> list[dict[str, object]]:
    return [
        {
            "graph_id": graph_id,
            "node_id": "n0",
            "base_p_kw": 5.0,
            "base_q_kvar": 1.0,
            "ev_p_kw": 0.0,
            "ev_q_kvar": 0.0,
            "total_p_kw": 5.0,
            "total_q_kvar": 1.0,
            "depth_to_root": 0,
            "path_r_ohm_to_root": 0.0,
            "path_x_ohm_to_root": 0.0,
            "node_type": "transformer",
            "feeder_id": "source",
        },
        {
            "graph_id": graph_id,
            "node_id": "n1",
            "base_p_kw": 8.0,
            "base_q_kvar": 2.0,
            "ev_p_kw": 12.0,
            "ev_q_kvar": 2.4,
            "total_p_kw": 20.0,
            "total_q_kvar": 4.4,
            "depth_to_root": 1,
            "path_r_ohm_to_root": 0.01,
            "path_x_ohm_to_root": 0.02,
            "node_type": "public_ev",
            "feeder_id": "feeder_01",
        },
    ]


def _edge_rows(graph_id: str) -> list[dict[str, object]]:
    return [
        {
            "graph_id": graph_id,
            "edge_id": "e0",
            "from_node_id": "n0",
            "to_node_id": "n1",
            "length_km": 0.1,
            "r_ohm_per_km": 0.2,
            "x_ohm_per_km": 0.05,
            "max_i_ka": 0.3,
            "edge_type": "public_ev_lateral",
            "feeder_id": "feeder_01",
        }
    ]


def test_build_opf_proxy_graphs_from_nested_contract(tmp_path) -> None:
    pytest.importorskip("torch_geometric.data")
    root = tmp_path / "solver"
    (root / "opf_proxy").mkdir(parents=True)
    pd.DataFrame(_node_rows("g1")).to_parquet(root / "pf_node_labels.parquet", index=False)
    pd.DataFrame(_edge_rows("g1")).to_parquet(root / "pf_edge_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "graph_id": "g1__opf_proxy",
                "secondary_area_id": "a1",
                "scenario_family": "boundary_violation",
                "opf_proxy_status": "optimal_ev_scale_found",
                "optimal_ev_scale": 0.75,
                "ev_curtailment_fraction": 0.25,
                "curtailed_ev_kw": 3.0,
                "post_control_pf_converged": True,
                "voltage_constraints_satisfied": True,
                "thermal_constraints_satisfied": True,
                "opf_proxy_valid_for_training": True,
            }
        ]
    ).to_parquet(root / "opf_proxy" / "opf_proxy_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "graph_id": "g1__opf_proxy",
                "secondary_area_id": "a1",
                "time_index": 0,
                "controllable_terminal_id": "n1",
                "served_fraction": 0.75,
            }
        ]
    ).to_parquet(root / "opf_proxy" / "opf_proxy_control_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "graph_id": "g1__opf_proxy",
                "secondary_area_id": "a1",
                "scenario_family": "boundary_violation",
                "served_fraction": 0.75,
                "objective_total": 3.0,
                "curtailment_cost": 3.0,
            }
        ]
    ).to_parquet(root / "opf_proxy" / "opf_proxy_objective_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "graph_id": "g1__opf_proxy",
                "secondary_area_id": "a1",
                "scenario_family": "boundary_violation",
                "post_control_pf_converged": True,
                "voltage_constraints_satisfied": True,
                "thermal_constraints_satisfied": True,
            }
        ]
    ).to_parquet(root / "opf_proxy" / "opf_proxy_constraint_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "graph_id": "g1__opf_proxy",
                "secondary_area_id": "a1",
                "scenario_family": "boundary_violation",
                "opf_proxy_status": "optimal_ev_scale_found",
                "post_control_pf_converged": True,
            }
        ]
    ).to_parquet(root / "opf_proxy" / "opf_proxy_solver_status.parquet", index=False)
    pd.DataFrame([{"graph_id": "g1__opf_proxy", "node_id": "n1", "vm_pu": 0.98}]).to_parquet(
        root / "opf_proxy" / "opf_proxy_post_pf_node_labels.parquet",
        index=False,
    )
    pd.DataFrame([{"graph_id": "g1__opf_proxy", "edge_id": "e0", "loading_percent": 50.0}]).to_parquet(
        root / "opf_proxy" / "opf_proxy_post_pf_edge_labels.parquet",
        index=False,
    )

    graphs, report = build_opf_proxy_graphs_from_root(root, pd.DataFrame({"secondary_area_id": ["a1"], "split": ["test"]}))

    assert report["built"] is True
    assert len(graphs) == 1
    assert graphs[0].y_opf_graph.tolist() == [[0.75, 0.25, 3.0]]
    assert int(graphs[0].y_opf_node_mask.sum().item()) == 1


def test_train_opf_proxy_one_epoch_on_tiny_graphs() -> None:
    torch = pytest.importorskip("torch")
    data_module = pytest.importorskip("torch_geometric.data")

    graphs = []
    splits = ["train", "train", "train", "train", "validation", "validation", "test", "test"]
    for idx, split in enumerate(splits):
        graph = data_module.Data(
            x=torch.rand((3, 31), dtype=torch.float32),
            edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
            edge_attr=torch.rand((4, 26), dtype=torch.float32),
            y_opf_graph=torch.tensor([[0.8, 0.2, float(idx + 1)]], dtype=torch.float32),
            y_opf_constraints=torch.ones((1, 3), dtype=torch.float32),
            y_opf_status=torch.tensor([1], dtype=torch.long),
            y_opf_node_served_fraction=torch.full((3, 1), 0.8, dtype=torch.float32),
            y_opf_node_mask=torch.tensor([[False], [True], [False]]),
        )
        graph.graph_id = f"g{idx}"
        graph.secondary_area_id = f"a{idx}"
        graph.split = split
        graphs.append(graph)

    metrics, predictions, skipped = train_opf_proxy_graphs(graphs, epochs=1, hidden_dim=8, layers=1, batch_size=2)

    assert skipped == []
    assert not metrics.empty
    assert not predictions.empty
    assert "opf_served_fraction_mae" in metrics.columns


def test_generate_ev_shift_candidate_labels_conserves_energy(tmp_path) -> None:
    scenario_root = tmp_path / "scenario"
    label_root = tmp_path / "labels"
    scenario_root.mkdir()
    label_root.mkdir()
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "secondary_area_id": "a1",
                "electrical_node_id": "n1",
                "time_index": 0,
                "injection_type": "ev_session_replay_load",
                "p_kw": 10.0,
                "q_kvar": 2.0,
                "synthetic_ev_session": True,
            },
            {
                "scenario_id": "s1",
                "secondary_area_id": "a1",
                "electrical_node_id": "n1",
                "time_index": 1,
                "injection_type": "base_calibrated_load",
                "p_kw": 0.0,
                "q_kvar": 0.0,
                "synthetic_ev_session": False,
            },
        ]
    ).to_parquet(scenario_root / "injection_timeseries.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "critical_time_index": 0,
                "pf_converged": True,
                "v_min_pu": 0.98,
                "v_max_pu": 1.02,
                "max_line_loading_percent": 40.0,
                "max_trafo_loading_percent": 50.0,
            },
            {
                "scenario_id": "s1",
                "critical_time_index": 1,
                "pf_converged": True,
                "v_min_pu": 0.97,
                "v_max_pu": 1.02,
                "max_line_loading_percent": 45.0,
                "max_trafo_loading_percent": 55.0,
            },
        ]
    ).to_parquet(label_root / "labels.parquet", index=False)

    labels, report = generate_ev_shift_candidate_labels(scenario_root, label_root, tmp_path / "out", max_shift_steps=1)

    assert report["built"] is True
    assert (tmp_path / "out" / "opf_proxy" / "opf_proxy_ev_shift_candidate_labels.parquet").exists()
    assert set(labels["shift_delta_steps"]) == {0, 1}
    assert (labels["served_energy_kwh"] + labels["unserved_energy_kwh"]).eq(5.0).all()
