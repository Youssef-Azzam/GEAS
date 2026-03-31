from __future__ import annotations

from pathlib import Path

import pandas as pd

from implementation_root.scenario_factory.v3 import (
    build_qa_gate_rows,
    compute_operator_severity,
    evaluate_pf_row,
    write_qa_gate_outputs,
)


def test_nonconverged_pf_fails() -> None:
    result = evaluate_pf_row(
        {
            "scenario_id": "s1",
            "secondary_area_id": "a1",
            "pf_converged": False,
            "label_valid_for_gnn": False,
            "v_min_pu": 0.99,
            "v_max_pu": 1.01,
            "max_line_loading_percent": 80.0,
            "max_trafo_loading_percent": 70.0,
        }
    )

    assert result.status == "fail"
    assert "pf_not_converged" in result.hard_reasons
    assert "label_invalid_for_gnn" in result.hard_reasons


def test_extreme_loading_fails_and_conservative_overload_warns() -> None:
    extreme = evaluate_pf_row(
        {
            "scenario_id": "s1",
            "secondary_area_id": "a1",
            "pf_converged": True,
            "label_valid_for_gnn": True,
            "v_min_pu": 0.99,
            "v_max_pu": 1.01,
            "max_line_loading_percent": 501.0,
            "max_trafo_loading_percent": 70.0,
        }
    )
    warning = evaluate_pf_row(
        {
            "scenario_id": "s2",
            "secondary_area_id": "a1",
            "pf_converged": True,
            "label_valid_for_gnn": True,
            "v_min_pu": 0.99,
            "v_max_pu": 1.01,
            "max_line_loading_percent": 120.0,
            "max_trafo_loading_percent": 70.0,
        }
    )

    assert extreme.status == "fail"
    assert "line_loading_above_hard_training_ceiling" in extreme.hard_reasons
    assert warning.status == "pass"
    assert "line_loading_above_thermal_limit" in warning.soft_reasons


def test_operator_severity_never_exceeds_100() -> None:
    assert compute_operator_severity(0.1, 1.5, 50000.0, 50000.0) == 100.0
    assert 0.0 <= compute_operator_severity(0.99, 1.01, 80.0, 70.0) <= 100.0


def test_qa_gate_outputs_quarantine_hard_failures_and_retain_warnings(tmp_path: Path) -> None:
    solver_root = tmp_path / "solver"
    root = solver_root / "snapshot=test_pf"
    root.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "scenario_id": "safe",
                "graph_id": "safe",
                "secondary_area_id": "area-1",
                "primary_class": "SAFE",
                "pf_detail_mode": "critical",
                "pf_converged": True,
                "label_valid_for_gnn": True,
                "v_min_pu": 0.99,
                "v_max_pu": 1.01,
                "max_line_loading_percent": 80.0,
                "max_trafo_loading_percent": 70.0,
            },
            {
                "scenario_id": "warning",
                "graph_id": "warning",
                "secondary_area_id": "area-1",
                "primary_class": "VIOLATION",
                "pf_detail_mode": "critical",
                "pf_converged": True,
                "label_valid_for_gnn": True,
                "v_min_pu": 0.99,
                "v_max_pu": 1.01,
                "max_line_loading_percent": 120.0,
                "max_trafo_loading_percent": 70.0,
            },
            {
                "scenario_id": "hard",
                "graph_id": "hard",
                "secondary_area_id": "area-1",
                "primary_class": "INFEASIBLE",
                "pf_detail_mode": "critical",
                "pf_converged": False,
                "label_valid_for_gnn": False,
                "v_min_pu": 0.99,
                "v_max_pu": 1.01,
                "max_line_loading_percent": 80.0,
                "max_trafo_loading_percent": 70.0,
            },
        ]
    ).to_parquet(root / "labels.parquet", index=False)
    pd.DataFrame({"graph_id": ["safe"], "time_index": [0], "node_id": ["n1"], "vm_pu": [1.0]}).to_parquet(
        root / "pf_node_labels.parquet",
        index=False,
    )
    pd.DataFrame({"graph_id": ["safe"], "time_index": [0], "edge_id": ["e1"], "loading_percent": [80.0]}).to_parquet(
        root / "pf_edge_labels.parquet",
        index=False,
    )

    outputs = write_qa_gate_outputs(solver_root=solver_root, report_root=tmp_path / "reports")
    rows = pd.read_parquet(outputs["qa_gate_rows"])
    report = outputs["qa_gate_report"].read_text(encoding="utf-8")

    assert outputs["qa_gate_rows"].exists()
    assert outputs["qa_gate_report"].exists()
    assert rows.set_index("scenario_id").loc["safe", "qa_action"] == "retain"
    assert rows.set_index("scenario_id").loc["warning", "qa_action"] == "retain_with_warning"
    assert rows.set_index("scenario_id").loc["hard", "qa_action"] == "quarantine"
    assert rows["operator_severity_0_100"].between(0, 100).all()
    assert rows["critical_pf_not_full_timeslice"].all()
    assert "Critical PF is not full time-slice PF" in report
    assert "Do not claim hidden UKPN LV cable truth" in report


def test_build_qa_gate_rows_reports_missing_node_edge_files(tmp_path: Path) -> None:
    solver_root = tmp_path / "solver"
    root = solver_root / "snapshot=missing_targets"
    root.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "graph_id": "s1",
                "secondary_area_id": "area-1",
                "pf_converged": True,
                "label_valid_for_gnn": True,
                "v_min_pu": 0.99,
                "v_max_pu": 1.01,
                "max_line_loading_percent": 80.0,
                "max_trafo_loading_percent": 70.0,
            }
        ]
    ).to_parquet(root / "labels.parquet", index=False)

    rows = build_qa_gate_rows(solver_root=solver_root)

    assert len(rows) == 1
    assert rows.iloc[0]["qa_action"] == "quarantine"
    assert "missing_required_file:pf_node_labels.parquet" in rows.iloc[0]["qa_hard_reasons"]
    assert "missing_required_file:pf_edge_labels.parquet" in rows.iloc[0]["qa_hard_reasons"]
