from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_phase3_9_gnn_readiness import (
    ALLOW_SMOKE_BASELINE_ONLY,
    BLOCK_TRAINING,
    audit_phase3_9_gnn_readiness,
)
from src.phase5.gnn_export import export_gnn_training_graph


def test_phase38_current_labels_are_blocked(tmp_path: Path) -> None:
    implementation_root = tmp_path / "implementation_root"
    solver_root = implementation_root / "solver" / "snapshot=phase38"
    scenario_root = implementation_root / "scenario_factory" / "snapshot=phase38"
    reports_root = implementation_root / "reports" / "snapshot=phase38"
    solver_root.mkdir(parents=True)
    scenario_root.mkdir(parents=True)
    reports_root.mkdir(parents=True)
    _write_json(
        implementation_root / "solver" / "latest_snapshot.json",
        {
            "scenario_batch_id": "phase38",
            "topology_source": "phase3_8_electrical_node_topology",
            "scenario_root": str(scenario_root),
            "solver_root": str(solver_root),
            "reports_root": str(reports_root),
        },
    )

    report = audit_phase3_9_gnn_readiness(implementation_root)

    assert report["final_verdict"] == BLOCK_TRAINING
    assert any(gate["gate_id"] == "topology_source_phase3_9" for gate in report["blockers"])
    assert (implementation_root / "surrogate" / "readiness" / "phase3_9_gnn_readiness_report.json").exists()


def test_phase39_clean_small_pilot_is_smoke_only(tmp_path: Path) -> None:
    implementation_root = _write_phase39_fixture(tmp_path)

    report = audit_phase3_9_gnn_readiness(implementation_root)
    gates = {gate["gate_id"]: gate for gate in report["gates"]}

    assert report["final_verdict"] == ALLOW_SMOKE_BASELINE_ONLY
    assert gates["topology_source_phase3_9"]["status"] == "pass"
    assert gates["line_loading_recompute_matches"]["status"] == "pass"
    assert gates["public_ev_profile_diversity"]["status"] == "pass"
    assert gates["train_val_test_split_isolates_topology_or_region"]["status"] == "fail"
    assert report["blockers"] == []


def test_line_loading_mismatch_blocks_training(tmp_path: Path) -> None:
    implementation_root = _write_phase39_fixture(tmp_path, bad_line_loading=True)

    report = audit_phase3_9_gnn_readiness(implementation_root)
    gates = {gate["gate_id"]: gate for gate in report["gates"]}

    assert report["final_verdict"] == BLOCK_TRAINING
    assert gates["line_loading_recompute_matches"]["status"] == "fail"
    assert any(gate["gate_id"] == "line_loading_recompute_matches" for gate in report["blockers"])


def test_gnn_export_builder_blocks_when_readiness_blocks(tmp_path: Path) -> None:
    implementation_root = tmp_path / "implementation_root"
    solver_root = implementation_root / "solver" / "snapshot=phase38"
    scenario_root = implementation_root / "scenario_factory" / "snapshot=phase38"
    reports_root = implementation_root / "reports" / "snapshot=phase38"
    topology_root = implementation_root / "topology" / "phase3_8" / "snapshot=phase38"
    for path in [solver_root, scenario_root, reports_root, topology_root, implementation_root / "validation" / "phase5"]:
        path.mkdir(parents=True, exist_ok=True)
    _write_json(
        implementation_root / "solver" / "latest_snapshot.json",
        {
            "scenario_batch_id": "phase38",
            "topology_source": "phase3_8_electrical_node_topology",
            "topology_root": str(topology_root),
            "scenario_root": str(scenario_root),
            "solver_root": str(solver_root),
            "reports_root": str(reports_root),
        },
    )
    _write_json(
        implementation_root / "topology" / "phase3_8" / "latest_snapshot.json",
        {"topology38_snapshot_id": "phase38", "topology_root": str(topology_root)},
    )
    _write_json(
        implementation_root / "validation" / "phase5" / "latest_snapshot.json",
        {"validation_snapshot_id": "validation", "validation_root": str(implementation_root / "validation" / "phase5" / "snapshot=validation")},
    )

    with pytest.raises(RuntimeError, match="GNN export blocked"):
        export_gnn_training_graph(implementation_root=implementation_root)


def _write_phase39_fixture(tmp_path: Path, *, bad_line_loading: bool = False) -> Path:
    implementation_root = tmp_path / "implementation_root"
    scenario_root = implementation_root / "scenario_factory" / "snapshot=phase39"
    solver_root = implementation_root / "solver" / "snapshot=phase39"
    reports_root = implementation_root / "reports" / "snapshot=phase39"
    topology_root = implementation_root / "topology" / "phase3_9" / "snapshot=phase39"
    dashboard_root = tmp_path / "dashboard" / "public" / "data" / "final-twin"
    for path in [scenario_root, solver_root, reports_root, topology_root, dashboard_root]:
        path.mkdir(parents=True, exist_ok=True)

    _write_json(
        implementation_root / "solver" / "latest_snapshot.json",
        {
            "scenario_batch_id": "phase39",
            "topology_source": "phase3_9_london_rnm_lite",
            "topology_candidate_id": "candidate-a",
            "scenario_root": str(scenario_root),
            "solver_root": str(solver_root),
            "reports_root": str(reports_root),
            "topology_root": str(topology_root),
        },
    )
    _write_json(
        dashboard_root / "manifest.json",
        {"scenario_load_metric_scope_contract": "phase3_9_metric_scopes_v1"},
    )

    scenarios = []
    families = ["base_no_ev", "public_ev_pressure_low", "public_ev_pressure_high", "depot_smart"]
    for idx in range(8):
        family = families[idx % len(families)]
        scenarios.append(
            {
                "scenario_id": f"scenario-{idx}",
                "ukpn_region_id": "area-1",
                "scenario_family": family,
                "public_ev_multiplier": 0.0 if family == "base_no_ev" else 1.0,
                "depot_ev_multiplier": 0.0 if family == "base_no_ev" else 0.5,
                "topology_source": "phase3_9_london_rnm_lite",
                "topology_candidate_id": "candidate-a",
            }
        )
    manifest = pd.DataFrame(scenarios)
    manifest.to_parquet(scenario_root / "scenario_manifest.parquet", index=False)
    pd.DataFrame({"step": [0, 1], "time_utc": ["2026-01-01T00:00:00Z", "2026-01-01T00:30:00Z"], "step_hours": [0.5, 0.5]}).to_parquet(
        scenario_root / "time_grid.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {"scenario_id": "scenario-0", "step": 0, "component": "baseline", "active_power_kw": 10.0},
            {"scenario_id": "scenario-1", "step": 0, "component": "public_ev_ambient", "active_power_kw": 5.0},
        ]
    ).to_parquet(scenario_root / "nodal_injections.parquet", index=False)
    pd.DataFrame(
        [
            {"station_profile_id": "station-a", "step": 0, "active_power_kw": 0.0},
            {"station_profile_id": "station-a", "step": 1, "active_power_kw": 10.0},
            {"station_profile_id": "station-b", "step": 0, "active_power_kw": 10.0},
            {"station_profile_id": "station-b", "step": 1, "active_power_kw": 0.0},
        ]
    ).to_parquet(scenario_root / "public_ev_behaviour_profile.parquet", index=False)

    summary = manifest[["scenario_id", "ukpn_region_id", "topology_source", "topology_candidate_id"]].copy()
    summary["critical_element_id"] = "line-a"
    summary["critical_element_type"] = "line"
    summary["critical_element_source_class"] = "phase3_9_generated"
    summary["critical_element_voltage_layer"] = "LV"
    summary["critical_element_installation_type"] = "underground"
    summary["critical_step"] = 0
    summary.to_parquet(solver_root / "solver_scenario_summary.parquet", index=False)
    loading = 75.0 if bad_line_loading else 50.0
    pd.DataFrame(
        [
            {
                "scenario_id": "scenario-1",
                "step": 0,
                "line_ref": "line-a",
                "synthetic_cable_id": "line-a",
                "i_from_ka": 0.05,
                "i_to_ka": -0.04,
                "i_ka": 0.05,
                "max_i_ka": 0.10,
                "p_from_mw": 0.01,
                "q_from_mvar": 0.002,
                "p_to_mw": -0.01,
                "q_to_mvar": -0.002,
                "loading_percent": loading,
                "converged": True,
                "topology_candidate_id": "candidate-a",
            }
        ]
    ).to_parquet(solver_root / "solver_line_step_results.parquet", index=False)
    pd.DataFrame({"scenario_id": ["scenario-1"], "step": [0], "converged": [True]}).to_parquet(
        solver_root / "convergence_log.parquet",
        index=False,
    )
    pd.DataFrame({"scenario_id": ["scenario-1"], "step": [0], "converged": [True]}).to_parquet(
        solver_root / "solver_bus_step_results.parquet",
        index=False,
    )
    pd.DataFrame({"scenario_id": ["scenario-1"], "step": [0], "converged": [True], "loading_percent": [10.0]}).to_parquet(
        solver_root / "solver_trafo_step_results.parquet",
        index=False,
    )

    pd.DataFrame(
        [
            {"topology_candidate_id": "candidate-a", "qa_pass": True, "converged": True},
        ]
    ).to_parquet(topology_root / "base_powerflow_results.parquet", index=False)
    pd.DataFrame(
        [
            {"electrical_node_id": "mv", "vn_kv": 11.0},
            {"electrical_node_id": "lv-a", "vn_kv": 0.4},
            {"electrical_node_id": "lv-b", "vn_kv": 0.4},
        ]
    ).to_parquet(topology_root / "electrical_nodes.parquet", index=False)
    pd.DataFrame(
        [
            {"electrical_edge_id": "line-a", "element_type": "line", "from_vn_kv": 0.4, "to_vn_kv": 0.4},
            {"electrical_edge_id": "trafo-a", "element_type": "transformer", "from_vn_kv": 11.0, "to_vn_kv": 0.4},
        ]
    ).to_parquet(topology_root / "electrical_edges.parquet", index=False)
    return implementation_root


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
