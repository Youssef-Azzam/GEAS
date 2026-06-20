from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.visualization.final_twin_payload import _scenario_load_payload
from src.visualization.phase39_dashboard_payload import (
    DashboardContractError,
    audit_dashboard_payload,
    assert_qa_pass_only,
    build_phase39_dashboard_payload_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
DASHBOARD_ROOT = REPO_ROOT / "dashboard" / "public" / "data" / "final-twin"


def test_final_dashboard_payload_lazy_contract() -> None:
    manifest_path = DASHBOARD_ROOT / "manifest.json"
    summary_path = DASHBOARD_ROOT / "summary.json"
    region_index_path = DASHBOARD_ROOT / "region_index.json"
    assert manifest_path.exists()
    assert summary_path.exists()
    assert region_index_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    region_index = json.loads(region_index_path.read_text(encoding="utf-8-sig"))

    assert manifest["lazy_loading_policy"].startswith("load only region_index")
    assert "not_observed_ukpn_cable" in manifest["route_truth_status"]
    assert str(manifest["topology_source"]).startswith("phase3_")
    assert summary["scenario_count"] >= 500
    assert summary["cable_count"] <= summary.get("engineering_edge_count", summary["cable_count"])
    assert "topology38_snapshot_id" in manifest["snapshots"]
    assert summary["region_count"] == len(region_index)
    assert len(region_index) > 0

    first = region_index[0]
    region_dir = DASHBOARD_ROOT / first["chunk_base_path"]
    for name in manifest["region_chunk_files"]:
        assert (region_dir / name).exists(), name


def test_final_dashboard_phase39_metric_scopes_are_separate() -> None:
    nodal = pd.DataFrame(
        [
            {
                "scenario_id": "scenario-a",
                "ukpn_region_id": "area-1",
                "step": 0,
                "time_utc": "2026-01-01T00:00:00Z",
                "simbench_node_id": "node-local",
                "component": "public_ev_ambient",
                "asset_id": "asset-low",
                "asset_type": "public_ev_station",
                "synthetic_bus_id": "bus-local",
                "active_power_kw": 5.0,
                "q_mvar": 0.001,
                "p_mw": 0.005,
                "asset_count": 1,
                "confidence": 0.8,
            },
            {
                "scenario_id": "scenario-a",
                "ukpn_region_id": "area-1",
                "step": 1,
                "time_utc": "2026-01-01T00:30:00Z",
                "simbench_node_id": "node-local",
                "component": "public_ev_ambient",
                "asset_id": "asset-low",
                "asset_type": "public_ev_station",
                "synthetic_bus_id": "bus-local",
                "active_power_kw": 6.0,
                "q_mvar": 0.001,
                "p_mw": 0.006,
                "asset_count": 1,
                "confidence": 0.8,
            },
        ]
    )
    assets = pd.DataFrame(
        [
            {
                "asset_id": "asset-low",
                "asset_type": "public_ev_station",
                "synthetic_asset_placement_id": "placement-1",
                "synthetic_bus_id": "bus-local",
                "feeder_synthetic_bus_id": "bus-feeder",
                "asset_pcc_synthetic_bus_id": "bus-local",
                "simbench_node_id": "node-local",
                "assigned_kw": 50.0,
            }
        ]
    )
    bus_steps = pd.DataFrame(
        [
            {"step": 0, "bus_ref": "bus-local", "synthetic_bus_id": "bus-local", "vm_pu": 0.99, "p_load_mw": 0.005, "q_load_mvar": 0.001, "converged": True},
            {"step": 1, "bus_ref": "bus-local", "synthetic_bus_id": "bus-local", "vm_pu": 0.985, "p_load_mw": 0.006, "q_load_mvar": 0.001, "converged": True},
        ]
    )
    line_steps = pd.DataFrame(
        [
            {
                "step": 0,
                "line_ref": "local-line",
                "synthetic_cable_id": "local-line",
                "from_synthetic_bus_id": "bus-feeder",
                "to_synthetic_bus_id": "bus-local",
                "loading_percent": 10.0,
                "p_from_mw": 0.005,
                "q_from_mvar": 0.001,
                "p_to_mw": -0.005,
                "q_to_mvar": -0.001,
                "i_from_ka": 0.01,
                "i_to_ka": 0.01,
                "i_ka": 0.01,
                "max_i_ka": 0.2,
                "converged": True,
            },
            {
                "step": 0,
                "line_ref": "global-critical-line",
                "synthetic_cable_id": "global-critical-line",
                "from_synthetic_bus_id": "other-a",
                "to_synthetic_bus_id": "other-b",
                "loading_percent": 100.0,
                "p_from_mw": 0.5,
                "q_from_mvar": 0.1,
                "p_to_mw": -0.5,
                "q_to_mvar": -0.1,
                "i_from_ka": 0.2,
                "i_to_ka": 0.2,
                "i_ka": 0.2,
                "max_i_ka": 0.2,
                "converged": True,
            },
        ]
    )
    payload = _scenario_load_payload(
        "area-1",
        "scenario-a",
        nodal,
        assets,
        bus_steps,
        line_steps,
        pd.DataFrame(),
        {
            "topology_source": "phase3_9_london_rnm_lite",
            "topology_candidate_id": "candidate-1",
            "candidate_type": "average_brownfield",
            "critical_element_id": "global-critical-line",
            "critical_element_type": "line",
            "critical_element_source_class": "phase3_9_generated",
            "critical_element_voltage_layer": "LV",
            "critical_element_installation_type": "underground",
            "critical_step": 0,
        },
    )

    scopes = payload["metric_scopes"]
    assert set(["selectedAsset", "selectedBus", "selectedLocalNetwork", "selectedRegion", "scenarioGlobal"]).issubset(scopes)
    assert set(["selected_asset", "selected_bus", "selected_local_network", "selected_secondary_area", "scenario_global", "metadata"]).issubset(scopes)
    assert scopes["selectedAsset"]["p_kw_series"] == []
    assert scopes["selected_asset"]["current_p_kw"] is None
    assert scopes["selected_local_network"]["parent_transformer_loading_series"] == []
    assert scopes["scenarioGlobal"]["critical_element_id"] == "global-critical-line"
    assert scopes["scenario_global"]["global_critical_element_id"] == "global-critical-line"
    assert scopes["topology_metadata"]["topology_candidate_id"] == "candidate-1"
    assert "representative RNM-lite" in scopes["topology_metadata"]["source_truth_caveat"]
    assert scopes["metadata"]["screening_label_not_operational_approval"] is True
    assert payload["topology_metadata"]["candidate_type"] == "average_brownfield"
    line = payload["line_step_results"][0]
    for field in ["i_from_ka", "i_to_ka", "i_ka", "max_i_ka", "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "loading_percent"]:
        assert field in line


def test_phase39_dashboard_contract_keeps_missing_selected_asset_unavailable() -> None:
    tables = _phase39_dashboard_contract_fixture(qa_pass=True)
    payload = build_phase39_dashboard_payload_contract(
        tables=tables,
        phase4_snapshot_id="phase4_phase39_public_ev_pilot_001",
        phase3_9_snapshot_id="phase39_3_public_ev_moderate_010",
    )
    audit = audit_dashboard_payload(payload)
    assert audit["verdict"] == "DASHBOARD_READY_FOR_INTERNAL_REVIEW"

    base = next(row for row in payload["scenarios"] if row["metadata"]["scenario_family"] == "base_no_ev")
    selected = base["selected_asset"]
    assert selected["active_in_selected_scenario"] is False
    assert selected["no_data_reason"] == "not active in selected scenario"
    assert selected["current_p_kw"] is None
    assert selected["current_q_kvar"] is None
    assert selected["peak_p_kw"] is None
    assert selected["mean_p_kw"] is None
    assert selected["p_kw_series"] == []
    assert selected["q_kvar_series"] == []
    assert all(row["public_ev_kw"] == 0.0 for row in base["scenario_global"]["global_total_injection_series"])


def test_phase39_dashboard_contract_preserves_scope_identity_and_caveats() -> None:
    tables = _phase39_dashboard_contract_fixture(qa_pass=True)
    payload = build_phase39_dashboard_payload_contract(
        tables=tables,
        phase4_snapshot_id="phase4_phase39_public_ev_pilot_001",
        phase3_9_snapshot_id="phase39_3_public_ev_moderate_010",
    )
    low = next(row for row in payload["scenarios"] if row["metadata"]["scenario_family"] == "public_ev_pressure_low")

    assert low["metadata"]["topology_candidate_id"] == "candidate-phase39"
    assert low["metadata"]["candidate_type"] == "average_brownfield"
    assert low["metadata"]["secondary_area_id"] == "phase3_9_secondary_area:LPN-S1"
    assert low["metadata"]["scenario_family"] == "public_ev_pressure_low"
    assert low["metadata"]["screening_label_not_operational_approval"] is True
    assert "Screening label, not operational approval." in low["metadata"]["caveats"]
    assert low["selected_asset"]["active_in_selected_scenario"] is True
    assert low["selected_asset"]["current_p_kw"] == 5.0
    assert "global_headroom_series" not in low["selected_local_network"]
    assert "selected_asset_service_headroom_series" not in low["scenario_global"]
    assert low["selected_local_network"]["local_critical_element_type"] == "line"
    assert low["scenario_global"]["global_critical_element_type"] == "line"


def test_phase39_dashboard_refuses_qa_fail_candidates() -> None:
    tables = _phase39_dashboard_contract_fixture(qa_pass=False)
    with np.testing.assert_raises(DashboardContractError):
        assert_qa_pass_only(tables["manifest"], tables["topology_qa"])


def _phase39_dashboard_contract_fixture(*, qa_pass: bool) -> dict[str, pd.DataFrame]:
    manifest = pd.DataFrame(
        [
            {
                "scenario_id": "base",
                "scenario_index": 1,
                "scenario_family": "base_no_ev",
                "topology_source": "phase3_9_london_rnm_lite",
                "topology_snapshot_id": "phase39_3_public_ev_moderate_010",
                "topology_candidate_id": "candidate-phase39",
                "candidate_type": "average_brownfield",
                "secondary_area_id": "phase3_9_secondary_area:LPN-S1",
                "qa_pass": True,
                "label_valid": True,
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": 0.5,
            },
            {
                "scenario_id": "low",
                "scenario_index": 2,
                "scenario_family": "public_ev_pressure_low",
                "topology_source": "phase3_9_london_rnm_lite",
                "topology_snapshot_id": "phase39_3_public_ev_moderate_010",
                "topology_candidate_id": "candidate-phase39",
                "candidate_type": "average_brownfield",
                "secondary_area_id": "phase3_9_secondary_area:LPN-S1",
                "qa_pass": True,
                "label_valid": True,
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": 0.5,
            },
        ]
    )
    injections = pd.DataFrame(
        [
            {"scenario_id": "base", "step": 0, "time_utc": "2026-01-01T00:00:00Z", "public_ev_kw": 0.0, "depot_ev_kw": 0.0, "depot_background_kw": 1.0, "total_incremental_kw": 1.0, "step_hours": 0.5},
            {"scenario_id": "low", "step": 0, "time_utc": "2026-01-01T00:00:00Z", "public_ev_kw": 5.0, "depot_ev_kw": 0.0, "depot_background_kw": 1.0, "total_incremental_kw": 6.0, "step_hours": 0.5},
        ]
    )
    nodal = pd.DataFrame(
        [
            {
                "scenario_id": "low",
                "topology_candidate_id": "candidate-phase39",
                "step": 0,
                "time_utc": "2026-01-01T00:00:00Z",
                "asset_id": "public-ev-1",
                "asset_type": "public_ev_station",
                "synthetic_bus_id": "bus-public",
                "component": "public_ev_ambient",
                "active_power_kw": 5.0,
                "q_mvar": 0.001,
                "profile_source": "seeded_public_ev_sampler",
            }
        ]
    )
    steps = pd.DataFrame(
        [
            {"scenario_id": "base", "step": 0, "time_utc": "2026-01-01T00:00:00Z", "max_loading_percent": 20.0, "stress_score": 0.0},
            {"scenario_id": "low", "step": 0, "time_utc": "2026-01-01T00:00:00Z", "max_loading_percent": 50.0, "stress_score": 0.0},
        ]
    )
    bus_steps = pd.DataFrame(
        [
            {"scenario_id": "base", "step": 0, "time_utc": "2026-01-01T00:00:00Z", "synthetic_bus_id": "bus-public", "bus_ref": "bus-public", "vm_pu": 0.99},
            {"scenario_id": "low", "step": 0, "time_utc": "2026-01-01T00:00:00Z", "synthetic_bus_id": "bus-public", "bus_ref": "bus-public", "vm_pu": 0.985},
        ]
    )
    line_steps = pd.DataFrame(
        [
            {
                "scenario_id": "base",
                "step": 0,
                "line_ref": "line-public",
                "synthetic_cable_id": "line-public",
                "from_synthetic_bus_id": "bus-root",
                "to_synthetic_bus_id": "bus-public",
                "i_from_ka": 0.02,
                "i_to_ka": -0.02,
                "i_ka": 0.02,
                "max_i_ka": 0.1,
                "p_from_mw": 0.001,
                "q_from_mvar": 0.0,
                "p_to_mw": -0.001,
                "q_to_mvar": 0.0,
                "loading_percent": 20.0,
                "critical_element_source_class": "phase3_9_generated_lv_feeder_line",
                "critical_element_voltage_layer": "LV",
                "critical_element_installation_type": "underground",
            },
            {
                "scenario_id": "low",
                "step": 0,
                "line_ref": "line-public",
                "synthetic_cable_id": "line-public",
                "from_synthetic_bus_id": "bus-root",
                "to_synthetic_bus_id": "bus-public",
                "i_from_ka": 0.05,
                "i_to_ka": -0.05,
                "i_ka": 0.05,
                "max_i_ka": 0.1,
                "p_from_mw": 0.006,
                "q_from_mvar": 0.001,
                "p_to_mw": -0.006,
                "q_to_mvar": -0.001,
                "loading_percent": 50.0,
                "critical_element_source_class": "phase3_9_generated_lv_feeder_line",
                "critical_element_voltage_layer": "LV",
                "critical_element_installation_type": "underground",
            },
        ]
    )
    trafo_steps = pd.DataFrame(
        [
            {"scenario_id": "base", "step": 0, "synthetic_transformer_link_id": "trafo-1", "hv_synthetic_bus_id": "mv", "lv_synthetic_bus_id": "bus-root", "loading_percent": 10.0},
            {"scenario_id": "low", "step": 0, "synthetic_transformer_link_id": "trafo-1", "hv_synthetic_bus_id": "mv", "lv_synthetic_bus_id": "bus-root", "loading_percent": 12.0},
        ]
    )
    summary = pd.DataFrame(
        [
            {"scenario_id": "base", "topology_candidate_id": "candidate-phase39", "candidate_type": "average_brownfield", "secondary_area_id": "phase3_9_secondary_area:LPN-S1", "scenario_family": "base_no_ev", "critical_element_type": "line", "critical_element_id": "line-public", "critical_element_source_class": "phase3_9_generated_lv_feeder_line", "critical_element_voltage_layer": "LV", "critical_element_installation_type": "underground", "critical_step": 0, "label_valid": True},
            {"scenario_id": "low", "topology_candidate_id": "candidate-phase39", "candidate_type": "average_brownfield", "secondary_area_id": "phase3_9_secondary_area:LPN-S1", "scenario_family": "public_ev_pressure_low", "critical_element_type": "line", "critical_element_id": "line-public", "critical_element_source_class": "phase3_9_generated_lv_feeder_line", "critical_element_voltage_layer": "LV", "critical_element_installation_type": "underground", "critical_step": 0, "label_valid": True},
        ]
    )
    topology_qa = pd.DataFrame(
        [
            {"topology_candidate_id": "candidate-phase39", "qa_pass": qa_pass, "failure_reason": "" if qa_pass else "low_voltage"}
        ]
    )
    return {
        "manifest": manifest,
        "injection_timeseries": injections,
        "nodal_injections": nodal,
        "solver_steps": steps,
        "bus_steps": bus_steps,
        "line_steps": line_steps,
        "trafo_steps": trafo_steps,
        "solver_summary": summary,
        "topology_qa": topology_qa,
    }


def test_gnn_export_contract() -> None:
    latest_path = IMPLEMENTATION_ROOT / "gnn" / "phase1" / "latest_snapshot.json"
    assert latest_path.exists()
    meta = json.loads(latest_path.read_text(encoding="utf-8-sig"))
    export_root = Path(meta["export_root"])

    nodes = pd.read_parquet(export_root / "gnn_node_features.parquet")
    edge_index = pd.read_parquet(export_root / "gnn_edge_index.parquet")
    edge_features = pd.read_parquet(export_root / "gnn_edge_features.parquet")
    labels = pd.read_parquet(export_root / "gnn_graph_labels.parquet")
    manifest = pd.read_parquet(export_root / "gnn_export_manifest.parquet")

    node_indices = set(pd.to_numeric(nodes["bus_index"], errors="coerce").dropna().astype(int))
    edge_indices = set(pd.to_numeric(edge_index["source_node_index"], errors="coerce").dropna().astype(int)).union(
        set(pd.to_numeric(edge_index["target_node_index"], errors="coerce").dropna().astype(int))
    )
    assert edge_indices.issubset(node_indices)
    assert len(edge_index) == len(edge_features)
    numeric = edge_features[["route_length_km", "r_total_ohm", "x_total_ohm", "thermal_rating_kva", "confidence"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()
    assert len(labels) > 0
    assert bool(manifest["is_bidirectional_edge_index"].iloc[0]) is True
