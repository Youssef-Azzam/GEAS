from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from implementation_root.scenario_factory.v3 import (
    PhysicalSmokePaths,
    ScenarioFactoryV3Config,
    build_physical_smoke_readiness,
    select_physical_smoke_areas,
    write_smoke_topology_snapshot,
    write_v3_physical_scenario_snapshot,
)


def test_physical_smoke_area_selection_excludes_bad_constraints(tmp_path: Path) -> None:
    report_root, topology_root = _write_smoke_inputs(tmp_path)

    selected, rejected = select_physical_smoke_areas(
        report_root=report_root,
        topology_search_root=topology_root.parent,
        area_count=2,
    )

    assert list(selected["secondary_area_id"]) == ["area-1", "area-0"]
    rejected_by_area = rejected.set_index("secondary_area_id")
    assert "constraint_base_load_exceeds_transformer_rating" in rejected_by_area.loc["area-2", "rejection_reasons"]
    assert "no_assigned_pcc" in rejected_by_area.loc["area-3", "rejection_reasons"]


def test_physical_scenario_export_writes_pf_worker_tables(tmp_path: Path) -> None:
    report_root, topology_root = _write_smoke_inputs(tmp_path)
    selected, _ = select_physical_smoke_areas(
        report_root=report_root,
        topology_search_root=topology_root.parent,
        area_count=2,
    )
    smoke_topology = tmp_path / "implementation_root" / "topology" / "phase3_9" / "snapshot=smoke"
    scenario_root = tmp_path / "implementation_root" / "scenario_factory" / "snapshot=smoke"

    write_smoke_topology_snapshot(selected, smoke_topology)
    outputs = write_v3_physical_scenario_snapshot(
        selected,
        scenario_root=scenario_root,
        report_root=report_root,
        timesteps=48,
    )

    manifest = pd.read_parquet(outputs["scenario_manifest_parquet"])
    injections = pd.read_parquet(outputs["injection_timeseries"])
    scenario_json = json.loads((scenario_root / "scenario_manifest.json").read_text(encoding="utf-8"))

    assert len(manifest) == 2 * 14
    assert set(manifest["scenario_generation_suite"]) == {"pf_surrogate_v3"}
    assert not injections.empty
    assert {"scenario_id", "secondary_area_id", "electrical_node_id", "time_index", "p_kw", "q_kvar"} <= set(
        injections.columns
    )
    ev_rows = injections[injections["injection_type"].astype(str).str.contains("ev")].copy()
    assert ev_rows["p_kw"].gt(0).any()
    assert set(ev_rows["profile_source"]) == {"v3_empirical_selected_session_curve_replay"}
    assert ev_rows["source_dataset"].astype(str).str.contains("dundee_public_sessions").any()
    assert ev_rows["session_ids_json"].astype(str).str.startswith("[").all()
    assert ev_rows["ev_session_use_case_mix_json"].astype(str).str.startswith("{").all()
    assert ev_rows["ev_charger_current_mix_json"].astype(str).str.startswith("{").all()
    assert scenario_json["physical_smoke_exported"] is True
    assert scenario_json["pf_worker_manifest_rows"] == 28


def test_empirical_balanced_physical_manifest_marks_classification_only_infeasible(tmp_path: Path) -> None:
    report_root, topology_root = _write_smoke_inputs(tmp_path)
    selected, _ = select_physical_smoke_areas(
        report_root=report_root,
        topology_search_root=topology_root.parent,
        area_count=2,
    )
    smoke_topology = tmp_path / "implementation_root" / "topology" / "phase3_9" / "snapshot=smoke"
    scenario_root = tmp_path / "implementation_root" / "scenario_factory" / "snapshot=smoke"
    cfg = ScenarioFactoryV3Config(
        project_root=tmp_path,
        class_balance_mode="empirical_balanced_v2",
        canary_area_min=1,
        canary_area_max=2,
    )

    write_smoke_topology_snapshot(selected, smoke_topology)
    outputs = write_v3_physical_scenario_snapshot(
        selected,
        scenario_root=scenario_root,
        report_root=report_root,
        config=cfg,
        timesteps=48,
    )

    manifest = pd.read_parquet(outputs["scenario_manifest_parquet"])
    scenarios = pd.read_parquet(outputs["scenarios"])

    assert len(manifest) == 2 * 14
    assert manifest["force_classification_infeasible"].sum() == 2
    assert manifest.loc[manifest["force_classification_infeasible"], "target_overall_tier"].eq("INFEASIBLE").all()
    assert scenarios.loc[scenarios["scenario_group"].eq("boundary"), "pcc_cap_multiplier"].max() > 0.95


def test_readiness_report_blocks_full_upstream_claim_while_primary_unmapped(tmp_path: Path) -> None:
    paths = PhysicalSmokePaths(
        scenario_root=tmp_path / "scenario",
        topology_root=tmp_path / "topology",
        solver_root=tmp_path / "solver" / "snapshot=pf_surrogate_v3_physical_smoke100_test",
        report_root=tmp_path / "reports",
    )
    paths.scenario_root.mkdir(parents=True)
    paths.solver_root.mkdir(parents=True)
    pd.DataFrame({"scenario_id": [f"s{i}" for i in range(28)]}).to_parquet(
        paths.scenario_root / "scenario_manifest.parquet",
        index=False,
    )
    labels = pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(28)],
            "pf_converged": [True] * 28,
            "label_valid_for_gnn": [True] * 28,
        }
    )
    readiness = build_physical_smoke_readiness(
        paths=paths,
        area_count=2,
        scenario_manifest=pd.read_parquet(paths.scenario_root / "scenario_manifest.parquet"),
        labels=labels,
        node_labels=pd.DataFrame({"node_id": ["n1"]}),
        edge_labels=pd.DataFrame({"edge_id": ["e1"]}),
        qa_rows=pd.DataFrame({"qa_action": ["retain"] * 28, "operator_severity_0_100": [0.0] * 28}),
        run_real_pf=True,
    )

    assert readiness["can_claim_full_connected_upstream_grid"] is False
    assert readiness["can_claim_full_time_slice_pf"] is False
    assert readiness["decision"] == "PAUSE_FIX_PANDAPOWER_BUILD"


def test_smoke_qa_root_filter_does_not_mix_historical_roots(tmp_path: Path) -> None:
    solver_root = tmp_path / "solver"
    smoke = solver_root / "snapshot=pf_surrogate_v3_physical_smoke100_test"
    old = solver_root / "snapshot=legacy_old"
    for root in (smoke, old):
        root.mkdir(parents=True)
    _write_minimal_label_root(smoke, "smoke")
    _write_minimal_label_root(old, "old")

    from implementation_root.scenario_factory.v3.qa_gates import build_qa_gate_rows

    rows = build_qa_gate_rows(solver_root=solver_root, root_name_filter="pf_surrogate_v3_physical_smoke100")

    assert len(rows) == 1
    assert rows.iloc[0]["scenario_id"] == "smoke"
    assert rows.iloc[0]["snapshot_root"] == smoke.name


def _write_smoke_inputs(tmp_path: Path) -> tuple[Path, Path]:
    report_root = tmp_path / "reports"
    report_root.mkdir()
    topology_root = tmp_path / "topology" / "snapshot=pylovo_backbone_uprn_simbench_source_topology"
    topology_root.mkdir(parents=True)
    pd.DataFrame(
        [
            _base_row("area-0", 60.0, 500.0),
            _base_row("area-1", 70.0, 500.0),
            _base_row("area-2", 900.0, 500.0),
            _base_row("area-3", 50.0, 500.0),
        ]
    ).to_parquet(report_root / "base_load_calibration.parquet", index=False)
    pd.DataFrame(
        [
            _pcc_row("area-0", "pcc-0", 120.0, "station-0"),
            _pcc_row("area-1", "pcc-1", 180.0, "station-1"),
            _pcc_row("area-1", "pcc-1b", 180.0, "station-1b"),
            {**_pcc_row("area-3", "pcc-3", 100.0, "station-3"), "status": "rejected"},
        ]
    ).to_parquet(report_root / "pcc_assignment.parquet", index=False)
    pd.DataFrame(
        [
            _rollup_row("area-0", "secondary_constraint_available"),
            _rollup_row("area-1", "secondary_constraint_available"),
            _rollup_row("area-2", "base_load_exceeds_transformer_rating"),
            _rollup_row("area-3", "secondary_constraint_available"),
        ]
    ).to_parquet(report_root / "secondary_primary_rollup_constraints.parquet", index=False)
    pd.DataFrame(_session_rows()).to_parquet(report_root / "ev_session_library.parquet", index=False)
    (report_root / "source_dataset_manifest.json").write_text(
        json.dumps({"source_count": 4, "missing_required_count": 0}),
        encoding="utf-8",
    )
    pd.DataFrame(_topology_nodes()).to_parquet(topology_root / "electrical_nodes.parquet", index=False)
    pd.DataFrame(_topology_edges()).to_parquet(topology_root / "electrical_edges.parquet", index=False)
    pd.DataFrame(_topology_candidates()).to_parquet(topology_root / "topology_candidates.parquet", index=False)
    pd.DataFrame(_topology_qa()).to_parquet(topology_root / "topology_qa.parquet", index=False)
    return report_root, topology_root


def _base_row(area_id: str, base_kw: float, transformer_kva: float) -> dict[str, object]:
    return {
        "secondary_area_id": area_id,
        "secondary_site_id": area_id,
        "base_peak_kw": base_kw,
        "base_load_quality": "ukpn_utilisation_calibrated",
        "transformer_kva": transformer_kva,
        "measured_load_claim": False,
    }


def _pcc_row(area_id: str, node_id: str, headroom_kw: float, asset_id: str) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "station_type": "public",
        "requested_peak_kw": 7.4,
        "requested_energy_kwh": 12.0,
        "secondary_area_id": area_id,
        "source_node_id": node_id,
        "source_dataset": "unit_test",
        "pcc_node_id": node_id,
        "connection_role": "secondary_pcc",
        "pcc_max_connection_kw": headroom_kw,
        "pcc_path_thermal_headroom_kw": headroom_kw,
        "pcc_voltage_headroom_pu": 0.05,
        "pcc_evidence_quality": "unit_test",
        "status": "assigned",
        "reasons": "",
        "utilisation_percent": 10.0,
    }


def _rollup_row(area_id: str, status: str) -> dict[str, object]:
    return {
        "secondary_area_id": area_id,
        "secondary_site_id": area_id,
        "primary_site_id": "",
        "primary_bridge_evidence_level": "unmapped_pending",
        "base_peak_kw": 50.0,
        "secondary_transformer_kva": 500.0,
        "secondary_transformer_headroom_kw": 300.0,
        "base_load_pct_of_transformer_rating": 20.0,
        "constraint_status": status,
        "constraint_caveat": "unit test",
    }


def _session_rows() -> list[dict[str, object]]:
    return [
        {
            "session_id": f"s-{idx}",
            "source_dataset": "dundee_public_sessions",
            "site_type": "public",
            "arrival_step": idx % 48,
            "duration_steps": 4,
            "energy_kwh": 12.0,
            "peak_kw": 7.4,
            "charger_rating_kw": 22.0,
            "power_factor": 0.95,
            "source_path": "unit",
            "quality": "observed",
            "session_use_case": "public_dc",
            "charger_current_type": "dc",
        }
        for idx in range(80)
    ]


def _topology_nodes() -> list[dict[str, object]]:
    rows = []
    for area_idx in range(4):
        area_id = f"area-{area_idx}"
        rows.extend(
            [
                _node(area_id, f"trafo-{area_idx}", "transformer", 0.0),
                _node(area_id, f"load-{area_idx}", "load_bus", 1.0),
                _node(area_id, f"pcc-{area_idx}", "load_bus", 0.0),
                _node(area_id, f"pcc-{area_idx}b", "load_bus", 0.0),
            ]
        )
    return rows


def _node(area_id: str, node_id: str, node_type: str, base_kw: float) -> dict[str, object]:
    return {
        "electrical_node_id": node_id,
        "secondary_area_id": area_id,
        "topology_candidate_id": f"candidate-{area_id}",
        "bus_role": node_type,
        "node_type": node_type,
        "vn_kv": 0.4,
        "x": 0.0,
        "y": 0.0,
        "p_base_kw": base_kw,
        "q_base_kvar": base_kw * 0.3,
        "p_ev_capacity_kw": 0.0,
    }


def _topology_edges() -> list[dict[str, object]]:
    rows = []
    for area_idx in range(4):
        area_id = f"area-{area_idx}"
        for end in [f"load-{area_idx}", f"pcc-{area_idx}", f"pcc-{area_idx}b"]:
            rows.append(
                {
                    "electrical_edge_id": f"edge-{area_idx}-{end}",
                    "topology_candidate_id": f"candidate-{area_id}",
                    "secondary_area_id": area_id,
                    "from_node_id": f"trafo-{area_idx}",
                    "to_node_id": end,
                    "edge_type": "lv_backbone",
                    "element_type": "line",
                    "vn_kv": 0.4,
                    "length_m": 10.0,
                    "length_km": 0.01,
                    "r_ohm_per_km": 0.08,
                    "x_ohm_per_km": 0.07,
                    "max_i_ka": 0.4,
                }
            )
    return rows


def _topology_candidates() -> list[dict[str, object]]:
    return [
        {
            "topology_candidate_id": f"candidate-area-{idx}",
            "secondary_area_id": f"area-{idx}",
            "service_terminal_count": 1,
            "load_bus_count": 3,
            "edge_count": 3,
            "customer_count_proxy": 20,
            "onan_kva_total": 500.0,
            "production_base_invalid": False,
        }
        for idx in range(4)
    ]


def _topology_qa() -> list[dict[str, object]]:
    return [
        {
            "secondary_area_id": f"area-{idx}",
            "visual_hard": False,
            "density_hard": False,
            "topology_hard": False,
        }
        for idx in range(4)
    ]


def _write_minimal_label_root(root: Path, scenario_id: str) -> None:
    pd.DataFrame(
        [
            {
                "scenario_id": scenario_id,
                "graph_id": scenario_id,
                "secondary_area_id": "area-1",
                "pf_detail_mode": "critical",
                "pf_converged": True,
                "label_valid_for_gnn": True,
                "v_min_pu": 0.99,
                "v_max_pu": 1.01,
                "max_line_loading_percent": 80.0,
                "max_trafo_loading_percent": 70.0,
            }
        ]
    ).to_parquet(root / "labels.parquet", index=False)
    pd.DataFrame({"graph_id": [scenario_id], "time_index": [0], "node_id": ["n1"], "vm_pu": [1.0]}).to_parquet(
        root / "pf_node_labels.parquet",
        index=False,
    )
    pd.DataFrame({"graph_id": [scenario_id], "time_index": [0], "edge_id": ["e1"], "loading_percent": [80.0]}).to_parquet(
        root / "pf_edge_labels.parquet",
        index=False,
    )
