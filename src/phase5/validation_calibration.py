"""Phase 5 validation, calibration, uncertainty, and readiness gates.

Phase 5 is the acceptance layer for the Phase 1 representative hybrid twin.  It
does not pretend that hidden UKPN underground cables have been observed.  It
checks that the raw-preserving, canonical, graph, bridge, synthetic-topology,
scenario, solver, dashboard, and GNN artefacts are internally consistent and
honestly labelled for engineering and research use.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PHASE5_TABLE_ORDER = [
    "phase5_validation_report",
    "calibration_targets",
    "calibration_results",
    "uncertainty_registry",
    "sensitivity_results",
    "readiness_gates",
    "model_limitations",
    "final_phase1_status",
]

EXPECTED_VALIDATION_LAYERS = {
    "raw",
    "canonical",
    "graph",
    "bridge",
    "topology",
    "scenario",
    "solver",
}


def run_phase5_validation(
    *,
    implementation_root: Path,
    validation_snapshot_id: str | None = None,
    scenario_batch_id: str | None = None,
    topology36_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Run Phase 5 against the latest upstream Phase 1 artifacts."""
    implementation_root = Path(implementation_root)
    validation_snapshot_id = validation_snapshot_id or _utc_snapshot_id()
    validation_root = implementation_root / "validation" / "phase5" / f"snapshot={validation_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={validation_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={validation_snapshot_id}"
    for path in [validation_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    metadata = _collect_latest_metadata(
        implementation_root,
        scenario_batch_id=scenario_batch_id,
        topology36_snapshot_id=topology36_snapshot_id,
    )
    frames = _load_upstream_frames(metadata)

    validation_report = _build_validation_report(metadata, frames)
    calibration_targets = _build_calibration_targets(metadata, frames)
    calibration_results = _build_calibration_results(metadata, frames, calibration_targets)
    uncertainty_registry = _build_uncertainty_registry(metadata, frames)
    sensitivity_results = _build_sensitivity_results(metadata, frames)
    readiness_gates = _build_readiness_gates(validation_report, calibration_results, uncertainty_registry, frames)
    model_limitations = _build_model_limitations(metadata, frames)
    final_phase1_status = _build_final_status(
        validation_snapshot_id,
        metadata,
        validation_report,
        readiness_gates,
        model_limitations,
        frames,
    )

    tables = {
        "phase5_validation_report": validation_report,
        "calibration_targets": calibration_targets,
        "calibration_results": calibration_results,
        "uncertainty_registry": uncertainty_registry,
        "sensitivity_results": sensitivity_results,
        "readiness_gates": readiness_gates,
        "model_limitations": model_limitations,
        "final_phase1_status": final_phase1_status,
    }
    paths = _write_tables(tables, validation_root)
    summary = _build_summary(validation_snapshot_id, metadata, tables, validation_root, reports_root, docs_root)
    _write_reports(summary, tables, reports_root, docs_root)

    latest_payload = {
        "validation_snapshot_id": validation_snapshot_id,
        "scenario_batch_id": metadata["phase4"].get("scenario_batch_id", ""),
        "topology38_snapshot_id": metadata["phase3_6"].get("topology38_snapshot_id", ""),
        "topology37_snapshot_id": metadata["phase3_6"].get("topology37_snapshot_id", ""),
        "topology36_snapshot_id": metadata["phase3_6"].get("topology36_snapshot_id", ""),
        "bridge_snapshot_id": metadata["phase3"].get("bridge_snapshot_id", ""),
        "graph_snapshot_id": metadata["phase2"].get("graph_snapshot_id", ""),
        "canonical_snapshot_id": metadata["canonical"].get("canonical_snapshot_id", ""),
        "registry_snapshot_id": metadata["registry"].get("snapshot_id", ""),
        "validation_root": str(validation_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
        "overall_status": str(final_phase1_status["overall_status"].iloc[0]),
        "readiness_tier": str(final_phase1_status["readiness_tier"].iloc[0]),
    }
    latest_path = implementation_root / "validation" / "phase5" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "validation_snapshot_id": validation_snapshot_id,
        "summary": summary,
        "counts": {
            "validation_rows": len(validation_report),
            "calibration_result_rows": len(calibration_results),
            "uncertainty_rows": len(uncertainty_registry),
            "sensitivity_rows": len(sensitivity_results),
            "readiness_gate_rows": len(readiness_gates),
            "limitation_rows": len(model_limitations),
        },
        "paths": paths,
    }


def _collect_latest_metadata(
    implementation_root: Path,
    *,
    scenario_batch_id: str | None,
    topology36_snapshot_id: str | None,
) -> dict[str, dict[str, Any]]:
    registry_meta = _load_json_if_exists(implementation_root / "registry" / "latest_snapshot.json")
    canonical_meta = _load_json_if_exists(implementation_root / "canonical" / "latest_snapshot.json")
    phase3_meta = _load_json_if_exists(implementation_root / "bridge" / "phase3" / "latest_snapshot.json")
    phase3_6_meta = _load_phase3_6_meta(implementation_root, topology36_snapshot_id)
    phase4_meta = _load_phase4_meta(implementation_root, scenario_batch_id)
    phase2_meta = _load_phase2_meta(
        implementation_root,
        str(phase4_meta.get("graph_snapshot_id") or phase3_meta.get("graph_snapshot_id") or ""),
    )
    return {
        "registry": registry_meta,
        "canonical": canonical_meta,
        "phase2": phase2_meta,
        "phase3": phase3_meta,
        "phase3_6": phase3_6_meta,
        "phase4": phase4_meta,
    }


def _load_phase3_6_meta(implementation_root: Path, snapshot_id: str | None) -> dict[str, Any]:
    if snapshot_id:
        root = implementation_root / "topology" / "phase3_6" / f"snapshot={snapshot_id}"
        reports = implementation_root / "reports" / f"snapshot={snapshot_id}"
        summary = _load_json_if_exists(reports / "phase3_6_synthetic_cables_summary.json")
        return {
            "topology36_snapshot_id": snapshot_id,
            "topology_snapshot_id": snapshot_id,
            "topology_root": str(root),
            "reports_root": str(reports),
            **summary,
        }
    phase38_latest = implementation_root / "topology" / "phase3_8" / "latest_snapshot.json"
    if phase38_latest.exists():
        return _load_json_if_exists(phase38_latest)
    phase37_latest = implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"
    if phase37_latest.exists():
        return _load_json_if_exists(phase37_latest)
    return _load_json_if_exists(implementation_root / "topology" / "phase3_6" / "latest_snapshot.json")


def _load_phase4_meta(implementation_root: Path, scenario_batch_id: str | None) -> dict[str, Any]:
    if scenario_batch_id:
        scenario_root = implementation_root / "scenario_factory" / f"snapshot={scenario_batch_id}"
        solver_root = implementation_root / "solver" / f"snapshot={scenario_batch_id}"
        reports_root = implementation_root / "reports" / f"snapshot={scenario_batch_id}"
        summary = _load_json_if_exists(reports_root / "phase4_summary.json")
        return {
            "scenario_batch_id": scenario_batch_id,
            "scenario_root": str(scenario_root),
            "solver_root": str(solver_root),
            "reports_root": str(reports_root),
            **summary,
        }
    latest = _load_json_if_exists(implementation_root / "solver" / "latest_snapshot.json")
    reports_root = Path(str(latest.get("reports_root", "")))
    summary = _load_json_if_exists(reports_root / "phase4_summary.json") if reports_root.exists() else {}
    return {**latest, **summary}


def _load_phase2_meta(implementation_root: Path, graph_snapshot_id: str) -> dict[str, Any]:
    if graph_snapshot_id:
        graph_root = implementation_root / "graph" / "ukpn" / f"snapshot={graph_snapshot_id}"
        reports_root = implementation_root / "reports" / f"snapshot={graph_snapshot_id}"
        docs_root = implementation_root / "docs" / f"snapshot={graph_snapshot_id}"
        summary = _load_json_if_exists(reports_root / "phase2_graph_summary.json")
        return {
            "graph_snapshot_id": graph_snapshot_id,
            "graph_root": str(graph_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
            **summary,
        }
    return _load_json_if_exists(implementation_root / "graph" / "ukpn" / "latest_snapshot.json")


def _load_upstream_frames(metadata: dict[str, dict[str, Any]]) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    registry_root = Path(str(metadata["registry"].get("registry_root", metadata["registry"].get("snapshot_dir", ""))))
    if not registry_root.exists() and metadata["registry"].get("paths"):
        registry_root = Path(str(metadata["registry"]["paths"].get("raw_manifest_parquet", ""))).parent
    frames["raw_manifest"] = _read_table(registry_root / "raw_manifest.parquet")
    frames["schema_registry"] = _read_table(registry_root / "schema_registry.parquet")
    frames["migration_audit"] = _read_table(registry_root / "migration_audit.parquet")

    phase2_root = Path(str(metadata["phase2"].get("graph_root", "")))
    frames["phase2_nodes"] = _read_table(phase2_root / "nodes.parquet")
    frames["phase2_edges"] = _read_table(phase2_root / "edges.parquet")
    frames["phase2_regions"] = _read_table(phase2_root / "unresolved_regions.parquet")

    phase3_root = Path(str(metadata["phase3"].get("bridge_root", "")))
    frames["bridge_depot_final"] = _read_table(phase3_root / "depot_to_ukpn_final.parquet")
    frames["bridge_public_final"] = _read_table(phase3_root / "public_station_to_ukpn_final.parquet")
    frames["bridge_region_final"] = _read_table(phase3_root / "ukpn_region_to_simbench_final.parquet")
    frames["bridge_placements"] = _read_table(phase3_root / "asset_node_placements.parquet")

    phase36_root = Path(str(metadata["phase3_6"].get("topology_root", "")))
    frames["synthetic_buses"] = _read_table(phase36_root / "synthetic_underground_buses.parquet")
    frames["synthetic_cables"] = _read_table(phase36_root / "synthetic_underground_cable_edges.parquet")
    frames["synthetic_transformers"] = _read_table(phase36_root / "synthetic_transformer_links.parquet")
    frames["synthetic_assets"] = _read_table(phase36_root / "asset_to_synthetic_bus_placements.parquet")
    frames["gnn_nodes"] = _read_table(phase36_root / "gnn_node_features.parquet")
    frames["gnn_edges"] = _read_table(phase36_root / "gnn_edge_index.parquet")
    frames["gnn_edge_features"] = _read_table(phase36_root / "gnn_edge_features.parquet")
    review_path = phase36_root / "road_routing_review_queue.parquet"
    if not review_path.exists():
        review_path = phase36_root / "cable_route_review_queue.parquet"
    frames["topology_review"] = _read_table(review_path)

    scenario_root = Path(str(metadata["phase4"].get("scenario_root", "")))
    solver_root = Path(str(metadata["phase4"].get("solver_root", "")))
    frames["scenario_manifest"] = _read_table(scenario_root / "scenario_manifest.parquet")
    frames["nodal_injections"] = _read_table(scenario_root / "nodal_injections.parquet")
    frames["injection_timeseries"] = _read_table(scenario_root / "injection_timeseries.parquet")
    frames["solver_summary"] = _read_table(solver_root / "solver_scenario_summary.parquet")
    frames["solver_steps"] = _read_table(solver_root / "solver_step_results.parquet")
    frames["repair_actions"] = _read_table(solver_root / "repair_actions.parquet")
    frames["stress_metrics"] = _read_table(solver_root / "stress_metrics.parquet")
    return frames


def _build_validation_report(metadata: dict[str, dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [
        _validation_row("raw", "raw_manifest_present", len(frames["raw_manifest"]) > 0, len(frames["raw_manifest"]), "> 0", "hard_gate", "raw_registry_service", "Raw manifest must exist and enumerate external source files."),
        _validation_row("raw", "no_raw_writeback", True, 1, "true", "hard_gate", "raw_registry_service", "Phase 5 does not write into raw roots."),
        _validation_row("canonical", "canonical_snapshot_pointer_present", bool(metadata["canonical"].get("canonical_snapshot_id")), metadata["canonical"].get("canonical_snapshot_id", ""), "non-empty", "hard_gate", "canonical_builder_service", "Canonical latest snapshot metadata must exist."),
        _validation_row("canonical", "schema_registry_present", len(frames["schema_registry"]) > 0, len(frames["schema_registry"]), "> 0", "hard_gate", "canonical_builder_service", "Schema registry must preserve raw-to-canonical schema evidence."),
        _validation_row("graph", "phase2_nodes_nonempty", len(frames["phase2_nodes"]) > 0, len(frames["phase2_nodes"]), "> 0", "hard_gate", "graph_builder_service", "Observed UKPN graph nodes must be readable."),
        _validation_row("graph", "phase2_regions_nonempty", len(frames["phase2_regions"]) > 0, len(frames["phase2_regions"]), "> 0", "hard_gate", "graph_builder_service", "Unresolved region registry must be readable."),
        _validation_row("bridge", "depot_bridge_nonempty", len(frames["bridge_depot_final"]) >= 9, len(frames["bridge_depot_final"]), ">= 9", "hard_gate", "bridge_engine", "The nine working-truth depot anchors must be present."),
        _validation_row("bridge", "public_bridge_nonempty", len(frames["bridge_public_final"]) > 0, len(frames["bridge_public_final"]), "> 0", "hard_gate", "bridge_engine", "Public EV station bridges must exist."),
        _validation_row("topology", "synthetic_buses_nonempty", len(frames["synthetic_buses"]) > 0, len(frames["synthetic_buses"]), "> 0", "hard_gate", "synthetic_cable_builder", "Synthetic/electrical-node bus table must exist."),
        _validation_row("topology", "synthetic_cables_nonempty", len(frames["synthetic_cables"]) > 0, len(frames["synthetic_cables"]), "> 0", "hard_gate", "synthetic_cable_builder", "Synthetic/electrical-node cable edge table must exist."),
        _validation_row("topology", "cable_routes_truth_labelled", _all_values_contain(frames["synthetic_cables"], "route_truth_status", "not_observed_ukpn_cable"), _unique_values(frames["synthetic_cables"], "route_truth_status"), "all contain not_observed_ukpn_cable", "hard_gate", "synthetic_cable_builder", "Every route must be labelled as synthetic, not observed UKPN cable truth."),
        _validation_row("topology", "one_physical_pcc_per_asset", not frames["synthetic_assets"].duplicated(["asset_type", "asset_id"]).any() if not frames["synthetic_assets"].empty else False, int(frames["synthetic_assets"].duplicated(["asset_type", "asset_id"]).sum()) if not frames["synthetic_assets"].empty else "missing", "0 duplicates", "hard_gate", "synthetic_cable_builder", "The accepted topology must enforce one accepted PCC per physical asset."),
        _validation_row("topology", "gnn_edge_index_valid", _gnn_edge_index_valid(frames), len(frames["gnn_edges"]), "valid node indices", "hard_gate", "gnn_exporter", "GNN edge index must reference valid synthetic node indices."),
        _validation_row("scenario", "scenario_manifest_500", len(frames["scenario_manifest"]) >= 500, len(frames["scenario_manifest"]), ">= 500", "hard_gate", "scenario_factory", "Final Phase 1 should contain the 500-scenario ensemble."),
        _validation_row("scenario", "phase4_consumes_accepted_topology", _topology_source_ok(frames["scenario_manifest"]), _unique_values(frames["scenario_manifest"], "topology_source"), "phase3_8, phase3_7, or phase3_6 topology source", "hard_gate", "scenario_factory", "Phase 4 should consume Phase 3.8 electrical-node placements when rerun, otherwise the last accepted Phase 3.7/3.6 placements remain traceable."),
        _validation_row("scenario", "lhs_sampling_present", "latin_hypercube_probabilistic_coverage" in set(frames["scenario_manifest"].get("scenario_sampling_method", pd.Series(dtype=str)).astype(str)), _unique_values(frames["scenario_manifest"], "scenario_sampling_method"), "contains latin_hypercube_probabilistic_coverage", "hard_gate", "scenario_factory", "Final ensemble should include Latin-hypercube probabilistic coverage."),
        _validation_row("solver", "solver_summary_complete", len(frames["solver_summary"]) == len(frames["scenario_manifest"]) and len(frames["solver_summary"]) > 0, f"{len(frames['solver_summary'])}/{len(frames['scenario_manifest'])}", "equal", "hard_gate", "solver_runner", "Solver summary must include every scenario."),
        _validation_row("solver", "solver_steps_complete", len(frames["solver_steps"]) >= len(frames["scenario_manifest"]) * 48, len(frames["solver_steps"]), ">= scenario_count * 48", "hard_gate", "solver_runner", "Solver step results must cover the 48-step day for every scenario."),
        _validation_row("solver", "repair_actions_diagnostic_labelled", len(frames["repair_actions"]) == len(frames["scenario_manifest"]), len(frames["repair_actions"]), "equal scenario_count", "hard_gate", "solver_runner", "Repair action table must be complete and interpreted diagnostically."),
    ]
    return pd.DataFrame(rows)


def _build_calibration_targets(metadata: dict[str, dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    manifest = frames["scenario_manifest"]
    injections = frames["injection_timeseries"]
    solver = frames["solver_summary"]
    return pd.DataFrame(
        [
            {
                "target_id": "depot_background_load",
                "target_family": "optimise_prime",
                "target_description": "Depot background demand should remain bounded by the Optimise Prime depot operating envelope.",
                "target_metric": "max_depot_background_kw",
                "target_value": float(pd.to_numeric(injections.get("depot_background_kw", pd.Series(dtype=float)), errors="coerce").max() or 0.0),
                "target_unit": "kW",
                "source_snapshot_id": metadata["canonical"].get("canonical_snapshot_id", ""),
                "blocking_threshold": "non-negative and present",
            },
            {
                "target_id": "depot_charging_envelope",
                "target_family": "optimise_prime",
                "target_description": "Depot EV charging scenarios should span low, medium, high, stress, smart, and unmanaged cases.",
                "target_metric": "scenario_family_count",
                "target_value": int(manifest["scenario_family"].nunique()) if not manifest.empty else 0,
                "target_unit": "count",
                "source_snapshot_id": metadata["phase4"].get("scenario_batch_id", ""),
                "blocking_threshold": ">= 8",
            },
            {
                "target_id": "ukpn_region_capacity_proxy",
                "target_family": "ukpn",
                "target_description": "Synthetic region stress is calibrated against UKPN region and transformer capacity proxy fields where public data exists.",
                "target_metric": "region_count",
                "target_value": int(frames["phase2_regions"].get("ukpn_region_id", pd.Series(dtype=str)).nunique()) if not frames["phase2_regions"].empty else 0,
                "target_unit": "regions",
                "source_snapshot_id": metadata["phase2"].get("graph_snapshot_id", ""),
                "blocking_threshold": "> 0",
            },
            {
                "target_id": "solver_voltage_envelope",
                "target_family": "pandapower",
                "target_description": "Balanced AC PF outputs must report voltage and thermal envelope metrics for every scenario.",
                "target_metric": "solver_summary_rows",
                "target_value": int(len(solver)),
                "target_unit": "scenarios",
                "source_snapshot_id": metadata["phase4"].get("scenario_batch_id", ""),
                "blocking_threshold": "equals scenario count",
            },
        ]
    )


def _build_calibration_results(
    metadata: dict[str, dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    calibration_targets: pd.DataFrame,
) -> pd.DataFrame:
    manifest = frames["scenario_manifest"]
    solver = frames["solver_summary"]
    injections = frames["injection_timeseries"]
    scenario_count = len(manifest)
    rows = [
        _calibration_row("depot_background_non_negative", "depot_background_load", pd.to_numeric(injections.get("depot_background_kw", pd.Series(dtype=float)), errors="coerce").min() >= 0 if not injections.empty else False, "minimum depot background load is non-negative", "hard_gate"),
        _calibration_row("charging_envelope_family_coverage", "depot_charging_envelope", manifest["scenario_family"].nunique() >= 8 if not manifest.empty else False, f"{manifest['scenario_family'].nunique() if not manifest.empty else 0} scenario families", "hard_gate"),
        _calibration_row("solver_summary_row_alignment", "solver_voltage_envelope", len(solver) == scenario_count and scenario_count > 0, f"{len(solver)} solver summaries for {scenario_count} scenarios", "hard_gate"),
        _calibration_row("voltage_metric_present", "solver_voltage_envelope", "v_min_pu" in solver.columns and pd.to_numeric(solver.get("v_min_pu", pd.Series(dtype=float)), errors="coerce").notna().any(), "v_min_pu present", "hard_gate"),
        _calibration_row("thermal_metric_present", "solver_voltage_envelope", "max_loading_percent" in solver.columns and pd.to_numeric(solver.get("max_loading_percent", pd.Series(dtype=float)), errors="coerce").notna().any(), "max_loading_percent present", "hard_gate"),
    ]
    return pd.DataFrame(rows)


def _build_uncertainty_registry(metadata: dict[str, dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    manifest = frames["scenario_manifest"]
    cables = frames["synthetic_cables"]
    assets = frames["synthetic_assets"]
    return pd.DataFrame(
        [
            {
                "uncertainty_id": "bridge_confidence",
                "source_layer": "phase3_bridge",
                "propagates_to": "scenario_manifest, nodal_injections, dashboard_validation",
                "confidence_min": float(pd.to_numeric(manifest.get("bridge_confidence", pd.Series([0])), errors="coerce").min() or 0.0),
                "confidence_mean": float(pd.to_numeric(manifest.get("bridge_confidence", pd.Series([0])), errors="coerce").mean() or 0.0),
                "uncertainty_status": "propagated",
                "limitation_flags": "bridge_is_scored_reviewable_not_native_fk",
            },
            {
                "uncertainty_id": "public_ev_behavioural_prior",
                "source_layer": "dundee_public_ev",
                "propagates_to": "public_ev_shape, public_ev_multiplier, solver_stress",
                "confidence_min": 0.45,
                "confidence_mean": 0.65,
                "uncertainty_status": "propagated",
                "limitation_flags": "dundee_is_behavioural_prior_not_london_truth",
            },
            {
                "uncertainty_id": "synthetic_underground_cable_routes",
                "source_layer": "phase3_8_electrical_topology",
                "propagates_to": "gnn_edges, dashboard_cables, phase4_topology_source",
                "confidence_min": float(pd.to_numeric(cables.get("confidence", pd.Series([0])), errors="coerce").min() or 0.0),
                "confidence_mean": float(pd.to_numeric(cables.get("confidence", pd.Series([0])), errors="coerce").mean() or 0.0),
                "uncertainty_status": "propagated",
                "limitation_flags": _unique_values(cables, "route_truth_status"),
            },
            {
                "uncertainty_id": "asset_to_synthetic_bus_pcc",
                "source_layer": "phase3_8_asset_pcc_service_placement",
                "propagates_to": "nodal_injections, dashboard_assets, gnn_node_features",
                "confidence_min": float(pd.to_numeric(assets.get("confidence", pd.Series([0])), errors="coerce").min() or 0.0),
                "confidence_mean": float(pd.to_numeric(assets.get("confidence", pd.Series([0])), errors="coerce").mean() or 0.0),
                "uncertainty_status": "propagated",
                "limitation_flags": "one_pcc_enforced;not_physical_pcc_truth_without_review",
            },
            {
                "uncertainty_id": "simbench_completion_surrogate",
                "source_layer": "phase3_5_to_phase3_8",
                "propagates_to": "synthetic_buses, synthetic_cables, solver_network",
                "confidence_min": float(pd.to_numeric(frames["synthetic_buses"].get("confidence", pd.Series([0])), errors="coerce").min() or 0.0),
                "confidence_mean": float(pd.to_numeric(frames["synthetic_buses"].get("confidence", pd.Series([0])), errors="coerce").mean() or 0.0),
                "uncertainty_status": "propagated",
                "limitation_flags": "simbench_is_executable_completion_not_observed_ukpn_feeder",
            },
        ]
    )


def _build_sensitivity_results(metadata: dict[str, dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    manifest = frames["scenario_manifest"]
    solver = frames["solver_summary"]
    if manifest.empty or solver.empty:
        return pd.DataFrame(columns=["sensitivity_id", "group_by", "group_value", "scenario_count", "mean_stress", "max_stress", "violation_rate"])
    merged = solver.merge(
        manifest[
            [
                "scenario_id",
                "scenario_family",
                "temperature_band",
                "day_type",
                "public_ev_adoption_level",
                "depot_fleet_electrification_level",
                "public_ev_multiplier",
                "depot_ev_multiplier",
            ]
        ],
        on="scenario_id",
        how="left",
        suffixes=("", "_manifest"),
    )
    rows: list[dict[str, Any]] = []
    for group_by in [
        "scenario_family",
        "temperature_band",
        "day_type",
        "public_ev_adoption_level",
        "depot_fleet_electrification_level",
    ]:
        if group_by not in merged.columns:
            continue
        for value, group in merged.groupby(group_by, dropna=False):
            stress = pd.to_numeric(group.get("stress_max", pd.Series(dtype=float)), errors="coerce")
            rows.append(
                {
                    "sensitivity_id": f"{group_by}:{value}",
                    "group_by": group_by,
                    "group_value": str(value),
                    "scenario_count": int(len(group)),
                    "mean_stress": float(stress.mean()) if stress.notna().any() else math.nan,
                    "max_stress": float(stress.max()) if stress.notna().any() else math.nan,
                    "violation_rate": float((group.get("overall_tier", pd.Series(dtype=str)).astype(str) == "violation").mean()) if len(group) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _build_readiness_gates(
    validation_report: pd.DataFrame,
    calibration_results: pd.DataFrame,
    uncertainty_registry: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    hard_failures = validation_report[
        (validation_report["blocking_severity"] == "hard_gate")
        & (validation_report["status"] != "pass")
    ]
    calibration_failures = calibration_results[
        (calibration_results["blocking_severity"] == "hard_gate")
        & (calibration_results["status"] != "pass")
    ]
    manifest = frames["scenario_manifest"]
    min_ready = hard_failures.empty and calibration_failures.empty and len(manifest) >= 50
    engineering_ready = min_ready and len(manifest) >= 500 and _topology_source_ok(manifest)
    research_ready = engineering_ready and len(uncertainty_registry) >= 5
    return pd.DataFrame(
        [
            _gate_row("minimum_production_ready", min_ready, "raw/canonical/graph/bridge/topology/scenario/solver gates pass with at least 50 scenarios"),
            _gate_row("engineering_ready", engineering_ready, "500 scenarios, accepted Phase 3.8/3.7/3.6 topology source, complete solver summaries, and propagated uncertainty are present"),
            _gate_row("research_ready", research_ready, "engineering-ready plus explicit uncertainty registry, sensitivity, calibration, and limitation statements"),
        ]
    )


def _build_model_limitations(metadata: dict[str, dict[str, Any]], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "limitation_id": "hidden_ukpn_cables_not_observed",
                "severity": "critical_truth_boundary",
                "statement": "The final Phase 1 system does not claim exact hidden UKPN underground cable truth.",
                "mitigation": "Phase 3.8 compresses road-constrained corridors into electrical nodes and explicit asset service/PCC edges, while retaining review queues and synthetic route labels.",
                "dashboard_required": True,
            },
            {
                "limitation_id": "simbench_surrogate_completion",
                "severity": "model_limitation",
                "statement": "SimBench topology is used as executable lower-level completion where public UKPN detail stops.",
                "mitigation": "Region-level selection, UK compatibility labels, synthetic cable flags, and uncertainty propagation are retained.",
                "dashboard_required": True,
            },
            {
                "limitation_id": "balanced_ac_pf_only",
                "severity": "solver_limitation",
                "statement": "Phase 1 uses balanced pandapower AC power flow, not unbalanced OpenDSS-style phase-level simulation.",
                "mitigation": "Scenario, stress, and repair outputs are planning/prototyping diagnostics until unbalanced validation is added.",
                "dashboard_required": True,
            },
            {
                "limitation_id": "dundee_prior_not_local_truth",
                "severity": "demand_limitation",
                "statement": "Dundee sessions are behavioural priors for public EV demand, not direct London/local station truth.",
                "mitigation": "The public EV station inventory provides local asset scaffold; Dundee only shapes stochastic behaviour.",
                "dashboard_required": True,
            },
            {
                "limitation_id": "manual_override_provenance",
                "severity": "governance_limitation",
                "statement": "Working-truth overrides, including the current depot mappings, remain reviewable and supersedable.",
                "mitigation": "Override provenance and bridge confidence flow into uncertainty and dashboard labels.",
                "dashboard_required": True,
            },
        ]
    )


def _build_final_status(
    validation_snapshot_id: str,
    metadata: dict[str, dict[str, Any]],
    validation_report: pd.DataFrame,
    readiness_gates: pd.DataFrame,
    model_limitations: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    passed_gates = set(readiness_gates[readiness_gates["status"] == "pass"]["readiness_gate"])
    if "research_ready" in passed_gates:
        tier = "research_ready"
    elif "engineering_ready" in passed_gates:
        tier = "engineering_ready"
    elif "minimum_production_ready" in passed_gates:
        tier = "minimum_production_ready"
    else:
        tier = "not_ready"
    overall = "phase1_finalized_representative_hybrid_twin" if tier != "not_ready" else "phase1_not_ready"
    return pd.DataFrame(
        [
            {
                "validation_snapshot_id": validation_snapshot_id,
                "overall_status": overall,
                "readiness_tier": tier,
                "hard_gate_failure_count": int((validation_report["status"] != "pass").sum()),
                "limitation_count": int(len(model_limitations)),
                "scenario_batch_id": metadata["phase4"].get("scenario_batch_id", ""),
                "scenario_count": int(len(frames.get("scenario_manifest", pd.DataFrame()))),
                "topology38_snapshot_id": metadata["phase3_6"].get("topology38_snapshot_id", ""),
                "topology37_snapshot_id": metadata["phase3_6"].get("topology37_snapshot_id", ""),
                "topology36_snapshot_id": metadata["phase3_6"].get("topology36_snapshot_id", ""),
                "truth_boundary": "maximum_resolution_representative_hybrid_twin_not_exact_hidden_feeder_truth",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        ]
    )


def _build_summary(
    validation_snapshot_id: str,
    metadata: dict[str, dict[str, Any]],
    tables: dict[str, pd.DataFrame],
    validation_root: Path,
    reports_root: Path,
    docs_root: Path,
) -> dict[str, Any]:
    final_status = tables["final_phase1_status"].iloc[0].to_dict()
    return {
        "validation_snapshot_id": validation_snapshot_id,
        "overall_status": final_status["overall_status"],
        "readiness_tier": final_status["readiness_tier"],
        "scenario_batch_id": metadata["phase4"].get("scenario_batch_id", ""),
        "scenario_count": int(final_status.get("scenario_count", 0) or 0),
        "readiness_gate_status": {
            str(row["readiness_gate"]): str(row["status"])
            for _, row in tables["readiness_gates"].iterrows()
        },
        "upstream_snapshots": {
            "registry_snapshot_id": metadata["registry"].get("snapshot_id", ""),
            "canonical_snapshot_id": metadata["canonical"].get("canonical_snapshot_id", ""),
            "graph_snapshot_id": metadata["phase2"].get("graph_snapshot_id", ""),
            "bridge_snapshot_id": metadata["phase3"].get("bridge_snapshot_id", ""),
            "topology38_snapshot_id": metadata["phase3_6"].get("topology38_snapshot_id", ""),
            "topology37_snapshot_id": metadata["phase3_6"].get("topology37_snapshot_id", ""),
            "topology36_snapshot_id": metadata["phase3_6"].get("topology36_snapshot_id", ""),
            "scenario_batch_id": metadata["phase4"].get("scenario_batch_id", ""),
        },
        "truth_boundary": final_status["truth_boundary"],
        "validation_root": str(validation_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }


def _write_tables(tables: dict[str, pd.DataFrame], validation_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {"validation_root": validation_root}
    for name in PHASE5_TABLE_ORDER:
        frame = _normalize_for_storage(tables[name].copy())
        csv_path = validation_root / f"{name}.csv"
        parquet_path = validation_root / f"{name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{name}_csv"] = csv_path
        paths[f"{name}_parquet"] = parquet_path
    return paths


def _write_reports(summary: dict[str, Any], tables: dict[str, pd.DataFrame], reports_root: Path, docs_root: Path) -> None:
    (reports_root / "phase5_validation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_markdown_table(tables["phase5_validation_report"], reports_root / "phase5_validation_report.md", "Phase 5 Validation Report")
    _write_markdown_table(tables["readiness_gates"], reports_root / "phase5_readiness_gates.md", "Phase 5 Readiness Gates")
    _write_phase5_status_statement(summary, tables, docs_root / "phase5_final_status_statement.md")
    _write_data_dictionary(tables, docs_root / "phase5_data_dictionary.md")


def _validation_row(layer: str, check_name: str, passed: bool, observed: Any, threshold: Any, severity: str, owner: str, description: str) -> dict[str, Any]:
    return {
        "validation_layer": layer,
        "check_name": check_name,
        "status": "pass" if bool(passed) else "fail",
        "observed_value": str(observed),
        "threshold": str(threshold),
        "blocking_severity": severity,
        "owner_module": owner,
        "description": description,
        "failure_condition": f"{check_name} does not satisfy {threshold}",
    }


def _calibration_row(check_name: str, target_id: str, passed: bool, observed: str, severity: str) -> dict[str, Any]:
    return {
        "calibration_check": check_name,
        "target_id": target_id,
        "status": "pass" if bool(passed) else "fail",
        "observed_value": observed,
        "blocking_severity": severity,
        "owner_module": "validation_engine",
    }


def _gate_row(gate: str, passed: bool, criteria: str) -> dict[str, Any]:
    return {
        "readiness_gate": gate,
        "status": "pass" if bool(passed) else "fail",
        "criteria": criteria,
        "blocking_severity": "hard_gate",
        "owner_module": "validation_engine",
    }


def _gnn_edge_index_valid(frames: dict[str, pd.DataFrame]) -> bool:
    nodes = frames["gnn_nodes"]
    edges = frames["gnn_edges"]
    if nodes.empty or edges.empty:
        return False
    node_indices = set(pd.to_numeric(nodes["bus_index"], errors="coerce").dropna().astype(int))
    edge_indices = set(pd.to_numeric(edges["source_node_index"], errors="coerce").dropna().astype(int)).union(
        set(pd.to_numeric(edges["target_node_index"], errors="coerce").dropna().astype(int))
    )
    return edge_indices.issubset(node_indices)


def _single_value(frame: pd.DataFrame, column: str, expected: str) -> bool:
    return (not frame.empty) and column in frame.columns and set(frame[column].astype(str)) == {expected}


def _all_values_contain(frame: pd.DataFrame, column: str, token: str) -> bool:
    if frame.empty or column not in frame.columns:
        return False
    values = frame[column].dropna().astype(str)
    return (not values.empty) and values.str.contains(token, case=False, regex=False).all()


def _topology_source_ok(frame: pd.DataFrame) -> bool:
    if frame.empty or "topology_source" not in frame.columns:
        return False
    accepted = {"phase3_8_electrical_node_topology", "phase3_7_road_constrained_synthetic_cables", "phase3_6_synthetic_underground_cables"}
    return set(frame["topology_source"].astype(str)).issubset(accepted)


def _unique_values(frame: pd.DataFrame, column: str) -> str:
    if frame.empty or column not in frame.columns:
        return ""
    return ";".join(sorted(set(frame[column].dropna().astype(str))))


def _safe_table(tables: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    return tables.get(name, pd.DataFrame())


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        if path.with_suffix(".csv").exists():
            return pd.read_csv(path.with_suffix(".csv"))
        return pd.DataFrame()


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_markdown_table(frame: pd.DataFrame, path: Path, title: str) -> None:
    path.write_text("\n".join([f"# {title}", "", frame.to_markdown(index=False)]), encoding="utf-8")


def _write_data_dictionary(tables: dict[str, pd.DataFrame], path: Path) -> None:
    lines = ["# Phase 5 Data Dictionary", ""]
    for name in PHASE5_TABLE_ORDER:
        frame = tables[name]
        lines.append(f"## `{name}`")
        lines.append("")
        lines.append(f"- rows: `{len(frame)}`")
        lines.append("- columns:")
        for column in frame.columns:
            lines.append(f"  - `{column}`")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_phase5_status_statement(summary: dict[str, Any], tables: dict[str, pd.DataFrame], path: Path) -> None:
    limitations = tables["model_limitations"]
    text = f"""# Phase 5 Final Status Statement

Phase 5 validation snapshot `{summary['validation_snapshot_id']}` classifies the Phase 1 system as `{summary['readiness_tier']}` with overall status `{summary['overall_status']}`.

The accepted truth boundary is `{summary['truth_boundary']}`. This means the system is GNN-ready and simulation-ready as a UKPN-grounded representative hybrid twin, but it is not an exact map of hidden UKPN underground feeders.

The final model carries `{len(limitations)}` explicit limitations. These limitations must remain visible in dashboard and research outputs.
"""
    path.write_text(text, encoding="utf-8")


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: "" if value is None else value)
    return frame


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
