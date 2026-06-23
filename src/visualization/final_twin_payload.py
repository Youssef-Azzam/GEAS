"""Build the static lazy-loaded final twin dashboard payload."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PHASE39_DASHBOARD_CAVEATS = [
    "representative RNM-lite topology",
    "not exact hidden UKPN LV cable truth",
    "balanced AC only",
    "unbalanced 3ph not validated",
    "harmonics not modelled",
    "transformer ageing not modelled",
    "protection / fault / N-1 not modelled",
    "Screening label, not operational approval.",
]

SCENARIO_METADATA_FIELDS = [
    "scenario_id",
    "ukpn_region_id",
    "secondary_area_id",
    "scenario_family",
    "scenario_sampling_method",
    "temperature_band",
    "day_type",
    "public_ev_adoption_level",
    "depot_fleet_electrification_level",
    "topology_source",
    "topology_snapshot_id",
    "topology_candidate_id",
    "candidate_type",
    "qa_pass",
    "label_valid",
    "critical_element_id",
    "critical_element_type",
    "critical_element_source_class",
    "critical_element_voltage_layer",
    "critical_element_installation_type",
    "critical_step",
]

SCENARIO_EXPORT_FIELDS = [
    "scenario_id",
    "ukpn_region_id",
    "secondary_area_id",
    "region_key",
    "scenario_family",
    "scenario_sampling_method",
    "temperature_band",
    "day_type",
    "overall_tier",
    "stress_max",
    "v_min_pu",
    "max_loading_percent",
    "repair_status",
    "public_ev_adoption_level",
    "depot_fleet_electrification_level",
    "topology_source",
    "topology_snapshot_id",
    "topology_candidate_id",
    "candidate_type",
    "qa_pass",
    "label_valid",
    "critical_element_id",
    "critical_element_type",
    "critical_element_source_class",
    "critical_element_voltage_layer",
    "critical_element_installation_type",
    "critical_step",
]

LINE_STEP_RESULT_FIELDS = [
    "step",
    "line_ref",
    "synthetic_cable_id",
    "from_synthetic_bus_id",
    "to_synthetic_bus_id",
    "cable_role",
    "route_length_km",
    "loading_percent",
    "p_from_mw",
    "q_from_mvar",
    "p_to_mw",
    "q_to_mvar",
    "i_from_ka",
    "i_to_ka",
    "i_ka",
    "max_i_ka",
    "converged",
    "topology_source",
    "topology_candidate_id",
    "candidate_type",
    "critical_element_type",
    "critical_element_id",
    "critical_element_source_class",
    "critical_element_voltage_layer",
    "critical_element_installation_type",
    "critical_step",
]

TRAFO_STEP_RESULT_FIELDS = [
    "step",
    "trafo_ref",
    "synthetic_transformer_link_id",
    "hv_synthetic_bus_id",
    "lv_synthetic_bus_id",
    "rated_power_mva",
    "loading_percent",
    "p_hv_mw",
    "q_hv_mvar",
    "p_lv_mw",
    "q_lv_mvar",
    "converged",
    "topology_source",
    "topology_candidate_id",
    "candidate_type",
    "critical_element_type",
    "critical_element_id",
    "critical_element_source_class",
    "critical_element_voltage_layer",
    "critical_element_installation_type",
    "critical_step",
]


def _load_latest_topology_meta(implementation_root: Path) -> dict[str, Any]:
    phase39 = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    if phase39.exists():
        return _load_json(phase39)
    phase38 = implementation_root / "topology" / "phase3_8" / "latest_snapshot.json"
    if phase38.exists():
        return _load_json(phase38)
    phase37 = implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"
    if phase37.exists():
        return _load_json(phase37)
    return _load_json(implementation_root / "topology" / "phase3_6" / "latest_snapshot.json")


def build_final_twin_dashboard_payload(
    *,
    project_root: Path,
    implementation_root: Path,
    output_root: Path | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    implementation_root = Path(implementation_root)
    output_root = output_root or project_root / "dashboard" / "public" / "data" / "final-twin"
    regions_root = output_root / "regions"
    regions_root.mkdir(parents=True, exist_ok=True)

    topology_meta = _load_latest_topology_meta(implementation_root)
    phase4_meta = _load_phase4_meta(implementation_root)
    phase5_meta = _load_json(implementation_root / "validation" / "phase5" / "latest_snapshot.json")
    gnn_meta = _load_json(implementation_root / "gnn" / "phase1" / "latest_snapshot.json")

    topology_root = Path(topology_meta["topology_root"])
    scenario_root = Path(phase4_meta["scenario_root"])
    solver_root = Path(phase4_meta["solver_root"])
    validation_root = Path(phase5_meta["validation_root"])
    gnn_root = Path(gnn_meta["export_root"])

    buses = pd.read_parquet(topology_root / "synthetic_underground_buses.parquet")
    cables = pd.read_parquet(topology_root / "synthetic_underground_cable_edges.parquet")
    transformers = pd.read_parquet(topology_root / "synthetic_transformer_links.parquet")
    assets = pd.read_parquet(topology_root / "asset_to_synthetic_bus_placements.parquet")
    scenarios = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    solver = pd.read_parquet(solver_root / "solver_scenario_summary.parquet")
    nodal_injections = _read_parquet_if_exists(scenario_root / "nodal_injections.parquet")
    solver_bus_steps = _read_parquet_if_exists(solver_root / "solver_bus_step_results.parquet")
    solver_line_steps = _read_parquet_if_exists(solver_root / "solver_line_step_results.parquet")
    solver_trafo_steps = _read_parquet_if_exists(solver_root / "solver_trafo_step_results.parquet")
    validation = pd.read_parquet(validation_root / "phase5_validation_report.parquet")
    readiness = pd.read_parquet(validation_root / "readiness_gates.parquet")
    limitations = pd.read_parquet(validation_root / "model_limitations.parquet")
    if (topology_root / "gnn_node_features.parquet").exists():
        gnn_nodes = pd.read_parquet(topology_root / "gnn_node_features.parquet")
        gnn_edges = pd.read_parquet(topology_root / "gnn_edge_index.parquet")
        gnn_edge_features = pd.read_parquet(topology_root / "gnn_edge_features.parquet")
    else:
        gnn_nodes = pd.read_parquet(gnn_root / "gnn_node_features.parquet")
        gnn_edges = pd.read_parquet(gnn_root / "gnn_edge_index.parquet")
        gnn_edge_features = pd.read_parquet(gnn_root / "gnn_edge_features.parquet")
    gnn_labels = pd.read_parquet(gnn_root / "gnn_graph_labels.parquet")

    scenario_solver = solver.merge(
        _select_columns(scenarios, SCENARIO_METADATA_FIELDS),
        on="scenario_id",
        how="left",
        suffixes=("", "_manifest"),
    )
    scenario_solver["region_key"] = scenario_solver["ukpn_region_id"].map(_safe_region_key)
    _apply_scenario_metadata_defaults(scenario_solver, phase4_meta)

    visible_cables = _dashboard_visible_cables(cables)
    load_summaries = _build_load_summaries(nodal_injections, assets)
    region_index = _build_region_index(
        buses,
        visible_cables,
        assets,
        scenario_solver,
        gnn_labels,
        load_summaries["region_loads"],
    )
    for _, region in region_index.iterrows():
        region_id = str(region["ukpn_region_id"])
        safe_region = str(region["region_key"])
        region_dir = regions_root / safe_region
        region_dir.mkdir(parents=True, exist_ok=True)
        region_buses = buses[buses["ukpn_region_id"].astype(str) == region_id].copy()
        region_bus_ids = set(region_buses["synthetic_bus_id"].astype(str))
        region_edges = cables[cables["ukpn_region_id"].astype(str) == region_id].copy()
        region_cables = visible_cables[visible_cables["ukpn_region_id"].astype(str) == region_id].copy()
        region_transformers = transformers[transformers["ukpn_region_id"].astype(str) == region_id].copy()
        region_assets = assets[assets["ukpn_region_id"].astype(str) == region_id].copy()
        region_scenarios = scenario_solver[scenario_solver["ukpn_region_id"].astype(str) == region_id].copy()
        region_gnn_nodes = gnn_nodes[gnn_nodes["synthetic_bus_id"].astype(str).isin(region_bus_ids)].copy()
        region_node_indices = set(pd.to_numeric(region_gnn_nodes["bus_index"], errors="coerce").dropna().astype(int))
        region_gnn_edges = gnn_edges[
            pd.to_numeric(gnn_edges["source_node_index"], errors="coerce").isin(region_node_indices)
            & pd.to_numeric(gnn_edges["target_node_index"], errors="coerce").isin(region_node_indices)
        ].copy()
        region_gnn_edge_features = gnn_edge_features[gnn_edge_features["edge_id"].astype(str).isin(set(region_gnn_edges["edge_id"].astype(str)))].copy()

        _write_json(region_dir / "nodes.json", _records(region_buses, [
            "synthetic_bus_id",
            "bus_index",
            "ukpn_region_id",
            "bus_kind",
            "node_type",
            "nominal_voltage_kv",
            "latitude",
            "longitude",
            "asset_attached_count",
            "confidence",
            "truth_status",
            "route_truth_status",
            "limitation_flags",
        ]))
        _write_json(region_dir / "edges.json", _records(region_edges, [
            "synthetic_cable_id",
            "from_synthetic_bus_id",
            "to_synthetic_bus_id",
            "cable_role",
            "edge_class",
            "is_service_connection",
            "edge_visibility",
            "route_length_km",
            "uk_cable_class",
            "nominal_voltage_kv",
            "r_total_ohm",
            "x_total_ohm",
            "thermal_rating_kva",
            "voltage_drop_proxy_pu_per_mw",
            "confidence",
            "route_truth_status",
            "review_required",
            "route_geometry_json",
        ]))
        _write_json(region_dir / "cables.json", _records(region_cables, [
            "synthetic_cable_id",
            "route_geometry_json",
            "route_length_km",
            "uk_cable_class",
            "cable_role",
            "edge_class",
            "is_service_connection",
            "edge_visibility",
            "estimated_downstream_kw",
            "confidence",
            "routing_source",
            "route_truth_status",
            "road_truth_status",
            "electrical_truth_status",
            "truth_status",
            "limitation_flags",
        ]))
        _write_json(region_dir / "assets.json", _records(region_assets, [
            "synthetic_asset_placement_id",
            "asset_id",
            "asset_type",
            "synthetic_bus_id",
            "feeder_synthetic_bus_id",
            "asset_pcc_synthetic_bus_id",
            "service_edge_id",
            "service_connection_length_km",
            "simbench_node_id",
            "latitude",
            "longitude",
            "assigned_kw",
            "placement_mode",
            "placement_truth_status",
            "confidence",
            "review_required",
            "limitation_flags",
        ]))
        _write_json(region_dir / "loads.json", _region_load_payload(region_id, load_summaries))
        _write_region_scenario_loads(
            region_dir,
            region_id,
            nodal_injections,
            assets,
            region_scenarios,
            solver_bus_steps,
            solver_line_steps,
            solver_trafo_steps,
        )
        _write_json(region_dir / "transformers.json", _records(region_transformers, [
            "synthetic_transformer_link_id",
            "hv_synthetic_bus_id",
            "lv_synthetic_bus_id",
            "rated_power_mva",
            "rated_hv_kv",
            "rated_lv_kv",
            "confidence",
            "truth_status",
        ]))
        _write_json(region_dir / "scenarios.json", _records(region_scenarios.sort_values("stress_max", ascending=False).head(80), SCENARIO_EXPORT_FIELDS))
        _write_json(region_dir / "validation.json", {
            "validation_report": _records(validation, ["validation_layer", "check_name", "status", "observed_value", "threshold", "description"]),
            "readiness_gates": _records(readiness, ["readiness_gate", "status", "criteria"]),
            "model_limitations": _records(limitations, ["limitation_id", "severity", "statement", "mitigation"]),
        })
        _write_json(region_dir / "gnn.json", {
            "nodes": _records(region_gnn_nodes, ["synthetic_bus_id", "bus_index", "ukpn_region_id", "nominal_voltage_kv", "asset_attached_count", "confidence", "region_label_id"]),
            "edge_index": _records(region_gnn_edges, ["edge_id", "source_node_index", "target_node_index", "edge_type", "ukpn_region_id"]),
            "edge_features": _records(region_gnn_edge_features, ["edge_id", "edge_type", "route_length_km", "r_total_ohm", "x_total_ohm", "thermal_rating_kva", "confidence"]),
            "labels": _records(gnn_labels[gnn_labels["ukpn_region_id"].astype(str) == region_id], ["region_label_id", "ukpn_region_id", "scenario_count", "worst_stress_max", "violation_rate", "label_class"]),
        })

    summary = _build_summary(region_index, topology_meta, phase4_meta, phase5_meta, gnn_meta, readiness, limitations)
    manifest = _build_manifest(region_index, summary, topology_meta, phase4_meta, phase5_meta, gnn_meta)
    _write_json(output_root / "manifest.json", manifest)
    _write_json(output_root / "summary.json", summary)
    _write_json(output_root / "region_index.json", _records(region_index, list(region_index.columns)))
    _write_json(output_root / "scenario_index.json", _records(scenario_solver.sort_values("stress_max", ascending=False), SCENARIO_EXPORT_FIELDS))
    return {
        "payload_root": output_root,
        "summary": summary,
        "counts": {
            "region_count": int(len(region_index)),
            "node_count": int(len(buses)),
            "cable_count": int(len(visible_cables)),
            "engineering_edge_count": int(len(cables)),
            "asset_count": int(len(assets)),
            "load_region_count": int(load_summaries["region_loads"]["ukpn_region_id"].nunique()) if not load_summaries["region_loads"].empty else 0,
            "scenario_count": int(len(scenarios)),
        },
        "paths": {
            "manifest_json": output_root / "manifest.json",
            "summary_json": output_root / "summary.json",
            "region_index_json": output_root / "region_index.json",
            "regions_root": regions_root,
        },
    }


def _build_region_index(
    buses: pd.DataFrame,
    cables: pd.DataFrame,
    assets: pd.DataFrame,
    scenario_solver: pd.DataFrame,
    gnn_labels: pd.DataFrame,
    region_loads: pd.DataFrame | None = None,
) -> pd.DataFrame:
    bus_group = buses.groupby("ukpn_region_id", dropna=False).agg(
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
        node_count=("synthetic_bus_id", "size"),
        mean_confidence=("confidence", "mean"),
    )
    cable_group = cables.groupby("ukpn_region_id", dropna=False).agg(cable_count=("synthetic_cable_id", "size"))
    asset_group = assets.groupby("ukpn_region_id", dropna=False).agg(
        asset_count=("asset_id", "nunique"),
        depot_count=("asset_id", lambda values: int(assets.loc[values.index, "asset_type"].astype(str).eq("depot").sum())),
        public_station_count=("asset_id", lambda values: int(assets.loc[values.index, "asset_type"].astype(str).eq("public_ev_station").sum())),
    )
    scenario_group = scenario_solver.groupby("ukpn_region_id", dropna=False).agg(
        scenario_count=("scenario_id", "nunique"),
        worst_stress=("stress_max", "max"),
        violation_count=("overall_tier", lambda values: int(pd.Series(values).astype(str).eq("violation").sum())),
    )
    load_group = pd.DataFrame()
    if region_loads is not None and not region_loads.empty:
        load_group = region_loads.set_index("ukpn_region_id")[["peak_load_kw", "mean_load_kw", "energy_kwh"]]
    index = bus_group.join(cable_group, how="left").join(asset_group, how="left").join(scenario_group, how="left").reset_index()
    if not load_group.empty:
        index = index.merge(load_group.reset_index(), on="ukpn_region_id", how="left")
    index = index.merge(
        gnn_labels[["ukpn_region_id", "label_class", "violation_rate"]].drop_duplicates("ukpn_region_id"),
        on="ukpn_region_id",
        how="left",
    )
    for column in ["cable_count", "asset_count", "depot_count", "public_station_count", "scenario_count", "violation_count"]:
        index[column] = pd.to_numeric(index[column], errors="coerce").fillna(0).astype(int)
    for column in ["peak_load_kw", "mean_load_kw", "energy_kwh"]:
        if column not in index.columns:
            index[column] = 0.0
        index[column] = pd.to_numeric(index[column], errors="coerce").fillna(0.0)
    index["region_key"] = index["ukpn_region_id"].map(_safe_region_key)
    index["chunk_base_path"] = index["region_key"].map(lambda value: f"regions/{value}")
    index["truth_status"] = "representative_hybrid_twin_region"
    route_status = ""
    if "route_truth_status" in cables.columns and not cables.empty:
        route_status = str(cables["route_truth_status"].mode(dropna=True).iloc[0])
    index["route_truth_status"] = route_status or "synthetic_not_observed_ukpn_cable"
    return index.sort_values(["depot_count", "public_station_count", "cable_count"], ascending=False).reset_index(drop=True)


def _dashboard_visible_cables(cables: pd.DataFrame) -> pd.DataFrame:
    """Keep only dashboard-meaningful cable/service routes.

    Full engineering edge data still goes to each region's ``edges.json``.  The
    browser-visible ``cables.json`` layer is intentionally limited to the final
    road-constrained/electrical-node routes and explicit service connections.
    Fallback spider routes stay available for engineering review but are hidden
    from the default map layer.
    """
    if cables.empty or "route_truth_status" not in cables.columns:
        return cables.copy()
    route_status = cables["route_truth_status"].astype(str)
    visible = cables[
        route_status.str.contains("electrical_topology_edge|synthetic_service_connection|street_constrained", case=False, regex=True, na=False)
        & ~cables.get("cable_role", pd.Series("", index=cables.index)).astype(str).str.contains("fallback", case=False, na=False)
    ].copy()
    return visible if not visible.empty else cables.copy()


def _build_load_summaries(nodal_injections: pd.DataFrame, assets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create compact dashboard load summaries from Phase 4 nodal injections.

    The Phase 4 solver remains the truth-bearing source for scenario load.  The
    dashboard only receives compact summaries so it can show load halos,
    per-asset popups, and region-level totals without loading the full
    500-scenario x 48-step injection tensor.
    """
    empty = {
        "node_loads": pd.DataFrame(),
        "asset_loads": pd.DataFrame(),
        "asset_load_totals": pd.DataFrame(),
        "region_loads": pd.DataFrame(),
        "component_totals": pd.DataFrame(),
    }
    if nodal_injections.empty:
        return empty

    nodal = nodal_injections.copy()
    for column in ["ukpn_region_id", "simbench_node_id", "component", "scenario_id"]:
        if column not in nodal.columns:
            nodal[column] = ""
        nodal[column] = nodal[column].astype(str)
    nodal["active_power_kw"] = pd.to_numeric(nodal.get("active_power_kw", 0.0), errors="coerce").fillna(0.0)
    nodal["confidence"] = pd.to_numeric(nodal.get("confidence", 0.0), errors="coerce").fillna(0.0)

    node_keys = ["ukpn_region_id", "simbench_node_id", "component"]
    node_loads = (
        nodal.groupby(node_keys, dropna=False)
        .agg(
            peak_kw=("active_power_kw", "max"),
            mean_kw=("active_power_kw", "mean"),
            energy_kwh=("active_power_kw", lambda values: float(values.sum()) * 0.5),
            scenario_count=("scenario_id", "nunique"),
            step_count=("active_power_kw", "size"),
            confidence=("confidence", "mean"),
        )
        .reset_index()
    )

    region_loads = (
        nodal.groupby(["ukpn_region_id", "scenario_id", "step"], dropna=False)["active_power_kw"]
        .sum()
        .reset_index()
        .groupby("ukpn_region_id", dropna=False)
        .agg(
            peak_load_kw=("active_power_kw", "max"),
            mean_load_kw=("active_power_kw", "mean"),
            energy_kwh=("active_power_kw", lambda values: float(values.sum()) * 0.5),
        )
        .reset_index()
    )

    component_totals = (
        nodal.groupby(["ukpn_region_id", "component"], dropna=False)
        .agg(
            peak_kw=("active_power_kw", "max"),
            mean_kw=("active_power_kw", "mean"),
            energy_kwh=("active_power_kw", lambda values: float(values.sum()) * 0.5),
            scenario_count=("scenario_id", "nunique"),
        )
        .reset_index()
    )

    asset_loads = _allocate_node_loads_to_assets(node_loads, assets)
    if asset_loads.empty:
        asset_totals = pd.DataFrame()
    else:
        id_fields = [
            "synthetic_asset_placement_id",
            "asset_id",
            "asset_type",
            "ukpn_region_id",
            "simbench_node_id",
            "synthetic_bus_id",
            "feeder_synthetic_bus_id",
            "asset_pcc_synthetic_bus_id",
            "service_edge_id",
            "assigned_kw",
            "latitude",
            "longitude",
            "placement_truth_status",
        ]
        asset_totals = (
            asset_loads.groupby(id_fields, dropna=False)
            .agg(
                peak_kw=("peak_kw", "sum"),
                mean_kw=("mean_kw", "sum"),
                energy_kwh=("energy_kwh", "sum"),
                scenario_count=("scenario_count", "max"),
                confidence=("confidence", "mean"),
                component_count=("component", "nunique"),
                source_components=("component", lambda values: ",".join(sorted({str(value) for value in values if str(value)}))),
            )
            .reset_index()
        )

    return {
        "node_loads": node_loads,
        "asset_loads": asset_loads,
        "asset_load_totals": asset_totals,
        "region_loads": region_loads,
        "component_totals": component_totals,
    }


def _allocate_node_loads_to_assets(node_loads: pd.DataFrame, assets: pd.DataFrame) -> pd.DataFrame:
    if node_loads.empty or assets.empty:
        return pd.DataFrame()
    asset_columns = [
        "synthetic_asset_placement_id",
        "asset_id",
        "asset_type",
        "ukpn_region_id",
        "simbench_node_id",
        "synthetic_bus_id",
        "feeder_synthetic_bus_id",
        "asset_pcc_synthetic_bus_id",
        "service_edge_id",
        "assigned_kw",
        "latitude",
        "longitude",
        "placement_truth_status",
        "confidence",
    ]
    safe_assets = assets.copy()
    for column in asset_columns:
        if column not in safe_assets.columns:
            safe_assets[column] = None
    for column in ["ukpn_region_id", "simbench_node_id", "asset_type"]:
        safe_assets[column] = safe_assets[column].astype(str)
    safe_assets["assigned_kw"] = pd.to_numeric(safe_assets["assigned_kw"], errors="coerce").fillna(0.0)

    expanded = safe_assets[asset_columns].merge(node_loads, on=["ukpn_region_id", "simbench_node_id"], how="inner")
    if expanded.empty:
        return expanded

    component = expanded["component"].astype(str)
    asset_type = expanded["asset_type"].astype(str)
    relevant = (
        (asset_type.eq("depot") & component.isin(["depot_background", "depot_ev"]))
        | (asset_type.eq("public_ev_station") & component.eq("public_ev_ambient"))
    )
    expanded = expanded[relevant].copy()
    if expanded.empty:
        return expanded

    weight_keys = ["ukpn_region_id", "simbench_node_id", "component"]
    expanded["component_asset_kw_total"] = expanded.groupby(weight_keys, dropna=False)["assigned_kw"].transform("sum")
    expanded["component_asset_count"] = expanded.groupby(weight_keys, dropna=False)["asset_id"].transform("count").clip(lower=1)
    expanded["load_allocation_fraction"] = expanded.apply(
        lambda row: (
            float(row["assigned_kw"]) / float(row["component_asset_kw_total"])
            if float(row["component_asset_kw_total"] or 0.0) > 0
            else 1.0 / float(row["component_asset_count"])
        ),
        axis=1,
    )
    for column in ["peak_kw", "mean_kw", "energy_kwh"]:
        expanded[column] = pd.to_numeric(expanded[column], errors="coerce").fillna(0.0) * expanded["load_allocation_fraction"]
    expanded["confidence"] = pd.to_numeric(expanded["confidence_y"], errors="coerce").fillna(
        pd.to_numeric(expanded["confidence_x"], errors="coerce").fillna(0.0)
    )
    return expanded.drop(columns=[column for column in ["confidence_x", "confidence_y"] if column in expanded.columns])


def _region_load_payload(region_id: str, load_summaries: dict[str, pd.DataFrame]) -> dict[str, Any]:
    def region_records(name: str, fields: list[str]) -> list[dict[str, Any]]:
        frame = load_summaries.get(name, pd.DataFrame())
        if frame.empty or "ukpn_region_id" not in frame.columns:
            return []
        region_frame = frame[frame["ukpn_region_id"].astype(str) == str(region_id)].copy()
        return _records(region_frame, fields)

    return {
        "node_loads": region_records(
            "node_loads",
            ["ukpn_region_id", "simbench_node_id", "component", "peak_kw", "mean_kw", "energy_kwh", "scenario_count", "step_count", "confidence"],
        ),
        "asset_loads": region_records(
            "asset_loads",
            [
                "synthetic_asset_placement_id",
                "asset_id",
                "asset_type",
                "ukpn_region_id",
                "simbench_node_id",
                "synthetic_bus_id",
                "feeder_synthetic_bus_id",
                "asset_pcc_synthetic_bus_id",
                "service_edge_id",
                "component",
                "peak_kw",
                "mean_kw",
                "energy_kwh",
                "scenario_count",
                "confidence",
                "load_allocation_fraction",
            ],
        ),
        "asset_load_totals": region_records(
            "asset_load_totals",
            [
                "synthetic_asset_placement_id",
                "asset_id",
                "asset_type",
                "ukpn_region_id",
                "simbench_node_id",
                "synthetic_bus_id",
                "feeder_synthetic_bus_id",
                "asset_pcc_synthetic_bus_id",
                "service_edge_id",
                "assigned_kw",
                "latitude",
                "longitude",
                "placement_truth_status",
                "peak_kw",
                "mean_kw",
                "energy_kwh",
                "scenario_count",
                "confidence",
                "component_count",
                "source_components",
            ],
        ),
        "component_totals": region_records(
            "component_totals",
            ["ukpn_region_id", "component", "peak_kw", "mean_kw", "energy_kwh", "scenario_count"],
        ),
        "region_loads": region_records(
            "region_loads",
            ["ukpn_region_id", "peak_load_kw", "mean_load_kw", "energy_kwh"],
        ),
    }


def _write_region_scenario_loads(
    region_dir: Path,
    region_id: str,
    nodal_injections: pd.DataFrame,
    assets: pd.DataFrame,
    region_scenarios: pd.DataFrame,
    solver_bus_steps: pd.DataFrame,
    solver_line_steps: pd.DataFrame,
    solver_trafo_steps: pd.DataFrame,
) -> None:
    if nodal_injections.empty:
        return
    region_nodal = nodal_injections[nodal_injections["ukpn_region_id"].astype(str) == str(region_id)].copy()
    if region_nodal.empty:
        return

    scenario_dir = region_dir / "scenario-loads"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    region_assets = assets[assets["ukpn_region_id"].astype(str) == str(region_id)].copy()

    for scenario_id, scenario_nodal in region_nodal.groupby("scenario_id", dropna=False):
        safe_scenario_id = _safe_chunk_name(scenario_id)
        scenario_summary = _scenario_summary_row(region_scenarios, scenario_id)
        payload = _scenario_load_payload(
            str(region_id),
            str(scenario_id),
            scenario_nodal,
            region_assets,
            _scenario_region_slice(solver_bus_steps, region_id, scenario_id),
            _scenario_region_slice(solver_line_steps, region_id, scenario_id),
            _scenario_region_slice(solver_trafo_steps, region_id, scenario_id),
            scenario_summary,
        )
        _write_json(scenario_dir / f"{safe_scenario_id}.json", payload)


def _scenario_load_payload(
    region_id: str,
    scenario_id: str,
    nodal: pd.DataFrame,
    assets: pd.DataFrame,
    solver_bus_steps: pd.DataFrame | None = None,
    solver_line_steps: pd.DataFrame | None = None,
    solver_trafo_steps: pd.DataFrame | None = None,
    scenario_summary: dict[str, Any] | pd.Series | None = None,
) -> dict[str, Any]:
    safe = nodal.copy()
    for column in ["step", "active_power_kw", "q_mvar", "p_mw"]:
        safe[column] = pd.to_numeric(safe.get(column, 0.0), errors="coerce").fillna(0.0)
    safe["reactive_power_kvar"] = safe["q_mvar"] * 1000.0
    for column in ["simbench_node_id", "component", "asset_id", "asset_type", "synthetic_bus_id"]:
        if column not in safe.columns:
            safe[column] = ""
        safe[column] = safe[column].astype(str)

    step_totals = (
        safe.groupby(["step", "time_utc"], dropna=False)
        .agg(
            active_power_kw=("active_power_kw", "sum"),
            reactive_power_kvar=("reactive_power_kvar", "sum"),
            component_count=("component", "nunique"),
            load_node_count=("simbench_node_id", "nunique"),
        )
        .reset_index()
        .sort_values("step")
    )
    component_timeseries = (
        safe.groupby(["step", "component"], dropna=False)
        .agg(
            active_power_kw=("active_power_kw", "sum"),
            reactive_power_kvar=("reactive_power_kvar", "sum"),
            load_node_count=("simbench_node_id", "nunique"),
        )
        .reset_index()
        .sort_values(["step", "component"])
    )
    node_step_loads = (
        safe.groupby(["step", "simbench_node_id", "component"], dropna=False)
        .agg(
            active_power_kw=("active_power_kw", "sum"),
            reactive_power_kvar=("reactive_power_kvar", "sum"),
            asset_count=("asset_count", "sum"),
            confidence=("confidence", "mean"),
        )
        .reset_index()
        .sort_values(["step", "simbench_node_id", "component"])
    )
    asset_step_loads = _allocate_step_loads_to_assets(safe, assets)
    scenario_context = _normalise_summary_record(scenario_summary)
    metric_scopes = _build_metric_scopes(
        region_id=region_id,
        scenario_id=scenario_id,
        step_totals=step_totals,
        solver_bus_steps=solver_bus_steps,
        solver_line_steps=solver_line_steps,
        solver_trafo_steps=solver_trafo_steps,
        scenario_summary=scenario_context,
    )

    return {
        "scenario_id": scenario_id,
        "ukpn_region_id": region_id,
        "truth_status": "scenario_load_projection_on_representative_twin",
        "solver_truth_boundary": "active/reactive load is from Phase 4 scenario injections; solved voltage, line loading, and transformer loading belong to the scenario topology, not automatically to a selected asset.",
        "topology_metadata": metric_scopes["topology_metadata"],
        "metric_scopes": metric_scopes,
        "step_totals": _records(step_totals, ["step", "time_utc", "active_power_kw", "reactive_power_kvar", "component_count", "load_node_count"]),
        "component_timeseries": _records(component_timeseries, ["step", "component", "active_power_kw", "reactive_power_kvar", "load_node_count"]),
        "node_step_loads": _records(node_step_loads, ["step", "simbench_node_id", "component", "active_power_kw", "reactive_power_kvar", "asset_count", "confidence"]),
        "asset_step_loads": _records(asset_step_loads, [
            "step",
            "asset_id",
            "asset_type",
            "synthetic_asset_placement_id",
            "synthetic_bus_id",
            "feeder_synthetic_bus_id",
            "asset_pcc_synthetic_bus_id",
            "simbench_node_id",
            "component",
            "active_power_kw",
            "reactive_power_kvar",
            "confidence",
        ]),
        "bus_step_results": _records(solver_bus_steps if solver_bus_steps is not None else pd.DataFrame(), [
            "step",
            "bus_ref",
            "synthetic_bus_id",
            "simbench_node_id",
            "bus_kind",
            "node_type",
            "latitude",
            "longitude",
            "nominal_voltage_kv",
            "vm_pu",
            "va_degree",
            "p_load_mw",
            "q_load_mvar",
            "converged",
        ]),
        "line_step_results": _records(solver_line_steps if solver_line_steps is not None else pd.DataFrame(), LINE_STEP_RESULT_FIELDS),
        "trafo_step_results": _records(solver_trafo_steps if solver_trafo_steps is not None else pd.DataFrame(), TRAFO_STEP_RESULT_FIELDS),
    }


def _build_metric_scopes(
    *,
    region_id: str,
    scenario_id: str,
    step_totals: pd.DataFrame,
    solver_bus_steps: pd.DataFrame | None,
    solver_line_steps: pd.DataFrame | None,
    solver_trafo_steps: pd.DataFrame | None,
    scenario_summary: dict[str, Any],
) -> dict[str, Any]:
    """Return explicit dashboard metric scopes so local and global values do not mix."""
    metric_rows = _scenario_metric_rows(step_totals, solver_bus_steps, solver_line_steps, solver_trafo_steps)
    topology_metadata = _topology_metadata_from_summary(scenario_summary)
    critical_element = _critical_element_from_summary(
        scenario_summary,
        solver_line_steps if solver_line_steps is not None else pd.DataFrame(),
        solver_trafo_steps if solver_trafo_steps is not None else pd.DataFrame(),
    )
    region_total_series = [
        {
            "step": row.get("step"),
            "time_utc": row.get("time_utc"),
            "active_power_kw": row.get("active_power_kw"),
            "reactive_power_kvar": row.get("reactive_power_kvar"),
            "active_power_mw": _safe_divide(row.get("active_power_kw"), 1000.0),
        }
        for row in _records(step_totals, ["step", "time_utc", "active_power_kw", "reactive_power_kvar"])
    ]
    worst_loading_series = [
        {"step": row["step"], "loading_percent": row["max_loading_percent"]}
        for row in metric_rows
    ]
    stress_series = [
        {"step": row["step"], "stress_score": row["stress_score"]}
        for row in metric_rows
    ]
    headroom_series = [
        {"step": row["step"], "headroom_mw": row["available_headroom_mw"]}
        for row in metric_rows
    ]
    scenario_total_series = [
        {
            "step": row["step"],
            "injected_mw": row["injected_mw"],
            "injected_mvar": row["injected_mvar"],
        }
        for row in metric_rows
    ]

    selected_asset = {
        "asset_id": None,
        "asset_type": None,
        "active_in_selected_scenario": None,
        "no_data_reason": "No asset selected.",
        "p_kw_series": [],
        "q_kvar_series": [],
        "current_p_kw": None,
        "current_q_kvar": None,
        "peak_p_kw": None,
        "mean_p_kw": None,
        "local_profile_source": None,
    }
    selected_bus = {
        "bus_id": None,
        "vm_pu_series": [],
        "current_vm_pu": None,
        "min_vm_pu": None,
        "voltage_tier": None,
    }
    selected_local_network = {
        "incident_line_loading_series": [],
        "parent_transformer_loading_series": [],
        "parent_trafo_loading_series": [],
        "selected_asset_service_headroom_series": [],
        "selected_bus_headroom_series": [],
        "local_critical_element_id": None,
        "local_critical_element_type": None,
        "local_critical_element": None,
    }
    selected_secondary_area = {
        "region_id": region_id,
        "secondary_area_id": topology_metadata.get("secondary_area_id") or region_id,
        "topology_candidate_id": topology_metadata.get("topology_candidate_id"),
        "candidate_type": topology_metadata.get("candidate_type"),
        "scenario_family": topology_metadata.get("scenario_family"),
        "total_injection_series": region_total_series,
        "worst_local_loading_series": worst_loading_series,
        "local_stress_score_series": stress_series,
        "local_headroom_series": headroom_series,
        "region_total_injection_series": region_total_series,
        "region_worst_loading_series": worst_loading_series,
        "region_stress_score_series": stress_series,
        "region_headroom_series": headroom_series,
    }
    scenario_global = {
        "scenario_id": scenario_id,
        "scenario_family": topology_metadata.get("scenario_family"),
        "global_total_injection_series": scenario_total_series,
        "global_worst_loading_series": worst_loading_series,
        "global_stress_score_series": stress_series,
        "global_headroom_series": headroom_series,
        "global_critical_element_id": critical_element.get("critical_element_id"),
        "global_critical_element_type": critical_element.get("critical_element_type"),
        "global_critical_element_source_class": critical_element.get("critical_element_source_class"),
        "global_critical_element_voltage_layer": critical_element.get("critical_element_voltage_layer"),
        "global_critical_element_installation_type": critical_element.get("critical_element_installation_type"),
        "scenario_total_injection_series": scenario_total_series,
        "scenario_worst_loading_series": worst_loading_series,
        "scenario_stress_score_series": stress_series,
        "scenario_headroom_series": headroom_series,
        "critical_element_id": critical_element.get("critical_element_id"),
        "critical_element_type": critical_element.get("critical_element_type"),
        "critical_element_source_class": critical_element.get("critical_element_source_class"),
        "critical_element_voltage_layer": critical_element.get("critical_element_voltage_layer"),
        "critical_element_installation_type": critical_element.get("critical_element_installation_type"),
        "critical_step": critical_element.get("critical_step"),
    }
    metadata = {
        **topology_metadata,
        "scenario_id": scenario_id,
        "scenario_family": topology_metadata.get("scenario_family"),
        "screening_label_not_operational_approval": True,
        "caveats": topology_metadata.get("caveats") or PHASE39_DASHBOARD_CAVEATS,
    }

    return {
        "contract_version": "phase3_9_metric_scopes_v2",
        "topology_metadata": topology_metadata,
        "selectedAsset": selected_asset,
        "selectedBus": selected_bus,
        "selectedLocalNetwork": selected_local_network,
        "selectedRegion": selected_secondary_area,
        "scenarioGlobal": scenario_global,
        "selected_asset": selected_asset,
        "selected_bus": selected_bus,
        "selected_local_network": selected_local_network,
        "selected_secondary_area": selected_secondary_area,
        "scenario_global": scenario_global,
        "metadata": metadata,
    }
