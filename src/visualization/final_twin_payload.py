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


def _scenario_metric_rows(
    step_totals: pd.DataFrame,
    solver_bus_steps: pd.DataFrame | None,
    solver_line_steps: pd.DataFrame | None,
    solver_trafo_steps: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    by_step: dict[Any, dict[str, Any]] = {}

    for row in _records(step_totals, ["step", "active_power_kw", "reactive_power_kvar"]):
        step = row.get("step")
        by_step[step] = {
            "step": step,
            "injected_mw": _safe_divide(row.get("active_power_kw"), 1000.0) or 0.0,
            "injected_mvar": _safe_divide(row.get("reactive_power_kvar"), 1000.0) or 0.0,
            "min_v_pu": None,
            "max_line_loading_percent": 0.0,
            "max_trafo_loading_percent": 0.0,
        }

    for row in _records(solver_bus_steps if solver_bus_steps is not None else pd.DataFrame(), ["step", "vm_pu"]):
        step = row.get("step")
        current = by_step.setdefault(step, _empty_metric_row(step))
        vm = _safe_float(row.get("vm_pu"))
        if vm is not None and vm > 0:
            current["min_v_pu"] = vm if current["min_v_pu"] is None else min(current["min_v_pu"], vm)

    for row in _records(solver_line_steps if solver_line_steps is not None else pd.DataFrame(), ["step", "loading_percent"]):
        step = row.get("step")
        current = by_step.setdefault(step, _empty_metric_row(step))
        loading = _safe_float(row.get("loading_percent"))
        if loading is not None:
            current["max_line_loading_percent"] = max(current.get("max_line_loading_percent") or 0.0, loading)

    for row in _records(solver_trafo_steps if solver_trafo_steps is not None else pd.DataFrame(), ["step", "loading_percent"]):
        step = row.get("step")
        current = by_step.setdefault(step, _empty_metric_row(step))
        loading = _safe_float(row.get("loading_percent"))
        if loading is not None:
            current["max_trafo_loading_percent"] = max(current.get("max_trafo_loading_percent") or 0.0, loading)

    rows = []
    for row in by_step.values():
        max_loading = max(row.get("max_line_loading_percent") or 0.0, row.get("max_trafo_loading_percent") or 0.0)
        injected = row.get("injected_mw") or 0.0
        available = max(0.0, injected * ((100.0 - max_loading) / max_loading)) if max_loading > 0 else None
        voltage_stress = 0.0 if row.get("min_v_pu") is None else max(0.0, (0.95 - float(row["min_v_pu"])) * 100.0)
        thermal_stress = max(0.0, max_loading - 85.0)
        rows.append({
            **row,
            "max_loading_percent": max_loading,
            "available_headroom_mw": available,
            "stress_score": max(voltage_stress, thermal_stress),
        })
    return sorted(rows, key=lambda row: _safe_float(row.get("step")) or 0.0)


def _empty_metric_row(step: Any) -> dict[str, Any]:
    return {
        "step": step,
        "injected_mw": 0.0,
        "injected_mvar": 0.0,
        "min_v_pu": None,
        "max_line_loading_percent": 0.0,
        "max_trafo_loading_percent": 0.0,
    }


def _topology_metadata_from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    topology_source = _first_nonempty(summary, "topology_source")
    is_phase39 = str(topology_source).startswith("phase3_9")
    phase3_9_snapshot_id = _first_nonempty(summary, "phase3_9_snapshot_id") or _first_nonempty(summary, "topology_snapshot_id")
    phase4_snapshot_id = _first_nonempty(summary, "phase4_snapshot_id") or _first_nonempty(summary, "scenario_batch_id")
    return {
        "topology_source": topology_source,
        "topology_candidate_id": _first_nonempty(summary, "topology_candidate_id"),
        "candidate_type": _first_nonempty(summary, "candidate_type"),
        "secondary_area_id": _first_nonempty(summary, "secondary_area_id") or _first_nonempty(summary, "ukpn_region_id"),
        "scenario_family": _first_nonempty(summary, "scenario_family"),
        "phase3_9_snapshot_id": phase3_9_snapshot_id,
        "phase4_snapshot_id": phase4_snapshot_id,
        "qa_pass": _safe_bool(_first_nonempty(summary, "qa_pass")) if "qa_pass" in summary else None,
        "label_valid": _safe_bool(_first_nonempty(summary, "label_valid")) if "label_valid" in summary else None,
        "screening_label_not_operational_approval": True,
        "caveats": PHASE39_DASHBOARD_CAVEATS if is_phase39 else ["Representative topology; not observed hidden UKPN cable truth."],
        "source_truth_caveat": (
            "This is a representative RNM-lite LV completion, not exact hidden UKPN cable truth."
            if is_phase39
            else "Representative synthetic topology; not observed hidden UKPN cable truth."
        ),
        "building_caveat": _first_nonempty(summary, "building_caveat") or "Building/load placement is a geospatial prior, not service-cable truth.",
        "route_truth_status": _first_nonempty(summary, "route_truth_status") or "observed_road_corridor_not_cable",
        "electrical_truth_status": _first_nonempty(summary, "electrical_truth_status") or "representative_electrical_completion",
    }


def _critical_element_from_summary(summary: dict[str, Any], line_steps: pd.DataFrame, trafo_steps: pd.DataFrame) -> dict[str, Any]:
    explicit_id = _first_nonempty(summary, "critical_element_id")
    if explicit_id:
        return {
            "critical_element_id": explicit_id,
            "critical_element_type": _first_nonempty(summary, "critical_element_type"),
            "critical_element_source_class": _first_nonempty(summary, "critical_element_source_class"),
            "critical_element_voltage_layer": _first_nonempty(summary, "critical_element_voltage_layer"),
            "critical_element_installation_type": _first_nonempty(summary, "critical_element_installation_type"),
            "critical_step": _first_nonempty(summary, "critical_step"),
        }

    candidates: list[dict[str, Any]] = []
    for row in _records(line_steps, [
        "step",
        "loading_percent",
        "line_ref",
        "synthetic_cable_id",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
    ]):
        candidates.append({
            "loading_percent": _safe_float(row.get("loading_percent")) or 0.0,
            "critical_element_id": row.get("synthetic_cable_id") or row.get("line_ref"),
            "critical_element_type": "line",
            "critical_element_source_class": row.get("critical_element_source_class"),
            "critical_element_voltage_layer": row.get("critical_element_voltage_layer"),
            "critical_element_installation_type": row.get("critical_element_installation_type"),
            "critical_step": row.get("step"),
        })
    for row in _records(trafo_steps, [
        "step",
        "loading_percent",
        "trafo_ref",
        "synthetic_transformer_link_id",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
    ]):
        candidates.append({
            "loading_percent": _safe_float(row.get("loading_percent")) or 0.0,
            "critical_element_id": row.get("synthetic_transformer_link_id") or row.get("trafo_ref"),
            "critical_element_type": "transformer",
            "critical_element_source_class": row.get("critical_element_source_class"),
            "critical_element_voltage_layer": row.get("critical_element_voltage_layer"),
            "critical_element_installation_type": row.get("critical_element_installation_type"),
            "critical_step": row.get("step"),
        })
    if not candidates:
        return {}
    return max(candidates, key=lambda row: row["loading_percent"])


def _scenario_summary_row(region_scenarios: pd.DataFrame, scenario_id: Any) -> dict[str, Any]:
    if region_scenarios.empty or "scenario_id" not in region_scenarios.columns:
        return {}
    matches = region_scenarios[region_scenarios["scenario_id"].astype(str) == str(scenario_id)]
    if matches.empty:
        return {}
    return _clean_record(matches.iloc[0].to_dict(), list(matches.columns))


def _normalise_summary_record(summary: dict[str, Any] | pd.Series | None) -> dict[str, Any]:
    if summary is None:
        return {}
    if isinstance(summary, pd.Series):
        raw = summary.to_dict()
    else:
        raw = dict(summary)
    return {str(key): _clean_value(value) for key, value in raw.items()}


def _scenario_region_slice(frame: pd.DataFrame, region_id: str, scenario_id: Any) -> pd.DataFrame:
    if frame.empty:
        return frame
    safe = frame
    if "ukpn_region_id" in safe.columns:
        safe = safe[safe["ukpn_region_id"].astype(str) == str(region_id)]
    if "scenario_id" in safe.columns:
        safe = safe[safe["scenario_id"].astype(str) == str(scenario_id)]
    return safe.copy()


def _allocate_step_loads_to_assets(nodal: pd.DataFrame, assets: pd.DataFrame) -> pd.DataFrame:
    if nodal.empty or assets.empty:
        return pd.DataFrame()

    if nodal["asset_id"].astype(str).replace("", pd.NA).notna().any():
        direct = nodal[nodal["asset_id"].astype(str).ne("")].copy()
        if not direct.empty:
            fields = ["asset_id", "asset_type", "synthetic_bus_id", "simbench_node_id"]
            asset_fields = [
                "asset_id",
                "synthetic_asset_placement_id",
                "feeder_synthetic_bus_id",
                "asset_pcc_synthetic_bus_id",
            ]
            direct = direct.merge(assets[asset_fields].drop_duplicates("asset_id"), on="asset_id", how="left")
            direct["synthetic_asset_placement_id"] = direct["synthetic_asset_placement_id"].fillna(direct.get("asset_placement_id", ""))
            return direct[[
                "step",
                *fields,
                "synthetic_asset_placement_id",
                "feeder_synthetic_bus_id",
                "asset_pcc_synthetic_bus_id",
                "component",
                "active_power_kw",
                "reactive_power_kvar",
                "confidence",
            ]]

    safe_assets = assets.copy()
    for column in [
        "asset_id",
        "asset_type",
        "synthetic_asset_placement_id",
        "synthetic_bus_id",
        "feeder_synthetic_bus_id",
        "asset_pcc_synthetic_bus_id",
        "simbench_node_id",
        "assigned_kw",
    ]:
        if column not in safe_assets.columns:
            safe_assets[column] = None
    safe_assets["assigned_kw"] = pd.to_numeric(safe_assets["assigned_kw"], errors="coerce").fillna(0.0)
    safe_assets["simbench_node_id"] = safe_assets["simbench_node_id"].astype(str)

    node_loads = nodal.groupby(["step", "simbench_node_id", "component"], dropna=False).agg(
        active_power_kw=("active_power_kw", "sum"),
        reactive_power_kvar=("reactive_power_kvar", "sum"),
        confidence=("confidence", "mean"),
    ).reset_index()
    expanded = safe_assets.merge(node_loads, on="simbench_node_id", how="inner")
    if expanded.empty:
        return expanded
    component = expanded["component"].astype(str)
    asset_type = expanded["asset_type"].astype(str)
    expanded = expanded[
        (asset_type.eq("depot") & component.isin(["depot_background", "depot_ev"]))
        | (asset_type.eq("public_ev_station") & component.eq("public_ev_ambient"))
    ].copy()
    if expanded.empty:
        return expanded
    weight_keys = ["step", "simbench_node_id", "component"]
    expanded["node_assigned_kw_total"] = expanded.groupby(weight_keys, dropna=False)["assigned_kw"].transform("sum")
    expanded["node_asset_count"] = expanded.groupby(weight_keys, dropna=False)["asset_id"].transform("count").clip(lower=1)
    expanded["allocation_fraction"] = expanded.apply(
        lambda row: (
            float(row["assigned_kw"]) / float(row["node_assigned_kw_total"])
            if float(row["node_assigned_kw_total"] or 0.0) > 0
            else 1.0 / float(row["node_asset_count"])
        ),
        axis=1,
    )
    expanded["active_power_kw"] = expanded["active_power_kw"] * expanded["allocation_fraction"]
    expanded["reactive_power_kvar"] = expanded["reactive_power_kvar"] * expanded["allocation_fraction"]
    if "confidence" not in expanded.columns:
        expanded["confidence"] = pd.to_numeric(expanded.get("confidence_y", 0.0), errors="coerce").fillna(
            pd.to_numeric(expanded.get("confidence_x", 0.0), errors="coerce").fillna(0.0)
        )
    return expanded[[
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
    ]]


def _build_summary(
    region_index: pd.DataFrame,
    topology_meta: dict[str, Any],
    phase4_meta: dict[str, Any],
    phase5_meta: dict[str, Any],
    gnn_meta: dict[str, Any],
    readiness: pd.DataFrame,
    limitations: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "title": "Final Phase 1 UKPN-grounded Representative Hybrid Twin",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "readiness_tier": phase5_meta.get("readiness_tier", ""),
        "overall_status": phase5_meta.get("overall_status", ""),
        "region_count": int(len(region_index)),
        "node_count": int(region_index["node_count"].sum()),
        "cable_count": int(region_index["cable_count"].sum()),
        "asset_count": int(region_index["asset_count"].sum()),
        "scenario_count": int(phase4_meta.get("scenario_count", 0) or 0),
        "truth_boundary": "UKPN-grounded representative hybrid twin; synthetic underground cables are not observed UKPN routes.",
        "topology_source": topology_meta.get("topology_source", ""),
        "scenario_topology_source": phase4_meta.get("topology_source", ""),
        "scenario_topology_snapshot_id": phase4_meta.get("topology_snapshot_id", ""),
        "topology_candidate_id": phase4_meta.get("topology_candidate_id", "") or topology_meta.get("topology_candidate_id", ""),
        "candidate_type": phase4_meta.get("candidate_type", "") or topology_meta.get("candidate_type", ""),
        "building_caveat": phase4_meta.get("building_caveat", "") or topology_meta.get("building_caveat", ""),
        "electrical_truth_status": phase4_meta.get("electrical_truth_status", "") or topology_meta.get("electrical_truth_status", ""),
        "source_truth_caveat": (
            "This is a representative RNM-lite LV completion, not exact hidden UKPN cable truth."
            if str(phase4_meta.get("topology_source", topology_meta.get("topology_source", ""))).startswith("phase3_9")
            else "UKPN-grounded representative hybrid twin; synthetic underground cables are not observed UKPN routes."
        ),
        "route_truth_status": topology_meta.get("route_truth_status", ""),
        "road_truth_status": topology_meta.get("road_truth_status", ""),
        "snapshots": {
            "topology39_snapshot_id": topology_meta.get("phase3_9_snapshot_id", "") or phase4_meta.get("topology_snapshot_id", ""),
            "topology38_snapshot_id": topology_meta.get("topology38_snapshot_id", ""),
            "topology37_snapshot_id": topology_meta.get("topology37_snapshot_id", ""),
            "topology36_snapshot_id": topology_meta.get("topology36_snapshot_id", ""),
            "scenario_batch_id": phase4_meta.get("scenario_batch_id", ""),
            "validation_snapshot_id": phase5_meta.get("validation_snapshot_id", ""),
            "gnn_export_snapshot_id": gnn_meta.get("gnn_export_snapshot_id", ""),
        },
        "readiness_gates": _records(readiness, ["readiness_gate", "status", "criteria"]),
        "model_limitations": _records(limitations, ["limitation_id", "severity", "statement", "mitigation"]),
    }


def _build_manifest(
    region_index: pd.DataFrame,
    summary: dict[str, Any],
    topology_meta: dict[str, Any],
    phase4_meta: dict[str, Any],
    phase5_meta: dict[str, Any],
    gnn_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "payload_version": "final_twin_static_lazy_v2",
        "generated_at_utc": summary["generated_at_utc"],
        "startup_files": ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"],
        "lazy_loading_policy": "load only region_index at startup; fetch per-region chunks on viewport or selection intersection; never load all cables at once",
        "available_layers": [
            "observed_ukpn_graph_context",
            "electrical_node_topology",
            "asset_service_connections",
            "road_constrained_synthetic_cables",
            "synthetic_underground_cables",
            "transformers",
            "depots",
            "public_ev_stations",
            "asset_loads",
            "node_loads",
            "scenario_stress",
            "validation_confidence",
            "gnn_features",
        ],
        "region_chunk_files": ["nodes.json", "edges.json", "cables.json", "assets.json", "loads.json", "transformers.json", "scenarios.json", "validation.json", "gnn.json"],
        "scenario_load_chunk_pattern": "regions/{region_key}/scenario-loads/{scenario_id}.json",
        "scenario_load_metric_scope_contract": "phase3_9_metric_scopes_v1",
        "region_count": int(len(region_index)),
        "truth_status": "final_phase1_representative_hybrid_twin",
        "route_truth_status": topology_meta.get("route_truth_status", "synthetic_not_observed_ukpn_cable"),
        "road_truth_status": topology_meta.get("road_truth_status", ""),
        "topology_source": topology_meta.get("topology_source", ""),
        "scenario_topology_source": phase4_meta.get("topology_source", ""),
        "scenario_topology_snapshot_id": phase4_meta.get("topology_snapshot_id", ""),
        "topology_candidate_id": phase4_meta.get("topology_candidate_id", "") or topology_meta.get("topology_candidate_id", ""),
        "candidate_type": phase4_meta.get("candidate_type", "") or topology_meta.get("candidate_type", ""),
        "source_truth_caveat": summary.get("source_truth_caveat", ""),
        "building_caveat": summary.get("building_caveat", ""),
        "electrical_truth_status": summary.get("electrical_truth_status", ""),
        "snapshots": {
            "topology39_snapshot_id": topology_meta.get("phase3_9_snapshot_id", "") or phase4_meta.get("topology_snapshot_id", ""),
            "topology38_snapshot_id": topology_meta.get("topology38_snapshot_id", ""),
            "topology37_snapshot_id": topology_meta.get("topology37_snapshot_id", ""),
            "topology36_snapshot_id": topology_meta.get("topology36_snapshot_id", ""),
            "scenario_batch_id": phase4_meta.get("scenario_batch_id", ""),
            "validation_snapshot_id": phase5_meta.get("validation_snapshot_id", ""),
            "gnn_export_snapshot_id": gnn_meta.get("gnn_export_snapshot_id", ""),
        },
    }


def _records(frame: pd.DataFrame, fields: list[str]) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    safe = frame.copy()
    for field in fields:
        if field not in safe.columns:
            safe[field] = None
    return [_clean_record(row, fields) for row in safe[fields].to_dict(orient="records")]


def _select_columns(frame: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    safe = frame.copy() if frame is not None else pd.DataFrame()
    for field in fields:
        if field not in safe.columns:
            safe[field] = None
    return safe[fields].copy()


def _apply_scenario_metadata_defaults(scenario_solver: pd.DataFrame, phase4_meta: dict[str, Any]) -> None:
    for field in SCENARIO_EXPORT_FIELDS:
        if field not in scenario_solver.columns:
            scenario_solver[field] = None
    defaults = {
        "topology_source": phase4_meta.get("topology_source", ""),
        "topology_candidate_id": phase4_meta.get("topology_candidate_id", ""),
        "candidate_type": phase4_meta.get("candidate_type", ""),
        "critical_element_id": phase4_meta.get("critical_element_id", ""),
        "critical_element_type": phase4_meta.get("critical_element_type", ""),
        "critical_element_source_class": phase4_meta.get("critical_element_source_class", ""),
        "critical_element_voltage_layer": phase4_meta.get("critical_element_voltage_layer", ""),
        "critical_element_installation_type": phase4_meta.get("critical_element_installation_type", ""),
    }
    for field, default in defaults.items():
        if not default:
            continue
        text = scenario_solver[field].astype("object")
        missing = text.isna() | text.astype(str).str.strip().eq("")
        scenario_solver.loc[missing, field] = default


def _clean_record(record: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    return {field: _clean_value(record.get(field)) for field in fields}


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return bool(value)


def _safe_divide(value: Any, denominator: float) -> float | None:
    parsed = _safe_float(value)
    if parsed is None or not denominator:
        return None
    return parsed / denominator


def _first_nonempty(record: dict[str, Any], field: str) -> Any:
    value = record.get(field)
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return value


def _safe_region_key(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return text[-96:] or "unknown_region"


def _safe_chunk_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return text[:160] or "unknown"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_parquet_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _load_phase4_meta(implementation_root: Path) -> dict[str, Any]:
    latest = _load_json(implementation_root / "solver" / "latest_snapshot.json")
    reports_root = Path(str(latest.get("reports_root", "")))
    if reports_root.exists():
        summary_path = reports_root / "phase4_summary.json"
        if summary_path.exists():
            return {**latest, **_load_json(summary_path)}
    return latest
