from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
DASHBOARD_PUBLIC_ROOT = REPO_ROOT / "dashboard" / "public" / "data" / "phase-frontends"

PHASE2_PUBLIC_STATION_SAMPLE = 6000
PHASE2_SECONDARY_NODE_SAMPLE = 3000
PHASE3_PUBLIC_STATION_SAMPLE = 6000
PHASE35_NODE_SAMPLE = 4500
PHASE35_LINE_SAMPLE = 2500
PHASE35_PLACEMENT_SAMPLE = 2500
PHASE4_PUBLIC_STATION_SAMPLE = 2500
PHASE4_PUBLIC_STATION_LINE_SAMPLE = 650


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _clean_record(record: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    return {field: _clean_value(record.get(field)) for field in fields}


def _records(frame: pd.DataFrame, fields: list[str]) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    safe = frame.copy()
    for field in fields:
        if field not in safe.columns:
            safe[field] = None
    return [_clean_record(record, fields) for record in safe[fields].to_dict(orient="records")]


def _valid_geo(frame: pd.DataFrame, lat_col: str, lon_col: str) -> pd.DataFrame:
    if frame.empty or lat_col not in frame.columns or lon_col not in frame.columns:
        return frame.iloc[0:0].copy()
    out = frame.copy()
    out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")
    out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")
    return out[
        out[lat_col].between(-90, 90)
        & out[lon_col].between(-180, 180)
        & out[lat_col].notna()
        & out[lon_col].notna()
    ].copy()


def _sample(frame: pd.DataFrame, max_rows: int, seed: int = 42) -> pd.DataFrame:
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame.copy()
    return frame.sample(n=max_rows, random_state=seed).copy()


def _center_from(frame: pd.DataFrame, lat_col: str, lon_col: str) -> dict[str, float]:
    geo = _valid_geo(frame, lat_col, lon_col)
    if geo.empty:
        return {"lat": 51.5074, "lon": -0.1278}
    return {"lat": float(geo[lat_col].median()), "lon": float(geo[lon_col].median())}


def _node_lookup(nodes: pd.DataFrame) -> pd.DataFrame:
    lookup = nodes[["node_id", "node_type", "display_name", "latitude", "longitude", "licence_area"]].copy()
    lookup["latitude"] = pd.to_numeric(lookup["latitude"], errors="coerce")
    lookup["longitude"] = pd.to_numeric(lookup["longitude"], errors="coerce")
    return lookup


def _attachment_lines(edges: pd.DataFrame, nodes: pd.DataFrame, edge_type: str) -> list[dict[str, Any]]:
    needed_edges = {"edge_type", "from_node_id", "to_node_id", "confidence", "distance_km", "relation_method"}
    if not needed_edges.issubset(edges.columns):
        return []

    lookup = _node_lookup(nodes)
    from_nodes = lookup.rename(
        columns={
            "node_id": "from_node_id",
            "node_type": "from_node_type",
            "display_name": "from_display_name",
            "latitude": "from_latitude",
            "longitude": "from_longitude",
            "licence_area": "from_licence_area",
        }
    )
    to_nodes = lookup.rename(
        columns={
            "node_id": "to_node_id",
            "node_type": "to_node_type",
            "display_name": "to_display_name",
            "latitude": "to_latitude",
            "longitude": "to_longitude",
            "licence_area": "to_licence_area",
        }
    )
    merged = (
        edges[edges["edge_type"] == edge_type]
        .merge(from_nodes, on="from_node_id", how="inner")
        .merge(to_nodes, on="to_node_id", how="inner")
    )
    merged = merged[
        merged["from_latitude"].notna()
        & merged["from_longitude"].notna()
        & merged["to_latitude"].notna()
        & merged["to_longitude"].notna()
    ].copy()
    return _records(
        merged,
        [
            "from_node_id",
            "from_display_name",
            "from_latitude",
            "from_longitude",
            "to_node_id",
            "to_display_name",
            "to_latitude",
            "to_longitude",
            "confidence",
            "distance_km",
            "relation_method",
        ],
    )


def _phase2_payload() -> dict[str, Any]:
    latest = _read_json(IMPLEMENTATION_ROOT / "graph" / "ukpn" / "latest_snapshot.json")
    graph_root = Path(latest["graph_root"])
    reports_root = Path(latest["reports_root"])
    summary = _read_json(reports_root / "phase2_graph_summary.json")

    nodes = pd.read_parquet(graph_root / "nodes.parquet")
    edges = pd.read_parquet(graph_root / "edges.parquet")
    regions = pd.read_parquet(graph_root / "unresolved_regions.parquet")

    regions_geo = _valid_geo(regions, "mean_latitude", "mean_longitude")
    public_nodes = _sample(
        _valid_geo(nodes[nodes["node_type"] == "public_ev_station"], "latitude", "longitude"),
        PHASE2_PUBLIC_STATION_SAMPLE,
    )
    depot_nodes = _valid_geo(nodes[nodes["node_type"] == "depot_anchor"], "latitude", "longitude")
    high_level_nodes = _valid_geo(
        nodes[nodes["node_type"].isin(["gsp", "grid_site", "primary_site", "primary_transformer"])],
        "latitude",
        "longitude",
    )
    secondary_nodes = _sample(
        _valid_geo(nodes[nodes["node_type"].isin(["secondary_site", "secondary_transformer"])], "latitude", "longitude"),
        PHASE2_SECONDARY_NODE_SAMPLE,
    )

    return {
        "phase": "phase2",
        "title": "Phase 2 UKPN Observed Graph",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshots": {
            "graph_snapshot_id": latest["graph_snapshot_id"],
            "canonical_snapshot_id": latest["canonical_snapshot_id"],
        },
        "summary": summary,
        "map": {
            "center": _center_from(regions_geo, "mean_latitude", "mean_longitude"),
            "sample_policy": {
                "public_station_sample_rows": len(public_nodes),
                "public_station_total_rows": int((nodes["node_type"] == "public_ev_station").sum()),
                "secondary_node_sample_rows": len(secondary_nodes),
                "secondary_node_total_rows": int(nodes["node_type"].isin(["secondary_site", "secondary_transformer"]).sum()),
            },
        },
        "layers": {
            "regions": _records(
                regions_geo,
                [
                    "ukpn_region_id",
                    "boundary_display_name",
                    "boundary_node_type",
                    "licence_area",
                    "mean_latitude",
                    "mean_longitude",
                    "member_node_count",
                    "secondary_site_count",
                    "secondary_transformer_count",
                    "depot_count",
                    "public_station_count",
                    "total_transformer_capacity_kva",
                    "unresolved_reason",
                ],
            ),
            "depots": _records(
                depot_nodes,
                ["node_id", "display_name", "licence_area", "latitude", "longitude", "source_family"],
            ),
            "public_stations_sample": _records(
                public_nodes,
                ["node_id", "display_name", "licence_area", "latitude", "longitude", "source_family"],
            ),
            "high_level_nodes": _records(
                high_level_nodes,
                ["node_id", "node_type", "display_name", "licence_area", "latitude", "longitude", "capacity_kva"],
            ),
            "secondary_nodes_sample": _records(
                secondary_nodes,
                ["node_id", "node_type", "display_name", "licence_area", "latitude", "longitude", "capacity_kva"],
            ),
            "depot_attachment_lines": _attachment_lines(edges, nodes, "depot_attachment"),
        },
    }


def _phase3_depot_lines(depot_final: pd.DataFrame, nodes: pd.DataFrame) -> list[dict[str, Any]]:
    needed_node_ids = set(depot_final.get("depot_node_id", pd.Series(dtype=str)).dropna().astype(str)).union(
        set(depot_final.get("ukpn_node_id", pd.Series(dtype=str)).dropna().astype(str))
    )
    if needed_node_ids:
        nodes = nodes[nodes["node_id"].astype(str).isin(needed_node_ids)].copy()
    lookup = _node_lookup(nodes)
    depot_lookup = lookup.add_prefix("depot_")
    ukpn_lookup = lookup.add_prefix("ukpn_")
    merged = (
        depot_final.merge(depot_lookup, left_on="depot_node_id", right_on="depot_node_id", how="left")
        .merge(ukpn_lookup, left_on="ukpn_node_id", right_on="ukpn_node_id", how="left")
    )
    merged = merged[
        merged["depot_latitude"].notna()
        & merged["depot_longitude"].notna()
        & merged["ukpn_latitude"].notna()
        & merged["ukpn_longitude"].notna()
    ].copy()
    return _records(
        merged,
        [
            "depot_id",
            "depot_name",
            "depot_latitude",
            "depot_longitude",
            "ukpn_node_id",
            "ukpn_native_id",
            "ukpn_node_type",
            "ukpn_latitude",
            "ukpn_longitude",
            "ukpn_region_id",
            "confidence",
            "review_required",
            "review_reason",
            "estimated_depot_kw",
        ],
    )


def _phase3_payload() -> dict[str, Any]:
    latest = _read_json(IMPLEMENTATION_ROOT / "bridge" / "phase3" / "latest_snapshot.json")
    bridge_root = Path(latest["bridge_root"])
    reports_root = Path(latest["reports_root"])
    graph_root = IMPLEMENTATION_ROOT / "graph" / "ukpn" / f"snapshot={latest['graph_snapshot_id']}"
    summary = _read_json(reports_root / "phase3_bridge_summary.json")

    nodes = pd.read_parquet(graph_root / "nodes.parquet")
    depot_final = pd.read_parquet(bridge_root / "depot_to_ukpn_final.parquet")
    public_final = pd.read_parquet(bridge_root / "public_station_to_ukpn_final.parquet")
    region_features = pd.read_parquet(bridge_root / "ukpn_region_features.parquet")
    region_final = pd.read_parquet(bridge_root / "ukpn_region_to_simbench_final.parquet")
    placements = pd.read_parquet(bridge_root / "asset_node_placements.parquet")

    completion = region_features.merge(
        region_final[
            [
                "ukpn_region_id",
                "simbench_network_id",
                "selection_score",
                "confidence",
                "completion_mode",
                "composition_count",
                "review_required",
                "review_reason",
            ]
        ],
        on="ukpn_region_id",
        how="left",
    )
    completion = _valid_geo(completion, "mean_latitude", "mean_longitude")

    lookup = _node_lookup(nodes)
    public_geo = public_final.merge(
        lookup.add_prefix("public_"),
        left_on="public_station_node_id",
        right_on="public_node_id",
        how="left",
    )
    review_public = public_geo[public_geo["review_required"].fillna(False)].copy()
    accepted_public = public_geo[~public_geo["review_required"].fillna(False)].copy()
    public_sample = pd.concat(
        [
            review_public,
            _sample(accepted_public, max(PHASE3_PUBLIC_STATION_SAMPLE - len(review_public), 0)),
        ],
        ignore_index=True,
    )
    public_sample = _valid_geo(public_sample, "public_latitude", "public_longitude")

    placement_counts = (
        placements.groupby(["asset_type", "placement_mode"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "phase": "phase3",
        "title": "Phase 3 Bridge and Regional Completion",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshots": {
            "bridge_snapshot_id": latest["bridge_snapshot_id"],
            "graph_snapshot_id": latest["graph_snapshot_id"],
            "canonical_snapshot_id": latest["canonical_snapshot_id"],
        },
        "summary": summary,
        "map": {
            "center": _center_from(completion, "mean_latitude", "mean_longitude"),
            "sample_policy": {
                "public_station_bridge_sample_rows": len(public_sample),
                "public_station_bridge_total_rows": len(public_final),
                "public_station_review_rows_in_sample": int(public_sample["review_required"].fillna(False).sum()),
            },
        },
        "placement_counts": [_clean_record(row, ["asset_type", "placement_mode", "count"]) for row in placement_counts],
        "layers": {
            "completed_regions": _records(
                completion,
                [
                    "ukpn_region_id",
                    "boundary_display_name",
                    "licence_area",
                    "mean_latitude",
                    "mean_longitude",
                    "region_required_capacity_kva",
                    "ev_pressure_kw",
                    "phase3_depot_count",
                    "phase3_public_station_count",
                    "simbench_network_id",
                    "completion_mode",
                    "composition_count",
                    "selection_score",
                    "confidence",
                    "review_required",
                    "review_reason",
                ],
            ),
            "depot_bridges": _phase3_depot_lines(depot_final, nodes),
            "public_station_bridges_sample": _records(
                public_sample,
                [
                    "public_station_id",
                    "public_station_name",
                    "public_latitude",
                    "public_longitude",
                    "ukpn_region_id",
                    "ukpn_native_id",
                    "ukpn_node_type",
                    "confidence",
                    "review_required",
                    "review_reason",
                    "estimated_public_ev_kw",
                ],
            ),
        },
    }


def _read_table(root: Path, table_name: str) -> pd.DataFrame:
    parquet_path = root / f"{table_name}.parquet"
    csv_path = root / f"{table_name}.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def _phase35_payload() -> dict[str, Any]:
    latest = _read_json(IMPLEMENTATION_ROOT / "topology" / "phase3_5" / "latest_snapshot.json")
    topology_root = Path(latest["topology_root"])
    reports_root = Path(latest["reports_root"])
    summary = _read_json(reports_root / "phase3_5_topology_summary.json")

    plan = _read_table(topology_root, "region_topology_materialization_plan")
    summary_by_region = _read_table(topology_root, "materialized_topology_summary_by_region")
    nodes = _read_table(topology_root, "materialized_feeder_nodes")
    lines = _read_table(topology_root, "materialized_feeder_lines")
    placements = _read_table(topology_root, "asset_to_materialized_bus_placements")

    regions = _valid_geo(plan, "target_latitude", "target_longitude")
    nodes_geo = _sample(_valid_geo(nodes, "display_latitude", "display_longitude"), PHASE35_NODE_SAMPLE)
    lines_geo = lines.copy()
    for column in ["from_display_latitude", "from_display_longitude", "to_display_latitude", "to_display_longitude"]:
        if column in lines_geo.columns:
            lines_geo[column] = pd.to_numeric(lines_geo[column], errors="coerce")
    if not lines_geo.empty:
        lines_geo = lines_geo[
            lines_geo["from_display_latitude"].between(-90, 90)
            & lines_geo["to_display_latitude"].between(-90, 90)
            & lines_geo["from_display_longitude"].between(-180, 180)
            & lines_geo["to_display_longitude"].between(-180, 180)
        ].copy()
        lines_geo["line_priority"] = pd.to_numeric(lines_geo["electrical_length_km"], errors="coerce").fillna(0)
        lines_geo = _sample(lines_geo.sort_values("line_priority", ascending=False), PHASE35_LINE_SAMPLE)

    placements_geo = _sample(_valid_geo(placements, "display_latitude", "display_longitude"), PHASE35_PLACEMENT_SAMPLE)

    return {
        "phase": "phase35",
        "title": "Phase 3.5 Representative Feeder Topology",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshots": {
            "topology_snapshot_id": latest["topology_snapshot_id"],
            "bridge_snapshot_id": latest["bridge_snapshot_id"],
            "graph_snapshot_id": latest["graph_snapshot_id"],
            "canonical_snapshot_id": latest["canonical_snapshot_id"],
        },
        "summary": summary,
        "map": {
            "center": _center_from(regions, "target_latitude", "target_longitude"),
            "sample_policy": {
                "materialized_node_sample_rows": len(nodes_geo),
                "materialized_node_total_rows": int(len(nodes)),
                "materialized_line_sample_rows": len(lines_geo),
                "materialized_line_total_rows": int(len(lines)),
                "asset_placement_sample_rows": len(placements_geo),
                "asset_placement_total_rows": int(len(placements)),
                "reason": "Phase 3.5 exports a deterministic browser sample; full topology remains local/internal.",
            },
        },
        "layers": {
            "topology_regions": _records(
                regions,
                [
                    "ukpn_region_id",
                    "boundary_display_name",
                    "licence_area",
                    "region_voltage_class",
                    "candidate_voltage_class",
                    "uk_voltage_compatibility_status",
                    "simbench_network_id",
                    "phase3_completion_mode",
                    "phase3_selection_confidence",
                    "materialized_node_count_expected",
                    "materialized_line_count_expected",
                    "materialized_transformer_count_expected",
                    "target_latitude",
                    "target_longitude",
                    "truth_status",
                    "geometry_policy",
                    "electrical_length_policy",
                ],
            ),
            "materialized_nodes_sample": _records(
                nodes_geo,
                [
                    "materialized_node_id",
                    "ukpn_region_id",
                    "simbench_network_id",
                    "simbench_node_id",
                    "node_type",
                    "nominal_voltage_kv",
                    "display_latitude",
                    "display_longitude",
                    "truth_status",
                    "display_geometry_policy",
                ],
            ),
            "materialized_lines_sample": _records(
                lines_geo,
                [
                    "materialized_line_id",
                    "ukpn_region_id",
                    "simbench_network_id",
                    "simbench_line_id",
                    "from_display_latitude",
                    "from_display_longitude",
                    "to_display_latitude",
                    "to_display_longitude",
                    "line_type_id",
                    "electrical_length_km",
                    "display_length_km",
                    "loading_max_percent",
                    "truth_status",
                    "electrical_length_policy",
                ],
            ),
            "asset_placements_sample": _records(
                placements_geo,
                [
                    "materialized_placement_id",
                    "asset_id",
                    "asset_type",
                    "ukpn_region_id",
                    "simbench_network_id",
                    "simbench_node_id",
                    "materialized_node_id",
                    "display_latitude",
                    "display_longitude",
                    "assigned_kw",
                    "assigned_fraction",
                    "placement_mode",
                    "placement_truth_status",
                    "review_required",
                    "review_reason",
                ],
            ),
        },
        "region_topology_counts": _records(
            summary_by_region.head(250) if not summary_by_region.empty else pd.DataFrame(),
            [
                "ukpn_region_id",
                "simbench_network_id",
                "region_voltage_class",
                "candidate_voltage_class",
                "uk_voltage_compatibility_status",
                "materialized_node_count",
                "materialized_line_count",
                "materialized_transformer_count",
                "materialized_placement_count",
                "review_placement_count",
                "region_topology_status",
            ],
        ),
    }


def _tier_priority(series: pd.Series) -> str:
    values = {str(value) for value in series.dropna()}
    for tier in ["infeasible", "violation", "near", "safe"]:
        if tier in values:
            return tier
    return "unknown"


def _phase4_station_region_lines(public_sample: pd.DataFrame, region_summary: pd.DataFrame) -> list[dict[str, Any]]:
    if public_sample.empty or region_summary.empty:
        return []
    region_lookup = region_summary[
        ["ukpn_region_id", "mean_latitude", "mean_longitude", "overall_tier", "stress_max"]
    ].rename(
        columns={
            "mean_latitude": "region_latitude",
            "mean_longitude": "region_longitude",
            "overall_tier": "region_overall_tier",
            "stress_max": "region_stress_max",
        }
    )
    merged = public_sample.merge(region_lookup, on="ukpn_region_id", how="inner")
    merged = merged[
        merged["public_latitude"].notna()
        & merged["public_longitude"].notna()
        & merged["region_latitude"].notna()
        & merged["region_longitude"].notna()
    ].copy()
    if merged.empty:
        return []
    merged["line_priority"] = (
        pd.to_numeric(merged["estimated_public_ev_kw"], errors="coerce").fillna(0)
        * pd.to_numeric(merged["region_stress_max"], errors="coerce").fillna(0).clip(lower=1)
    )
    merged = merged.sort_values("line_priority", ascending=False).head(PHASE4_PUBLIC_STATION_LINE_SAMPLE)
    return _records(
        merged,
        [
            "public_station_id",
            "public_station_name",
            "public_latitude",
            "public_longitude",
            "ukpn_region_id",
            "region_latitude",
            "region_longitude",
            "region_overall_tier",
            "region_stress_max",
            "estimated_public_ev_kw",
            "confidence",
        ],
    )


def _phase4_payload() -> dict[str, Any]:
    latest = _read_json(IMPLEMENTATION_ROOT / "solver" / "latest_snapshot.json")
    scenario_root = Path(latest["scenario_root"])
    solver_root = Path(latest["solver_root"])
    reports_root = Path(latest["reports_root"])
    bridge_root = IMPLEMENTATION_ROOT / "bridge" / "phase3" / f"snapshot={latest['bridge_snapshot_id']}"
    summary = _read_json(reports_root / "phase4_summary.json")

    manifest = _read_table(scenario_root, "scenario_manifest")
    injection = _read_table(scenario_root, "injection_timeseries")
    public_profile = _read_table(scenario_root, "public_ev_behaviour_profile")
    solver_summary = _read_table(solver_root, "solver_scenario_summary")
    stress = _read_table(solver_root, "stress_metrics")
    repairs = _read_table(solver_root, "repair_actions")
    region_features = _read_table(bridge_root, "ukpn_region_features")
    public_final = _read_table(bridge_root, "public_station_to_ukpn_final")

    graph_root = IMPLEMENTATION_ROOT / "graph" / "ukpn" / f"snapshot={latest['graph_snapshot_id']}"
    nodes = _read_table(graph_root, "nodes")
    node_lookup = _node_lookup(nodes) if not nodes.empty else pd.DataFrame()

    family_curves = pd.DataFrame()
    if not injection.empty and not manifest.empty:
        family_curves = (
            injection.merge(manifest[["scenario_id", "scenario_family"]], on="scenario_id", how="left")
            .groupby(["scenario_family", "step"], dropna=False)
            .agg(
                depot_background_kw=("depot_background_kw", "mean"),
                depot_ev_kw=("depot_ev_kw", "mean"),
                public_ev_kw=("public_ev_kw", "mean"),
                total_incremental_kw=("total_incremental_kw", "mean"),
            )
            .reset_index()
        )

    region_summary = pd.DataFrame()
    if not solver_summary.empty:
        region_summary = (
            solver_summary.groupby("ukpn_region_id", dropna=False)
            .agg(
                scenario_count=("scenario_id", "nunique"),
                stress_max=("stress_max", "max"),
                v_min_pu=("v_min_pu", "min"),
                max_loading_percent=("max_loading_percent", "max"),
                overall_tier=("overall_tier", _tier_priority),
            )
            .reset_index()
        )
        if not region_features.empty:
            region_summary = region_summary.merge(
                region_features[
                    [
                        "ukpn_region_id",
                        "boundary_display_name",
                        "licence_area",
                        "mean_latitude",
                        "mean_longitude",
                        "phase3_public_station_count",
                        "ev_pressure_kw",
                        "region_required_capacity_kva",
                    ]
                ],
                on="ukpn_region_id",
                how="left",
            )
        region_summary = _valid_geo(region_summary, "mean_latitude", "mean_longitude")

    public_sample = pd.DataFrame()
    if not public_final.empty and not region_summary.empty and not node_lookup.empty:
        scenario_regions = set(region_summary["ukpn_region_id"].astype(str))
        public_sample = public_final[public_final["ukpn_region_id"].astype(str).isin(scenario_regions)].copy()
        public_sample = public_sample.merge(
            node_lookup.add_prefix("public_"),
            left_on="public_station_node_id",
            right_on="public_node_id",
            how="left",
        )
        public_sample = _sample(_valid_geo(public_sample, "public_latitude", "public_longitude"), PHASE4_PUBLIC_STATION_SAMPLE)
    public_station_region_lines = _phase4_station_region_lines(public_sample, region_summary)

    scenario_fields = [
        "scenario_id",
        "scenario_family",
        "scenario_class",
        "ukpn_region_id",
        "simbench_network_id",
        "target_depot_name",
        "overall_tier",
        "voltage_tier",
        "thermal_tier",
        "convergence_rate",
        "stress_max",
        "stress_mean",
        "v_min_pu",
        "max_loading_percent",
        "peak_incremental_load_mw",
        "repair_status",
        "repair_action",
        "repair_ev_scale",
        "repaired_overall_tier",
        "repaired_stress_max",
    ]
    scenario_summaries = solver_summary.merge(
        manifest[["scenario_id", "depot_policy", "flexibility_policy", "public_ev_multiplier", "depot_ev_multiplier"]],
        on="scenario_id",
        how="left",
    ) if not solver_summary.empty and not manifest.empty else solver_summary

    return {
        "phase": "phase4",
        "title": "Phase 4 Scenario Solver",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshots": {
            "scenario_batch_id": latest["scenario_batch_id"],
            "bridge_snapshot_id": latest["bridge_snapshot_id"],
            "graph_snapshot_id": latest["graph_snapshot_id"],
            "canonical_snapshot_id": latest["canonical_snapshot_id"],
        },
        "summary": summary,
        "map": {
            "center": _center_from(region_summary, "mean_latitude", "mean_longitude"),
            "sample_policy": {
                "public_station_sample_rows": len(public_sample),
                "public_station_region_line_rows": len(public_station_region_lines),
                "public_station_total_rows_in_scenario_regions": int(len(public_final[public_final["ukpn_region_id"].astype(str).isin(set(region_summary["ukpn_region_id"].astype(str)))]) if not public_final.empty and not region_summary.empty else 0),
                "raw_nodal_injection_rows_not_exported": int(summary.get("nodal_injection_rows", 0)),
                "reason": "Phase 4 frontend exports compact summaries, not full nodal solver internals.",
            },
        },
        "layers": {
            "scenario_regions": _records(
                region_summary,
                [
                    "ukpn_region_id",
                    "boundary_display_name",
                    "licence_area",
                    "mean_latitude",
                    "mean_longitude",
                    "scenario_count",
                    "overall_tier",
                    "stress_max",
                    "v_min_pu",
                    "max_loading_percent",
                    "phase3_public_station_count",
                    "ev_pressure_kw",
                    "region_required_capacity_kva",
                ],
            ),
            "public_station_sample": _records(
                public_sample,
                [
                    "public_station_id",
                    "public_station_name",
                    "public_latitude",
                    "public_longitude",
                    "ukpn_region_id",
                    "estimated_public_ev_kw",
                    "confidence",
                    "review_required",
                ],
            ),
            "public_station_region_lines": public_station_region_lines,
        },
        "scenario_summaries": _records(scenario_summaries, scenario_fields),
        "family_curves": _records(
            family_curves,
            ["scenario_family", "step", "depot_background_kw", "depot_ev_kw", "public_ev_kw", "total_incremental_kw"],
        ),
        "public_ev_behaviour_profile": _records(
            public_profile,
            [
                "step",
                "time_utc",
                "public_ev_shape",
                "public_ev_energy_shape",
                "public_ev_occupancy_shape",
                "profile_source",
                "dundee_sessions_used",
                "dundee_parts_used",
                "median_duration_hours",
                "p90_duration_hours",
                "median_energy_kwh",
                "p90_energy_kwh",
                "dominant_connector_class",
                "rapid_dc_energy_share",
                "ac_fast_energy_share",
            ],
        ),
        "repair_counts": _records(
            repairs.groupby(["repair_status", "repair_action"], dropna=False).size().rename("count").reset_index()
            if not repairs.empty
            else pd.DataFrame(),
            ["repair_status", "repair_action", "count"],
        ),
        "stress_top": _records(
            stress.sort_values("stress_max", ascending=False).head(15) if not stress.empty else pd.DataFrame(),
            [
                "scenario_id",
                "scenario_family",
                "overall_tier",
                "stress_max",
                "v_min_pu",
                "max_loading_percent",
                "repair_status",
                "stress_driver",
            ],
        ),
    }


def _unavailable_phase_payload(name: str, error: Exception) -> dict[str, Any]:
    return {
        "phase": name,
        "title": f"{name} legacy payload unavailable",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unavailable": True,
        "reason": (
            "The legacy phase source files are not present in this workspace. "
            "This placeholder is emitted so the V3 operator dashboard build can continue."
        ),
        "error": f"{type(error).__name__}: {error}",
        "summary": {},
        "map": {"center": {"lat": 51.5074, "lon": -0.1278}, "sample_policy": {}},
        "layers": {},
    }


def _safe_phase_payload(name: str, builder) -> dict[str, Any]:
    try:
        return builder()
    except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
        print(f"Warning: {name} legacy payload unavailable: {exc}")
        return _unavailable_phase_payload(name, exc)


def main() -> None:
    DASHBOARD_PUBLIC_ROOT.mkdir(parents=True, exist_ok=True)
    output_paths = [DASHBOARD_PUBLIC_ROOT / f"{name}.json" for name in ["phase2", "phase3", "phase35", "phase4"]]
    force_export = os.getenv("FORCE_PHASE_FRONTEND_EXPORT", "").strip().lower() in {"1", "true", "yes", "y"}
    if not force_export and all(path.exists() and path.stat().st_size > 0 for path in output_paths):
        print(
            "Phase frontend payloads already exist; skipping predev export. "
            "Set FORCE_PHASE_FRONTEND_EXPORT=1 to regenerate them."
        )
        return
    payloads = {
        "phase2": _safe_phase_payload("phase2", _phase2_payload),
        "phase3": _safe_phase_payload("phase3", _phase3_payload),
        "phase35": _safe_phase_payload("phase35", _phase35_payload),
        "phase4": _safe_phase_payload("phase4", _phase4_payload),
    }
    for name, payload in payloads.items():
        path = DASHBOARD_PUBLIC_ROOT / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
