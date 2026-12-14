"""Generate voltage-safe Phase 3.9 LV feeder topology candidates.

This module replaces the deprecated Phase 3.8 topology construction for solver
labels. It produces representative LV feeder completions around UKPN secondary
anchors while enforcing that MV/LV transitions are transformers and that LV
lines/services remain at 0.4 kV.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

from src.phase3_9.config import Phase39Config
from src.phase3_9.equipment_catalogue import (
    choose_lv_cable,
    choose_transformer,
    compute_three_phase_current_ka,
    load_cable_catalogue,
    load_transformer_catalogue,
)
from src.phase3_9.topology_candidate_generator import (
    build_topology_candidate_table,
)
from src.phase3_9.voltage_taxonomy import (
    PUBLIC_EV_DEFAULT_VN_KV,
    assert_line_voltage,
    validate_transformer_voltage_transition,
)


AREA_ID_COLUMN = "secondary_area_id"
TOPOLOGY_CANDIDATES_PARQUET = "topology_candidates.parquet"
ELECTRICAL_NODES_PARQUET = "electrical_nodes.parquet"
ELECTRICAL_EDGES_PARQUET = "electrical_edges.parquet"
REPORT_JSON = "topology_candidate_report.json"
REPORT_MD = "topology_candidate_report.md"

LV_KV = PUBLIC_EV_DEFAULT_VN_KV
DEFAULT_MV_KV = 11.0


@dataclass(frozen=True)
class LVGeneratorSettings:
    """Configurable controls for Phase 3.9 LV topology generation."""

    voltage_drop_limit_pu: float = 0.08
    service_length_km: float = 0.005
    transformer_root_offset_m: float = 2.0
    minimum_line_length_km: float = 0.001
    large_public_ev_mv_threshold_kw: float = 1000.0
    default_mv_kv: float = DEFAULT_MV_KV
    max_points_per_lateral: int = 8


def build_lv_feeder_topologies(
    config: Phase39Config,
    secondary_area_containers: gpd.GeoDataFrame | pd.DataFrame | str | Path | None = None,
    demand_points: gpd.GeoDataFrame | pd.DataFrame | str | Path | None = None,
    feeder_clusters: pd.DataFrame | str | Path | None = None,
    route_distance_matrix: pd.DataFrame | str | Path | None = None,
    *,
    snapshot_dir: str | Path | None = None,
    selected_area_ids: list[str] | None = None,
    include_reinforcement_profiles: bool = False,
    reinforcement_only: bool = False,
    candidate_types: list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Generate and persist candidate topology, node, and edge tables."""

    settings = _load_settings(config)
    target_dir = _resolve_snapshot_dir(config, snapshot_dir)
    containers = _load_containers(
        secondary_area_containers
        if secondary_area_containers is not None
        else target_dir / "secondary_area_containers.parquet"
    )
    demands = _load_demand_points(
        demand_points if demand_points is not None else target_dir / "lv_demand_points.parquet"
    )
    clusters = _load_feeder_clusters(
        feeder_clusters if feeder_clusters is not None else target_dir / "feeder_clusters.parquet"
    )
    routes = _load_route_matrix(
        route_distance_matrix
        if route_distance_matrix is not None
        else target_dir / "route_distance_matrix.parquet"
    )

    if selected_area_ids is None:
        selected_area_ids = sorted(clusters[AREA_ID_COLUMN].dropna().astype(str).unique().tolist())

    candidates = build_topology_candidate_table(
        config,
        containers,
        clusters,
        selected_area_ids=selected_area_ids,
        include_reinforcement_profiles=include_reinforcement_profiles,
        reinforcement_only=reinforcement_only,
        candidate_types=candidate_types,
    )
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    report_areas: list[dict[str, Any]] = []

    route_lookup = _build_route_lookup(routes)
    for candidate in candidates.itertuples(index=False):
        area_id = str(getattr(candidate, AREA_ID_COLUMN))
        area = containers[containers[AREA_ID_COLUMN].astype(str).eq(area_id)]
        area_clusters = clusters[clusters[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
        area_demands = demands[demands[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
        if area.empty or area_clusters.empty:
            continue
        nodes, edges, area_report = _generate_candidate(
            config,
            settings,
            area.iloc[0],
            candidate,
            area_clusters,
            area_demands,
            route_lookup,
        )
        node_rows.extend(nodes)
        edge_rows.extend(edges)
        report_areas.append(area_report)

    electrical_nodes = gpd.GeoDataFrame(
        node_rows,
        columns=_node_columns(),
        geometry="geometry",
        crs="EPSG:27700",
    )
    electrical_edges = gpd.GeoDataFrame(
        edge_rows,
        columns=_edge_columns(),
        geometry="geometry",
        crs="EPSG:27700",
    )
    _validate_generated_edges(electrical_edges)

    target_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(target_dir / TOPOLOGY_CANDIDATES_PARQUET)
    electrical_nodes.to_parquet(target_dir / ELECTRICAL_NODES_PARQUET)
    electrical_edges.to_parquet(target_dir / ELECTRICAL_EDGES_PARQUET)
    report = _build_report(candidates, electrical_nodes, electrical_edges, report_areas, target_dir)
    _write_json(target_dir / REPORT_JSON, report)
    (target_dir / REPORT_MD).write_text(_render_markdown_report(report), encoding="utf-8")
    return candidates, electrical_nodes, electrical_edges


def _generate_candidate(
    config: Phase39Config,
    settings: LVGeneratorSettings,
    area: pd.Series,
    candidate: Any,
    feeder_clusters: pd.DataFrame,
    demand_points: gpd.GeoDataFrame,
    route_lookup: dict[tuple[str, str], float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    area_id = str(getattr(candidate, AREA_ID_COLUMN))
    candidate_id = str(candidate.topology_candidate_id)
    candidate_type = str(candidate.candidate_type)
    reinforcement_study = _candidate_bool(candidate, "reinforcement_study")
    tx_x, tx_y = _secondary_site_xy(area)
    mv_kv = float(getattr(candidate, "nominal_mv_kv", settings.default_mv_kv) or settings.default_mv_kv)
    total_p_kw = float(feeder_clusters["estimated_p_kw"].sum())
    total_q_kvar = float(feeder_clusters["estimated_q_kvar"].sum())
    required_kva = sqrt(total_p_kw**2 + total_q_kvar**2)
    transformer, transformer_review = _safe_choose_transformer(
        required_kva,
        _num(getattr(area, "onan_kva_total", None)),
        config,
    )
    mv_kv = float(transformer["vn_hv_kv"])

    nodes = [
        _node(
            candidate_id,
            area_id,
            f"{candidate_id}:mv_anchor",
            "mv_anchor",
            mv_kv,
            tx_x,
            tx_y,
            "ukpn_secondary_site_mv_anchor",
            "ukpn_anchor_location_inferred_mv_bus",
            linked_asset_id=_text(getattr(area, "secondary_site_id", None)),
        ),
    ]
    edges: list[dict[str, Any]] = []
    if not reinforcement_study:
        nodes.append(
            _node(
            candidate_id,
            area_id,
            f"{candidate_id}:lv_transformer_bus",
            "lv_transformer_bus",
            LV_KV,
            tx_x,
            tx_y,
            "ukpn_secondary_transformer_lv_bus_candidate",
            "synthetic_lv_bus_at_observed_secondary_anchor",
            linked_asset_id=_text(getattr(area, "secondary_site_id", None)),
            )
        )
        edges.append(
            _transformer_edge(
                candidate_id,
                area_id,
                f"{candidate_id}:edge:transformer",
                f"{candidate_id}:mv_anchor",
                f"{candidate_id}:lv_transformer_bus",
                mv_kv,
                LV_KV,
                transformer,
                candidate_type,
                transformer_review,
                transformer_parallel_count=int(float(getattr(area, "transformer_parallel_count", 1) or 1)),
                transformer_rating_source=str(getattr(area, "transformer_rating_source", transformer.get("rating_source", "")) or ""),
            )
        )

    candidate_feeder_count = int(candidate.candidate_feeder_count)
    feeder_assignments = _candidate_feeder_assignments(feeder_clusters, candidate_feeder_count)
    feeder_reports = []
    for feeder_index, group in feeder_assignments.groupby("candidate_feeder_index"):
        root_node = f"{candidate_id}:feeder:{int(feeder_index):02d}:root"
        if reinforcement_study:
            root_x, root_y = _reinforcement_root_xy(group, demand_points, tx_x, tx_y)
        else:
            root_x, root_y = _root_xy(tx_x, tx_y, int(feeder_index), candidate_feeder_count, settings)
        nodes.append(
            _node(
                candidate_id,
                area_id,
                root_node,
                "lv_feeder_bus",
                LV_KV,
                root_x,
                root_y,
                "phase3_9_generated_lv_feeder_root",
                "synthetic_lv_feeder_root_not_observed_bus",
            )
        )
        if reinforcement_study:
            feeder_required_kva = sqrt(float(group["estimated_p_kw"].sum()) ** 2 + float(group["estimated_q_kvar"].sum()) ** 2)
            feeder_transformer, feeder_transformer_review = _safe_choose_transformer(
                feeder_required_kva,
                None,
                config,
            )
            edges.append(
                _transformer_edge(
                    candidate_id,
                    area_id,
                    f"{candidate_id}:edge:reinforcement_transformer:{int(feeder_index):02d}",
                    f"{candidate_id}:mv_anchor",
                    root_node,
                    mv_kv,
                    LV_KV,
                    feeder_transformer,
                    candidate_type,
                    _reinforcement_transformer_review(feeder_transformer_review, candidate),
                    transformer_parallel_count=_candidate_transformer_parallel_count(
                        candidate,
                        feeder_required_kva,
                        feeder_transformer,
                        fallback_parallel=1,
                    ),
                    transformer_rating_source="reinforcement_parallel_equivalent",
                    source_class="phase3_9_reinforcement_mv_lv_transformer_candidate",
                    electrical_truth_status="synthetic_reinforcement_transformer_not_existing_grid_truth",
                )
            )
        else:
            edges.append(
                _switch_edge(
                    candidate_id,
                    area_id,
                    f"{candidate_id}:edge:lv_board:{int(feeder_index):02d}",
                    f"{candidate_id}:lv_transformer_bus",
                    root_node,
                    root_x,
                    root_y,
                    tx_x,
                    tx_y,
                    candidate_type,
                )
            )
        feeder_nodes, feeder_edges, feeder_report = _generate_feeder(
            config,
            settings,
            candidate,
            area_id,
            root_node,
            root_x,
            root_y,
            int(feeder_index),
            group,
            demand_points,
            route_lookup,
        )
        nodes.extend(feeder_nodes)
        edges.extend(feeder_edges)
        feeder_reports.append(feeder_report)

    area_report = {
        "topology_candidate_id": candidate_id,
        AREA_ID_COLUMN: area_id,
        "candidate_type": candidate_type,
        "feeder_count": candidate_feeder_count,
        "demand_point_count": int(feeder_clusters["demand_point_id"].nunique()),
        "estimated_p_kw": total_p_kw,
        "estimated_q_kvar": total_q_kvar,
        "transformer_type_id": transformer["transformer_type_id"],
        "transformer_review_required": transformer_review["review_required"],
        "edge_count": len(edges),
        "node_count": len(nodes),
        "feeders": feeder_reports,
    }
    return nodes, edges, area_report


def _generate_feeder(
    config: Phase39Config,
    settings: LVGeneratorSettings,
    candidate: Any,
    area_id: str,
    root_node: str,
    root_x: float,
    root_y: float,
    feeder_index: int,
    group: pd.DataFrame,
    demand_points: gpd.GeoDataFrame,
    route_lookup: dict[tuple[str, str], float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    candidate_id = str(candidate.topology_candidate_id)
    str(candidate.candidate_type)
    group = group.sort_values(["assigned_order", "demand_point_id"]).reset_index(drop=True)
    demand_lookup = demand_points.set_index("demand_point_id") if not demand_points.empty else pd.DataFrame()
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    feeder_p_kw = float(group["estimated_p_kw"].sum())
    feeder_q_kvar = float(group["estimated_q_kvar"].sum())
    line_review_count = 0
    max_points_per_lateral = _candidate_max_points_per_lateral(candidate, settings)

    for order, row in enumerate(group.itertuples(index=False)):
        lateral_start = order - (order % max(1, max_points_per_lateral))
        if order == lateral_start:
            previous_node = root_node
            previous_x = root_x
            previous_y = root_y
            previous_demand_id: str | None = None
        else:
            previous_row = group.iloc[order - 1]
            previous_node = f"{candidate_id}:feeder:{feeder_index:02d}:bus:{order - 1:04d}"
            previous_x, previous_y = _demand_xy(previous_row, demand_lookup.loc[previous_row.demand_point_id] if not demand_lookup.empty and previous_row.demand_point_id in demand_lookup.index else None)
            previous_demand_id = str(previous_row.demand_point_id)
        demand_id = str(row.demand_point_id)
        demand = demand_lookup.loc[demand_id] if not demand_lookup.empty and demand_id in demand_lookup.index else None
        x, y = _demand_xy(row, demand)
        feeder_bus_id = f"{candidate_id}:feeder:{feeder_index:02d}:bus:{order:04d}"
        pcc_node_id = f"{candidate_id}:service_pcc:{demand_id}"
        load_node_id = f"{candidate_id}:load_bus:{demand_id}"

        nodes.extend(
            [
                _node(
                    candidate_id,
                    area_id,
                    feeder_bus_id,
                    "lv_feeder_bus",
                    LV_KV,
                    x,
                    y,
                    "phase3_9_generated_lv_feeder_bus",
                    "synthetic_lv_feeder_bus_not_observed_bus",
                    linked_demand_point_id=demand_id,
                ),
                _node(
                    candidate_id,
                    area_id,
                    pcc_node_id,
                    "service_pcc",
                    LV_KV,
                    x,
                    y,
                    "phase3_9_generated_service_pcc",
                    "synthetic_service_pcc_not_observed_connection",
                    linked_demand_point_id=demand_id,
                ),
                _node(
                    candidate_id,
                    area_id,
                    load_node_id,
                    "load_bus",
                    LV_KV,
                    x,
                    y,
                    "phase3_9_demand_point_load_bus",
                    "load_attachment_to_pseudo_or_real_demand_anchor",
                    linked_demand_point_id=demand_id,
                ),
            ]
        )

        lateral_end = min(len(group), lateral_start + max(1, max_points_per_lateral))
        downstream = group.iloc[order:lateral_end]
        line_length_km, used_route_distance = _line_length_km(
            previous_x,
            previous_y,
            x,
            y,
            previous_demand_id,
            demand_id,
            route_lookup,
            float(candidate.route_length_multiplier),
            settings,
        )
        line_edge, line_review = _line_edge(
            config,
            settings,
            candidate,
            area_id,
            f"{candidate_id}:edge:lv_line:{feeder_index:02d}:{order:04d}",
            previous_node,
            feeder_bus_id,
            previous_x,
            previous_y,
            x,
            y,
            line_length_km,
            float(downstream["estimated_p_kw"].sum()),
            float(downstream["estimated_q_kvar"].sum()),
            used_route_distance,
        )
        edges.append(line_edge)
        if line_review["review_required"]:
            line_review_count += 1

        service_edge, service_review = _service_edge(
            config,
            settings,
            candidate,
            area_id,
            f"{candidate_id}:edge:service:{order:04d}:{demand_id}",
            feeder_bus_id,
            pcc_node_id,
            x,
            y,
            float(row.estimated_p_kw),
            float(row.estimated_q_kvar),
            str(row.demand_type),
        )
        load_edge = _load_attachment_edge(
            candidate,
            area_id,
            f"{candidate_id}:edge:load_attachment:{order:04d}:{demand_id}",
            pcc_node_id,
            load_node_id,
            x,
            y,
            str(row.demand_type),
            bool(getattr(row, "review_required", False)) or service_review["review_required"],
            _join_reasons([_text(getattr(row, "review_reason", "")), service_review["review_reason"]]),
        )
        edges.extend([service_edge, load_edge])

    feeder_report = {
        "feeder_index": feeder_index,
        "demand_point_count": int(len(group)),
        "estimated_p_kw": feeder_p_kw,
        "estimated_q_kvar": feeder_q_kvar,
        "public_ev_count": int(group["demand_type"].eq("public_ev").sum()),
        "line_review_count": line_review_count,
    }
    return nodes, edges, feeder_report


def _candidate_feeder_assignments(
    feeder_clusters: pd.DataFrame,
    candidate_feeder_count: int,
) -> pd.DataFrame:
    frame = feeder_clusters.copy()
    frame = frame.sort_values(["feeder_index", "assigned_order", "demand_point_id"]).reset_index(drop=True)
    base_count = max(1, int(frame["feeder_index"].nunique()))
    if candidate_feeder_count == base_count:
        feeder_values = sorted(frame["feeder_index"].dropna().unique().tolist())
        mapping = {value: index for index, value in enumerate(feeder_values)}
        frame["candidate_feeder_index"] = frame["feeder_index"].map(mapping).fillna(0).astype(int)
    else:
        frame["_rank"] = range(len(frame))
        frame["candidate_feeder_index"] = (
            frame["_rank"] * candidate_feeder_count / max(1, len(frame))
        ).astype(int).clip(upper=candidate_feeder_count - 1)
    return frame


def _candidate_bool(candidate: Any, field: str) -> bool:
    value = getattr(candidate, field, False)
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _candidate_max_points_per_lateral(candidate: Any, settings: LVGeneratorSettings) -> int:
    override = getattr(candidate, "max_points_per_lateral_override", 0)
    try:
        parsed = int(float(override or 0))
    except Exception:
        parsed = 0
    return parsed if parsed > 0 else int(settings.max_points_per_lateral)


def _candidate_transformer_parallel_count(
    candidate: Any,
    required_kva: float,
    transformer: dict[str, Any],
    *,
    fallback_parallel: int,
) -> int:
    if not _candidate_bool(candidate, "reinforcement_study"):
        return max(1, int(fallback_parallel))
    target_loading_percent = float(getattr(candidate, "target_transformer_loading_percent", 80.0) or 80.0)
    target_loading_fraction = max(0.1, min(1.0, target_loading_percent / 100.0))
    transformer_kva = max(1.0, float(transformer.get("sn_mva", 1.0)) * 1000.0)
    multiplier = max(1.0, float(getattr(candidate, "transformer_parallel_multiplier", 1.0) or 1.0))
    required_parallel = int((float(required_kva) * multiplier) / (transformer_kva * target_loading_fraction) + 0.999)
    return max(1, int(fallback_parallel), required_parallel)


def _reinforcement_transformer_review(base_review: dict[str, Any], candidate: Any) -> dict[str, Any]:
    reasons = [
        base_review.get("review_reason", ""),
        "reinforcement_planning_parallel_transformer_equivalent_not_existing_grid_truth",
        str(getattr(candidate, "reinforcement_strategy", "") or ""),
    ]
    return {
        "review_required": True,
        "review_reason": _join_reasons(reasons),
    }


def _reinforcement_root_xy(
    group: pd.DataFrame,
    demand_points: gpd.GeoDataFrame,
    fallback_x: float,
    fallback_y: float,
) -> tuple[float, float]:
    if demand_points.empty or "demand_point_id" not in demand_points.columns:
        return fallback_x, fallback_y
    ids = set(group["demand_point_id"].dropna().astype(str))
    local = demand_points[demand_points["demand_point_id"].astype(str).isin(ids)].copy()
    if local.empty:
        return fallback_x, fallback_y
    x = pd.to_numeric(local.get("x"), errors="coerce").dropna()
    y = pd.to_numeric(local.get("y"), errors="coerce").dropna()
    if x.empty or y.empty:
        return fallback_x, fallback_y
    return float(x.mean()), float(y.mean())


def _node(
    topology_candidate_id: str,
    area_id: str,
    node_id: str,
    bus_role: str,
    vn_kv: float,
    x: float,
    y: float,
    source_class: str,
    truth_status: str,
    *,
    linked_asset_id: str | None = None,
    linked_demand_point_id: str | None = None,
) -> dict[str, Any]:
    return {
        "electrical_node_id": node_id,
        AREA_ID_COLUMN: area_id,
        "topology_candidate_id": topology_candidate_id,
        "bus_role": bus_role,
        "vn_kv": float(vn_kv),
        "x": float(x),
        "y": float(y),
        "geometry": Point(float(x), float(y)),
        "source_class": source_class,
        "truth_status": truth_status,
        "linked_asset_id": linked_asset_id,
        "linked_demand_point_id": linked_demand_point_id,
    }


def _transformer_edge(
    candidate_id: str,
    area_id: str,
    edge_id: str,
    from_node: str,
    to_node: str,
    from_vn_kv: float,
    to_vn_kv: float,
    transformer: dict[str, Any],
    candidate_type: str,
    transformer_review: dict[str, Any],
    transformer_parallel_count: int = 1,
    transformer_rating_source: str = "",
    source_class: str = "ukpn_anchor_with_catalogue_transformer_candidate",
    electrical_truth_status: str = "synthetic_transformer_metadata_at_observed_secondary_anchor",
) -> dict[str, Any]:
    if not validate_transformer_voltage_transition(from_vn_kv, to_vn_kv):
        raise ValueError("Transformer edge must represent an MV/LV voltage transition")
    return {
        "electrical_edge_id": edge_id,
        "topology_candidate_id": candidate_id,
        AREA_ID_COLUMN: area_id,
        "from_node_id": from_node,
        "to_node_id": to_node,
        "element_type": "transformer",
        "vn_kv": pd.NA,
        "from_vn_kv": float(from_vn_kv),
        "to_vn_kv": float(to_vn_kv),
        "length_km": 0.0,
        "r_ohm_per_km": pd.NA,
        "x_ohm_per_km": pd.NA,
        "max_i_ka": pd.NA,
        "transformer_type_id": transformer["transformer_type_id"],
        "transformer_parallel_count": max(1, int(transformer_parallel_count)),
        "transformer_rating_source": transformer_rating_source or transformer.get("rating_source", ""),
        "cable_type_id": pd.NA,
        "installation_type": "substation_transformer",
        "source_class": source_class,
        "route_truth_status": "not_routed_transformer_transition",
        "electrical_truth_status": electrical_truth_status,
        "candidate_type": candidate_type,
        "review_required": bool(transformer_review["review_required"]),
        "review_reason": transformer_review["review_reason"],
        "geometry": LineString(),
        "required_current_ka": pd.NA,
    }


def _switch_edge(
    candidate_id: str,
    area_id: str,
    edge_id: str,
    from_node: str,
    to_node: str,
    to_x: float,
    to_y: float,
    from_x: float,
    from_y: float,
    candidate_type: str,
) -> dict[str, Any]:
    assert_line_voltage(LV_KV, LV_KV)
    return {
        "electrical_edge_id": edge_id,
        "topology_candidate_id": candidate_id,
        AREA_ID_COLUMN: area_id,
        "from_node_id": from_node,
        "to_node_id": to_node,
        "element_type": "switch",
        "vn_kv": LV_KV,
        "from_vn_kv": LV_KV,
        "to_vn_kv": LV_KV,
        "length_km": 0.0,
        "r_ohm_per_km": 0.0,
        "x_ohm_per_km": 0.0,
        "max_i_ka": pd.NA,
        "transformer_type_id": pd.NA,
        "cable_type_id": pd.NA,
        "installation_type": "substation_lv_board",
        "source_class": "phase3_9_generated_lv_board_switch",
        "route_truth_status": "not_routed_switching_artifact",
        "electrical_truth_status": "synthetic_lv_switch_not_observed_asset",
        "candidate_type": candidate_type,
        "review_required": False,
        "review_reason": "",
        "geometry": LineString([(from_x, from_y), (to_x, to_y)]),
        "required_current_ka": pd.NA,
    }


def _line_edge(
    config: Phase39Config,
    settings: LVGeneratorSettings,
    candidate: Any,
    area_id: str,
    edge_id: str,
    from_node: str,
    to_node: str,
    from_x: float,
    from_y: float,
    to_x: float,
    to_y: float,
    length_km: float,
    downstream_p_kw: float,
    downstream_q_kvar: float,
    used_route_distance: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert_line_voltage(LV_KV, LV_KV)
    required_current = compute_three_phase_current_ka(downstream_p_kw, downstream_q_kvar, LV_KV)
    required_current *= float(candidate.cable_sizing_margin) * (1.0 + float(candidate.spare_capacity_target))
    cable, review = _safe_choose_lv_cable(
        required_current,
        length_km,
        settings.voltage_drop_limit_pu,
        config,
        p_kw=downstream_p_kw,
        q_kvar=downstream_q_kvar,
    )
    route_status = (
        "road_distance_matrix_route_prior_not_observed_cable_truth"
        if used_route_distance
        else "euclidean_route_fallback_not_observed_cable_truth"
    )
    return (
        {
            "electrical_edge_id": edge_id,
            "topology_candidate_id": candidate.topology_candidate_id,
            AREA_ID_COLUMN: area_id,
            "from_node_id": from_node,
            "to_node_id": to_node,
            "element_type": "line",
            "vn_kv": LV_KV,
            "from_vn_kv": LV_KV,
            "to_vn_kv": LV_KV,
            "length_km": length_km,
            "r_ohm_per_km": cable["r_ohm_per_km"],
            "x_ohm_per_km": cable["x_ohm_per_km"],
            "max_i_ka": cable.get("max_i_ka_derated", cable["max_i_ka"]),
            "transformer_type_id": pd.NA,
            "cable_type_id": cable["cable_type_id"],
            "installation_type": cable["installation_type"],
            "source_class": "phase3_9_generated_lv_feeder_line",
            "route_truth_status": route_status,
            "electrical_truth_status": "synthetic_lv_line_not_observed_ukpn_cable",
            "candidate_type": candidate.candidate_type,
            "review_required": review["review_required"],
            "review_reason": review["review_reason"],
            "geometry": LineString([(from_x, from_y), (to_x, to_y)]),
            "required_current_ka": required_current,
        },
        review,
    )


def _service_edge(
    config: Phase39Config,
    settings: LVGeneratorSettings,
    candidate: Any,
    area_id: str,
    edge_id: str,
    from_node: str,
    to_node: str,
    x: float,
    y: float,
    p_kw: float,
    q_kvar: float,
    demand_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert_line_voltage(LV_KV, LV_KV)
    required_current = compute_three_phase_current_ka(p_kw, q_kvar, LV_KV)
    required_current *= float(candidate.cable_sizing_margin) * (1.0 + float(candidate.spare_capacity_target))
    review_reasons = []
    if demand_type == "public_ev" and p_kw >= settings.large_public_ev_mv_threshold_kw:
        review_reasons.append("large_public_ev_site_defaulted_to_lv_service_pending_dedicated_transformer_rule")
    cable, cable_review = _safe_choose_lv_cable(
        required_current,
        settings.service_length_km,
        settings.voltage_drop_limit_pu,
        config,
        p_kw=p_kw,
        q_kvar=q_kvar,
    )
    if cable_review["review_required"]:
        review_reasons.append(cable_review["review_reason"])
    review = {
        "review_required": bool(review_reasons),
        "review_reason": _join_reasons(review_reasons),
    }
    return (
        {
            "electrical_edge_id": edge_id,
            "topology_candidate_id": candidate.topology_candidate_id,
            AREA_ID_COLUMN: area_id,
            "from_node_id": from_node,
            "to_node_id": to_node,
            "element_type": "service",
            "vn_kv": LV_KV,
            "from_vn_kv": LV_KV,
            "to_vn_kv": LV_KV,
            "length_km": settings.service_length_km,
            "r_ohm_per_km": cable["r_ohm_per_km"],
            "x_ohm_per_km": cable["x_ohm_per_km"],
            "max_i_ka": cable.get("max_i_ka_derated", cable["max_i_ka"]),
            "transformer_type_id": pd.NA,
            "cable_type_id": cable["cable_type_id"],
            "installation_type": cable["installation_type"],
            "source_class": "phase3_9_generated_lv_service_pcc",
            "route_truth_status": "service_connection_synthetic_not_observed_cable_truth",
            "electrical_truth_status": "synthetic_service_connection_not_observed_ukpn_service",
            "candidate_type": candidate.candidate_type,
            "review_required": review["review_required"],
            "review_reason": review["review_reason"],
            "geometry": LineString([(x, y), (x, y)]),
            "required_current_ka": required_current,
        },
        review,
    )


def _load_attachment_edge(
    candidate: Any,
    area_id: str,
    edge_id: str,
    from_node: str,
    to_node: str,
    x: float,
    y: float,
    demand_type: str,
    review_required: bool,
    review_reason: str,
) -> dict[str, Any]:
    assert_line_voltage(LV_KV, LV_KV)
    return {
        "electrical_edge_id": edge_id,
        "topology_candidate_id": candidate.topology_candidate_id,
        AREA_ID_COLUMN: area_id,
        "from_node_id": from_node,
        "to_node_id": to_node,
        "element_type": "service",
        "vn_kv": LV_KV,
        "from_vn_kv": LV_KV,
        "to_vn_kv": LV_KV,
        "length_km": 0.0,
        "r_ohm_per_km": 0.0,
        "x_ohm_per_km": 0.0,
        "max_i_ka": pd.NA,
        "transformer_type_id": pd.NA,
        "cable_type_id": pd.NA,
        "installation_type": "load_attachment",
        "source_class": f"phase3_9_load_attachment_{demand_type}",
        "route_truth_status": "not_routed_load_attachment",
        "electrical_truth_status": "synthetic_load_attachment_not_observed_service_connection",
        "candidate_type": candidate.candidate_type,
        "review_required": bool(review_required),
        "review_reason": review_reason,
        "geometry": LineString([(x, y), (x, y)]),
        "required_current_ka": pd.NA,
    }


def _safe_choose_lv_cable(
    required_current_ka: float,
    length_km: float,
    voltage_drop_limit: float,
    config: Phase39Config,
    *,
    p_kw: float | None = None,
    q_kvar: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        cable = choose_lv_cable(
            required_current_ka,
            length_km,
            voltage_drop_limit,
            config,
            p_kw=p_kw,
            q_kvar=q_kvar,
        )
        return cable, {"review_required": False, "review_reason": ""}
    except ValueError:
        cables = load_cable_catalogue(config.equipment_catalogues["uk_lv_cable_catalogue"].path, voltage_class="LV")
        cable = sorted(cables, key=lambda item: item["max_i_ka"])[-1].copy()
        return cable, {
            "review_required": True,
            "review_reason": "lv_cable_catalogue_capacity_or_voltage_drop_shortfall_largest_assumption_used",
        }



def _safe_choose_transformer(
    required_kva: float,
    available_onan_kva: float | None,
    config: Phase39Config,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        transformer = choose_transformer(required_kva, available_onan_kva, config)
        return transformer, {"review_required": False, "review_reason": ""}
    except ValueError:
        transformers = load_transformer_catalogue(config.equipment_catalogues["transformer_catalogue"].path)
        transformer = sorted(transformers, key=lambda item: item["sn_mva"])[-1].copy()
        return transformer, {
            "review_required": True,
            "review_reason": "transformer_catalogue_capacity_shortfall_largest_assumption_used",
        }


def _line_length_km(
    from_x: float,
    from_y: float,
    to_x: float,
    to_y: float,
    from_demand_id: str | None,
    to_demand_id: str,
    route_lookup: dict[tuple[str, str], float],
    route_length_multiplier: float,
    settings: LVGeneratorSettings,
) -> tuple[float, bool]:
    used_route = False
    if from_demand_id and (from_demand_id, to_demand_id) in route_lookup:
        length_m = route_lookup[(from_demand_id, to_demand_id)]
        used_route = True
    else:
        length_m = sqrt((from_x - to_x) ** 2 + (from_y - to_y) ** 2)
    length_km = max(settings.minimum_line_length_km, length_m * route_length_multiplier / 1000.0)
    return float(length_km), used_route


def _build_route_lookup(routes: pd.DataFrame) -> dict[tuple[str, str], float]:
    if routes.empty:
        return {}
    lookup: dict[tuple[str, str], float] = {}
    for row in routes.itertuples(index=False):
        from_id = str(row.from_demand_point_id)
        to_id = str(row.to_demand_point_id)
        distance = float(row.route_distance_m)
        lookup[(from_id, to_id)] = distance
        lookup[(to_id, from_id)] = distance
    return lookup


def _validate_generated_edges(edges: gpd.GeoDataFrame) -> None:
    if edges.empty:
        return
    for row in edges.itertuples(index=False):
        element_type = str(row.element_type)
        if element_type in {"line", "service", "switch"}:
            assert_line_voltage(row.from_vn_kv, row.to_vn_kv)
            if float(row.from_vn_kv) != LV_KV or float(row.to_vn_kv) != LV_KV:
                raise ValueError(f"LV feeder/service edge is not 0.4 kV: {row.electrical_edge_id}")
        elif element_type == "transformer":
            if not validate_transformer_voltage_transition(row.from_vn_kv, row.to_vn_kv):
                raise ValueError(f"Invalid transformer transition: {row.electrical_edge_id}")
            if pd.isna(row.transformer_type_id):
                raise ValueError(f"Transformer edge missing transformer_type_id: {row.electrical_edge_id}")
        else:
            raise ValueError(f"Unexpected element_type: {element_type}")
        for column in ("source_class", "route_truth_status", "electrical_truth_status", "installation_type"):
            if pd.isna(getattr(row, column)) or str(getattr(row, column)) == "":
                raise ValueError(f"Edge {row.electrical_edge_id} missing {column}")


def _build_report(
    candidates: pd.DataFrame,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    area_reports: list[dict[str, Any]],
    snapshot_dir: Path,
) -> dict[str, Any]:
    edge_counts = edges["element_type"].value_counts().sort_index().to_dict() if not edges.empty else {}
    return {
        "phase": "3.9",
        "artifact": "lv_feeder_topology_candidates",
        "snapshot_dir": str(snapshot_dir),
        "candidate_count": int(len(candidates)),
        "area_count": int(candidates[AREA_ID_COLUMN].nunique()) if not candidates.empty else 0,
        "node_count": int(len(nodes)),
        "edge_count": int(len(edges)),
        "edge_counts_by_type": {str(key): int(value) for key, value in edge_counts.items()},
        "line_voltage_rule_failures": int(_mixed_voltage_line_count(edges)),
        "review_required_edge_count": int(edges["review_required"].sum()) if not edges.empty else 0,
        "candidate_types": sorted(candidates["candidate_type"].unique().tolist()) if not candidates.empty else [],
        "areas": area_reports,
    }


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Topology Candidate Report",
        "",
        f"Candidates: {report['candidate_count']}",
        f"Areas: {report['area_count']}",
        f"Electrical nodes: {report['node_count']}",
        f"Electrical edges: {report['edge_count']}",
        f"Mixed-voltage line failures: {report['line_voltage_rule_failures']}",
        f"Review-required edges: {report['review_required_edge_count']}",
        "",
        "## Edge Counts By Type",
        "",
    ]
    for key, value in report["edge_counts_by_type"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Candidate Areas", ""])
    rows = [
        {
            "secondary_area_id": area[AREA_ID_COLUMN],
            "candidate_type": area["candidate_type"],
            "feeder_count": area["feeder_count"],
            "demand_point_count": area["demand_point_count"],
            "transformer_type_id": area["transformer_type_id"],
        }
        for area in report["areas"]
    ]
    lines.extend(_markdown_table(rows[:100]))
    lines.append("")
    return "\n".join(lines)


def _mixed_voltage_line_count(edges: gpd.GeoDataFrame) -> int:
    if edges.empty:
        return 0
    mask = edges["element_type"].isin(["line", "service", "switch"]) & (
        pd.to_numeric(edges["from_vn_kv"], errors="coerce")
        != pd.to_numeric(edges["to_vn_kv"], errors="coerce")
    )
    return int(mask.sum())


def _load_settings(config: Phase39Config) -> LVGeneratorSettings:
    raw = {}
    if config.config_path.exists():
        import yaml

        loaded = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
        raw = loaded.get("lv_feeder_generator", {}) or {}
    return LVGeneratorSettings(
        voltage_drop_limit_pu=float(raw.get("voltage_drop_limit_pu", 0.08)),
        service_length_km=float(raw.get("service_length_km", 0.005)),
        transformer_root_offset_m=float(raw.get("transformer_root_offset_m", 2.0)),
        minimum_line_length_km=float(raw.get("minimum_line_length_km", 0.001)),
        large_public_ev_mv_threshold_kw=float(raw.get("large_public_ev_mv_threshold_kw", 1000.0)),
        default_mv_kv=float(raw.get("default_mv_kv", DEFAULT_MV_KV)),
        max_points_per_lateral=int(raw.get("max_points_per_lateral", 8)),
    )


def _load_containers(value: gpd.GeoDataFrame | pd.DataFrame | str | Path) -> gpd.GeoDataFrame:
    if isinstance(value, (str, Path)):
        gdf = gpd.read_parquet(value)
    elif isinstance(value, gpd.GeoDataFrame):
        gdf = value.copy()
    else:
        gdf = gpd.GeoDataFrame(value.copy(), geometry="area_geometry", crs="EPSG:27700")
    if "area_geometry" in gdf.columns:
        gdf = gdf.set_geometry("area_geometry")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


def _load_demand_points(value: gpd.GeoDataFrame | pd.DataFrame | str | Path) -> gpd.GeoDataFrame:
    if isinstance(value, (str, Path)):
        gdf = gpd.read_parquet(value)
    elif isinstance(value, gpd.GeoDataFrame):
        gdf = value.copy()
    else:
        gdf = gpd.GeoDataFrame(value.copy(), geometry="geometry", crs="EPSG:27700")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


def _load_feeder_clusters(value: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(value, (str, Path)):
        return pd.read_parquet(value)
    return value.copy()


def _load_route_matrix(value: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(value, (str, Path)):
        path = Path(value)
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return value.copy()


def _resolve_snapshot_dir(config: Phase39Config, snapshot_dir: str | Path | None) -> Path:
    if snapshot_dir:
        return Path(snapshot_dir)
    if config.latest_snapshot_path.exists():
        latest = json.loads(config.latest_snapshot_path.read_text(encoding="utf-8"))
        root = Path(latest.get("topology_root", ""))
        if root.exists():
            return root
    snapshots = sorted(path for path in config.snapshot_root.glob("snapshot=*") if path.is_dir())
    if snapshots:
        return snapshots[-1]
    raise FileNotFoundError("No Phase 3.9 snapshot found. Run the Phase 3.9 skeleton CLI first.")


def _secondary_site_xy(area: pd.Series) -> tuple[float, float]:
    x = _num(area.get("secondary_site_x"))
    y = _num(area.get("secondary_site_y"))
    if x is not None and y is not None:
        return x, y
    if getattr(area, "geometry", None) is not None:
        centroid = area.geometry.centroid
        return float(centroid.x), float(centroid.y)
    geom = area.get("area_geometry")
    if geom is not None:
        centroid = geom.centroid
        return float(centroid.x), float(centroid.y)
    return 0.0, 0.0


def _root_xy(
    tx_x: float,
    tx_y: float,
    feeder_index: int,
    feeder_count: int,
    settings: LVGeneratorSettings,
) -> tuple[float, float]:
    angle = 2.0 * pi * feeder_index / max(1, feeder_count)
    return (
        tx_x + cos(angle) * settings.transformer_root_offset_m,
        tx_y + sin(angle) * settings.transformer_root_offset_m,
    )


def _demand_xy(row: Any, demand: Any) -> tuple[float, float]:
    x = _num(getattr(row, "x", None))
    y = _num(getattr(row, "y", None))
    if x is not None and y is not None:
        return x, y
    if demand is not None:
        if _num(getattr(demand, "x", None)) is not None and _num(getattr(demand, "y", None)) is not None:
            return float(demand.x), float(demand.y)
        if getattr(demand, "geometry", None) is not None:
            return float(demand.geometry.x), float(demand.geometry.y)
    return 0.0, 0.0


def _num(value: Any) -> float | None:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(parsed) else float(parsed)


def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _join_reasons(values: list[Any]) -> str:
    return ";".join(str(value) for value in values if value is not None and str(value) != "")


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No rows."]
    columns = list(rows[0].keys())
    table = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        table.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return table


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _node_columns() -> list[str]:
    return [
        "electrical_node_id",
        AREA_ID_COLUMN,
        "topology_candidate_id",
        "bus_role",
        "vn_kv",
        "x",
        "y",
        "geometry",
        "source_class",
        "truth_status",
        "linked_asset_id",
        "linked_demand_point_id",
    ]


def _edge_columns() -> list[str]:
    return [
        "electrical_edge_id",
        "topology_candidate_id",
        AREA_ID_COLUMN,
        "from_node_id",
        "to_node_id",
        "element_type",
        "vn_kv",
        "from_vn_kv",
        "to_vn_kv",
        "length_km",
        "r_ohm_per_km",
        "x_ohm_per_km",
        "max_i_ka",
        "transformer_type_id",
        "transformer_parallel_count",
        "transformer_rating_source",
        "cable_type_id",
        "installation_type",
        "source_class",
        "route_truth_status",
        "electrical_truth_status",
        "candidate_type",
        "review_required",
        "review_reason",
        "geometry",
        "required_current_ka",
    ]
