"""Cluster Phase 3.9 LV demand points into brownfield-like feeders.

The clustering here is intentionally representative rather than perfectly
optimised. It uses current/baseline demand, real demand anchors, and road-route
distance where available, but it does not design feeders for all future Phase 4
EV stress.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import ceil
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from src.phase3_9.config import Phase39Config


OUTPUT_PARQUET = "feeder_clusters.parquet"
REPORT_JSON = "feeder_clustering_report.json"
REPORT_MD = "feeder_clustering_report.md"
AREA_ID_COLUMN = "secondary_area_id"


@dataclass(frozen=True)
class FeederClusteringSettings:
    """Configurable Phase 3.9 feeder clustering parameters."""

    random_seed: int = 3909
    pilot_area_limit: int = 5
    max_customers_per_feeder: int = 120
    max_feeder_kw: float = 250.0
    max_public_ev_points_per_feeder: int = 12
    spatial_spread_minimum: int = 1
    spatial_spread_feeder_distance_m: float = 450.0
    max_feeders_per_area: int = 12
    public_ev_baseline_coincidence: float = 0.35
    depot_baseline_coincidence: float = 0.50
    public_ev_weight_multiplier: float = 2.5
    depot_weight_multiplier: float = 3.0
    route_penalty: float = 1.15
    euclidean_fallback_penalty: float = 1.30
    uneven_load_tolerance: float = 0.35
    max_cluster_imbalance_threshold: float = 1.75
    balance_penalty_multiplier: float = 600.0
    brownfield_imperfection_factor: float = 0.08


def build_feeder_clusters(
    config: Phase39Config,
    secondary_area_containers: gpd.GeoDataFrame | pd.DataFrame | str | Path | None = None,
    demand_points: gpd.GeoDataFrame | pd.DataFrame | str | Path | None = None,
    route_distance_matrix: pd.DataFrame | str | Path | None = None,
    *,
    snapshot_dir: str | Path | None = None,
    selected_area_ids: list[str] | None = None,
    max_areas: int | None = None,
) -> pd.DataFrame:
    """Build and persist feeder-cluster assignments for selected pilot areas."""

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
    routes = _load_route_matrix(
        route_distance_matrix
        if route_distance_matrix is not None
        else target_dir / "route_distance_matrix.parquet"
    )

    area_ids = _select_area_ids(containers, demands, routes, settings, selected_area_ids, max_areas)
    assignments = []
    reports = []
    for area_id in area_ids:
        area = containers[containers[AREA_ID_COLUMN].astype(str).eq(area_id)]
        if area.empty:
            continue
        area_demands = demands[demands[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
        if area_demands.empty:
            continue
        area_routes = routes[routes[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
        area_assignments, area_report = _cluster_area(area.iloc[0], area_demands, area_routes, settings)
        assignments.append(area_assignments)
        reports.append(area_report)

    result = pd.concat(assignments, ignore_index=True) if assignments else pd.DataFrame(columns=_output_columns())
    result = result.reindex(columns=_output_columns())
    target_dir.mkdir(parents=True, exist_ok=True)
    result.to_parquet(target_dir / OUTPUT_PARQUET)

    report = _build_report(result, reports, target_dir, settings)
    _write_json(target_dir / REPORT_JSON, report)
    (target_dir / REPORT_MD).write_text(_render_markdown_report(report), encoding="utf-8")
    return result


def _cluster_area(
    area: pd.Series,
    demand_points: gpd.GeoDataFrame,
    routes: pd.DataFrame,
    settings: FeederClusteringSettings,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    area_id = str(area[AREA_ID_COLUMN])
    prepared = _prepare_demand_points(demand_points, settings)
    feeder_count, components, feeder_review_reason = _decide_feeder_count(area, prepared, settings)
    feeder_count = max(1, min(feeder_count, len(prepared)))
    distance_lookup = _build_distance_lookup(routes)
    route_available = bool(distance_lookup)
    method = (
        "road_distance_seeded_greedy_brownfield_load_balanced"
        if route_available
        else "euclidean_seeded_greedy_brownfield_load_balanced"
    )

    seed_ids = _choose_seed_points(prepared, feeder_count, distance_lookup, settings)
    feeder_loads = {index: 0.0 for index in range(feeder_count)}
    feeder_ev_counts = {index: 0 for index in range(feeder_count)}
    public_ev_total = int(prepared["demand_type"].eq("public_ev").sum())
    target_public_ev_per_feeder = public_ev_total / feeder_count if feeder_count else 0.0
    cluster_rows = []
    target_weight = max(float(prepared["cluster_weight"].sum()) / feeder_count, 1e-9)
    sorted_points = prepared.assign(
        _priority=prepared["demand_type"].map(_demand_priority).fillna(0),
        _jitter=prepared["demand_point_id"].map(lambda value: _stable_unit_interval(settings.random_seed, value, "assign")),
    ).sort_values(["_priority", "cluster_weight", "_jitter", "demand_point_id"], ascending=[False, False, True, True])

    for order, point in enumerate(sorted_points.itertuples(index=False)):
        feeder_index, used_fallback = _choose_feeder_for_point(
            point,
            seed_ids,
            prepared,
            feeder_loads,
            feeder_ev_counts,
            target_weight,
            target_public_ev_per_feeder,
            distance_lookup,
            route_available,
            settings,
        )
        feeder_loads[feeder_index] += float(point.cluster_weight)
        if str(point.demand_type) == "public_ev":
            feeder_ev_counts[feeder_index] += 1
        cluster_rows.append(
            _assignment_row(
                area_id,
                point,
                feeder_index,
                order,
                method,
                route_available,
                used_fallback,
                feeder_review_reason,
            )
        )

    clustered = pd.DataFrame(cluster_rows)
    clustered = _mark_imbalance_review(clustered, target_weight, feeder_review_reason, settings)
    feeder_report = _area_report(area, clustered, feeder_count, components, method, route_available, settings)
    return clustered, feeder_report


def _prepare_demand_points(
    demand_points: gpd.GeoDataFrame,
    settings: FeederClusteringSettings,
) -> gpd.GeoDataFrame:
    prepared = demand_points.copy()
    for column in (
        "p_base_kw",
        "q_base_kvar",
        "p_ev_capacity_kw",
        "q_ev_capacity_kvar",
        "estimated_customer_count",
        "uprn_count",
    ):
        if column not in prepared.columns:
            prepared[column] = 0.0
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce").fillna(0.0).clip(lower=0.0)
    prepared["x"] = pd.to_numeric(prepared.get("x"), errors="coerce")
    prepared["y"] = pd.to_numeric(prepared.get("y"), errors="coerce")
    missing_xy = prepared["x"].isna() | prepared["y"].isna()
    if missing_xy.any() and isinstance(prepared, gpd.GeoDataFrame):
        prepared.loc[missing_xy, "x"] = prepared.loc[missing_xy].geometry.x
        prepared.loc[missing_xy, "y"] = prepared.loc[missing_xy].geometry.y

    ev_coincidence = prepared["demand_type"].map(
        lambda value: settings.depot_baseline_coincidence
        if str(value) == "depot"
        else settings.public_ev_baseline_coincidence
    )
    prepared["estimated_p_kw"] = prepared["p_base_kw"] + prepared["p_ev_capacity_kw"] * ev_coincidence
    prepared["estimated_q_kvar"] = prepared["q_base_kvar"] + prepared["q_ev_capacity_kvar"] * ev_coincidence
    multiplier = prepared["demand_type"].map(
        lambda value: settings.depot_weight_multiplier
        if str(value) == "depot"
        else settings.public_ev_weight_multiplier
        if str(value) == "public_ev"
        else 1.0
    )
    customer_proxy = prepared["estimated_customer_count"].where(
        prepared["estimated_customer_count"].gt(0),
        prepared["uprn_count"],
    )
    prepared["customer_proxy"] = customer_proxy.fillna(0.0).clip(lower=0.0)
    prepared["cluster_weight"] = (
        prepared["estimated_p_kw"].clip(lower=0.05) * multiplier
        + prepared["customer_proxy"].clip(lower=0.0) * 0.05
    )
    return prepared


def _decide_feeder_count(
    area: pd.Series,
    demand_points: gpd.GeoDataFrame,
    settings: FeederClusteringSettings,
) -> tuple[int, dict[str, int | float], str]:
    customer_count = _positive_value(area.get("customer_count"))
    if customer_count <= 0:
        customer_count = float(demand_points["customer_proxy"].sum())
    baseline_peak_kw = float(demand_points["estimated_p_kw"].sum())
    public_ev_count = int(max(_positive_value(area.get("public_ev_count")), demand_points["demand_type"].eq("public_ev").sum()))
    spread_minimum = _spatial_spread_minimum(demand_points, settings)
    by_customers = ceil(customer_count / settings.max_customers_per_feeder) if customer_count > 0 else 1
    by_kw = ceil(baseline_peak_kw / settings.max_feeder_kw) if baseline_peak_kw > 0 else 1
    by_ev = ceil(public_ev_count / settings.max_public_ev_points_per_feeder) if public_ev_count > 0 else 1
    raw_count = max(by_customers, by_kw, by_ev, spread_minimum, 1)
    capped_count = min(raw_count, settings.max_feeders_per_area)
    review_reason = ""
    if capped_count < raw_count:
        review_reason = "feeder_count_capped_by_config"
    components = {
        "by_customers": int(by_customers),
        "by_kw": int(by_kw),
        "by_public_ev": int(by_ev),
        "spatial_spread_minimum": int(spread_minimum),
        "raw_feeder_count": int(raw_count),
        "feeder_count": int(capped_count),
        "customer_count": float(customer_count),
        "coincident_baseline_peak_kw": float(baseline_peak_kw),
        "public_ev_count": int(public_ev_count),
    }
    return int(capped_count), components, review_reason


def _spatial_spread_minimum(
    demand_points: gpd.GeoDataFrame,
    settings: FeederClusteringSettings,
) -> int:
    if demand_points.empty:
        return max(1, settings.spatial_spread_minimum)
    x_span = float(demand_points["x"].max() - demand_points["x"].min())
    y_span = float(demand_points["y"].max() - demand_points["y"].min())
    diagonal = (x_span**2 + y_span**2) ** 0.5
    if settings.spatial_spread_feeder_distance_m <= 0:
        return max(1, settings.spatial_spread_minimum)
    by_spread = ceil(diagonal / settings.spatial_spread_feeder_distance_m)
    return max(1, settings.spatial_spread_minimum, by_spread)


def _choose_seed_points(
    demand_points: gpd.GeoDataFrame,
    feeder_count: int,
    distance_lookup: dict[tuple[str, str], float],
    settings: FeederClusteringSettings,
) -> list[str]:
    ordered = demand_points.sort_values(["cluster_weight", "demand_point_id"], ascending=[False, True])
    seed_ids = [str(ordered.iloc[0]["demand_point_id"])]
    while len(seed_ids) < feeder_count:
        best_id = None
        best_score = float("-inf")
        for row in demand_points.itertuples(index=False):
            point_id = str(row.demand_point_id)
            if point_id in seed_ids:
                continue
            min_distance = min(
                _distance_between(point_id, seed_id, demand_points, distance_lookup, settings, for_seed=True)
                for seed_id in seed_ids
            )
            jitter = _stable_unit_interval(settings.random_seed, point_id, "seed")
            score = min_distance * (1.0 + settings.brownfield_imperfection_factor * jitter) + float(row.cluster_weight)
            if score > best_score or (score == best_score and (best_id is None or point_id < best_id)):
                best_score = score
                best_id = point_id
        if best_id is None:
            break
        seed_ids.append(best_id)
    return seed_ids


def _choose_feeder_for_point(
    point: Any,
    seed_ids: list[str],
    demand_points: gpd.GeoDataFrame,
    feeder_loads: dict[int, float],
    feeder_ev_counts: dict[int, int],
    target_weight: float,
    target_public_ev_per_feeder: float,
    distance_lookup: dict[tuple[str, str], float],
    route_available: bool,
    settings: FeederClusteringSettings,
) -> tuple[int, bool]:
    best_index = 0
    best_score = float("inf")
    used_any_fallback = False
    for feeder_index, seed_id in enumerate(seed_ids):
        distance, used_fallback = _distance_between(
            str(point.demand_point_id),
            seed_id,
            demand_points,
            distance_lookup,
            settings,
            return_fallback=True,
        )
        projected_load = feeder_loads[feeder_index] + float(point.cluster_weight)
        allowed_soft = target_weight * (1.0 + settings.uneven_load_tolerance)
        overload_ratio = max(0.0, projected_load - allowed_soft) / max(target_weight, 1e-9)
        load_penalty = overload_ratio * settings.balance_penalty_multiplier
        ev_penalty = 0.0
        if str(point.demand_type) == "public_ev":
            projected_ev = feeder_ev_counts[feeder_index] + 1
            allowed_ev = max(
                float(settings.max_public_ev_points_per_feeder),
                target_public_ev_per_feeder * (1.0 + settings.uneven_load_tolerance),
            )
            ev_penalty = max(0.0, projected_ev - allowed_ev) * settings.balance_penalty_multiplier
        brownfield_jitter = (
            _stable_unit_interval(settings.random_seed, str(point.demand_point_id), str(feeder_index))
            * settings.brownfield_imperfection_factor
            * max(distance, 1.0)
        )
        score = distance + load_penalty + ev_penalty + brownfield_jitter
        if score < best_score:
            best_score = score
            best_index = feeder_index
        used_any_fallback = used_any_fallback or (used_fallback and route_available)
    return best_index, used_any_fallback


def _assignment_row(
    area_id: str,
    point: Any,
    feeder_index: int,
    assigned_order: int,
    method: str,
    route_available: bool,
    used_fallback: bool,
    feeder_review_reason: str,
) -> dict[str, Any]:
    review_reasons = []
    if bool(getattr(point, "review_required", False)):
        review_reasons.append(str(getattr(point, "review_reason", "")) or "source_demand_point_review_required")
    if used_fallback:
        review_reasons.append("route_distance_missing_euclidean_fallback_used")
    if feeder_review_reason:
        review_reasons.append(feeder_review_reason)
    return {
        "feeder_cluster_id": f"phase3_9_feeder_cluster:{area_id}:{feeder_index:02d}",
        AREA_ID_COLUMN: area_id,
        "feeder_index": int(feeder_index),
        "demand_point_id": str(point.demand_point_id),
        "demand_type": str(point.demand_type),
        "cluster_method": method if route_available else "euclidean_seeded_greedy_brownfield_load_balanced",
        "cluster_weight": float(point.cluster_weight),
        "estimated_p_kw": float(point.estimated_p_kw),
        "estimated_q_kvar": float(point.estimated_q_kvar),
        "assigned_order": int(assigned_order),
        "review_required": bool(review_reasons),
        "review_reason": ";".join(reason for reason in review_reasons if reason),
        "customer_proxy": float(point.customer_proxy),
        "source_class": "phase3_9_generated_feeder_cluster_assignment",
        "truth_status": "synthetic_brownfield_like_feeder_group_not_observed_cable_truth",
    }


def _mark_imbalance_review(
    clustered: pd.DataFrame,
    target_weight: float,
    feeder_review_reason: str,
    settings: FeederClusteringSettings,
) -> pd.DataFrame:
    if clustered.empty:
        return clustered
    load_by_feeder = clustered.groupby("feeder_index")["cluster_weight"].sum()
    imbalance = load_by_feeder / max(target_weight, 1e-9)
    bad_feeders = set(imbalance[imbalance.gt(settings.max_cluster_imbalance_threshold)].index.tolist())
    if not bad_feeders:
        return clustered
    clustered = clustered.copy()
    mask = clustered["feeder_index"].isin(bad_feeders)
    reason = "cluster_imbalance_exceeds_configured_threshold"
    if feeder_review_reason:
        reason = f"{reason};{feeder_review_reason}"
    clustered.loc[mask, "review_required"] = True
    clustered.loc[mask, "review_reason"] = clustered.loc[mask, "review_reason"].map(
        lambda value: f"{value};{reason}" if value else reason
    )
    return clustered


def _build_distance_lookup(routes: pd.DataFrame) -> dict[tuple[str, str], float]:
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


def _distance_between(
    from_id: str,
    to_id: str,
    demand_points: gpd.GeoDataFrame,
    distance_lookup: dict[tuple[str, str], float],
    settings: FeederClusteringSettings,
    *,
    for_seed: bool = False,
    return_fallback: bool = False,
) -> float | tuple[float, bool]:
    if from_id == to_id:
        return (0.0, False) if return_fallback else 0.0
    if (from_id, to_id) in distance_lookup:
        distance = distance_lookup[(from_id, to_id)] * settings.route_penalty
        return (distance, False) if return_fallback else distance
    points = demand_points.set_index("demand_point_id")
    from_point = points.loc[from_id]
    to_point = points.loc[to_id]
    distance = ((float(from_point.x) - float(to_point.x)) ** 2 + (float(from_point.y) - float(to_point.y)) ** 2) ** 0.5
    if not for_seed:
        distance *= settings.euclidean_fallback_penalty
    return (distance, True) if return_fallback else distance


def _area_report(
    area: pd.Series,
    clustered: pd.DataFrame,
    feeder_count: int,
    components: dict[str, Any],
    method: str,
    route_available: bool,
    settings: FeederClusteringSettings,
) -> dict[str, Any]:
    load_rows = []
    grouped = clustered.groupby(["feeder_cluster_id", "feeder_index"], as_index=False).agg(
        demand_point_count=("demand_point_id", "count"),
        estimated_p_kw=("estimated_p_kw", "sum"),
        estimated_q_kvar=("estimated_q_kvar", "sum"),
        cluster_weight=("cluster_weight", "sum"),
        public_ev_count=("demand_type", lambda values: int((values == "public_ev").sum())),
        depot_count=("demand_type", lambda values: int((values == "depot").sum())),
        customer_proxy=("customer_proxy", "sum"),
        review_required_count=("review_required", "sum"),
    )
    for record in grouped.sort_values("feeder_index").to_dict(orient="records"):
        load_rows.append({key: _json_safe(value) for key, value in record.items()})
    target_weight = max(float(clustered["cluster_weight"].sum()) / feeder_count, 1e-9)
    max_imbalance = float(grouped["cluster_weight"].max() / target_weight) if not grouped.empty else 0.0
    return {
        AREA_ID_COLUMN: str(area[AREA_ID_COLUMN]),
        "feeder_count": int(feeder_count),
        "feeder_count_components": {key: _json_safe(value) for key, value in components.items()},
        "cluster_method": method,
        "route_distance_available": route_available,
        "demand_point_count": int(len(clustered)),
        "max_cluster_imbalance": max_imbalance,
        "max_cluster_imbalance_threshold": settings.max_cluster_imbalance_threshold,
        "review_required_count": int(clustered["review_required"].sum()),
        "feeders": load_rows,
    }


def _build_report(
    clusters: pd.DataFrame,
    area_reports: list[dict[str, Any]],
    snapshot_dir: Path,
    settings: FeederClusteringSettings,
) -> dict[str, Any]:
    return {
        "phase": "3.9",
        "artifact": "feeder_clusters",
        "snapshot_dir": str(snapshot_dir),
        "row_count": int(len(clusters)),
        "area_count": int(len(area_reports)),
        "random_seed": int(settings.random_seed),
        "cluster_methods": sorted(clusters["cluster_method"].dropna().unique().tolist()) if not clusters.empty else [],
        "review_required_count": int(clusters["review_required"].sum()) if not clusters.empty else 0,
        "areas": area_reports,
    }


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Feeder Clustering Report",
        "",
        f"Rows: {report['row_count']}",
        f"Areas: {report['area_count']}",
        f"Deterministic seed: {report['random_seed']}",
        f"Review required rows: {report['review_required_count']}",
        "",
        "## Feeder Counts",
        "",
    ]
    count_rows = [
        {
            "secondary_area_id": area[AREA_ID_COLUMN],
            "feeder_count": area["feeder_count"],
            "demand_point_count": area["demand_point_count"],
            "review_required_count": area["review_required_count"],
            "max_cluster_imbalance": round(area["max_cluster_imbalance"], 3),
        }
        for area in report["areas"]
    ]
    lines.extend(_markdown_table(count_rows))
    lines.extend(["", "## Load Per Feeder", ""])
    feeder_rows = []
    for area in report["areas"]:
        for feeder in area["feeders"]:
            feeder_rows.append(
                {
                    "secondary_area_id": area[AREA_ID_COLUMN],
                    "feeder_index": feeder["feeder_index"],
                    "estimated_p_kw": round(float(feeder["estimated_p_kw"]), 3),
                    "public_ev_count": feeder["public_ev_count"],
                    "customer_proxy": round(float(feeder["customer_proxy"]), 3),
                    "demand_point_count": feeder["demand_point_count"],
                }
            )
    lines.extend(_markdown_table(feeder_rows[:100]))
    lines.append("")
    return "\n".join(lines)


def _load_settings(config: Phase39Config) -> FeederClusteringSettings:
    raw = {}
    if config.config_path.exists():
        import yaml

        loaded = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
        raw = loaded.get("feeder_clustering", {}) or {}
    return FeederClusteringSettings(
        random_seed=int(raw.get("random_seed", 3909)),
        pilot_area_limit=int(raw.get("pilot_area_limit", 5)),
        max_customers_per_feeder=int(raw.get("max_customers_per_feeder", 120)),
        max_feeder_kw=float(raw.get("max_feeder_kw", 250.0)),
        max_public_ev_points_per_feeder=int(raw.get("max_public_ev_points_per_feeder", 12)),
        spatial_spread_minimum=int(raw.get("spatial_spread_minimum", 1)),
        spatial_spread_feeder_distance_m=float(raw.get("spatial_spread_feeder_distance_m", 450.0)),
        max_feeders_per_area=int(raw.get("max_feeders_per_area", 12)),
        public_ev_baseline_coincidence=float(raw.get("public_ev_baseline_coincidence", 0.35)),
        depot_baseline_coincidence=float(raw.get("depot_baseline_coincidence", 0.50)),
        public_ev_weight_multiplier=float(raw.get("public_ev_weight_multiplier", 2.5)),
        depot_weight_multiplier=float(raw.get("depot_weight_multiplier", 3.0)),
        route_penalty=float(raw.get("route_penalty", 1.15)),
        euclidean_fallback_penalty=float(raw.get("euclidean_fallback_penalty", 1.30)),
        uneven_load_tolerance=float(raw.get("uneven_load_tolerance", 0.35)),
        max_cluster_imbalance_threshold=float(raw.get("max_cluster_imbalance_threshold", 1.75)),
        balance_penalty_multiplier=float(raw.get("balance_penalty_multiplier", 600.0)),
        brownfield_imperfection_factor=float(raw.get("brownfield_imperfection_factor", 0.08)),
    )


def _select_area_ids(
    containers: gpd.GeoDataFrame,
    demand_points: gpd.GeoDataFrame,
    routes: pd.DataFrame,
    settings: FeederClusteringSettings,
    selected_area_ids: list[str] | None,
    max_areas: int | None,
) -> list[str]:
    if selected_area_ids:
        return [str(value) for value in selected_area_ids]
    if not routes.empty and AREA_ID_COLUMN in routes.columns:
        area_ids = sorted(routes[AREA_ID_COLUMN].dropna().astype(str).unique().tolist())
    else:
        counts = demand_points.groupby(AREA_ID_COLUMN).agg(
            demand_point_count=("demand_point_id", "count"),
            ev_kw=("p_ev_capacity_kw", "sum"),
        )
        ranked = containers.merge(counts, on=AREA_ID_COLUMN, how="left")
        for column in ("public_ev_count", "ev_kw", "demand_point_count"):
            if column not in ranked.columns:
                ranked[column] = 0
            ranked[column] = pd.to_numeric(ranked[column], errors="coerce").fillna(0)
        area_ids = ranked.sort_values(
            ["public_ev_count", "ev_kw", "demand_point_count", AREA_ID_COLUMN],
            ascending=[False, False, False, True],
        )[AREA_ID_COLUMN].astype(str).tolist()
    limit = max_areas if max_areas is not None else settings.pilot_area_limit
    return area_ids[:limit] if limit and limit > 0 else area_ids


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


def _output_columns() -> list[str]:
    return [
        "feeder_cluster_id",
        AREA_ID_COLUMN,
        "feeder_index",
        "demand_point_id",
        "demand_type",
        "cluster_method",
        "cluster_weight",
        "estimated_p_kw",
        "estimated_q_kvar",
        "assigned_order",
        "review_required",
        "review_reason",
        "customer_proxy",
        "source_class",
        "truth_status",
    ]


def _demand_priority(value: Any) -> int:
    mapping = {
        "depot": 4,
        "public_ev": 3,
        "residual_area_load": 2,
        "commercial_cluster": 1,
        "mixed_building_cluster": 1,
        "residential_cluster": 0,
    }
    return mapping.get(str(value), 0)


def _positive_value(value: Any) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return 0.0
    return max(0.0, float(parsed))


def _stable_unit_interval(seed: int, *parts: Any) -> float:
    text = "|".join([str(seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return int(digest, 16) / float(16**16 - 1)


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


def _json_safe(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value
