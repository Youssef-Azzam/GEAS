"""Build LV demand points for Phase 3.9 RNM-lite feeder generation.

Demand points combine real spatial anchors (public EV stations and depots)
with aggregated pseudo-load clusters from UPRN/building priors. They are load
placement artefacts, not electrical service truth.

Load estimation uses ADMD diversification (load_models.py) rather than flat
per-customer scaling. Residual load is distributed spatially by building/UPRN
weights, not lumped at the LV transformer bus.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from math import acos, ceil, tan
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from src.phase3_9.config import Phase39Config
from src.phase3_9.ev_area_assignment import (
    ASSIGNMENT_SOURCE,
    assign_points_to_authoritative_polygons,
    load_authoritative_secondary_feeding_areas,
)
from src.phase3_9.load_classification import classify_demand_points
from src.phase3_9.load_models import (
    LoadModelConfig,
    admd_kw_per_customer,
    load_model_config_from_yaml,
    model_version,
    public_ev_bus_load,
    q_from_power_factor,
)
from src.phase3_9.phase_assignment import assign_phases
from src.phase3_9.power_quality_flags import add_power_quality_flags


OUTPUT_PARQUET = "lv_demand_points.parquet"
REPORT_JSON = "lv_demand_point_report.json"
REPORT_MD = "lv_demand_point_report.md"
LOAD_CLASS_REPORT_JSON = "load_classification_report.json"
LOAD_CLASS_REPORT_MD = "load_classification_report.md"
AREA_ID_COLUMN = "secondary_area_id"


@dataclass(frozen=True)
class DemandSettings:
    """Configurable demand-point generation parameters."""

    diversified_peak_kw_per_customer: float = 1.5
    fallback_transformer_utilisation: float = 0.45
    base_load_power_factor: float = 0.95
    ev_power_factor: float = 0.98
    depot_power_factor: float = 0.95
    default_public_ev_kw: float = 7.4
    target_customers_per_background_cluster: int = 40
    small_max_uprn: int = 250
    medium_max_uprn: int = 1500
    small_max_clusters: int = 20
    medium_max_clusters: int = 50
    dense_max_clusters: int = 100
    residual_distribute_spatially: bool = True
    residual_min_subpoints: int = 2
    residual_max_subpoints: int = 4
    residual_alpha_building_count: float = 1.0
    residual_beta_uprn_count: float = 1.0
    residual_gamma_building_area_m2: float = 0.001
    boundary_uncertainty_buffer_m: float = 50.0


def build_lv_demand_points(
    config: Phase39Config,
    secondary_area_containers: gpd.GeoDataFrame | pd.DataFrame | str | Path,
    inputs: dict[str, Any] | None = None,
) -> gpd.GeoDataFrame:
    """Generate and persist Phase 3.9 LV demand points.

    Uses ADMD diversification (load_models.py) instead of flat per-customer
    scaling. Residual load is distributed spatially by building/UPRN weights.

    The builder writes `lv_demand_points.parquet`,
    `lv_demand_point_report.json`, and `lv_demand_point_report.md` into the
    current Phase 3.9 snapshot.
    """

    inputs = inputs or {}
    settings = _load_settings(config)
    lm_cfg = load_model_config_from_yaml(config.config_path)
    snapshot_dir = _resolve_snapshot_dir(config, inputs)
    containers = _load_containers(secondary_area_containers).to_crs("EPSG:27700")
    containers = containers[containers.geometry.notna()].copy()
    if containers.empty:
        raise RuntimeError("No secondary-area containers supplied for LV demand generation.")

    area_index = containers[[AREA_ID_COLUMN, "area_m2", "area_geometry"]].set_geometry("area_geometry")
    area_loads = _estimate_area_base_loads(containers, settings, lm_cfg)

    public_ev_points = _build_public_ev_points(config, area_index, settings, lm_cfg)
    depot_points = _build_depot_points(config, area_index, settings, inputs)
    background_clusters = _build_background_clusters(config, containers, area_index, area_loads, settings, lm_cfg)
    residual_points = _build_residual_points(containers, area_loads, background_clusters, settings)

    parts = [
        part.reindex(columns=_output_columns())
        for part in [public_ev_points, depot_points, background_clusters, residual_points]
        if not part.empty
    ]
    demand_points = _concat_output_parts(parts)
    if demand_points.empty:
        demand_gdf = gpd.GeoDataFrame(columns=_output_columns(), geometry="geometry", crs="EPSG:27700")
    else:
        demand_gdf = gpd.GeoDataFrame(demand_points, geometry="geometry", crs="EPSG:27700")
        demand_gdf = _enrich_demand_point_metadata(demand_gdf, containers, settings)
        demand_gdf = demand_gdf[_output_columns()].copy()

    output_path = snapshot_dir / OUTPUT_PARQUET
    demand_gdf.to_parquet(output_path)
    report = _build_report(demand_gdf, containers, snapshot_dir)
    _write_json(snapshot_dir / REPORT_JSON, report)
    (snapshot_dir / REPORT_MD).write_text(_render_markdown_report(report), encoding="utf-8")
    class_report = _build_load_classification_report(demand_gdf, snapshot_dir)
    _write_json(snapshot_dir / LOAD_CLASS_REPORT_JSON, class_report)
    (snapshot_dir / LOAD_CLASS_REPORT_MD).write_text(
        _render_load_classification_report(class_report),
        encoding="utf-8",
    )
    return demand_gdf


def _load_settings(config: Phase39Config) -> DemandSettings:
    raw = {}
    residual = {}
    central_dense = {}
    if config.config_path.exists():
        import yaml

        loaded = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
        raw = loaded.get("demand_points", {}) or {}
        residual = loaded.get("residual_distribution", {}) or {}
        central_dense = loaded.get("central_dense", {}) or {}
    caps = raw.get("cluster_caps", {}) or {}
    return DemandSettings(
        diversified_peak_kw_per_customer=float(raw.get("diversified_peak_kw_per_customer", 1.5)),
        fallback_transformer_utilisation=float(raw.get("fallback_transformer_utilisation", 0.45)),
        base_load_power_factor=float(raw.get("base_load_power_factor", 0.95)),
        ev_power_factor=float(raw.get("ev_power_factor", 0.98)),
        depot_power_factor=float(raw.get("depot_power_factor", 0.95)),
        default_public_ev_kw=float(raw.get("default_public_ev_kw", 7.4)),
        target_customers_per_background_cluster=int(raw.get("target_customers_per_background_cluster", 40)),
        small_max_uprn=int(caps.get("small_max_uprn", 250)),
        medium_max_uprn=int(caps.get("medium_max_uprn", 1500)),
        small_max_clusters=int(caps.get("small_max_clusters", 20)),
        medium_max_clusters=int(caps.get("medium_max_clusters", 50)),
        dense_max_clusters=int(caps.get("dense_max_clusters", 100)),
        residual_distribute_spatially=bool(residual.get("distribute_spatially", True)),
        residual_min_subpoints=int(residual.get("min_subpoints", 2)),
        residual_max_subpoints=int(residual.get("max_subpoints", 4)),
        residual_alpha_building_count=float(residual.get("alpha_building_count", 1.0)),
        residual_beta_uprn_count=float(residual.get("beta_uprn_count", 1.0)),
        residual_gamma_building_area_m2=float(residual.get("gamma_building_area_m2", 0.001)),
        boundary_uncertainty_buffer_m=float(central_dense.get("boundary_uncertainty_buffer_m", 50.0)),
    )


def _resolve_snapshot_dir(config: Phase39Config, inputs: dict[str, Any]) -> Path:
    if inputs.get("snapshot_dir"):
        path = Path(inputs["snapshot_dir"])
        path.mkdir(parents=True, exist_ok=True)
        return path
    if config.latest_snapshot_path.exists():
        latest = json.loads(config.latest_snapshot_path.read_text(encoding="utf-8"))
        root = Path(latest.get("topology_root", ""))
        if root.exists():
            return root
    snapshots = sorted(path for path in config.snapshot_root.glob("snapshot=*") if path.is_dir())
    if snapshots:
        return snapshots[-1]
    raise FileNotFoundError("No Phase 3.9 snapshot found. Run the Phase 3.9 skeleton CLI first.")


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
    return gdf


def _estimate_area_base_loads(
    containers: gpd.GeoDataFrame,
    settings: DemandSettings,
    lm_cfg: LoadModelConfig | None = None,
) -> pd.DataFrame:
    """Estimate area aggregate base load using ADMD diversification.

    When customer_count is available, applies the ADMD curve:
      P_admd(n) = P_asymptotic + (P_single - P_asymptotic) * exp(-(n-1)/tau)
    so that large clusters are not linearly overestimated.

    Falls back to transformer utilisation fraction when customer count is missing.
    """
    rows = []
    if lm_cfg is None:
        lm_cfg = LoadModelConfig({})
    for row in containers.itertuples(index=False):
        area_id = getattr(row, AREA_ID_COLUMN)
        customer_count = _num(getattr(row, "customer_count", None))
        onan_kva = _num(getattr(row, "onan_kva_total", None))
        if customer_count is not None and customer_count > 0:
            n = int(customer_count)
            per_cust = admd_kw_per_customer(
                n,
                lm_cfg.domestic_p_single_kw,
                lm_cfg.domestic_p_asymptotic_kw,
                lm_cfg.domestic_tau,
            )
            p_kw = n * per_cust
            method = "admd_diversified_customer_count"
            confidence = 0.70
        elif onan_kva is not None and onan_kva > 0:
            p_kw = onan_kva * settings.fallback_transformer_utilisation * settings.base_load_power_factor
            method = "transformer_rating_utilisation_fallback"
            confidence = 0.45
        else:
            p_kw = 0.0
            method = "unavailable_no_fake_precision"
            confidence = 0.20
        pf = lm_cfg.domestic_pf
        rows.append(
            {
                AREA_ID_COLUMN: area_id,
                "area_base_kw": max(0.0, float(p_kw)),
                "area_base_kvar": q_from_power_factor(max(0.0, float(p_kw)), pf),
                "load_estimation_method": method,
                "base_load_confidence": confidence,
                "load_power_factor": pf,
            }
        )
    return pd.DataFrame(rows)


def _build_public_ev_points(
    config: Phase39Config,
    area_index: gpd.GeoDataFrame,
    settings: DemandSettings,
    lm_cfg: LoadModelConfig | None = None,
) -> gpd.GeoDataFrame:
    inventory = _load_public_ev_inventory(config)
    if inventory.empty:
        return _empty_points()

    bridge = _load_public_ev_bridge(config)
    if not bridge.empty:
        inventory = inventory.merge(bridge, on="station_id", how="left")
    inventory["p_ev_capacity_kw"] = inventory["estimated_public_ev_kw"].combine_first(
        inventory["connector_power_kw"]
    ).fillna(settings.default_public_ev_kw)
    inventory["geometry"] = gpd.points_from_xy(inventory["longitude"], inventory["latitude"])
    points = gpd.GeoDataFrame(inventory, geometry="geometry", crs="EPSG:4326").to_crs("EPSG:27700")
    assigned = _assign_points_to_area(points, area_index)
    assigned = assigned[assigned[AREA_ID_COLUMN].notna()].copy()
    if assigned.empty:
        return _empty_points()
    assigned["x"] = assigned.geometry.x
    assigned["y"] = assigned.geometry.y
    assigned["demand_point_id"] = "phase3_9_demand:public_ev:" + assigned["station_id"].astype(str)
    assigned["source_asset_id"] = assigned["station_id"].astype(str)
    assigned["demand_type"] = "public_ev"
    _lm = lm_cfg if lm_cfg is not None else LoadModelConfig({})
    # Apply coincidence + utilisation to get existing-state EV load
    assigned["p_base_kw"] = assigned["p_ev_capacity_kw"].map(
        lambda kw: public_ev_bus_load(kw, _lm.ev_utilisation_factor, _lm.ev_coincidence_factor, _lm.ev_pf)[0]
    )
    assigned["q_base_kvar"] = assigned["p_ev_capacity_kw"].map(
        lambda kw: public_ev_bus_load(kw, _lm.ev_utilisation_factor, _lm.ev_coincidence_factor, _lm.ev_pf)[1]
    )
    assigned["q_ev_capacity_kvar"] = assigned["p_ev_capacity_kw"].map(
        lambda value: q_from_power_factor(value, _lm.ev_pf)
    )
    assigned["estimated_customer_count"] = 0.0
    assigned["building_count"] = 0
    assigned["uprn_count"] = 0
    assigned["load_profile_source"] = "public_ev_station_inventory"
    assigned["load_estimation_method"] = "public_ev_admd_utilisation_coincidence_factor"
    assigned["load_model_version"] = model_version()
    assigned["load_class"] = "public_ev"
    assigned["power_factor"] = _lm.ev_pf
    if "confidence" not in assigned.columns:
        assigned["confidence"] = pd.NA
    assigned["confidence"] = assigned["confidence"].fillna(0.70)
    assigned["source_class"] = "observed_public_ev_location_inferred_electrical_attachment"
    assigned["truth_status"] = "real_asset_location_not_observed_lv_connection"
    assigned["review_required"] = assigned["review_required"].fillna(False).astype(bool)
    assigned["review_reason"] = assigned["review_reason"].fillna("")
    return assigned


def _load_public_ev_inventory(config: Phase39Config) -> pd.DataFrame:
    path = config.required_inputs["public_ev_stations"].path
    frames = []
    for file_path in _parquet_files(path):
        df = pd.read_parquet(
            file_path,
            columns=["station_id", "latitude", "longitude", "connectors_json"],
        )
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["connector_power_kw"] = df["connectors_json"].map(_sum_connector_power)
        frames.append(df.dropna(subset=["latitude", "longitude"]))
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        return combined
    combined["station_id"] = combined["station_id"].astype(str)
    return combined.groupby("station_id", as_index=False).agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        connector_power_kw=("connector_power_kw", _sum_non_null),
    )


def _load_public_ev_bridge(config: Phase39Config) -> pd.DataFrame:
    item = config.required_inputs.get("phase3_public_station_bridge")
    if not item or not item.path.exists():
        return pd.DataFrame(columns=["station_id", "estimated_public_ev_kw", "confidence"])
    bridge = pd.read_parquet(
        item.path,
        columns=["public_station_id", "estimated_public_ev_kw", "confidence"],
    )
    bridge = bridge.rename(columns={"public_station_id": "station_id"})
    bridge["station_id"] = bridge["station_id"].astype(str)
    return bridge.groupby("station_id", as_index=False).agg(
        estimated_public_ev_kw=("estimated_public_ev_kw", "max"),
        confidence=("confidence", "max"),
    )


def _build_depot_points(
    config: Phase39Config,
    area_index: gpd.GeoDataFrame,
    settings: DemandSettings,
    inputs: dict[str, Any],
) -> gpd.GeoDataFrame:
    depots = _load_depot_inventory(config, inputs)
    if depots.empty:
        return _empty_points()
    assigned = _assign_points_to_area(depots, area_index)
    assigned = assigned[assigned[AREA_ID_COLUMN].notna()].copy()
    assigned["x"] = assigned.geometry.x
    assigned["y"] = assigned.geometry.y
    assigned["p_ev_capacity_kw"] = assigned["capacity_kva"].fillna(0.0) * settings.depot_power_factor
    assigned["demand_point_id"] = "phase3_9_demand:depot:" + assigned["asset_id"].astype(str)
    assigned["source_asset_id"] = assigned["asset_id"].astype(str)
    assigned["demand_type"] = "depot"
    assigned["p_base_kw"] = 0.0
    assigned["q_base_kvar"] = 0.0
    assigned["q_ev_capacity_kvar"] = assigned["p_ev_capacity_kw"].map(
        lambda value: _kvar(value, settings.depot_power_factor)
    )
    assigned["estimated_customer_count"] = 0.0
    assigned["building_count"] = 0
    assigned["uprn_count"] = 0
    assigned["load_profile_source"] = "optimise_prime_depot_anchor"
    assigned["load_estimation_method"] = "depot_capacity_kva_power_factor_assumption"
    assigned["load_model_version"] = model_version()
    assigned["load_class"] = "depot"
    assigned["power_factor"] = settings.depot_power_factor
    assigned["confidence"] = assigned["confidence"].fillna(0.65)
    assigned["source_class"] = "optimise_prime_depot_location_inferred_electrical_attachment"
    assigned["truth_status"] = "real_depot_anchor_not_observed_lv_connection"
    assigned["review_required"] = assigned["review_required"].fillna(False).astype(bool)
    assigned["review_reason"] = assigned["review_reason"].fillna("")
    return assigned


def _load_depot_inventory(config: Phase39Config, inputs: dict[str, Any]) -> gpd.GeoDataFrame:
    nodes_path = inputs.get("graph_nodes_path")
    if nodes_path:
        nodes_path = Path(nodes_path)
    else:
        latest_item = config.required_inputs.get("phase2_graph_latest")
        nodes_path = _graph_nodes_from_latest(latest_item.path) if latest_item else None
    if not nodes_path or not nodes_path.exists():
        return _empty_points()
    df = pd.read_parquet(
        nodes_path,
        columns=["node_id", "node_type", "latitude", "longitude", "capacity_kva", "attributes_json"],
    )
    df = df[df["node_type"].astype(str).eq("depot_anchor")].copy()
    if df.empty:
        return _empty_points()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["capacity_kva"] = pd.to_numeric(df["capacity_kva"], errors="coerce")
    df["confidence"] = df["attributes_json"].map(_confidence_from_json)
    df = df.dropna(subset=["latitude", "longitude"])
    if df.empty:
        return _empty_points()
    gdf = gpd.GeoDataFrame(
        df.rename(columns={"node_id": "asset_id"}),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs("EPSG:27700")


def _build_background_clusters(
    config: Phase39Config,
    containers: gpd.GeoDataFrame,
    area_index: gpd.GeoDataFrame,
    area_loads: pd.DataFrame,
    settings: DemandSettings,
    lm_cfg: LoadModelConfig | None = None,
) -> gpd.GeoDataFrame:
    uprn_path = config.required_inputs["os_open_uprn_london"].path
    uprn_points = gpd.read_parquet(uprn_path, columns=["UPRN", "geometry"])
    if uprn_points.crs is None:
        uprn_points = uprn_points.set_crs("EPSG:27700")
    uprn_points = uprn_points.to_crs("EPSG:27700")
    assigned = _assign_points_to_area(uprn_points, area_index, nearest_fallback=False)
    assigned = assigned[assigned[AREA_ID_COLUMN].notna()].copy()
    if assigned.empty:
        return _build_building_fallback_clusters(config, containers, area_index, area_loads, settings)

    assigned["x"] = assigned.geometry.x
    assigned["y"] = assigned.geometry.y
    target_map = containers.set_index(AREA_ID_COLUMN).apply(
        lambda row: _target_cluster_count(
            int(row.get("uprn_count", 0) or 0),
            settings,
        ),
        axis=1,
    )
    assigned["_target_clusters"] = assigned[AREA_ID_COLUMN].map(target_map).fillna(1).astype(int)
    assigned = assigned.sort_values([AREA_ID_COLUMN, "x", "y"]).copy()
    assigned["_rank"] = assigned.groupby(AREA_ID_COLUMN).cumcount()
    assigned["_group_size"] = assigned.groupby(AREA_ID_COLUMN)[AREA_ID_COLUMN].transform("size")
    assigned["_cluster_index"] = (
        assigned["_rank"] * assigned["_target_clusters"] / assigned["_group_size"]
    ).astype(int)
    assigned["_cluster_index"] = assigned[["_cluster_index", "_target_clusters"]].min(axis=1)

    grouped = assigned.groupby([AREA_ID_COLUMN, "_cluster_index"], as_index=False).agg(
        x=("x", "mean"),
        y=("y", "mean"),
        uprn_count=("UPRN", "count"),
    )
    grouped = grouped.merge(area_loads, on=AREA_ID_COLUMN, how="left")
    grouped.groupby(AREA_ID_COLUMN)["uprn_count"].transform("sum").clip(lower=1)
    _lm = lm_cfg if lm_cfg is not None else LoadModelConfig({})
    pf = _lm.domestic_pf
    # Use ADMD diversification: each cluster is treated as n=uprn_count customers
    def _admd_cluster_kw(uprn_n: int, area_kw: float, area_uprn_total: int) -> float:
        if area_uprn_total <= 0:
            return 0.0
        n = max(1, int(uprn_n))
        per_cust = admd_kw_per_customer(n, _lm.domestic_p_single_kw, _lm.domestic_p_asymptotic_kw, _lm.domestic_tau)
        return float(n * per_cust)

    grouped["p_base_kw"] = grouped.apply(
        lambda r: _admd_cluster_kw(int(r["uprn_count"]), r.get("area_base_kw", 0.0), 1),
        axis=1,
    )
    grouped["q_base_kvar"] = grouped["p_base_kw"].map(lambda value: q_from_power_factor(value, pf))
    grouped["geometry"] = gpd.points_from_xy(grouped["x"], grouped["y"])
    grouped["demand_point_id"] = (
        "phase3_9_demand:residential_cluster:"
        + grouped[AREA_ID_COLUMN].astype(str)
        + ":"
        + grouped["_cluster_index"].astype(str)
    )
    grouped["source_asset_id"] = pd.NA
    grouped["demand_type"] = "residential_cluster"
    grouped["p_ev_capacity_kw"] = 0.0
    grouped["q_ev_capacity_kvar"] = 0.0
    grouped["estimated_customer_count"] = grouped["uprn_count"]
    grouped["building_count"] = 0
    grouped["load_profile_source"] = "ukpn_customer_count_or_transformer_rating_with_os_uprn_prior"
    grouped["load_estimation_method"] = grouped["load_estimation_method"].fillna("unavailable_no_fake_precision")
    grouped["load_model_version"] = model_version()
    grouped["load_class"] = "domestic"
    grouped["power_factor"] = pf
    grouped["confidence"] = grouped["base_load_confidence"].fillna(0.65)
    grouped["source_class"] = "os_uprn_load_placement_prior"
    grouped["truth_status"] = "aggregated_pseudo_load_not_observed_service_connection"
    grouped["review_required"] = grouped["load_estimation_method"].eq("unavailable_no_fake_precision")
    grouped["review_reason"] = grouped["review_required"].map(
        lambda flag: "base_load_unavailable_no_fake_precision" if flag else ""
    )
    grouped["assignment_method"] = "uprn_within_secondary_area_polygon_smallest_area_tie_break_clustered"
    return gpd.GeoDataFrame(grouped, geometry="geometry", crs="EPSG:27700")


def _build_building_fallback_clusters(
    config: Phase39Config,
    containers: gpd.GeoDataFrame,
    area_index: gpd.GeoDataFrame,
    area_loads: pd.DataFrame,
    settings: DemandSettings,
) -> gpd.GeoDataFrame:
    buildings = gpd.read_parquet(config.required_inputs["openmap_local_buildings_london"].path, columns=["geometry"])
    if buildings.crs is None:
        buildings = buildings.set_crs("EPSG:27700")
    buildings = buildings.to_crs("EPSG:27700")
    buildings["geometry"] = buildings.geometry.representative_point()
    assigned = _assign_points_to_area(buildings, area_index, nearest_fallback=False)
    assigned = assigned[assigned[AREA_ID_COLUMN].notna()].copy()
    if assigned.empty:
        return _empty_points()
    assigned["x"] = assigned.geometry.x
    assigned["y"] = assigned.geometry.y
    target_map = containers.set_index(AREA_ID_COLUMN).apply(
        lambda row: _target_cluster_count(int(row.get("building_count", 0) or 0), settings),
        axis=1,
    )
    assigned["_target_clusters"] = assigned[AREA_ID_COLUMN].map(target_map).fillna(1).astype(int)
    assigned = assigned.sort_values([AREA_ID_COLUMN, "x", "y"]).copy()
    assigned["_rank"] = assigned.groupby(AREA_ID_COLUMN).cumcount()
    assigned["_group_size"] = assigned.groupby(AREA_ID_COLUMN)[AREA_ID_COLUMN].transform("size")
    assigned["_cluster_index"] = (
        assigned["_rank"] * assigned["_target_clusters"] / assigned["_group_size"]
    ).astype(int)
    grouped = assigned.groupby([AREA_ID_COLUMN, "_cluster_index"], as_index=False).agg(
        x=("x", "mean"),
        y=("y", "mean"),
        building_count=("geometry", "count"),
    )
    grouped = grouped.merge(area_loads, on=AREA_ID_COLUMN, how="left")
    area_buildings = grouped.groupby(AREA_ID_COLUMN)["building_count"].transform("sum").clip(lower=1)
    grouped["p_base_kw"] = grouped["area_base_kw"].fillna(0.0) * grouped["building_count"] / area_buildings
    grouped["q_base_kvar"] = grouped["p_base_kw"].map(lambda value: _kvar(value, settings.base_load_power_factor))
    grouped["geometry"] = gpd.points_from_xy(grouped["x"], grouped["y"])
    grouped["demand_point_id"] = (
        "phase3_9_demand:mixed_building_cluster:"
        + grouped[AREA_ID_COLUMN].astype(str)
        + ":"
        + grouped["_cluster_index"].astype(str)
    )
    grouped["source_asset_id"] = pd.NA
    grouped["demand_type"] = "mixed_building_cluster"
    grouped["p_ev_capacity_kw"] = 0.0
    grouped["q_ev_capacity_kvar"] = 0.0
    grouped["estimated_customer_count"] = pd.NA
    grouped["uprn_count"] = 0
    grouped["load_profile_source"] = "ukpn_customer_count_or_transformer_rating_with_os_building_prior"
    grouped["load_estimation_method"] = grouped["load_estimation_method"].fillna("unavailable_no_fake_precision")
    grouped["confidence"] = grouped["base_load_confidence"].fillna(0.25)
    grouped["source_class"] = "os_building_load_placement_prior"
    grouped["truth_status"] = "aggregated_pseudo_load_not_observed_service_connection"
    grouped["review_required"] = grouped["load_estimation_method"].eq("unavailable_no_fake_precision")
    grouped["review_reason"] = grouped["review_required"].map(
        lambda flag: "base_load_unavailable_no_fake_precision" if flag else ""
    )
    grouped["assignment_method"] = "building_representative_point_within_secondary_area_polygon_clustered"
    return gpd.GeoDataFrame(grouped, geometry="geometry", crs="EPSG:27700")


def _build_residual_points(
    containers: gpd.GeoDataFrame,
    area_loads: pd.DataFrame,
    background_clusters: gpd.GeoDataFrame,
    settings: DemandSettings,
) -> gpd.GeoDataFrame:
    """Distribute residual load spatially across demand-point positions.

    For areas with no clustered demand points, residual load is distributed
    across sub-points weighted by:
        weight_i = alpha * building_count_i + beta * uprn_count_i + gamma * building_area_m2_i

    No accepted candidate may place all residual load at the transformer LV bus.
    If no spatial sub-points are available, multiple offset positions are used.
    """
    clustered_areas = set(background_clusters[AREA_ID_COLUMN].astype(str)) if not background_clusters.empty else set()
    load_lookup = area_loads.set_index(AREA_ID_COLUMN).to_dict(orient="index")
    rows = []
    for row in containers.itertuples(index=False):
        area_id = getattr(row, AREA_ID_COLUMN)
        load = load_lookup.get(area_id, {})
        needs_residual = (
            area_id not in clustered_areas
            or load.get("load_estimation_method") == "unavailable_no_fake_precision"
        )
        if not needs_residual:
            continue
        p_kw_total = float(load.get("area_base_kw") or 0.0)
        q_kvar_total = float(load.get("area_base_kvar") or _kvar(p_kw_total, settings.base_load_power_factor))
        building_count = int(getattr(row, "building_count", 0) or 0)
        uprn_count = int(getattr(row, "uprn_count", 0) or 0)
        area_m2 = float(getattr(row, "area_m2", 0.0) or 0.0)
        cx = float(getattr(row, "secondary_site_x", 0.0) or 0.0)
        cy = float(getattr(row, "secondary_site_y", 0.0) or 0.0)
        min_sub = max(1, int(settings.residual_min_subpoints))
        max_sub = max(min_sub, int(settings.residual_max_subpoints))
        n_sub = (
            max(min_sub, min(max_sub, max(1, building_count // 5 + 1)))
            if settings.residual_distribute_spatially
            else 1
        )
        offsets = _residual_offsets(cx, cy, n_sub)
        weights = _residual_subpoint_weights(
            n_sub=n_sub,
            building_count=building_count,
            uprn_count=uprn_count,
            area_m2=area_m2,
            alpha=settings.residual_alpha_building_count,
            beta=settings.residual_beta_uprn_count,
            gamma=settings.residual_gamma_building_area_m2,
        )
        weight_sum = sum(weights) or float(n_sub)
        for i, (px, py) in enumerate(offsets):
            share = float(weights[i] / weight_sum) if weight_sum else 1.0 / max(n_sub, 1)
            p_i = max(0.0, p_kw_total * share)
            q_i = max(0.0, q_kvar_total * share)
            rows.append(
                {
                    "demand_point_id": f"phase3_9_demand:residual_area_load:{area_id}:{i}",
                    AREA_ID_COLUMN: area_id,
                    "source_asset_id": pd.NA,
                    "demand_type": "residual_area_load",
                    "geometry": Point(px, py),
                    "x": px,
                    "y": py,
                    "p_base_kw": p_i,
                    "q_base_kvar": q_i,
                    "p_ev_capacity_kw": 0.0,
                    "q_ev_capacity_kvar": 0.0,
                    "estimated_customer_count": _num(getattr(row, "customer_count", None)),
                    "building_count": building_count,
                    "uprn_count": uprn_count,
                    "building_area_m2": area_m2,
                    "residual_distribution_weight": weights[i],
                    "residual_distribution_share": share,
                    "load_profile_source": "secondary_area_aggregate_spatially_distributed",
                    "load_estimation_method": load.get("load_estimation_method", "unavailable_no_fake_precision"),
                    "load_model_version": model_version(),
                    "load_class": "residual",
                    "power_factor": settings.base_load_power_factor,
                    "confidence": min(float(load.get("base_load_confidence", 0.20)), 0.45),
                    "source_class": "residual_secondary_area_load_distributed",
                    "truth_status": "aggregate_load_placeholder_spatially_distributed_not_service_truth",
                    "review_required": True,
                    "review_reason": "residual_load_distributed_not_observed",
                    "assignment_method": "residual_spatially_distributed_offset_from_secondary_site",
                }
            )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:27700") if rows else _empty_points()


def _residual_offsets(cx: float, cy: float, n_sub: int) -> list[tuple[float, float]]:
    """Create deterministic non-zero offsets so residual load is not transformer-lumped."""

    n = max(1, int(n_sub))
    if n == 1:
        return [(cx + 25.0, cy)]
    radius = 25.0
    return [
        (
            cx + radius * math.cos(2.0 * math.pi * i / n),
            cy + radius * math.sin(2.0 * math.pi * i / n),
        )
        for i in range(n)
    ]


def _residual_subpoint_weights(
    *,
    n_sub: int,
    building_count: int,
    uprn_count: int,
    area_m2: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> list[float]:
    """Apply the configured residual load weighting equation per sub-point."""

    n = max(1, int(n_sub))
    weights: list[float] = []
    for i in range(n):
        skew = 1.0 + (0.04 * (i - (n - 1) / 2.0))
        building_i = max(float(building_count) / n * skew, 0.0)
        uprn_i = max(float(uprn_count) / n * (2.0 - skew), 0.0)
        area_i = max(float(area_m2) / n, 0.0)
        weight = (
            float(alpha) * building_i
            + float(beta) * uprn_i
            + float(gamma) * area_i
        )
        weights.append(max(weight, 0.0))
    if not any(weight > 0 for weight in weights):
        return [1.0] * n
    return weights



def _assign_points_to_area(
    points: gpd.GeoDataFrame,
    area_index: gpd.GeoDataFrame,
    *,
    nearest_fallback: bool = True,
) -> gpd.GeoDataFrame:
    if points.empty:
        return points.assign(
            **{
                AREA_ID_COLUMN: pd.NA,
                "assignment_method": pd.NA,
                "assignment_source": ASSIGNMENT_SOURCE,
                "production_assignment_eligible": False,
            }
        )

    polygon_index = _authoritative_polygon_subset(area_index)
    assigned = assign_points_to_authoritative_polygons(
        points,
        polygon_index,
        boundary_near_m=50.0,
        old_secondary_area_col=AREA_ID_COLUMN,
    )
    assigned[AREA_ID_COLUMN] = assigned["new_secondary_area_id"].where(
        assigned["production_assignment_eligible"].fillna(False),
        pd.NA,
    )
    if not nearest_fallback:
        assigned = assigned[assigned["production_assignment_eligible"].fillna(False)].copy()
    return gpd.GeoDataFrame(assigned, geometry="geometry", crs="EPSG:27700")


def _authoritative_polygon_subset(area_index: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Prefer normalized UKPN polygons, falling back to the supplied containers."""

    area_ids = set(area_index[AREA_ID_COLUMN].dropna().astype(str)) if AREA_ID_COLUMN in area_index.columns else set()
    try:
        polygons = load_authoritative_secondary_feeding_areas()
        if area_ids:
            polygons = polygons[polygons[AREA_ID_COLUMN].astype(str).isin(area_ids)].copy()
        if not polygons.empty:
            return polygons
    except Exception:
        pass

    fallback = area_index.copy()
    if "area_geometry" in fallback.columns:
        fallback = fallback.set_geometry("area_geometry").rename_geometry("geometry")
    if fallback.crs is None:
        fallback = fallback.set_crs("EPSG:27700")
    fallback = fallback.to_crs("EPSG:27700")
    if "area_m2" not in fallback.columns:
        fallback["area_m2"] = fallback.geometry.area
    return fallback


def _target_cluster_count(count: int, settings: DemandSettings) -> int:
    if count <= 0:
        return 0
    if count <= settings.small_max_uprn:
        cap = settings.small_max_clusters
    elif count <= settings.medium_max_uprn:
        cap = settings.medium_max_clusters
    else:
        cap = settings.dense_max_clusters
    by_density = ceil(count / max(1, settings.target_customers_per_background_cluster))
    return max(1, min(cap, by_density, count))


def _graph_nodes_from_latest(latest_path: Path) -> Path:
    if latest_path.exists():
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        snapshot_id = latest.get("graph_snapshot_id")
        local = latest_path.parent / f"snapshot={snapshot_id}" / "nodes.parquet"
        if local.exists():
            return local
        graph_root = latest.get("graph_root")
        if graph_root:
            return Path(graph_root) / "nodes.parquet"
    return latest_path.parent / "nodes.parquet"


def _parquet_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.parquet"))
    return [path] if path.exists() else []


def _concat_output_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=_output_columns())

    compact_parts = [part.dropna(axis=1, how="all") for part in parts]
    return pd.concat(compact_parts, ignore_index=True).reindex(columns=_output_columns())


def _enrich_demand_point_metadata(
    demand_gdf: gpd.GeoDataFrame,
    containers: gpd.GeoDataFrame,
    settings: DemandSettings,
) -> gpd.GeoDataFrame:
    """Add classification, phase, PQ, and boundary-uncertainty metadata."""

    enriched = classify_demand_points(demand_gdf)
    enriched = assign_phases(enriched)
    enriched = add_power_quality_flags(enriched)
    enriched = _add_boundary_uncertainty(enriched, containers, settings.boundary_uncertainty_buffer_m)

    # Preserve hard classes already assigned by the builders while making the
    # classification contract explicit for every row.
    enriched["load_class_source"] = enriched.get("load_class_source", "phase3_9_heuristic")
    enriched["load_class_confidence"] = pd.to_numeric(
        enriched.get("load_class_confidence", enriched.get("classification_confidence", 0.45)),
        errors="coerce",
    ).fillna(0.45)
    enriched["load_class_review_required"] = enriched.get(
        "load_class_review_required",
        enriched["load_class_confidence"].lt(0.50),
    )
    existing_review = _bool_series(enriched, "review_required")
    pq_review = _bool_series(enriched, "pq_review_required")
    enriched["review_required"] = (
        existing_review
        | enriched["load_class_review_required"].fillna(False).astype(bool)
        | enriched["boundary_assignment_uncertain"].fillna(False).astype(bool)
        | pq_review
    )
    review_reason = _string_series(enriched, "review_reason")
    extra_reasons = []
    for row in enriched.itertuples(index=False):
        reasons: list[str] = []
        if bool(getattr(row, "load_class_review_required", False)):
            reasons.append("load_class_review_required")
        if bool(getattr(row, "boundary_assignment_uncertain", False)):
            reasons.append("boundary_assignment_uncertain")
        if bool(getattr(row, "pq_review_required", False)):
            reasons.append("power_quality_review_required")
        extra_reasons.append(";".join(reasons))
    enriched["review_reason"] = [
        ";".join(reason for reason in [base, extra] if reason)
        for base, extra in zip(review_reason.tolist(), extra_reasons)
    ]
    return gpd.GeoDataFrame(enriched, geometry="geometry", crs=demand_gdf.crs or "EPSG:27700")


def _bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([False] * len(frame), index=frame.index)
    return frame[column].fillna(False).astype(bool)


def _string_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([""] * len(frame), index=frame.index)
    return frame[column].fillna("").astype(str)


def _add_boundary_uncertainty(
    demand_gdf: gpd.GeoDataFrame,
    containers: gpd.GeoDataFrame,
    buffer_m: float,
) -> gpd.GeoDataFrame:
    if demand_gdf.empty:
        demand_gdf["boundary_assignment_uncertain"] = pd.Series(dtype=bool)
        demand_gdf["boundary_uncertainty_distance_m"] = pd.Series(dtype=float)
        return demand_gdf
    area_geometry = containers[[AREA_ID_COLUMN, "area_geometry"]].copy()
    area_geometry[AREA_ID_COLUMN] = area_geometry[AREA_ID_COLUMN].astype(str)
    area_lookup = area_geometry.set_index(AREA_ID_COLUMN)["area_geometry"].to_dict()
    uncertain: list[bool] = []
    distances: list[float | None] = []
    threshold = max(float(buffer_m), 0.0)
    for row in demand_gdf.itertuples(index=False):
        geom = getattr(row, "geometry", None)
        area_id = str(getattr(row, AREA_ID_COLUMN, ""))
        area = area_lookup.get(area_id)
        if geom is None or area is None or pd.isna(geom):
            uncertain.append(True)
            distances.append(None)
            continue
        try:
            distance = float(geom.distance(area.boundary))
        except Exception:
            uncertain.append(True)
            distances.append(None)
            continue
        distances.append(distance)
        uncertain.append(distance <= threshold)
    out = demand_gdf.copy()
    out["boundary_assignment_uncertain"] = uncertain
    out["boundary_uncertainty_distance_m"] = distances
    return out


def _sum_non_null(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return float(numeric.sum()) if not numeric.empty else None


def _sum_connector_power(value: Any) -> float | None:
    try:
        records = json.loads(value) if isinstance(value, str) else value
    except Exception:
        return None
    if not isinstance(records, list):
        return None
    total = 0.0
    seen = False
    for record in records:
        if not isinstance(record, dict):
            continue
        power = record.get("power_kw")
        count = record.get("count", 1) or 1
        if power is not None:
            total += float(power) * float(count)
            seen = True
    return total if seen else None


def _confidence_from_json(value: Any) -> float | None:
    try:
        payload = json.loads(value) if isinstance(value, str) else value
        return float(payload.get("confidence")) if isinstance(payload, dict) and payload.get("confidence") is not None else None
    except Exception:
        return None


def _kvar(p_kw: Any, power_factor: float) -> float:
    p = max(0.0, float(p_kw or 0.0))
    pf = min(max(float(power_factor), 0.01), 1.0)
    if p == 0 or pf >= 1.0:
        return 0.0
    return p * tan(acos(pf))


def _num(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(parsed) else float(parsed)


def _empty_points() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(columns=_output_columns(), geometry="geometry", crs="EPSG:27700")


def _output_columns() -> list[str]:
    return [
        "demand_point_id",
        AREA_ID_COLUMN,
        "source_asset_id",
        "demand_type",
        "geometry",
        "x",
        "y",
        "p_base_kw",
        "q_base_kvar",
        "p_ev_capacity_kw",
        "q_ev_capacity_kvar",
        "estimated_customer_count",
        "building_count",
        "uprn_count",
        "building_area_m2",
        "load_profile_source",
        "load_estimation_method",
        "load_model_version",
        "load_class",
        "load_class_source",
        "load_class_confidence",
        "load_class_review_required",
        "classification_reason",
        "classification_confidence",
        "power_factor",
        "phase_connection",
        "phase_assignment_method",
        "phase_assignment_confidence",
        "charger_power_kw",
        "charger_type_class",
        "harmonic_risk_class",
        "harmonic_model_status",
        "harmonic_not_yet_validated",
        "pq_review_required",
        "boundary_assignment_uncertain",
        "boundary_uncertainty_distance_m",
        "residual_distribution_weight",
        "residual_distribution_share",
        "confidence",
        "source_class",
        "truth_status",
        "review_required",
        "review_reason",
        "assignment_method",
        "assignment_source",
        "old_secondary_area_id",
        "new_secondary_area_id",
        "inside_authoritative_polygon",
        "polygon_overlap_count",
        "distance_to_polygon_boundary_m",
        "reassignment_required",
        "production_assignment_eligible",
    ]


def _build_report(
    demand_points: gpd.GeoDataFrame,
    containers: gpd.GeoDataFrame,
    snapshot_dir: Path,
) -> dict[str, Any]:
    type_counts = demand_points["demand_type"].value_counts().sort_index().to_dict()
    by_area = demand_points.groupby(AREA_ID_COLUMN).agg(
        demand_point_count=("demand_point_id", "count"),
        p_base_kw=("p_base_kw", "sum"),
        p_ev_capacity_kw=("p_ev_capacity_kw", "sum"),
        review_required=("review_required", "sum"),
    ).reset_index()
    area_context = containers[
        [AREA_ID_COLUMN, "secondary_site_id", "public_ev_count", "depot_count", "onan_kva_total", "review_required"]
    ].copy()
    by_area = by_area.merge(area_context, on=AREA_ID_COLUMN, how="left")
    residual = demand_points[demand_points["demand_type"].eq("residual_area_load")]
    return {
        "phase": "3.9",
        "artifact": "lv_demand_points",
        "snapshot_dir": str(snapshot_dir),
        "row_count": int(len(demand_points)),
        "counts_by_type": {str(key): int(value) for key, value in type_counts.items()},
        "review_required_count": int(demand_points["review_required"].sum()) if not demand_points.empty else 0,
        "total_p_base_kw": float(demand_points["p_base_kw"].sum()) if not demand_points.empty else 0.0,
        "total_p_ev_capacity_kw": float(demand_points["p_ev_capacity_kw"].sum()) if not demand_points.empty else 0.0,
        "top_20_high_ev_secondary_areas": _report_rows(
            by_area.sort_values("p_ev_capacity_kw", ascending=False).head(20)
        ),
        "areas_with_residual_load_fallback": _report_rows(
            residual[[AREA_ID_COLUMN, "demand_point_id", "p_base_kw", "confidence", "review_reason"]]
            .sort_values("p_base_kw", ascending=False)
            .head(50)
        ),
        "assignment_methods": sorted(demand_points["assignment_method"].dropna().astype(str).unique().tolist())
        if not demand_points.empty
        else [],
    }


def _build_load_classification_report(
    demand_points: gpd.GeoDataFrame,
    snapshot_dir: Path,
) -> dict[str, Any]:
    if demand_points.empty:
        return {
            "phase": "3.9.2",
            "artifact": "load_classification_report",
            "snapshot_dir": str(snapshot_dir),
            "row_count": 0,
            "load_class_counts": {},
            "review_required_count": 0,
            "low_confidence_count": 0,
            "unknown_review_count": 0,
            "top_review_rows": [],
        }
    confidence = pd.to_numeric(demand_points.get("load_class_confidence", pd.Series(dtype=float)), errors="coerce")
    review_mask = _bool_series(demand_points, "load_class_review_required")
    review = demand_points[review_mask].copy()
    columns = [
        "demand_point_id",
        AREA_ID_COLUMN,
        "demand_type",
        "load_class",
        "load_class_source",
        "load_class_confidence",
        "classification_reason",
        "review_reason",
    ]
    return {
        "phase": "3.9.2",
        "artifact": "load_classification_report",
        "snapshot_dir": str(snapshot_dir),
        "row_count": int(len(demand_points)),
        "load_class_counts": {
            str(k): int(v)
            for k, v in demand_points["load_class"].value_counts(dropna=False).sort_index().to_dict().items()
        },
        "load_class_source_counts": {
            str(k): int(v)
            for k, v in demand_points["load_class_source"].value_counts(dropna=False).sort_index().to_dict().items()
        } if "load_class_source" in demand_points else {},
        "review_required_count": int(review_mask.sum()),
        "low_confidence_count": int(confidence.lt(0.50).sum()),
        "unknown_review_count": int(demand_points["load_class"].astype(str).eq("unknown_review").sum()),
        "top_review_rows": _report_rows(review.reindex(columns=columns).head(50)),
    }


def _report_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for record in df.to_dict(orient="records"):
        rows.append({key: _json_safe(value) for key, value in record.items()})
    return rows


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 LV Demand Point Report",
        "",
        f"Rows: {report['row_count']}",
        f"Total base load kW: {report['total_p_base_kw']:.2f}",
        f"Total EV/depot capacity kW: {report['total_p_ev_capacity_kw']:.2f}",
        f"Review required: {report['review_required_count']}",
        "",
        "## Demand Point Counts By Type",
        "",
    ]
    for key, value in report["counts_by_type"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Top 20 High-EV Secondary Areas", ""])
    lines.extend(_markdown_table(report["top_20_high_ev_secondary_areas"]))
    lines.extend(["", "## Areas With Residual Load Fallback", ""])
    lines.extend(_markdown_table(report["areas_with_residual_load_fallback"]))
    lines.extend(["", "## Assignment Methods", ""])
    for method in report["assignment_methods"]:
        lines.append(f"- `{method}`")
    lines.append("")
    return "\n".join(lines)


def _render_load_classification_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9.2 Load Classification Report",
        "",
        f"Rows: {report['row_count']}",
        f"Review required: {report['review_required_count']}",
        f"Low confidence: {report['low_confidence_count']}",
        f"Unknown review: {report['unknown_review_count']}",
        "",
        "## Load Class Counts",
        "",
    ]
    for key, value in report.get("load_class_counts", {}).items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Top Review Rows", ""])
    lines.extend(_markdown_table(report.get("top_review_rows", [])))
    lines.append("")
    return "\n".join(lines)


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
