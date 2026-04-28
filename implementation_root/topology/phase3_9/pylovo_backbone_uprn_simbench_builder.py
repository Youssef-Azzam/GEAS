"""Road-routed PyLoVo/UPRN/SimBench topology builder for the 5-area pilot."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry
from shapely import wkb
from shapely.ops import nearest_points


REPO_ROOT = Path(__file__).resolve().parents[3]
REPORTS = REPO_ROOT / "implementation_root" / "reports"
CRS_BNG = "EPSG:27700"

TOPOLOGY_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=pylovo_backbone_uprn_simbench_5area_001"
)
SCENARIO_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "scenario_factory"
    / "snapshot=pylovo_backbone_uprn_simbench_scenarios_5area_001"
)


def _area_tag(area_count: int = 5) -> str:
    return f"{int(area_count)}area"


def topology_root_for_suffix(snapshot_suffix: str = "001", area_count: int = 5) -> Path:
    suffix = str(snapshot_suffix).strip() or "001"
    name = f"snapshot=pylovo_backbone_uprn_simbench_{_area_tag(area_count)}_{suffix}"
    return REPO_ROOT / "implementation_root" / "topology" / "phase3_9" / name


def scenario_root_for_suffix(snapshot_suffix: str = "001", area_count: int = 5) -> Path:
    suffix = str(snapshot_suffix).strip() or "001"
    name = f"snapshot=pylovo_backbone_uprn_simbench_scenarios_{_area_tag(area_count)}_{suffix}"
    return REPO_ROOT / "implementation_root" / "scenario_factory" / name

UPRN_PATH = REPO_ROOT / "data" / "processed" / "os" / "london" / "uprn_london.parquet"
BUILDINGS_PATH = REPO_ROOT / "data" / "processed" / "os" / "london" / "buildings_london.parquet"
ROADS_PATH = REPO_ROOT / "data" / "processed" / "os" / "london" / "roads_london.parquet"
CONTAINERS_PATH = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=phase39_4_high_ev_repair_010"
    / "secondary_area_containers.parquet"
)
CURRENT_TOPOLOGY_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn"
)
PUBLIC_EV_PATH = (
    REPO_ROOT
    / "implementation_root"
    / "canonical"
    / "ukpn"
    / "ukpn.network_infrastructure.uk_ev_charging_stations"
    / "snapshot=20260423T082255Z"
)

DEFAULT_AREAS = [
    "phase3_9_secondary_area:LPN-S000000006008",
    "phase3_9_secondary_area:LPN-S000000006109",
    "phase3_9_secondary_area:LPN-S000000006001",
    "phase3_9_secondary_area:LPN-S000000006050",
    "phase3_9_secondary_area:LPN-S000000027119",
]


@dataclass(frozen=True)
class BuilderConfig:
    target_customers_per_terminal: int = 25
    min_customers_per_terminal: int = 15
    max_customers_per_terminal: int = 35
    road_buffer_m: float = 80.0
    terminal_road_snap_max_m: float = 120.0
    production_admd_kw_per_customer: float = 0.60
    service_pf: float = 0.95
    enable_transformer_aware_base_load_cap: bool = True
    production_base_target_transformer_utilization: float = 0.85
    seed: int = 7
    snapshot_suffix: str = "001"
    area_count: int = 5
    enable_downstream_cable_sizing: bool = False
    enable_multi_feeder_split: bool = False
    preferred_customers_per_feeder: int = 120
    warning_customers_per_feeder: int = 180
    hard_customers_per_feeder: int = 250
    min_outgoing_feeders: int = 2
    max_outgoing_feeders: int = 5
    feeder_source_link_margin_m: float = 8.0


CABLE_PARAMETERS = {
    "transformer_link": {
        "r_ohm_per_km": 0.001,
        "x_ohm_per_km": 0.001,
        "max_i_ka": 0.80,
        "cable_type_id": "idealized_transformer_link",
    },
    "lv_backbone_road_segment": {
        "r_ohm_per_km": 0.206,
        "x_ohm_per_km": 0.080,
        "max_i_ka": 0.285,
        "cable_type_id": "NAYY_4_150_representative_main",
    },
    "lv_branch_road_segment": {
        "r_ohm_per_km": 0.320,
        "x_ohm_per_km": 0.078,
        "max_i_ka": 0.220,
        "cable_type_id": "NAYY_4_95_representative_branch",
    },
    "service_lateral": {
        "r_ohm_per_km": 0.868,
        "x_ohm_per_km": 0.083,
        "max_i_ka": 0.125,
        "cable_type_id": "NYY_4_35_representative_service",
    },
    "public_ev_lateral": {
        "r_ohm_per_km": 1.150,
        "x_ohm_per_km": 0.090,
        "max_i_ka": 0.100,
        "cable_type_id": "NYY_4_16_representative_ev_lateral",
    },
}


REPRESENTATIVE_LV_CABLE_CATALOG = [
    {
        "cable_class_id": "service_lateral_small",
        "role": "service_lateral",
        "r_ohm_per_km": 0.868,
        "x_ohm_per_km": 0.083,
        "max_i_ka": 0.125,
        "caveat": "small representative service cable for short final drops",
        "source": "representative_lv_catalog",
    },
    {
        "cable_class_id": "service_lateral_large",
        "role": "service_lateral",
        "r_ohm_per_km": 0.524,
        "x_ohm_per_km": 0.080,
        "max_i_ka": 0.180,
        "caveat": "larger representative service cable for high customer terminal drops",
        "source": "representative_lv_catalog",
    },
    {
        "cable_class_id": "lv_branch_small",
        "role": "lv_branch",
        "r_ohm_per_km": 0.320,
        "x_ohm_per_km": 0.078,
        "max_i_ka": 0.220,
        "caveat": "small representative LV branch cable",
        "source": "representative_lv_catalog",
    },
    {
        "cable_class_id": "lv_branch_medium",
        "role": "lv_branch",
        "r_ohm_per_km": 0.206,
        "x_ohm_per_km": 0.080,
        "max_i_ka": 0.285,
        "caveat": "medium representative LV branch/main cable",
        "source": "representative_lv_catalog",
    },
    {
        "cable_class_id": "lv_backbone_medium",
        "role": "lv_backbone",
        "r_ohm_per_km": 0.164,
        "x_ohm_per_km": 0.075,
        "max_i_ka": 0.355,
        "caveat": "medium representative LV feeder/backbone cable",
        "source": "representative_lv_catalog",
    },
    {
        "cable_class_id": "lv_backbone_large",
        "role": "lv_backbone",
        "r_ohm_per_km": 0.125,
        "x_ohm_per_km": 0.072,
        "max_i_ka": 0.430,
        "caveat": "large representative LV feeder/backbone cable",
        "source": "representative_lv_catalog",
    },
    {
        "cable_class_id": "lv_backbone_extra_large",
        "role": "lv_backbone",
        "r_ohm_per_km": 0.078,
        "x_ohm_per_km": 0.068,
        "max_i_ka": 0.600,
        "caveat": "extra-large representative LV main for high downstream load; not observed UKPN cable truth",
        "source": "representative_lv_catalog",
    },
]

CABLE_CATALOG_BY_ID = {item["cable_class_id"]: item for item in REPRESENTATIVE_LV_CABLE_CATALOG}

_CONTAINERS_CACHE: gpd.GeoDataFrame | None = None
_BUILDINGS_CACHE: gpd.GeoDataFrame | None = None
_ROADS_CACHE: gpd.GeoDataFrame | None = None
_PUBLIC_EV_CACHE: pd.DataFrame | None = None
_CURRENT_EDGES_CACHE: gpd.GeoDataFrame | None = None


def _format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m"


def _progress_log(message: str) -> None:
    try:
        print(f"[pylovo_backbone][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)
    except OSError:
        pass


def _eta_text(start: float, completed: int, total: int) -> str:
    if completed <= 0 or total <= 0:
        return "eta unknown"
    elapsed = time.perf_counter() - start
    avg = elapsed / completed
    remaining = avg * max(total - completed, 0)
    return f"elapsed {_format_duration(elapsed)}, avg {_format_duration(avg)}/area, eta {_format_duration(remaining)}"


def _read_containers() -> gpd.GeoDataFrame:
    global _CONTAINERS_CACHE
    if _CONTAINERS_CACHE is None:
        _progress_log(f"loading secondary area containers: {CONTAINERS_PATH}")
        _CONTAINERS_CACHE = gpd.read_parquet(CONTAINERS_PATH)
    return _CONTAINERS_CACHE


def _read_buildings() -> gpd.GeoDataFrame:
    global _BUILDINGS_CACHE
    if _BUILDINGS_CACHE is None:
        _progress_log(f"loading OS buildings once: {BUILDINGS_PATH}")
        _BUILDINGS_CACHE = gpd.read_parquet(
            BUILDINGS_PATH,
            columns=["id", "feature_code", "building_theme", "classification", "geometry"],
        ).to_crs(CRS_BNG)
    return _BUILDINGS_CACHE


def _read_roads() -> gpd.GeoDataFrame:
    global _ROADS_CACHE
    if _ROADS_CACHE is None:
        _progress_log(f"loading OS roads once: {ROADS_PATH}")
        _ROADS_CACHE = gpd.read_parquet(ROADS_PATH).to_crs(CRS_BNG)
    return _ROADS_CACHE


def _read_public_ev() -> pd.DataFrame:
    global _PUBLIC_EV_CACHE
    if _PUBLIC_EV_CACHE is None:
        _progress_log(f"loading public EV stations once: {PUBLIC_EV_PATH}")
        _PUBLIC_EV_CACHE = pd.read_parquet(PUBLIC_EV_PATH)
    return _PUBLIC_EV_CACHE


def _read_current_edges() -> gpd.GeoDataFrame:
    global _CURRENT_EDGES_CACHE
    if _CURRENT_EDGES_CACHE is not None:
        return _CURRENT_EDGES_CACHE
    edge_path = CURRENT_TOPOLOGY_ROOT / "electrical_edges.parquet"
    if not edge_path.exists():
        _CURRENT_EDGES_CACHE = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=CRS_BNG)
        return _CURRENT_EDGES_CACHE
    _progress_log(f"loading current full-LPN comparison edges once: {edge_path}")
    try:
        edges = gpd.read_parquet(edge_path)
    except ValueError:
        edges = pd.read_parquet(edge_path)
        if "geometry" in edges.columns:
            edges["geometry"] = edges["geometry"].map(
                lambda value: wkb.loads(bytes(value)) if isinstance(value, (bytes, bytearray, memoryview)) else value
            )
        edges = gpd.GeoDataFrame(edges, geometry="geometry", crs=CRS_BNG)
    _CURRENT_EDGES_CACHE = edges
    return _CURRENT_EDGES_CACHE


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def area_tail(area_id: str) -> str:
    return str(area_id).split(":")[-1]


def area_slug(area_id: str) -> str:
    return f"phase3_9_secondary_area_{area_tail(area_id)}"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def safe_int(value: Any, default: int = 0) -> int:
    return int(round(safe_float(value, float(default))))


def q_from_pf(p_kw: float, pf: float = 0.95) -> float:
    pf = min(max(pf, 0.05), 1.0)
    return float(p_kw * math.tan(math.acos(pf)))


def load_area_polygon(area_id: str) -> pd.Series:
    containers = _read_containers()
    row = containers[containers["secondary_area_id"].astype(str).eq(area_id)]
    if row.empty:
        row = containers[containers["secondary_area_id"].astype(str).str.endswith(area_tail(area_id))]
    if row.empty:
        raise KeyError(f"Area not found in secondary containers: {area_id}")
    return row.iloc[0]


def load_transformer_anchor(area_id: str) -> Point:
    row = load_area_polygon(area_id)
    polygon = row.get("area_geometry", row.get("geometry"))
    x = safe_float(row.get("secondary_site_x"), polygon.centroid.x)
    y = safe_float(row.get("secondary_site_y"), polygon.centroid.y)
    return Point(x, y)


def _read_uprn_for_polygon(polygon: Any) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = polygon.bounds
    table = pq.read_table(
        UPRN_PATH,
        columns=["UPRN", "X_COORDINATE", "Y_COORDINATE"],
        filters=[
            ("X_COORDINATE", ">=", float(minx)),
            ("X_COORDINATE", "<=", float(maxx)),
            ("Y_COORDINATE", ">=", float(miny)),
            ("Y_COORDINATE", "<=", float(maxy)),
        ],
    )
    df = table.to_pandas()
    if df.empty:
        return gpd.GeoDataFrame(columns=["evidence_id", "source_id", "evidence_type", "geometry"], geometry="geometry", crs=CRS_BNG)
    gdf = gpd.GeoDataFrame(
        {
            "evidence_id": "uprn:" + df["UPRN"].astype(str),
            "source_id": df["UPRN"].astype(str),
            "evidence_type": "uprn_premises",
            "customer_weight": 1.0,
        },
        geometry=gpd.points_from_xy(df["X_COORDINATE"], df["Y_COORDINATE"]),
        crs=CRS_BNG,
    )
    return gdf[gdf.geometry.within(polygon)].copy()


def _subset_by_polygon(gdf: gpd.GeoDataFrame, polygon: Any, predicate: str = "intersects") -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf.copy()
    minx, miny, maxx, maxy = polygon.bounds
    subset = gdf.cx[minx:maxx, miny:maxy].copy()
    if subset.empty:
        return subset
    if predicate == "centroid_within":
        return subset[subset.geometry.representative_point().within(polygon)].copy()
    if predicate == "within":
        return subset[subset.geometry.within(polygon)].copy()
    return subset[subset.geometry.intersects(polygon)].copy()


def load_uprn_building_evidence(area_id: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    row = load_area_polygon(area_id)
    polygon = row.get("area_geometry", row.get("geometry"))
    uprn = _read_uprn_for_polygon(polygon)
    buildings_all = _read_buildings()
    buildings = _subset_by_polygon(buildings_all, polygon, predicate="centroid_within")
    building_points = gpd.GeoDataFrame(
        {
            "evidence_id": "building:" + buildings["id"].astype(str),
            "source_id": buildings["id"].astype(str),
            "evidence_type": "building_centroid",
            "customer_weight": 0.20,
        },
        geometry=buildings.geometry.representative_point(),
        crs=CRS_BNG,
    )
    evidence = pd.concat([uprn, building_points], ignore_index=True)
    evidence = gpd.GeoDataFrame(evidence, geometry="geometry", crs=CRS_BNG)
    evidence["secondary_area_id"] = area_id
    return uprn, buildings, evidence


def load_area_roads(area_id: str) -> gpd.GeoDataFrame:
    row = load_area_polygon(area_id)
    polygon = row.get("area_geometry", row.get("geometry"))
    roads = _read_roads()
    return _subset_by_polygon(roads, polygon.buffer(BuilderConfig().road_buffer_m), predicate="intersects")


def _ev_power_kw(connectors_json: Any) -> float:
    try:
        connectors = json.loads(connectors_json) if isinstance(connectors_json, str) else connectors_json
        if not isinstance(connectors, list):
            return 7.4
        total = 0.0
        for item in connectors:
            count = safe_float(item.get("count"), 1.0)
            power = safe_float(item.get("power_kw"), 7.4)
            total += max(power, 0.0) * max(count, 1.0)
        return total if total > 0 else 7.4
    except Exception:
        return 7.4


def load_public_ev_for_area(area_id: str) -> gpd.GeoDataFrame:
    row = load_area_polygon(area_id)
    polygon = row.get("area_geometry", row.get("geometry"))
    ev = _read_public_ev()
    if ev.empty:
        return gpd.GeoDataFrame(columns=["station_id", "charger_power_kw", "geometry"], geometry="geometry", crs=CRS_BNG)
    gdf = gpd.GeoDataFrame(
        ev.copy(),
        geometry=gpd.points_from_xy(pd.to_numeric(ev["longitude"], errors="coerce"), pd.to_numeric(ev["latitude"], errors="coerce")),
        crs="EPSG:4326",
    ).to_crs(CRS_BNG)
    gdf = _subset_by_polygon(gdf, polygon, predicate="within")
    if gdf.empty:
        return gdf
    gdf["charger_power_kw"] = gdf["connectors_json"].map(_ev_power_kw)
    return gdf


def extract_existing_pylovo_backbone(area_id: str) -> gpd.GeoDataFrame:
    edges = _read_current_edges()
    if "secondary_area_id" not in edges.columns:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=CRS_BNG)
    subset = edges[
        edges["secondary_area_id"].astype(str).eq(area_id)
        & edges["element_type"].astype(str).str.contains("line", case=False, na=False)
    ].copy()
    return gpd.GeoDataFrame(subset, geometry="geometry", crs=CRS_BNG)


def _iter_lines(geometry: Any) -> Iterable[LineString]:
    if geometry is None or geometry.is_empty:
        return
    if isinstance(geometry, LineString):
        yield geometry
    elif isinstance(geometry, MultiLineString):
        for part in geometry.geoms:
            yield part


def _node_key(point: Point | tuple[float, float]) -> tuple[float, float]:
    if isinstance(point, Point):
        return (round(float(point.x), 3), round(float(point.y), 3))
    return (round(float(point[0]), 3), round(float(point[1]), 3))


def _node_point(node: tuple[float, float]) -> Point:
    return Point(float(node[0]), float(node[1]))


def build_area_road_graph(area_polygon: Any, roads_gdf: gpd.GeoDataFrame) -> nx.Graph:
    graph = nx.Graph()
    for _, road in roads_gdf.iterrows():
        for line in _iter_lines(road.geometry):
            coords = list(line.coords)
            for idx in range(len(coords) - 1):
                a = _node_key(coords[idx])
                b = _node_key(coords[idx + 1])
                if a == b:
                    continue
                geom = LineString([a, b])
                length = float(geom.length)
                graph.add_node(a, geometry=_node_point(a), node_kind="road")
                graph.add_node(b, geometry=_node_point(b), node_kind="road")
                if not graph.has_edge(a, b) or length < graph[a][b].get("weight", float("inf")):
                    graph.add_edge(a, b, weight=length, length_m=length, geometry=geom, source="os_roads")
    if graph.number_of_nodes() == 0:
        centroid = area_polygon.centroid
        graph.add_node(_node_key(centroid), geometry=centroid, node_kind="road_fallback")
    return graph


def snap_point_to_road_graph(point: Point, road_graph: nx.Graph) -> tuple[tuple[float, float], Point, float]:
    """Snap a point to the nearest graph edge, inserting a projected road node."""

    if road_graph.number_of_edges() == 0:
        nearest_node = min(road_graph.nodes, key=lambda node: point.distance(_node_point(node)))
        snapped = _node_point(nearest_node)
        return nearest_node, snapped, float(point.distance(snapped))

    best: tuple[float, tuple[float, float], tuple[float, float], Point, LineString] | None = None
    for a, b, data in road_graph.edges(data=True):
        geom = data.get("geometry") or LineString([a, b])
        snapped = nearest_points(point, geom)[1]
        distance = float(point.distance(snapped))
        if best is None or distance < best[0]:
            best = (distance, a, b, Point(snapped.x, snapped.y), geom)
    assert best is not None
    distance, a, b, snapped, _ = best
    key = _node_key(snapped)
    road_graph.add_node(key, geometry=snapped, node_kind="projected_snap")
    for endpoint in (a, b):
        if endpoint == key:
            continue
        seg = LineString([key, endpoint])
        length = max(float(seg.length), 0.001)
        if not road_graph.has_edge(key, endpoint) or length < road_graph[key][endpoint].get("weight", float("inf")):
            road_graph.add_edge(key, endpoint, weight=length, length_m=length, geometry=seg, source="projected_snap_split")
    return key, snapped, distance


def _weighted_kmeans(points: np.ndarray, k: int, weights: np.ndarray, iterations: int = 20) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.empty((0, 2)), np.array([], dtype=int)
    k = max(1, min(k, len(points)))
    order = np.argsort(points[:, 0] + points[:, 1] * 0.031)
    seeds = np.linspace(0, len(points) - 1, k).round().astype(int)
    centers = points[order[seeds]].astype(float).copy()
    labels = np.zeros(len(points), dtype=int)
    for _ in range(iterations):
        d2 = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        for idx in range(k):
            mask = labels == idx
            if mask.any():
                centers[idx] = np.average(points[mask], axis=0, weights=weights[mask])
    return centers, labels


def cluster_premises_to_service_terminals(
    uprns: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    customer_count_proxy: int,
    config: BuilderConfig | None = None,
) -> gpd.GeoDataFrame:
    cfg = config or BuilderConfig()
    terminal_columns = [
        "cluster",
        "parent_cluster",
        "service_terminal_id",
        "customer_count_proxy",
        "uprn_count_proxy",
        "building_count_proxy",
        "terminal_weight",
        "cluster_radius_m",
        "split_from_overlarge_cluster",
        "geometry",
    ]
    evidence_rows: list[dict[str, Any]] = []
    for _, row in uprns.iterrows():
        evidence_rows.append(
            {
                "evidence_type": "uprn_premises",
                "geometry": row.geometry,
                "customer_weight": 1.0,
            }
        )
    if not evidence_rows:
        for _, row in buildings.iterrows():
            evidence_rows.append(
                {
                    "evidence_type": "building_centroid_fallback",
                    "geometry": row.geometry.representative_point(),
                    "customer_weight": 1.0,
                }
            )
    elif len(uprns) < max(customer_count_proxy * 0.4, 1):
        for _, row in buildings.iterrows():
            evidence_rows.append(
                {
                    "evidence_type": "building_density_smoothing",
                    "geometry": row.geometry.representative_point(),
                    "customer_weight": 0.20,
                }
            )
    if not evidence_rows:
        return gpd.GeoDataFrame(columns=terminal_columns, geometry="geometry", crs=CRS_BNG)

    evidence = gpd.GeoDataFrame(evidence_rows, geometry="geometry", crs=CRS_BNG)
    customer_count = max(int(customer_count_proxy), int(len(uprns)), int(len(buildings)), 1)
    target = int(math.ceil(customer_count / cfg.target_customers_per_terminal))
    target = min(max(1, target), max(1, int(math.ceil(customer_count / cfg.min_customers_per_terminal))))
    if customer_count >= cfg.min_customers_per_terminal * 3:
        target = max(3, target)
    target = min(target, max(1, len(evidence)))
    points = np.array([[geom.x, geom.y] for geom in evidence.geometry], dtype=float)
    weights = evidence["customer_weight"].to_numpy(dtype=float)
    centers, labels = _weighted_kmeans(points, target, weights)
    evidence["cluster"] = labels
    total_weight = max(float(weights.sum()), 1.0)
    rows = []
    next_cluster_id = 0
    for idx, center in enumerate(centers):
        cluster = evidence[evidence["cluster"].eq(idx)]
        cluster_weight = float(cluster["customer_weight"].sum())
        allocated = max(1, int(round(customer_count * cluster_weight / total_weight)))
        split_count = int(math.ceil(allocated / max(cfg.max_customers_per_terminal, 1)))
        split_count = max(1, min(split_count, len(cluster)))
        if split_count == 1:
            sub_centers = np.array([[float(center[0]), float(center[1])]])
            sub_labels = np.zeros(len(cluster), dtype=int)
        else:
            sub_points = np.array([[geom.x, geom.y] for geom in cluster.geometry], dtype=float)
            sub_weights = cluster["customer_weight"].to_numpy(dtype=float)
            sub_centers, sub_labels = _weighted_kmeans(sub_points, split_count, sub_weights)
            if len(set(sub_labels.tolist())) < split_count:
                order = np.argsort(sub_points[:, 0] + sub_points[:, 1] * 0.031 + np.arange(len(sub_points)) * 1e-6)
                fallback_labels = np.zeros(len(sub_points), dtype=int)
                for order_idx, point_idx in enumerate(order):
                    fallback_labels[point_idx] = order_idx % split_count
                sub_labels = fallback_labels
                sub_centers = np.array(
                    [
                        np.average(sub_points[sub_labels == label], axis=0, weights=sub_weights[sub_labels == label])
                        for label in range(split_count)
                    ],
                    dtype=float,
                )
        cluster = cluster.copy()
        cluster["sub_cluster"] = sub_labels
        for sub_idx, sub_center in enumerate(sub_centers):
            sub = cluster[cluster["sub_cluster"].eq(sub_idx)]
            sub_weight = float(sub["customer_weight"].sum())
            sub_allocated = max(1, int(round(customer_count * sub_weight / total_weight)))
            distances = sub.geometry.distance(Point(float(sub_center[0]), float(sub_center[1])))
            rows.append(
                {
                    "cluster": int(next_cluster_id),
                    "parent_cluster": int(idx),
                    "service_terminal_id": f"service_terminal:{next_cluster_id:03d}",
                    "customer_count_proxy": sub_allocated,
                    "uprn_count_proxy": int(sub["evidence_type"].astype(str).str.contains("uprn").sum()),
                    "building_count_proxy": int(sub["evidence_type"].astype(str).str.contains("building").sum()),
                    "terminal_weight": sub_weight,
                    "cluster_radius_m": float(distances.max()) if len(distances) else 0.0,
                    "split_from_overlarge_cluster": bool(split_count > 1),
                    "geometry": Point(float(sub_center[0]), float(sub_center[1])),
                }
            )
            next_cluster_id += 1
    terminals = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS_BNG)
    if terminals.empty:
        return gpd.GeoDataFrame(columns=terminal_columns, geometry="geometry", crs=CRS_BNG)
    terminals = _merge_small_service_terminal_clusters(terminals, cfg)
    return terminals


def _ensure_service_terminal_schema(terminals: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = terminals.copy()
    if "geometry" not in out.columns:
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=CRS_BNG)
    if out.crs is None:
        out = out.set_crs(CRS_BNG)
    defaults: dict[str, Any] = {
        "cluster": range(len(out)),
        "parent_cluster": range(len(out)),
        "service_terminal_id": [f"service_terminal:{idx:03d}" for idx in range(len(out))],
        "customer_count_proxy": 1,
        "uprn_count_proxy": 0,
        "building_count_proxy": 0,
        "cluster_radius_m": 0.0,
        "split_from_overlarge_cluster": False,
        "terminal_weight_source": "clustered_evidence",
    }
    for column, default in defaults.items():
        if column not in out.columns:
            out[column] = list(default) if isinstance(default, range) else default
    if "terminal_weight" not in out.columns:
        evidence_weight = pd.to_numeric(out.get("uprn_count_proxy", 0), errors="coerce").fillna(0.0)
        building_weight = pd.to_numeric(out.get("building_count_proxy", 0), errors="coerce").fillna(0.0) * 0.20
        customer_weight = pd.to_numeric(out.get("customer_count_proxy", 1), errors="coerce").fillna(1.0)
        out["terminal_weight"] = (evidence_weight + building_weight).where(lambda values: values > 0.0, customer_weight)
        out["terminal_weight_source"] = "reconstructed_from_customer_uprn_building_proxy"
    out["customer_count_proxy"] = pd.to_numeric(out["customer_count_proxy"], errors="coerce").fillna(1).clip(lower=1)
    out["terminal_weight"] = pd.to_numeric(out["terminal_weight"], errors="coerce").fillna(out["customer_count_proxy"]).clip(lower=0.001)
    if "terminal_weight_source" not in out.columns:
        out["terminal_weight_source"] = "clustered_evidence"
    return gpd.GeoDataFrame(out, geometry="geometry", crs=CRS_BNG)


def _fallback_service_terminal(area_row: pd.Series, polygon: BaseGeometry, transformer: Point) -> gpd.GeoDataFrame:
    customer_count = max(safe_int(area_row.get("customer_count"), 0), 1)
    try:
        point = polygon.representative_point()
        if point.is_empty:
            point = transformer
    except Exception:
        point = transformer
    return gpd.GeoDataFrame(
        [
            {
                "cluster": 0,
                "parent_cluster": 0,
                "service_terminal_id": "service_terminal:000",
                "customer_count_proxy": customer_count,
                "uprn_count_proxy": 0,
                "building_count_proxy": 0,
                "terminal_weight": float(customer_count),
                "cluster_radius_m": 0.0,
                "split_from_overlarge_cluster": False,
                "terminal_position_caveat": "fallback_terminal_no_uprn_or_building_evidence",
                "geometry": point,
            }
        ],
        geometry="geometry",
        crs=CRS_BNG,
    )


def _merge_small_service_terminal_clusters(terminals: gpd.GeoDataFrame, cfg: BuilderConfig) -> gpd.GeoDataFrame:
    if terminals.empty:
        return terminals
    work = terminals.copy().reset_index(drop=True)
    min_reasonable = max(10, int(cfg.min_customers_per_terminal * 0.65))
    max_merge_target = max(cfg.max_customers_per_terminal + 10, 45)
    guard = 0
    while len(work) > 3 and safe_float(work["customer_count_proxy"].min()) < min_reasonable and guard < 1000:
        guard += 1
        small_idx = int(work["customer_count_proxy"].astype(float).idxmin())
        small = work.loc[small_idx]
        candidates = work.drop(index=small_idx).copy()
        if candidates.empty:
            break
        candidates["merge_distance"] = candidates.geometry.distance(small.geometry)
        preferred = candidates[candidates["customer_count_proxy"].astype(float) + safe_float(small["customer_count_proxy"]) <= max_merge_target]
        target = (preferred if not preferred.empty else candidates).sort_values("merge_distance").iloc[0]
        target_idx = int(target.name)
        total_weight = safe_float(work.at[target_idx, "terminal_weight"], 0.0) + safe_float(small["terminal_weight"], 0.0)
        if total_weight <= 0:
            total_weight = 1.0
        x = (
            safe_float(work.at[target_idx, "terminal_weight"], 0.0) * work.at[target_idx, "geometry"].x
            + safe_float(small["terminal_weight"], 0.0) * small.geometry.x
        ) / total_weight
        y = (
            safe_float(work.at[target_idx, "terminal_weight"], 0.0) * work.at[target_idx, "geometry"].y
            + safe_float(small["terminal_weight"], 0.0) * small.geometry.y
        ) / total_weight
        work.at[target_idx, "customer_count_proxy"] = safe_int(work.at[target_idx, "customer_count_proxy"]) + safe_int(small["customer_count_proxy"])
        work.at[target_idx, "uprn_count_proxy"] = safe_int(work.at[target_idx, "uprn_count_proxy"]) + safe_int(small["uprn_count_proxy"])
        work.at[target_idx, "building_count_proxy"] = safe_int(work.at[target_idx, "building_count_proxy"]) + safe_int(small["building_count_proxy"])
        work.at[target_idx, "terminal_weight"] = total_weight
        work.at[target_idx, "cluster_radius_m"] = max(
            safe_float(work.at[target_idx, "cluster_radius_m"]),
            safe_float(small["cluster_radius_m"]),
            float(work.at[target_idx, "geometry"].distance(small.geometry)),
        )
        target_split = bool(work.loc[target_idx].get("split_from_overlarge_cluster", False))
        work.at[target_idx, "split_from_overlarge_cluster"] = target_split or bool(small.get("split_from_overlarge_cluster", False))
        work.at[target_idx, "geometry"] = Point(float(x), float(y))
        work = work.drop(index=small_idx).reset_index(drop=True)
    work["cluster"] = range(len(work))
    work["service_terminal_id"] = [f"service_terminal:{idx:03d}" for idx in range(len(work))]
    return gpd.GeoDataFrame(work, geometry="geometry", crs=CRS_BNG)


def build_road_routed_backbone(
    transformer_point: Point,
    terminal_points: list[Point],
    road_graph: nx.Graph,
    existing_backbone: gpd.GeoDataFrame | None = None,
) -> tuple[nx.Graph, tuple[float, float], list[tuple[float, float]], dict[str, Any]]:
    """Build a shared tree from root to terminal attachment road nodes."""

    root_node, _, root_snap_distance = snap_point_to_road_graph(transformer_point, road_graph)
    terminal_nodes = []
    terminal_snap_distances = []
    for point in terminal_points:
        terminal_node, _, distance = snap_point_to_road_graph(point, road_graph)
        terminal_nodes.append(terminal_node)
        terminal_snap_distances.append(distance)

    tree = nx.Graph()
    tree.add_node(root_node, geometry=_node_point(root_node))
    reusable_seed_count = int(len(existing_backbone)) if existing_backbone is not None else 0
    connected_terminal_count = 0
    for terminal_node in terminal_nodes:
        tree.add_node(terminal_node, geometry=_node_point(terminal_node))
        try:
            path = nx.shortest_path(road_graph, root_node, terminal_node, weight="weight")
            connected_terminal_count += 1
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            # Connect disconnected pockets to the nearest existing tree node, not always to root.
            if tree.number_of_nodes() == 0:
                path = [root_node, terminal_node]
            else:
                nearest_tree_node = min(tree.nodes, key=lambda node: _node_point(node).distance(_node_point(terminal_node)))
                path = [nearest_tree_node, terminal_node]
        if len(path) == 1:
            tree.add_node(path[0], geometry=_node_point(path[0]))
        for idx in range(len(path) - 1):
            a = path[idx]
            b = path[idx + 1]
            data = road_graph.get_edge_data(a, b, default={})
            geom = data.get("geometry") or LineString([a, b])
            length = max(float(data.get("length_m", geom.length)), 0.001)
            tree.add_node(a, geometry=_node_point(a))
            tree.add_node(b, geometry=_node_point(b))
            if not tree.has_edge(a, b):
                tree.add_edge(
                    a,
                    b,
                    length_m=length,
                    geometry=geom,
                    source_class="os_road_shortest_path_with_pylovo_prior" if reusable_seed_count else "os_road_shortest_path",
                )
    metadata = {
        "root_snap_distance_m": float(root_snap_distance),
        "terminal_snap_distance_p95_m": float(np.quantile(terminal_snap_distances, 0.95)) if terminal_snap_distances else None,
        "terminal_snap_distance_max_m": float(max(terminal_snap_distances)) if terminal_snap_distances else None,
        "terminal_count": len(terminal_nodes),
        "connected_terminal_count": connected_terminal_count,
        "existing_pylovo_backbone_edge_count": reusable_seed_count,
        "pylovo_backbone_used_as_prior": bool(reusable_seed_count),
    }
    return tree, root_node, terminal_nodes, metadata


def simplify_backbone_tree(tree_graph: nx.Graph) -> nx.Graph:
    """Keep explicit branch/junction nodes; avoid collapsing away QA depth."""

    simplified = nx.Graph()
    for node, data in tree_graph.nodes(data=True):
        simplified.add_node(node, **data)
    for a, b, data in tree_graph.edges(data=True):
        simplified.add_edge(a, b, **data)
    return simplified


def _electrical_node_id(candidate_id: str, prefix: str, index: int | str) -> str:
    return f"{candidate_id}:{prefix}:{index}"


def _make_edge(
    candidate_id: str,
    area_id: str,
    edge_id: str,
    from_node_id: str,
    to_node_id: str,
    edge_type: str,
    geometry: LineString,
    source_class: str,
    provenance: str,
    caveat_flags: list[str] | None = None,
) -> dict[str, Any]:
    length_m = max(float(geometry.length), 0.001)
    params = CABLE_PARAMETERS[edge_type]
    return {
        "electrical_edge_id": f"{candidate_id}:edge:{edge_id}",
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "from_node_id": from_node_id,
        "to_node_id": to_node_id,
        "edge_type": edge_type,
        "element_type": edge_type,
        "vn_kv": 0.4,
        "from_vn_kv": 0.4,
        "to_vn_kv": 0.4,
        "length_m": length_m,
        "length_km": length_m / 1000.0,
        "r_ohm_per_km": params["r_ohm_per_km"],
        "x_ohm_per_km": params["x_ohm_per_km"],
        "max_i_ka": params["max_i_ka"],
        "cable_type_id": params["cable_type_id"],
        "source_class": source_class,
        "provenance": provenance,
        "route_truth_status": "representative_road_routed_not_observed_cable_truth",
        "electrical_truth_status": "synthetic_representative_lv_edge",
        "caveat_flags": ";".join(caveat_flags or ["default_representative_parameters"]),
        "geometry": geometry,
    }


def attach_service_terminals_to_backbone(
    service_terminals: gpd.GeoDataFrame,
    backbone_graph: nx.Graph,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict[int, tuple[float, float]]]:
    candidate_id = str(service_terminals.iloc[0]["topology_candidate_id"])
    area_id = str(service_terminals.iloc[0]["secondary_area_id"])
    nodes = []
    edges = []
    terminal_attachment: dict[int, tuple[float, float]] = {}
    backbone_nodes = list(backbone_graph.nodes)
    for idx, terminal in service_terminals.iterrows():
        terminal_point = terminal.geometry
        nearest_backbone_node = min(backbone_nodes, key=lambda node: terminal_point.distance(_node_point(node)))
        terminal_attachment[int(terminal["cluster"])] = nearest_backbone_node
        node_id = str(terminal["service_terminal_id"])
        nodes.append(
            {
                "electrical_node_id": node_id,
                "secondary_area_id": area_id,
                "topology_candidate_id": candidate_id,
                "bus_role": "aggregated_service_terminal",
                "node_type": "service_terminal",
                "vn_kv": 0.4,
                "x": float(terminal_point.x),
                "y": float(terminal_point.y),
                "p_base_kw": float(terminal["p_base_kw"]),
                "q_base_kvar": float(terminal["q_base_kvar"]),
                "p_ev_capacity_kw": 0.0,
                "customer_count_proxy": int(terminal["customer_count_proxy"]),
                "uprn_count_proxy": int(terminal["uprn_count_proxy"]),
                "building_count_proxy": int(terminal["building_count_proxy"]),
                "source_class": "uprn_cluster_service_terminal",
                "truth_status": "premises_evidence_load_terminal_not_observed_service_cable",
                "road_snap_distance_m": float(terminal["road_snap_distance_m"]),
                "cluster_radius_m": float(terminal["cluster_radius_m"]),
                "terminal_position_caveat": str(terminal.get("terminal_position_caveat", "")),
                "geometry": terminal_point,
            }
        )
        edges.append(
            _make_edge(
                candidate_id,
                area_id,
                f"service_lateral:{int(terminal['cluster']):03d}",
                str(backbone_graph.nodes[nearest_backbone_node]["electrical_node_id"]),
                node_id,
                "service_lateral",
                LineString([_node_point(nearest_backbone_node), terminal_point]),
                "uprn_building_short_service_lateral",
                "UPRN/building evidence terminal to nearest shared road-routed backbone node",
                ["service_lateral_default_parameters"],
            )
        )
    return (
        gpd.GeoDataFrame(nodes, geometry="geometry", crs=CRS_BNG),
        gpd.GeoDataFrame(edges, geometry="geometry", crs=CRS_BNG),
        terminal_attachment,
    )


def attach_ev_stations_to_network(
    ev_stations: gpd.GeoDataFrame,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    area_polygon: Any,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if ev_stations.empty:
        return nodes, edges
    service_or_backbone = nodes[nodes["node_type"].astype(str).isin(["service_terminal", "backbone_node", "branch_node"])]
    candidate_id = str(nodes.iloc[0]["topology_candidate_id"])
    area_id = str(nodes.iloc[0]["secondary_area_id"])
    new_nodes = []
    new_edges = []
    for ev_idx, (_, ev) in enumerate(ev_stations.iterrows()):
        if not ev.geometry.within(area_polygon):
            continue
        nearest_idx = int(service_or_backbone.geometry.distance(ev.geometry).idxmin())
        nearest = service_or_backbone.loc[nearest_idx]
        ev_id = f"{candidate_id}:public_ev:{ev_idx:03d}"
        power_kw = safe_float(ev.get("charger_power_kw"), 7.4)
        new_nodes.append(
            {
                "electrical_node_id": ev_id,
                "secondary_area_id": area_id,
                "topology_candidate_id": candidate_id,
                "bus_role": "public_ev_load_terminal",
                "node_type": "public_ev",
                "vn_kv": 0.4,
                "x": float(ev.geometry.x),
                "y": float(ev.geometry.y),
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
                "p_ev_capacity_kw": power_kw,
                "customer_count_proxy": 0,
                "uprn_count_proxy": 0,
                "building_count_proxy": 0,
                "source_class": "public_ev_station_separate_controllable_load",
                "truth_status": "ev_load_point_not_base_premises_topology",
                "station_id": str(ev.get("station_id", ev_idx)),
                "synthetic_ev": False,
                "geometry": ev.geometry,
            }
        )
        new_edges.append(
            _make_edge(
                candidate_id,
                area_id,
                f"public_ev_lateral:{ev_idx:03d}",
                str(nearest["electrical_node_id"]),
                ev_id,
                "public_ev_lateral",
                LineString([nearest.geometry, ev.geometry]),
                "public_ev_separate_lateral",
                "public EV station attached separately to nearest valid network node",
                ["public_ev_not_base_topology"],
            )
        )
    if new_nodes:
        nodes = pd.concat([nodes, gpd.GeoDataFrame(new_nodes, geometry="geometry", crs=CRS_BNG)], ignore_index=True)
        edges = pd.concat([edges, gpd.GeoDataFrame(new_edges, geometry="geometry", crs=CRS_BNG)], ignore_index=True)
        nodes = gpd.GeoDataFrame(nodes, geometry="geometry", crs=CRS_BNG)
        edges = gpd.GeoDataFrame(edges, geometry="geometry", crs=CRS_BNG)
    return nodes, edges


def _node_lookup(nodes: pd.DataFrame) -> dict[str, pd.Series]:
    return {str(row["electrical_node_id"]): row for _, row in nodes.iterrows()}


def _root_node_id(nodes: pd.DataFrame) -> str:
    root = nodes[nodes["node_type"].astype(str).str.contains("transformer", case=False, na=False)]
    if root.empty:
        return str(nodes.iloc[0]["electrical_node_id"])
    return str(root.iloc[0]["electrical_node_id"])


def _edge_graph(edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    for _, edge in edges.iterrows():
        a = str(edge["from_node_id"])
        b = str(edge["to_node_id"])
        length = safe_float(edge.get("length_m"), 1.0)
        edge_id = str(edge["electrical_edge_id"])
        graph.add_edge(a, b, weight=max(length, 0.001), edge_id=edge_id)
    return graph


def _descendant_nodes_for_edge(graph: nx.Graph, root_id: str, from_id: str, to_id: str) -> set[str]:
    if from_id not in graph or to_id not in graph:
        return set()
    if not graph.has_edge(from_id, to_id):
        return set()
    work = graph.copy()
    work.remove_edge(from_id, to_id)
    components = list(nx.connected_components(work))
    root_component: set[str] = set()
    for component in components:
        if root_id in component:
            root_component = set(component)
            break
    if not root_component:
        return set()
    to_component = set()
    from_component = set()
    for component in components:
        if to_id in component:
            to_component = set(component)
        if from_id in component:
            from_component = set(component)
    if from_id in root_component and to_id not in root_component:
        return to_component
    if to_id in root_component and from_id not in root_component:
        return from_component
    return set()


def _edge_downstream_metrics(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, dict[str, Any]]:
    graph = _edge_graph(edges)
    root_id = _root_node_id(nodes)
    metrics: dict[str, dict[str, Any]] = {
        str(edge["electrical_edge_id"]): {
            "downstream_service_terminal_count": 0,
            "downstream_customer_count": 0,
            "downstream_base_kw": 0.0,
            "downstream_base_kvar": 0.0,
            "downstream_base_kva": 0.0,
            "estimated_current_a": 0.0,
            "planning_current_a": 0.0,
        }
        for _, edge in edges.iterrows()
    }
    edge_id_by_pair: dict[tuple[str, str], str] = {}
    for _, edge in edges.iterrows():
        a = str(edge["from_node_id"])
        b = str(edge["to_node_id"])
        edge_id_by_pair[(a, b)] = str(edge["electrical_edge_id"])
        edge_id_by_pair[(b, a)] = str(edge["electrical_edge_id"])

    service_nodes = nodes[nodes["node_type"].astype(str).eq("service_terminal")].copy()
    for _, node in service_nodes.iterrows():
        node_id = str(node["electrical_node_id"])
        try:
            path = nx.shortest_path(graph, root_id, node_id, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        p_kw = safe_float(node.get("p_base_kw"), 0.0)
        q_kvar = safe_float(node.get("q_base_kvar"), 0.0)
        customers = safe_int(node.get("customer_count_proxy"), 0)
        for idx in range(len(path) - 1):
            edge_id = edge_id_by_pair.get((str(path[idx]), str(path[idx + 1])))
            if edge_id is None:
                continue
            metrics[edge_id]["downstream_service_terminal_count"] += 1
            metrics[edge_id]["downstream_customer_count"] += customers
            metrics[edge_id]["downstream_base_kw"] += p_kw
            metrics[edge_id]["downstream_base_kvar"] += q_kvar
    for edge_id, item in metrics.items():
        p_kw = float(item["downstream_base_kw"])
        q_kvar = float(item["downstream_base_kvar"])
        s_kva = math.sqrt(p_kw * p_kw + q_kvar * q_kvar)
        current_a = (s_kva * 1000.0) / (math.sqrt(3.0) * 400.0) if s_kva > 0 else 0.0
        item["downstream_base_kva"] = float(s_kva)
        item["estimated_current_a"] = float(current_a)
        item["planning_current_a"] = float(current_a * 1.25)

    # Tree fallback for disconnected or non-shortest dangling edges.
    by_node = _node_lookup(nodes)
    for _, edge in edges.iterrows():
        edge_id = str(edge["electrical_edge_id"])
        if metrics[edge_id]["downstream_service_terminal_count"] > 0:
            continue
        descendants = _descendant_nodes_for_edge(graph, root_id, str(edge["from_node_id"]), str(edge["to_node_id"]))
        if not descendants:
            continue
        p_kw = 0.0
        q_kvar = 0.0
        customers = 0
        terminals = 0
        for node_id in descendants:
            node = by_node.get(node_id)
            if node is None:
                continue
            node_type = str(node.get("node_type", ""))
            if node_type == "public_ev":
                continue
            p_kw += safe_float(node.get("p_base_kw"), 0.0)
            q_kvar += safe_float(node.get("q_base_kvar"), 0.0)
            customers += safe_int(node.get("customer_count_proxy"), 0)
            if node_type == "service_terminal":
                terminals += 1
        s_kva = math.sqrt(p_kw * p_kw + q_kvar * q_kvar)
        current_a = (s_kva * 1000.0) / (math.sqrt(3.0) * 400.0) if s_kva > 0 else 0.0
        metrics[edge_id].update(
            {
                "downstream_service_terminal_count": int(terminals),
                "downstream_customer_count": int(customers),
                "downstream_base_kw": float(p_kw),
                "downstream_base_kvar": float(q_kvar),
                "downstream_base_kva": float(s_kva),
                "estimated_current_a": float(current_a),
                "planning_current_a": float(current_a * 1.25),
            }
        )
    return metrics


def _select_cable_class(edge_type: str, planning_current_a: float, downstream_customers: int, length_m: float = 0.0) -> dict[str, Any]:
    current_ka = planning_current_a / 1000.0
    if edge_type == "transformer_link":
        return {
            "cable_class_id": "idealized_transformer_link",
            "role": "transformer_link",
            "r_ohm_per_km": 0.001,
            "x_ohm_per_km": 0.001,
            "max_i_ka": 0.800,
            "caveat": "idealized transformer-to-LV-bus link",
            "source": "representative_lv_catalog",
        }
    if edge_type in {"service_lateral", "public_ev_lateral"}:
        if current_ka > 0.100 or downstream_customers > 35:
            return CABLE_CATALOG_BY_ID["service_lateral_large"]
        return CABLE_CATALOG_BY_ID["service_lateral_small"]
    if edge_type == "lv_backbone_road_segment":
        if current_ka <= 0.220 and downstream_customers <= 80 and length_m <= 60.0:
            return CABLE_CATALOG_BY_ID["lv_backbone_medium"]
        if current_ka <= 0.380 and downstream_customers <= 180:
            return CABLE_CATALOG_BY_ID["lv_backbone_large"]
        return CABLE_CATALOG_BY_ID["lv_backbone_extra_large"]
    if edge_type == "lv_branch_road_segment" and (length_m > 80.0 or downstream_customers > 80):
        if current_ka <= 0.330 and downstream_customers <= 160:
            return CABLE_CATALOG_BY_ID["lv_backbone_medium"]
        if current_ka <= 0.430 and downstream_customers <= 220:
            return CABLE_CATALOG_BY_ID["lv_backbone_large"]
        return CABLE_CATALOG_BY_ID["lv_backbone_extra_large"]
    if edge_type == "lv_branch_road_segment":
        if current_ka <= 0.240 and downstream_customers <= 70:
            return CABLE_CATALOG_BY_ID["lv_branch_medium"]
        if current_ka <= 0.330 and downstream_customers <= 140:
            return CABLE_CATALOG_BY_ID["lv_backbone_medium"]
        return CABLE_CATALOG_BY_ID["lv_backbone_large"]
    if current_ka <= 0.200 and downstream_customers <= 60:
        return CABLE_CATALOG_BY_ID["lv_branch_small"]
    if current_ka <= 0.265 and downstream_customers <= 100:
        return CABLE_CATALOG_BY_ID["lv_branch_medium"]
    if current_ka <= 0.330 and downstream_customers <= 140:
        return CABLE_CATALOG_BY_ID["lv_backbone_medium"]
    if current_ka <= 0.410 and downstream_customers <= 200:
        return CABLE_CATALOG_BY_ID["lv_backbone_large"]
    return CABLE_CATALOG_BY_ID["lv_backbone_extra_large"]


def apply_downstream_cable_sizing(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    planning_margin: float = 1.25,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    sized = edges.copy()
    metrics = _edge_downstream_metrics(nodes, sized)
    report_rows: list[dict[str, Any]] = []
    for idx, edge in sized.iterrows():
        edge_id = str(edge["electrical_edge_id"])
        item = metrics.get(edge_id, {})
        planning_current_a = safe_float(item.get("estimated_current_a"), 0.0) * planning_margin
        item["planning_current_a"] = planning_current_a
        cable = _select_cable_class(
            str(edge["edge_type"]),
            planning_current_a,
            safe_int(item.get("downstream_customer_count"), 0),
            safe_float(edge.get("length_m"), 0.0),
        )
        for key in ["r_ohm_per_km", "x_ohm_per_km", "max_i_ka"]:
            sized.at[idx, key] = cable[key]
        sized.at[idx, "cable_class_id"] = cable["cable_class_id"]
        sized.at[idx, "cable_type_id"] = cable["cable_class_id"]
        sized.at[idx, "cable_sizing_source"] = cable["source"]
        sized.at[idx, "cable_sizing_role"] = cable["role"]
        sized.at[idx, "planning_margin"] = planning_margin
        for key, value in item.items():
            sized.at[idx, key] = value
        flags = str(sized.at[idx, "caveat_flags"])
        if "downstream_load_sized" not in flags:
            flags = flags + ";downstream_load_sized"
        if str(edge["edge_type"]) in {"lv_backbone_road_segment", "lv_branch_road_segment"} and cable["role"] == "service_lateral":
            flags = flags + ";shared_edge_service_cable_blocked"
        sized.at[idx, "caveat_flags"] = flags.strip(";")
        report_rows.append(
            {
                "secondary_area_id": edge["secondary_area_id"],
                "electrical_edge_id": edge_id,
                "edge_type": edge["edge_type"],
                "length_m": safe_float(edge.get("length_m"), 0.0),
                **item,
                "planning_margin": planning_margin,
                "assigned_cable_class_id": cable["cable_class_id"],
                "assigned_role": cable["role"],
                "assigned_r_ohm_per_km": cable["r_ohm_per_km"],
                "assigned_x_ohm_per_km": cable["x_ohm_per_km"],
                "assigned_max_i_ka": cable["max_i_ka"],
                "catalog_caveat": cable["caveat"],
            }
        )
    return gpd.GeoDataFrame(sized, geometry="geometry", crs=CRS_BNG), pd.DataFrame(report_rows)


def _terminal_angle(transformer: Point, terminal: pd.Series) -> float:
    geom = terminal.geometry
    return math.atan2(float(geom.y) - float(transformer.y), float(geom.x) - float(transformer.x))


def _decode_attachment_node(value: Any) -> tuple[float, float] | None:
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
        if isinstance(parsed, (list, tuple)) and len(parsed) == 2:
            return (round(float(parsed[0]), 3), round(float(parsed[1]), 3))
    except Exception:
        return None
    return None


def apply_multi_feeder_root_splitting(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    service_terminals: gpd.GeoDataFrame,
    transformer: Point,
    road_graph: nx.Graph,
    root_node: tuple[float, float],
    config: BuilderConfig,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    if not config.enable_multi_feeder_split or len(service_terminals) <= 3:
        return nodes, edges, pd.DataFrame()
    total_customers = int(pd.to_numeric(service_terminals["customer_count_proxy"], errors="coerce").fillna(0).sum())
    feeder_count = int(math.ceil(total_customers / max(config.preferred_customers_per_feeder, 1)))
    feeder_count = max(config.min_outgoing_feeders, min(config.max_outgoing_feeders, feeder_count, len(service_terminals)))
    if feeder_count <= 1:
        return nodes, edges, pd.DataFrame()

    terms = service_terminals.copy().reset_index(drop=True)
    terms["angle"] = terms.apply(lambda row: _terminal_angle(transformer, row), axis=1)
    terms = terms.sort_values("angle").reset_index(drop=True)
    groups = [[] for _ in range(feeder_count)]
    group_customers = [0 for _ in range(feeder_count)]
    for _, terminal in terms.iterrows():
        target_idx = int(np.argmin(group_customers))
        groups[target_idx].append(terminal)
        group_customers[target_idx] += safe_int(terminal.get("customer_count_proxy"), 0)

    existing_edge_ids = set(edges["electrical_edge_id"].astype(str))
    root_bus = _root_node_id(nodes)
    node_ids = set(nodes["electrical_node_id"].astype(str))
    candidate_id = str(nodes.iloc[0]["topology_candidate_id"])
    area_id = str(nodes.iloc[0]["secondary_area_id"])
    new_edges: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    for feeder_idx, group in enumerate(groups):
        if not group:
            continue
        group_frame = gpd.GeoDataFrame(group, geometry="geometry", crs=CRS_BNG)
        group_frame["distance_from_transformer"] = group_frame.geometry.distance(transformer)
        head_row = group_frame.sort_values("distance_from_transformer").iloc[0]
        attachment = _decode_attachment_node(head_row.get("road_attachment_node"))
        if attachment is None:
            continue
        head_node_id = None
        for _, node in nodes.iterrows():
            if abs(safe_float(node.get("x")) - attachment[0]) < 0.01 and abs(safe_float(node.get("y")) - attachment[1]) < 0.01:
                head_node_id = str(node["electrical_node_id"])
                break
        if head_node_id is None or head_node_id not in node_ids:
            continue
        try:
            path = nx.shortest_path(road_graph, root_node, attachment, weight="weight")
        except Exception:
            path = [root_node, attachment]
        coords = [(transformer.x, transformer.y)]
        for node in path:
            coords.append((float(node[0]), float(node[1])))
        if coords[-1] != (attachment[0], attachment[1]):
            coords.append((attachment[0], attachment[1]))
        geometry = LineString(coords)
        edge_id = f"{candidate_id}:edge:multi_feeder_source:{feeder_idx:02d}"
        if edge_id in existing_edge_ids:
            continue
        group_kw = float(pd.to_numeric(group_frame["p_base_kw"], errors="coerce").fillna(0.0).sum())
        group_kvar = float(pd.to_numeric(group_frame["q_base_kvar"], errors="coerce").fillna(0.0).sum())
        group_kva = math.sqrt(group_kw * group_kw + group_kvar * group_kvar)
        current_a = (group_kva * 1000.0) / (math.sqrt(3.0) * 400.0) if group_kva > 0 else 0.0
        edge = _make_edge(
            candidate_id,
            area_id,
            f"multi_feeder_source:{feeder_idx:02d}",
            root_bus,
            head_node_id,
            "lv_backbone_road_segment",
            geometry,
            "calibrated_multi_feeder_root_split",
            "calibrated outgoing feeder source link along road-routed path to reduce artificial single-trunk concentration",
            ["fix1_multi_feeder_split", "representative_parallel_feeder_not_observed_cable_truth"],
        )
        edge["is_feeder_source_link"] = True
        edge["outgoing_feeder_id"] = f"feeder_{feeder_idx + 1:02d}"
        new_edges.append(edge)
        report_rows.append(
            {
                "secondary_area_id": area_id,
                "outgoing_feeder_id": f"feeder_{feeder_idx + 1:02d}",
                "feeder_head_node_id": head_node_id,
                "downstream_customers": int(group_customers[feeder_idx]),
                "downstream_service_terminals": int(len(group_frame)),
                "downstream_kw": group_kw,
                "downstream_kvar": group_kvar,
                "downstream_kva": group_kva,
                "estimated_current_a": current_a,
                "source_link_length_m": float(geometry.length),
                "warning_over_180_customers": bool(group_customers[feeder_idx] > config.warning_customers_per_feeder),
                "hard_over_250_customers": bool(group_customers[feeder_idx] > config.hard_customers_per_feeder),
            }
        )
    if new_edges:
        edges = pd.concat([edges, gpd.GeoDataFrame(new_edges, geometry="geometry", crs=CRS_BNG)], ignore_index=True)
        edges = gpd.GeoDataFrame(edges, geometry="geometry", crs=CRS_BNG)
    return nodes, edges, pd.DataFrame(report_rows)


def assign_edge_electrical_parameters(edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = edges.copy()
    for idx, edge in out.iterrows():
        params = CABLE_PARAMETERS[str(edge["edge_type"])]
        for key, value in params.items():
            out.at[idx, key] = value
        out.at[idx, "length_m"] = max(float(edge.geometry.length), 0.001)
        out.at[idx, "length_km"] = max(float(edge.geometry.length), 0.001) / 1000.0
        if str(edge["edge_type"]) == "service_lateral" and float(out.at[idx, "length_m"]) > 150.0:
            flags = str(out.at[idx, "caveat_flags"])
            out.at[idx, "caveat_flags"] = flags + ";long_service_lateral_review"
    return out


def validate_hierarchical_lv_topology(nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame) -> dict[str, Any]:
    from implementation_root.topology.phase3_9.pylovo_backbone_uprn_simbench_qa import compute_topology_qa

    return compute_topology_qa(nodes, edges)


def _base_load_budget(area_row: pd.Series, customer_count: int, config: BuilderConfig) -> dict[str, Any]:
    configured_admd = float(config.production_admd_kw_per_customer)
    uncapped_kw = configured_admd * max(int(customer_count), 1)
    onan_kva = max(safe_float(area_row.get("onan_kva_total"), 630.0), 1.0)
    target_utilization = max(min(float(config.production_base_target_transformer_utilization), 1.0), 0.01)
    cap_kw = onan_kva * 0.95 * target_utilization
    cap_applied = bool(config.enable_transformer_aware_base_load_cap and uncapped_kw > cap_kw)
    area_base_kw = cap_kw if cap_applied else uncapped_kw
    return {
        "area_base_kw": float(area_base_kw),
        "uncapped_area_base_kw": float(uncapped_kw),
        "area_base_cap_kw": float(cap_kw),
        "base_load_capped_to_transformer": cap_applied,
        "configured_production_admd_kw_per_customer": configured_admd,
        "effective_production_admd_kw_per_customer": float(area_base_kw / max(int(customer_count), 1)),
        "production_base_target_transformer_utilization": target_utilization,
    }


def _base_load_calibration(area_row: pd.Series, service_terminals: gpd.GeoDataFrame, admd_kw_per_customer: float) -> dict[str, Any]:
    total_p = float(service_terminals["p_base_kw"].sum())
    onan_kva = max(safe_float(area_row.get("onan_kva_total"), 630.0), 1.0)
    ratio = total_p / max(onan_kva * 0.95, 1.0)
    first = service_terminals.iloc[0] if len(service_terminals) else pd.Series(dtype=object)
    uncapped_kw = safe_float(first.get("uncapped_area_base_kw"), total_p)
    target_utilization = safe_float(first.get("production_base_target_transformer_utilization"), 0.85)
    cap_applied = bool(first.get("base_load_capped_to_transformer", False))
    configured_admd = safe_float(first.get("configured_production_admd_kw_per_customer"), admd_kw_per_customer)
    effective_admd = safe_float(first.get("effective_production_admd_kw_per_customer"), admd_kw_per_customer)
    uncapped_ratio = uncapped_kw / max(onan_kva * 0.95, 1.0)
    return {
        "secondary_area_id": str(area_row["secondary_area_id"]),
        "area_base_kw": total_p,
        "uncapped_area_base_kw": uncapped_kw,
        "area_base_cap_kw": safe_float(first.get("area_base_cap_kw"), onan_kva * 0.95 * target_utilization),
        "onan_kva_total": onan_kva,
        "base_to_transformer_usable_ratio": ratio,
        "uncapped_base_to_transformer_usable_ratio": uncapped_ratio,
        "production_base_no_ev_plausible": bool(ratio <= target_utilization),
        "production_invalid_due_base_overload": bool(ratio >= 1.0),
        "base_load_capped_to_transformer": cap_applied,
        "admd_kw_per_customer": effective_admd,
        "configured_admd_kw_per_customer": configured_admd,
        "production_base_target_transformer_utilization": target_utilization,
        "base_formula": (
            f"area_base_kw = min({configured_admd:.2f} kW/customer * customer_count_proxy, "
            f"{target_utilization:.0%} of usable transformer kVA); terminal allocation by terminal_weight"
        ),
        "caveat": "UK diversified ADMD proxy with transformer-aware production-base cap; not SimBench magnitude.",
    }


def _prepare_service_terminals(
    area_id: str,
    area_row: pd.Series,
    terminals: gpd.GeoDataFrame,
    road_graph: nx.Graph,
    terminal_nodes: list[tuple[float, float]],
    config: BuilderConfig,
) -> gpd.GeoDataFrame:
    candidate_id = f"pylovo_backbone_uprn_simbench:{area_id}:{config.area_count}area_{config.snapshot_suffix}"
    terminals = _ensure_service_terminal_schema(terminals)
    if "terminal_weight" not in terminals.columns:
        terminals = _ensure_service_terminal_schema(terminals.assign(terminal_weight=terminals.get("customer_count_proxy", 1)))
    terminals["customer_count_proxy"] = pd.to_numeric(terminals["customer_count_proxy"], errors="coerce").fillna(1).clip(lower=1)
    terminals["terminal_weight"] = pd.to_numeric(terminals["terminal_weight"], errors="coerce").fillna(terminals["customer_count_proxy"]).clip(lower=0.001)
    customer_count = max(
        safe_int(area_row.get("customer_count"), 0),
        int(terminals["customer_count_proxy"].sum()) if len(terminals) else 0,
        1,
    )
    total_weight = max(float(terminals["terminal_weight"].sum()), 1.0)
    base_budget = _base_load_budget(area_row, customer_count, config)
    area_base_kw = float(base_budget["area_base_kw"])
    prepared = terminals.copy().reset_index(drop=True)
    prepared["secondary_area_id"] = area_id
    prepared["topology_candidate_id"] = candidate_id
    prepared["service_terminal_id"] = [
        f"{candidate_id}:service_terminal:{idx:03d}" for idx in range(len(prepared))
    ]
    prepared["terminal_weight"] = prepared["terminal_weight"].clip(lower=0.001)
    prepared["p_base_kw"] = area_base_kw * prepared["terminal_weight"] / total_weight
    prepared["q_base_kvar"] = prepared["p_base_kw"].map(lambda value: q_from_pf(float(value), config.service_pf))
    for key, value in base_budget.items():
        prepared[key] = value
    snap_distances = []
    snapped_points = []
    position_caveats = []
    for node in terminal_nodes:
        point = _node_point(node)
        snapped_points.append(point)
        row_idx = len(snap_distances)
        distance = float(point.distance(prepared.iloc[row_idx].geometry))
        snap_distances.append(distance)
        if distance > config.terminal_road_snap_max_m:
            prepared.at[row_idx, "geometry"] = point
            position_caveats.append("terminal_reprojected_to_road_attachment_due_outlier_snap")
        else:
            position_caveats.append("")
    prepared["road_attachment_node"] = [json.dumps(list(node)) for node in terminal_nodes]
    prepared["road_snap_distance_m"] = snap_distances
    prepared["road_attachment_x"] = [point.x for point in snapped_points]
    prepared["road_attachment_y"] = [point.y for point in snapped_points]
    prepared["terminal_position_caveat"] = position_caveats
    return prepared


def build_area_topology(area_id: str, output_root: Path = TOPOLOGY_ROOT, config: BuilderConfig | None = None) -> dict[str, Any]:
    cfg = config or BuilderConfig()
    area_row = load_area_polygon(area_id)
    polygon = area_row.get("area_geometry", area_row.get("geometry"))
    transformer = load_transformer_anchor(area_id)
    uprn, buildings, evidence = load_uprn_building_evidence(area_id)
    roads = load_area_roads(area_id)
    existing_backbone = extract_existing_pylovo_backbone(area_id)
    ev_stations = load_public_ev_for_area(area_id)
    raw_terminals = cluster_premises_to_service_terminals(
        uprn,
        buildings,
        max(safe_int(area_row.get("customer_count"), 0), len(uprn), len(buildings), 1),
        cfg,
    )
    raw_terminals = _ensure_service_terminal_schema(raw_terminals)
    if raw_terminals.empty:
        raw_terminals = _fallback_service_terminal(area_row, polygon, transformer)
    road_graph = build_area_road_graph(polygon, roads)
    backbone, root_node, terminal_nodes, backbone_meta = build_road_routed_backbone(
        transformer,
        list(raw_terminals.geometry),
        road_graph,
        existing_backbone=existing_backbone,
    )
    backbone = simplify_backbone_tree(backbone)
    service_terminals = _prepare_service_terminals(area_id, area_row, raw_terminals, road_graph, terminal_nodes, cfg)
    candidate_id = str(service_terminals.iloc[0]["topology_candidate_id"])

    node_rows = [
        {
            "electrical_node_id": f"{candidate_id}:lv_transformer_bus",
            "secondary_area_id": area_id,
            "topology_candidate_id": candidate_id,
            "bus_role": "lv_transformer_bus",
            "node_type": "transformer",
            "vn_kv": 0.4,
            "x": float(transformer.x),
            "y": float(transformer.y),
            "p_base_kw": 0.0,
            "q_base_kvar": 0.0,
            "p_ev_capacity_kw": 0.0,
            "customer_count_proxy": 0,
            "uprn_count_proxy": 0,
            "building_count_proxy": 0,
            "source_class": "ukpn_secondary_transformer_anchor",
            "truth_status": "ukpn_anchor_not_hidden_lv_cable_truth",
            "geometry": transformer,
        }
    ]
    road_node_to_id: dict[tuple[float, float], str] = {}
    if root_node not in backbone:
        backbone.add_node(root_node, geometry=_node_point(root_node))

    def _append_backbone_node_row(node: tuple[float, float], node_id: str, degree: int) -> None:
        point = _node_point(node)
        node_rows.append(
            {
                "electrical_node_id": node_id,
                "secondary_area_id": area_id,
                "topology_candidate_id": candidate_id,
                "bus_role": "lv_backbone_bus" if degree > 2 else "lv_branch_bus",
                "node_type": "backbone_node" if degree > 2 or node == root_node else "branch_node",
                "vn_kv": 0.4,
                "x": float(point.x),
                "y": float(point.y),
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
                "p_ev_capacity_kw": 0.0,
                "customer_count_proxy": 0,
                "uprn_count_proxy": 0,
                "building_count_proxy": 0,
                "source_class": "os_road_routed_backbone_with_pylovo_prior" if backbone_meta["pylovo_backbone_used_as_prior"] else "os_road_routed_backbone",
                "truth_status": "representative_road_backbone_not_observed_cable_truth",
                "geometry": point,
            }
        )

    for idx, node in enumerate(backbone.nodes):
        degree = int(backbone.degree[node])
        node_id = _electrical_node_id(candidate_id, "road_node", f"{idx:04d}")
        road_node_to_id[node] = node_id
        backbone.nodes[node]["electrical_node_id"] = node_id
        _append_backbone_node_row(node, node_id, degree)

    root_road_node_id = road_node_to_id.get(root_node)
    if root_road_node_id is None and road_node_to_id:
        root_point = _node_point(root_node)
        nearest_root_node = min(road_node_to_id, key=lambda node: _node_point(node).distance(root_point))
        if _node_point(nearest_root_node).distance(root_point) <= 1.0:
            root_road_node_id = road_node_to_id[nearest_root_node]
    if root_road_node_id is None:
        node_id = _electrical_node_id(candidate_id, "road_node", f"{len(road_node_to_id):04d}")
        road_node_to_id[root_node] = node_id
        backbone.add_node(root_node, geometry=_node_point(root_node), electrical_node_id=node_id)
        root_road_node_id = node_id
        _append_backbone_node_row(root_node, node_id, int(backbone.degree[root_node]))

    edge_rows = [
        _make_edge(
            candidate_id,
            area_id,
            "transformer_link",
            f"{candidate_id}:lv_transformer_bus",
            root_road_node_id,
            "transformer_link",
            LineString([transformer, _node_point(root_node)]),
            "ukpn_anchor_to_road_backbone",
            "transformer anchor linked to nearest road-routed LV backbone node",
            ["not_observed_transformer_tail"],
        )
    ]
    for idx, (a, b, data) in enumerate(backbone.edges(data=True)):
        degree_max = max(int(backbone.degree[a]), int(backbone.degree[b]))
        edge_type = "lv_backbone_road_segment" if degree_max > 2 or a == root_node or b == root_node else "lv_branch_road_segment"
        edge_rows.append(
            _make_edge(
                candidate_id,
                area_id,
                f"{edge_type}:{idx:04d}",
                road_node_to_id[a],
                road_node_to_id[b],
                edge_type,
                data.get("geometry") or LineString([a, b]),
                data.get("source_class", "os_road_shortest_path"),
                "shared road-routed shortest-path tree from transformer to terminal attachments",
                ["pylovo_prior_available"] if backbone_meta["pylovo_backbone_used_as_prior"] else ["os_road_prior_only"],
            )
        )

    nodes = gpd.GeoDataFrame(node_rows, geometry="geometry", crs=CRS_BNG)
    edges = gpd.GeoDataFrame(edge_rows, geometry="geometry", crs=CRS_BNG)
    service_nodes, service_edges, _ = attach_service_terminals_to_backbone(service_terminals, backbone)
    nodes = pd.concat([nodes, service_nodes], ignore_index=True)
    edges = pd.concat([edges, service_edges], ignore_index=True)
    nodes = gpd.GeoDataFrame(nodes, geometry="geometry", crs=CRS_BNG)
    edges = gpd.GeoDataFrame(edges, geometry="geometry", crs=CRS_BNG)
    nodes, edges = attach_ev_stations_to_network(ev_stations, nodes, edges, polygon)
    nodes, edges, feeder_split_report = apply_multi_feeder_root_splitting(
        nodes,
        edges,
        service_terminals,
        transformer,
        road_graph,
        root_node,
        cfg,
    )
    edges = assign_edge_electrical_parameters(gpd.GeoDataFrame(edges, geometry="geometry", crs=CRS_BNG))
    cable_sizing_report = pd.DataFrame()
    if cfg.enable_downstream_cable_sizing:
        edges, cable_sizing_report = apply_downstream_cable_sizing(nodes, edges)

    evidence = evidence.copy()
    evidence["topology_candidate_id"] = candidate_id
    service_terminals = service_terminals.copy()
    service_terminals["area_base_kw"] = float(service_terminals["p_base_kw"].sum())
    calibration = _base_load_calibration(area_row, service_terminals, cfg.production_admd_kw_per_customer)
    qa = validate_hierarchical_lv_topology(nodes, edges)
    candidate = {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "candidate_type": "pylovo_backbone_uprn_simbench_road_routed",
        "candidate_rank": 1,
        "constructor_name": "pylovo_backbone_uprn_simbench_builder",
        "service_terminal_count": int((nodes["node_type"] == "service_terminal").sum()),
        "load_bus_count": int(nodes["node_type"].isin(["service_terminal", "public_ev"]).sum()),
        "edge_count": int(len(edges)),
        "uprn_count": int(len(uprn)),
        "building_count": int(len(buildings)),
        "public_ev_count": int(len(ev_stations)),
        "customer_count_proxy": int(max(safe_int(area_row.get("customer_count"), 0), len(uprn), len(buildings), 1)),
        "area_base_kw": calibration["area_base_kw"],
        "uncapped_area_base_kw": calibration["uncapped_area_base_kw"],
        "onan_kva_total": calibration["onan_kva_total"],
        "base_to_transformer_usable_ratio": calibration["base_to_transformer_usable_ratio"],
        "uncapped_base_to_transformer_usable_ratio": calibration["uncapped_base_to_transformer_usable_ratio"],
        "base_load_capped_to_transformer": calibration["base_load_capped_to_transformer"],
        "production_base_invalid": calibration["production_invalid_due_base_overload"],
        "production_admd_kw_per_customer": calibration["admd_kw_per_customer"],
        "configured_production_admd_kw_per_customer": calibration["configured_admd_kw_per_customer"],
        "production_base_target_transformer_utilization": calibration["production_base_target_transformer_utilization"],
        "outgoing_feeder_count": int(feeder_split_report["outgoing_feeder_id"].nunique()) if not feeder_split_report.empty else 1,
        "max_downstream_customers_per_feeder": int(feeder_split_report["downstream_customers"].max()) if not feeder_split_report.empty else int(_candidate_downstream_customers := service_terminals["customer_count_proxy"].sum()),
        "max_downstream_kw_per_feeder": float(feeder_split_report["downstream_kw"].max()) if not feeder_split_report.empty else float(service_terminals["p_base_kw"].sum()),
        "downstream_cable_sizing_applied": bool(cfg.enable_downstream_cable_sizing),
        "pylovo_backbone_used_as_prior": backbone_meta["pylovo_backbone_used_as_prior"],
        "existing_pylovo_backbone_edge_count": backbone_meta["existing_pylovo_backbone_edge_count"],
        "source_class": "ukpn_anchor_os_road_uprn_building_pylovo_prior",
        "truth_status": "representative_synthetic_not_hidden_ukpn_cable_truth",
        **{f"qa_{key}": value for key, value in qa.items() if isinstance(value, (int, float, bool, str))},
    }

    write_topology_outputs(area_id, nodes, edges, {"evidence_points": evidence, "service_terminals": service_terminals}, output_root)
    return {
        "area_id": area_id,
        "nodes": nodes,
        "edges": edges,
        "evidence": evidence,
        "service_terminals": service_terminals,
        "candidate": candidate,
        "qa": qa,
        "calibration": calibration,
        "cable_sizing_report": cable_sizing_report,
        "feeder_split_report": feeder_split_report,
        "roads": roads,
        "uprn": uprn,
        "buildings": buildings,
        "ev_stations": ev_stations,
        "polygon": polygon,
    }


def write_topology_outputs(
    area_id: str,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    evidence_layers: dict[str, gpd.GeoDataFrame],
    output_root: Path = TOPOLOGY_ROOT,
) -> None:
    area_dir = output_root / "area_work" / area_slug(area_id)
    area_dir.mkdir(parents=True, exist_ok=True)
    nodes.to_parquet(area_dir / "electrical_nodes.parquet", index=False)
    edges.to_parquet(area_dir / "electrical_edges.parquet", index=False)
    for name, layer in evidence_layers.items():
        layer.to_parquet(area_dir / f"{name}.parquet", index=False)


def write_cable_parameter_report(output_root: Path = TOPOLOGY_ROOT) -> dict[str, Any]:
    report = {
        "artifact": "pylovo_backbone_uprn_simbench_cable_parameter_report",
        "generated_at_utc": now_utc(),
        "edge_types": CABLE_PARAMETERS,
        "rules": [
            "lv_backbone_road_segment and lv_branch_road_segment use LV main/feeder representative parameters.",
            "service_lateral and public_ev_lateral use weaker lateral parameters.",
            "long backbone/branch edges are never typed as service_lateral.",
            "all defaults are representative parameters and not hidden UKPN cable truth.",
        ],
    }
    write_json(REPORTS / "pylovo_backbone_uprn_simbench_cable_parameter_report.json", report)
    lines = [
        "# PyLoVo Backbone UPRN SimBench Cable Parameter Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "| Edge type | r ohm/km | x ohm/km | max i kA | Cable type |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for edge_type, params in CABLE_PARAMETERS.items():
        lines.append(
            f"| `{edge_type}` | {params['r_ohm_per_km']} | {params['x_ohm_per_km']} | {params['max_i_ka']} | `{params['cable_type_id']}` |"
        )
    lines += ["", "## Rules", ""]
    lines += [f"- {item}" for item in report["rules"]]
    (REPORTS / "pylovo_backbone_uprn_simbench_cable_parameter_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def _report_prefix(snapshot_suffix: str, area_count: int = 5) -> str:
    suffix = str(snapshot_suffix).strip() or "001"
    base = "pylovo_backbone_uprn_simbench" if suffix == "001" else f"pylovo_backbone_uprn_simbench_{suffix}"
    return base if int(area_count) == 5 else f"{base}_{int(area_count):03d}"


def write_cable_sizing_report(rows: pd.DataFrame, snapshot_suffix: str = "fix1", area_count: int = 5) -> dict[str, Any]:
    prefix = _report_prefix(snapshot_suffix, area_count)
    rows = rows.copy()
    csv_path = REPORTS / f"{prefix}_cable_sizing_report.csv"
    json_path = REPORTS / f"{prefix}_cable_sizing_report.json"
    md_path = REPORTS / f"{prefix}_cable_sizing_report.md"
    rows.to_csv(csv_path, index=False)
    class_counts = rows["assigned_cable_class_id"].astype(str).value_counts().to_dict() if not rows.empty else {}
    report = {
        "artifact": f"{prefix}_cable_sizing_report",
        "generated_at_utc": now_utc(),
        "catalog": REPRESENTATIVE_LV_CABLE_CATALOG,
        "edge_count": int(len(rows)),
        "assigned_cable_class_distribution": class_counts,
        "rules": [
            "downstream service-terminal/customer load is computed from the rooted electrical graph",
            "three-phase current uses I_A = S_kVA * 1000 / (sqrt(3) * 400)",
            "planning margin defaults to 1.25",
            "shared branch/backbone edges are never downgraded to service cable classes",
            "catalog values are representative LV parameters, not observed UKPN cable truth",
        ],
        "rows": rows.to_dict("records"),
    }
    write_json(json_path, report)
    lines = [
        "# PyLoVo Backbone UPRN SimBench Fix1 Cable Sizing Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"- Edges sized: `{report['edge_count']}`",
        f"- Cable class distribution: `{class_counts}`",
        "",
        "| Cable class | Count |",
        "| --- | ---: |",
    ]
    for key, value in class_counts.items():
        lines.append(f"| `{key}` | {value} |")
    lines += ["", "## Rules", ""]
    lines += [f"- {item}" for item in report["rules"]]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


def write_feeder_split_report(rows: pd.DataFrame, snapshot_suffix: str = "fix1", area_count: int = 5) -> dict[str, Any]:
    prefix = _report_prefix(snapshot_suffix, area_count)
    csv_path = REPORTS / f"{prefix}_feeder_split_report.csv"
    json_path = REPORTS / f"{prefix}_feeder_split_report.json"
    md_path = REPORTS / f"{prefix}_feeder_split_report.md"
    rows = rows.copy()
    rows.to_csv(csv_path, index=False)
    summary = []
    if not rows.empty:
        for area_id, group in rows.groupby("secondary_area_id"):
            summary.append(
                {
                    "secondary_area_id": area_id,
                    "outgoing_feeder_count": int(group["outgoing_feeder_id"].nunique()),
                    "max_downstream_customers": int(group["downstream_customers"].max()),
                    "max_downstream_kw": float(group["downstream_kw"].max()),
                    "max_feeder_current_a": float(group["estimated_current_a"].max()),
                    "hard_over_250_count": int(group["hard_over_250_customers"].sum()),
                }
            )
    report = {
        "artifact": f"{prefix}_feeder_split_report",
        "generated_at_utc": now_utc(),
        "summary": summary,
        "rows": rows.to_dict("records"),
        "caveat": "Feeder split is a representative electrical calibration using road-routed feeder source links, not observed UKPN feeder truth.",
    }
    write_json(json_path, report)
    lines = [
        "# PyLoVo Backbone UPRN SimBench Fix1 Feeder Split Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "| Area | Feeders | Max customers/feed | Max kW/feed | Max current A | Hard >250 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary:
        lines.append(
            f"| `{item['secondary_area_id']}` | {item['outgoing_feeder_count']} | "
            f"{item['max_downstream_customers']} | {item['max_downstream_kw']:.2f} | "
            f"{item['max_feeder_current_a']:.1f} | {item['hard_over_250_count']} |"
        )
    lines += ["", report["caveat"]]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report


def build_many_topologies(
    area_ids: list[str],
    output_root: Path = TOPOLOGY_ROOT,
    config: BuilderConfig | None = None,
    scenario_root: Path | None = None,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = config or BuilderConfig()
    scenario_root = scenario_root or scenario_root_for_suffix(cfg.snapshot_suffix, cfg.area_count)
    all_nodes: list[gpd.GeoDataFrame] = []
    all_edges: list[gpd.GeoDataFrame] = []
    all_evidence: list[gpd.GeoDataFrame] = []
    all_terminals: list[gpd.GeoDataFrame] = []
    candidates: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    cable_sizing_rows: list[pd.DataFrame] = []
    feeder_split_rows: list[pd.DataFrame] = []
    area_payloads = []
    build_start = time.perf_counter()
    _progress_log(f"topology build starting for {len(area_ids)} areas -> {output_root}")
    for area_index, area_id in enumerate(area_ids, start=1):
        area_start = time.perf_counter()
        _progress_log(f"topology area {area_index}/{len(area_ids)} start: {area_id}")
        payload = build_area_topology(area_id, output_root=output_root, config=cfg)
        area_payloads.append(payload)
        all_nodes.append(payload["nodes"])
        all_edges.append(payload["edges"])
        all_evidence.append(payload["evidence"])
        all_terminals.append(payload["service_terminals"])
        candidates.append(payload["candidate"])
        qa_rows.append({"secondary_area_id": area_id, **payload["qa"]})
        calibration_rows.append(payload["calibration"])
        if not payload["cable_sizing_report"].empty:
            cable_sizing_rows.append(payload["cable_sizing_report"])
        if not payload["feeder_split_report"].empty:
            feeder_split_rows.append(payload["feeder_split_report"])
        _progress_log(
            "topology area "
            f"{area_index}/{len(area_ids)} done in {_format_duration(time.perf_counter() - area_start)}; "
            f"nodes={len(payload['nodes'])}, edges={len(payload['edges'])}, terminals={len(payload['service_terminals'])}; "
            f"{_eta_text(build_start, area_index, len(area_ids))}"
        )

    _progress_log("writing combined topology parquet outputs")
    nodes = gpd.GeoDataFrame(pd.concat(all_nodes, ignore_index=True), geometry="geometry", crs=CRS_BNG)
    edges = gpd.GeoDataFrame(pd.concat(all_edges, ignore_index=True), geometry="geometry", crs=CRS_BNG)
    evidence = gpd.GeoDataFrame(pd.concat(all_evidence, ignore_index=True), geometry="geometry", crs=CRS_BNG)
    terminals = gpd.GeoDataFrame(pd.concat(all_terminals, ignore_index=True), geometry="geometry", crs=CRS_BNG)
    candidates_df = pd.DataFrame(candidates)
    qa_df = pd.DataFrame(qa_rows)
    calibration_df = pd.DataFrame(calibration_rows)

    nodes.to_parquet(output_root / "electrical_nodes.parquet", index=False)
    edges.to_parquet(output_root / "electrical_edges.parquet", index=False)
    evidence.to_parquet(output_root / "evidence_points.parquet", index=False)
    terminals.to_parquet(output_root / "service_terminals.parquet", index=False)
    candidates_df.to_parquet(output_root / "topology_candidates.parquet", index=False)
    qa_df.to_parquet(output_root / "topology_qa.parquet", index=False)
    scenario_root.mkdir(parents=True, exist_ok=True)
    calibration_df.to_parquet(scenario_root / "base_load_calibration.parquet", index=False)
    write_cable_parameter_report(output_root)
    cable_report = None
    feeder_report = None
    if cable_sizing_rows:
        cable_df = pd.concat(cable_sizing_rows, ignore_index=True)
        cable_df.to_parquet(output_root / "cable_sizing.parquet", index=False)
        cable_report = write_cable_sizing_report(cable_df, cfg.snapshot_suffix, cfg.area_count)
    if feeder_split_rows:
        feeder_df = pd.concat(feeder_split_rows, ignore_index=True)
        feeder_df.to_parquet(output_root / "feeder_split.parquet", index=False)
        feeder_report = write_feeder_split_report(feeder_df, cfg.snapshot_suffix, cfg.area_count)
    _progress_log(f"topology build complete in {_format_duration(time.perf_counter() - build_start)}")
    return {
        "nodes": nodes,
        "edges": edges,
        "evidence": evidence,
        "service_terminals": terminals,
        "candidates": candidates_df,
        "qa": qa_df,
        "calibration": calibration_df,
        "cable_sizing_report": cable_report,
        "feeder_split_report": feeder_report,
        "area_payloads": area_payloads,
    }
