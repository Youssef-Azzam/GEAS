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
