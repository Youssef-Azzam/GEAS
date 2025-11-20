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
