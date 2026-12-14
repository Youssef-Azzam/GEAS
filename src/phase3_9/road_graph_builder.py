"""Build Phase 3.9 road-prior routing graphs.

Roads are used only as civil-route priors for later candidate LV feeder
generation. The outputs in this module deliberately avoid electrical voltage
fields and do not claim observed UKPN cable truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry

from src.phase3_9.config import Phase39Config


ROAD_NODES_PARQUET = "road_graph_nodes.parquet"
ROAD_EDGES_PARQUET = "road_graph_edges.parquet"
SNAP_POINTS_PARQUET = "road_snap_points.parquet"
ROUTE_MATRIX_PARQUET = "route_distance_matrix.parquet"
REPORT_JSON = "road_graph_report.json"

AREA_ID_COLUMN = "secondary_area_id"
SOURCE_CLASS = "os_open_roads_or_openmap_road_prior"
ROUTE_TRUTH_STATUS = "observed_road_corridor_not_cable"


@dataclass(frozen=True)
class RoadGraphSettings:
    """Configurable road-prior graph construction parameters."""

    area_buffer_m: float = 50.0
    snap_review_threshold_m: float = 100.0
    pilot_area_limit: int = 5
    max_matrix_points_per_area: int = 120
    water_crossing_penalty_m: float = 250.0
    barrier_penalty_m: float = 500.0
    block_barrier_crossings: bool = False
    node_rounding_dp: int = 3
    routing_costs: dict = None

    def __post_init__(self):
        if self.routing_costs is None:
            object.__setattr__(self, 'routing_costs', _DEFAULT_ROUTING_COSTS.copy())


_DEFAULT_ROUTING_COSTS = {
    "local_road": 1.0,
    "minor_road": 1.5,
    "major_road": 5.0,
    "motorway_or_trunk": 10.0,
    "water_intersection": 20.0,
    "rail_intersection": 15.0,
    "straight_line_fallback": 50.0,
    "unknown_road_class": 2.0,
}


def build_road_graph_for_area(
    area: gpd.GeoSeries | pd.Series | dict[str, Any],
    roads: gpd.GeoDataFrame,
    config: Phase39Config,
) -> nx.MultiGraph:
    """Build a simple NetworkX road-prior graph for one secondary area.

    Roads are spatially filtered to the area geometry plus a configurable
    buffer. Disconnected road graphs retain the largest connected component;
    this keeps later shortest-path calls predictable while snap outputs still
    flag far-away points for review.
    """

    settings = _load_settings(config)
    area_id = str(_area_value(area, AREA_ID_COLUMN, "unknown_area"))
    area_geometry = _area_geometry(area)
    if area_geometry is None or area_geometry.is_empty:
        return _empty_graph(area_id, "area_missing_geometry")

    roads = _ensure_gdf(roads).to_crs("EPSG:27700")
    area_buffer = area_geometry.buffer(settings.area_buffer_m)
    area_roads = roads[roads.geometry.notna() & roads.intersects(area_buffer)].copy()
    area_roads = area_roads[~area_roads.geometry.is_empty].copy()
    if area_roads.empty:
        return _empty_graph(area_id, "no_roads_in_area_buffer")

    barriers = load_optional_barrier_layers(config)
    barrier_union = _barrier_union_for_area(barriers, area_buffer)
    graph = nx.MultiGraph()
    graph.graph.update(
        {
            "secondary_area_id": area_id,
            "area_buffer_m": settings.area_buffer_m,
            "component_count_before_filter": 0,
            "dropped_component_count": 0,
            "dropped_node_count": 0,
            "status": "built",
        }
    )

    edge_counter = 0
    for row in area_roads.itertuples(index=False):
        for part_index, line in enumerate(_iter_lines(row.geometry)):
            if line.length <= 0:
                continue
            if settings.block_barrier_crossings and barrier_union is not None and line.intersects(barrier_union):
                continue

            from_node_key = _road_node_key(row, "start_node", line.coords[0], settings)
            to_node_key = _road_node_key(row, "end_node", line.coords[-1], settings)
            if from_node_key == to_node_key:
                continue

            from_node_id = f"{area_id}:road_node:{from_node_key}"
            to_node_id = f"{area_id}:road_node:{to_node_key}"
            _add_node(graph, from_node_id, line.coords[0])
            _add_node(graph, to_node_id, line.coords[-1])

            source_id = _safe_text(getattr(row, "id", None), f"generated_{edge_counter}")
            road_edge_id = f"{area_id}:road_edge:{source_id}:{part_index}"
            length_m = _positive_length(row, line)
            water_crossing_penalty = _barrier_penalty(line, barrier_union, settings.water_crossing_penalty_m)
            barrier_penalty = _barrier_penalty(line, barrier_union, settings.barrier_penalty_m)
            road_class_str = _road_class(row)
            road_class_weight = _road_class_weight(road_class_str, settings.routing_costs)
            weighted_length_m = length_m * road_class_weight
            graph.add_edge(
                from_node_id,
                to_node_id,
                key=road_edge_id,
                road_edge_id=road_edge_id,
                from_road_node_id=from_node_id,
                to_road_node_id=to_node_id,
                geometry=line,
                length_m=length_m,
                weight_m=weighted_length_m + water_crossing_penalty + barrier_penalty,
                road_class=road_class_str,
                road_class_weight=road_class_weight,
                source_layer="os_open_roads_london",
                source_class=SOURCE_CLASS,
                route_truth_status=ROUTE_TRUTH_STATUS,
                water_crossing_penalty=water_crossing_penalty,
                barrier_penalty=barrier_penalty,
            )
            edge_counter += 1

    if graph.number_of_edges() == 0:
        return _empty_graph(area_id, "no_positive_length_road_edges")

    components = list(nx.connected_components(graph))
    graph.graph["component_count_before_filter"] = len(components)
    if len(components) > 1:
        largest = max(components, key=len)
        dropped_nodes = graph.number_of_nodes() - len(largest)
        graph = graph.subgraph(largest).copy()
        graph.graph.update(
            {
                "secondary_area_id": area_id,
                "area_buffer_m": settings.area_buffer_m,
                "component_count_before_filter": len(components),
                "dropped_component_count": len(components) - 1,
                "dropped_node_count": dropped_nodes,
                "status": "largest_component_retained",
            }
        )

    return graph


def load_optional_barrier_layers(config: Phase39Config) -> dict[str, gpd.GeoDataFrame]:
    """Load optional water/barrier support layers registered in the config."""

    barrier_layers: dict[str, gpd.GeoDataFrame] = {}
    for key, item in config.optional_inputs.items():
        key_lower = key.lower()
        if not any(token in key_lower for token in ("water", "barrier", "river")):
            continue
        if not item.path.exists():
            continue
        frames = []
        for file_path in _parquet_files(item.path):
            try:
                frame = gpd.read_parquet(file_path)
            except Exception:
                continue
            if frame.empty or "geometry" not in frame.columns:
                continue
            if frame.crs is None:
                frame = frame.set_crs("EPSG:27700")
            frame = frame.to_crs("EPSG:27700")
            frame["support_layer_key"] = key
            frames.append(frame[["support_layer_key", "geometry"]])
        if frames:
            barrier_layers[key] = pd.concat(frames, ignore_index=True)
            barrier_layers[key] = gpd.GeoDataFrame(barrier_layers[key], geometry="geometry", crs="EPSG:27700")
    return barrier_layers


def snap_points_to_road_graph(
    points: gpd.GeoDataFrame,
    graph: nx.MultiGraph,
    config: Phase39Config,
) -> gpd.GeoDataFrame:
    """Snap demand points to nearest retained road graph node.

    Points farther than the configured threshold remain snapped for later
    fallback routing, but are flagged for review.
    """

    settings = _load_settings(config)
    points = _ensure_gdf(points).to_crs("EPSG:27700")
    point_rows = points[points.geometry.notna()].copy()
    if point_rows.empty:
        return _empty_snap_points()

    node_records = _node_records(graph)
    if not node_records:
        rows = []
        for row in point_rows.itertuples(index=False):
            rows.append(
                {
                    "demand_point_id": str(getattr(row, "demand_point_id")),
                    AREA_ID_COLUMN: _safe_text(getattr(row, AREA_ID_COLUMN, None), ""),
                    "nearest_road_node_id": pd.NA,
                    "geometry": row.geometry,
                    "snap_distance_m": float("nan"),
                    "snap_method": "no_road_graph_available_straight_line_review",
                    "review_required": True,
                    "review_reason": "no_road_graph_available",
                }
            )
        return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:27700")

    nodes = gpd.GeoDataFrame(
        node_records,
        geometry=[Point(record["x"], record["y"]) for record in node_records],
        crs="EPSG:27700",
    )
    joined = gpd.sjoin_nearest(
        point_rows,
        nodes[["road_node_id", "geometry"]],
        how="left",
        distance_col="snap_distance_m",
    )
    joined = joined.sort_values(["demand_point_id", "snap_distance_m", "road_node_id"]).drop_duplicates(
        "demand_point_id",
        keep="first",
    )
    joined = joined.rename(columns={"road_node_id": "nearest_road_node_id"})
    joined["snap_method"] = "nearest_retained_road_graph_node"
    joined["review_required"] = joined["snap_distance_m"].fillna(float("inf")).gt(settings.snap_review_threshold_m)
    joined["review_reason"] = joined["review_required"].map(
        lambda flag: "snap_distance_exceeds_threshold_or_isolated" if flag else ""
    )
    keep = [
        "demand_point_id",
        AREA_ID_COLUMN,
        "nearest_road_node_id",
        "geometry",
        "snap_distance_m",
        "snap_method",
        "review_required",
        "review_reason",
    ]
    return gpd.GeoDataFrame(joined[keep], geometry="geometry", crs="EPSG:27700")


def compute_route_distance_matrix(
    area: gpd.GeoSeries | pd.Series | dict[str, Any],
    demand_points: gpd.GeoDataFrame,
    graph: nx.MultiGraph,
    config: Phase39Config,
) -> pd.DataFrame:
    """Compute a capped pairwise route-distance matrix for one area."""

    settings = _load_settings(config)
    area_id = str(_area_value(area, AREA_ID_COLUMN, "unknown_area"))
    points = _ensure_gdf(demand_points).to_crs("EPSG:27700")
    points = points[points[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
    if points.empty:
        return _empty_route_matrix()
    points = _limit_matrix_points(points, settings.max_matrix_points_per_area)
    snaps = snap_points_to_road_graph(points, graph, config)
    point_lookup = points.set_index("demand_point_id")
    snap_lookup = snaps.set_index("demand_point_id")
    rows = []

    for from_id, to_id in combinations(points["demand_point_id"].astype(str).tolist(), 2):
        from_snap = snap_lookup.loc[from_id]
        to_snap = snap_lookup.loc[to_id]
        from_point = point_lookup.loc[from_id].geometry
        to_point = point_lookup.loc[to_id].geometry
        straight = float(from_point.distance(to_point))
        from_node = from_snap.get("nearest_road_node_id")
        to_node = to_snap.get("nearest_road_node_id")
        route_distance = None
        route_method = "road_graph_shortest_path_with_snap_offsets"
        review_required = bool(from_snap.get("review_required")) or bool(to_snap.get("review_required"))

        if pd.isna(from_node) or pd.isna(to_node) or not graph.has_node(from_node) or not graph.has_node(to_node):
            route_method = "straight_line_fallback_no_road_snap"
            review_required = True
        else:
            try:
                road_distance = nx.shortest_path_length(graph, from_node, to_node, weight="weight_m")
                route_distance = (
                    float(road_distance)
                    + _finite_float(from_snap.get("snap_distance_m"))
                    + _finite_float(to_snap.get("snap_distance_m"))
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                route_method = "straight_line_fallback_no_road_path"
                review_required = True

        if route_distance is None:
            fallback_penalty = float(settings.routing_costs.get("straight_line_fallback", 50.0))
            route_distance = straight * fallback_penalty
            road_distance = float("nan")
        else:
            road_distance = max(0.0, route_distance - _finite_float(from_snap.get("snap_distance_m")) - _finite_float(to_snap.get("snap_distance_m")))

        rows.append(
            {
                AREA_ID_COLUMN: area_id,
                "from_demand_point_id": from_id,
                "to_demand_point_id": to_id,
                "route_distance_m": max(0.0, float(route_distance)),
                "road_path_distance_m": road_distance,
                "straight_line_distance_m": straight,
                "route_method": route_method,
                "review_required": review_required,
            }
        )

    return pd.DataFrame(rows, columns=_route_matrix_columns())


def export_road_graph_layers(
    config: Phase39Config,
    secondary_area_containers: gpd.GeoDataFrame | pd.DataFrame | str | Path | None = None,
    demand_points: gpd.GeoDataFrame | pd.DataFrame | str | Path | None = None,
    roads: gpd.GeoDataFrame | str | Path | None = None,
    *,
    snapshot_dir: str | Path | None = None,
    max_areas: int | None = None,
    selected_area_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build and export Phase 3.9 pilot road-prior graph layers."""

    settings = _load_settings(config)
    target_dir = _resolve_snapshot_dir(config, snapshot_dir)
    container_source = (
        secondary_area_containers
        if secondary_area_containers is not None
        else target_dir / "secondary_area_containers.parquet"
    )
    demand_source = demand_points if demand_points is not None else target_dir / "lv_demand_points.parquet"
    road_source = roads if roads is not None else config.required_inputs["os_open_roads_london"].path
    containers = _load_containers(container_source)
    demands = _load_demand_points(demand_source)
    road_gdf = _load_roads(road_source)

    area_limit = settings.pilot_area_limit if max_areas is None else max_areas
    pilot_areas = _select_pilot_areas(containers, demands, area_limit, selected_area_ids=selected_area_ids)
    all_nodes = []
    all_edges = []
    all_snaps = []
    all_routes = []
    area_reports = []

    for area in pilot_areas.itertuples(index=False):
        area_series = pd.Series(area._asdict())
        graph = build_road_graph_for_area(area_series, road_gdf, config)
        area_id = str(area_series[AREA_ID_COLUMN])
        area_demands = demands[demands[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
        snaps = snap_points_to_road_graph(area_demands, graph, config)
        nodes, edges = _graph_to_frames(graph)
        matrix = compute_route_distance_matrix(area_series, area_demands, graph, config)

        if not nodes.empty:
            all_nodes.append(nodes)
        if not edges.empty:
            all_edges.append(edges)
        if not snaps.empty:
            all_snaps.append(snaps)
        if not matrix.empty:
            all_routes.append(matrix)
        area_reports.append(_area_report(area_id, graph, area_demands, snaps, matrix))

    road_nodes = _concat_gdf(all_nodes, _road_node_columns(), "geometry")
    road_edges = _concat_gdf(all_edges, _road_edge_columns(), "geometry")
    snap_points = _concat_gdf(all_snaps, _snap_point_columns(), "geometry")
    route_matrix = pd.concat(all_routes, ignore_index=True) if all_routes else _empty_route_matrix()

    target_dir.mkdir(parents=True, exist_ok=True)
    road_nodes.to_parquet(target_dir / ROAD_NODES_PARQUET)
    road_edges.to_parquet(target_dir / ROAD_EDGES_PARQUET)
    snap_points.to_parquet(target_dir / SNAP_POINTS_PARQUET)
    route_matrix.to_parquet(target_dir / ROUTE_MATRIX_PARQUET)

    report = {
        "phase": "3.9",
        "artifact": "road_graph_layers",
        "snapshot_dir": str(target_dir),
        "area_count": int(len(pilot_areas)),
        "road_node_count": int(len(road_nodes)),
        "road_edge_count": int(len(road_edges)),
        "snap_point_count": int(len(snap_points)),
        "route_matrix_row_count": int(len(route_matrix)),
        "review_snap_count": int(snap_points["review_required"].sum()) if not snap_points.empty else 0,
        "review_route_count": int(route_matrix["review_required"].sum()) if not route_matrix.empty else 0,
        "fallback_route_count": (
            int(route_matrix["route_method"].astype(str).str.contains("straight_line_fallback", na=False).sum())
            if not route_matrix.empty
            else 0
        ),
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "source_class": SOURCE_CLASS,
        "barrier_layer_count": int(len(load_optional_barrier_layers(config))),
        "routing_cost_formula": (
            "edge_cost = length_m * road_class_weight + water_crossing_penalty "
            "+ barrier_penalty; fallback routes use straight_line_distance_m * straight_line_fallback"
        ),
        "routing_costs": settings.routing_costs,
        "route_cost_components": [
            "length_m",
            "road_class_weight",
            "water_crossing_penalty",
            "barrier_penalty",
            "straight_line_fallback",
        ],
        "fallback_routes_review_required": True,
        "areas": area_reports,
    }
    _write_json(target_dir / REPORT_JSON, report)
    return report


def _load_settings(config: Phase39Config) -> RoadGraphSettings:
    raw = {}
    if config.config_path.exists():
        import yaml

        loaded = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
        raw = loaded.get("road_graph", {}) or {}
    routing_costs_raw = raw.get("routing_costs", {}) or {}
    routing_costs = _DEFAULT_ROUTING_COSTS.copy()
    routing_costs.update({str(k): float(v) for k, v in routing_costs_raw.items()})
    return RoadGraphSettings(
        area_buffer_m=float(raw.get("area_buffer_m", 50.0)),
        snap_review_threshold_m=float(raw.get("snap_review_threshold_m", 100.0)),
        pilot_area_limit=int(raw.get("pilot_area_limit", 5)),
        max_matrix_points_per_area=int(raw.get("max_matrix_points_per_area", 120)),
        water_crossing_penalty_m=float(raw.get("water_crossing_penalty_m", 250.0)),
        barrier_penalty_m=float(raw.get("barrier_penalty_m", 500.0)),
        block_barrier_crossings=bool(raw.get("block_barrier_crossings", False)),
        node_rounding_dp=int(raw.get("node_rounding_dp", 3)),
        routing_costs=routing_costs,
    )


def _area_geometry(area: gpd.GeoSeries | pd.Series | dict[str, Any]) -> BaseGeometry | None:
    for key in ("area_geometry", "geometry"):
        value = _area_value(area, key, None)
        if isinstance(value, BaseGeometry):
            return value
    return None


def _area_value(area: gpd.GeoSeries | pd.Series | dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(area, dict):
        return area.get(key, default)
    if hasattr(area, "get"):
        return area.get(key, default)
    return getattr(area, key, default)


def _ensure_gdf(value: gpd.GeoDataFrame | pd.DataFrame) -> gpd.GeoDataFrame:
    if isinstance(value, gpd.GeoDataFrame):
        gdf = value.copy()
    else:
        geometry = "geometry" if "geometry" in value.columns else None
        gdf = gpd.GeoDataFrame(value.copy(), geometry=geometry, crs="EPSG:27700")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf


def _load_containers(value: gpd.GeoDataFrame | pd.DataFrame | str | Path) -> gpd.GeoDataFrame:
    if isinstance(value, (str, Path)):
        gdf = gpd.read_parquet(value)
    else:
        gdf = _ensure_gdf(value)
    if "area_geometry" in gdf.columns:
        gdf = gdf.set_geometry("area_geometry")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


def _load_demand_points(value: gpd.GeoDataFrame | pd.DataFrame | str | Path) -> gpd.GeoDataFrame:
    if isinstance(value, (str, Path)):
        gdf = gpd.read_parquet(value)
    else:
        gdf = _ensure_gdf(value)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


def _load_roads(value: gpd.GeoDataFrame | str | Path) -> gpd.GeoDataFrame:
    if isinstance(value, (str, Path)):
        gdf = gpd.read_parquet(value)
    else:
        gdf = value.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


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


def _select_pilot_areas(
    containers: gpd.GeoDataFrame,
    demand_points: gpd.GeoDataFrame,
    max_areas: int,
    *,
    selected_area_ids: list[str] | None = None,
) -> gpd.GeoDataFrame:
    containers = containers[containers.geometry.notna()].copy()
    if containers.empty:
        return containers
    if selected_area_ids:
        selected = {str(value) for value in selected_area_ids}
        return containers[containers[AREA_ID_COLUMN].astype(str).isin(selected)].copy()
    demand_counts = demand_points.groupby(AREA_ID_COLUMN).agg(
        demand_point_count=("demand_point_id", "count"),
        ev_kw=("p_ev_capacity_kw", "sum"),
        base_kw=("p_base_kw", "sum"),
    )
    ranked = containers.merge(demand_counts, on=AREA_ID_COLUMN, how="left")
    for column in ("demand_point_count", "ev_kw", "base_kw", "road_edge_count", "public_ev_count"):
        if column not in ranked.columns:
            ranked[column] = 0
        ranked[column] = pd.to_numeric(ranked[column], errors="coerce").fillna(0)
    ranked = ranked.sort_values(
        ["public_ev_count", "ev_kw", "demand_point_count", "road_edge_count", AREA_ID_COLUMN],
        ascending=[False, False, False, False, True],
    )
    if max_areas and max_areas > 0:
        ranked = ranked.head(max_areas)
    return gpd.GeoDataFrame(ranked, geometry=containers.geometry.name, crs=containers.crs)


def _iter_lines(geometry: BaseGeometry) -> list[LineString]:
    if isinstance(geometry, LineString):
        return [geometry]
    if isinstance(geometry, MultiLineString):
        return list(geometry.geoms)
    if hasattr(geometry, "geoms"):
        lines = []
        for part in geometry.geoms:
            lines.extend(_iter_lines(part))
        return lines
    return []


def _road_node_key(
    row: Any,
    attr: str,
    coord: tuple[float, float],
    settings: RoadGraphSettings,
) -> str:
    value = getattr(row, attr, None)
    if value is not None and not pd.isna(value):
        return str(value)
    x = round(float(coord[0]), settings.node_rounding_dp)
    y = round(float(coord[1]), settings.node_rounding_dp)
    return f"xy_{x}_{y}"


def _add_node(graph: nx.MultiGraph, node_id: str, coord: tuple[float, float]) -> None:
    if graph.has_node(node_id):
        return
    graph.add_node(
        node_id,
        road_node_id=node_id,
        x=float(coord[0]),
        y=float(coord[1]),
        source_layer="os_open_roads_london",
        source_class=SOURCE_CLASS,
        route_truth_status=ROUTE_TRUTH_STATUS,
    )


def _positive_length(row: Any, line: LineString) -> float:
    line_length = float(line.length)
    source_length = getattr(row, "length", None)
    parsed = pd.to_numeric(pd.Series([source_length]), errors="coerce").iloc[0]
    if pd.notna(parsed) and float(parsed) > 0:
        return float(parsed)
    return max(line_length, 0.001)


def _road_class(row: Any) -> str | None:
    for attr in ("road_class", "road_classification", "road_function", "form_of_way"):
        value = getattr(row, attr, None)
        if value is not None and not pd.isna(value):
            return str(value)
    return None


def _road_class_weight(road_class: str | None, routing_costs: dict) -> float:
    """Map a road class string to a cost weight multiplier from routing_costs config."""
    if road_class is None:
        return routing_costs.get("unknown_road_class", 2.0)
    rc_lower = road_class.lower()
    # Direct match
    if rc_lower in routing_costs:
        return float(routing_costs[rc_lower])
    # Keyword matching for OS Open Roads road_function / form_of_way values
    if any(k in rc_lower for k in ("motorway", "trunk")):
        return routing_costs.get("motorway_or_trunk", 10.0)
    if any(k in rc_lower for k in ("a road", "primary", "major", "classified")):
        return routing_costs.get("major_road", 5.0)
    if any(k in rc_lower for k in ("b road", "secondary", "minor")):
        return routing_costs.get("minor_road", 1.5)
    if any(k in rc_lower for k in ("local", "residential", "unclassified", "restricted")):
        return routing_costs.get("local_road", 1.0)
    return routing_costs.get("unknown_road_class", 2.0)


def _barrier_union_for_area(
    barriers: dict[str, gpd.GeoDataFrame],
    area_buffer: BaseGeometry,
) -> BaseGeometry | None:
    if not barriers:
        return None
    parts = []
    for layer in barriers.values():
        subset = layer[layer.geometry.notna() & layer.intersects(area_buffer)]
        if subset.empty:
            continue
        parts.append(subset.geometry.union_all())
    if not parts:
        return None
    return gpd.GeoSeries(parts, crs="EPSG:27700").union_all()


def _barrier_penalty(line: LineString, barrier_union: BaseGeometry | None, penalty: float) -> float:
    if barrier_union is None:
        return 0.0
    return float(penalty) if line.intersects(barrier_union) else 0.0


def _graph_to_frames(graph: nx.MultiGraph) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes = gpd.GeoDataFrame(
        [_node_record(node_id, attrs, graph) for node_id, attrs in graph.nodes(data=True)],
        geometry="geometry",
        crs="EPSG:27700",
    )
    edges = gpd.GeoDataFrame(
        [
            _edge_record(attrs, graph)
            for _, _, _, attrs in graph.edges(keys=True, data=True)
            if attrs.get("length_m", 0) > 0
        ],
        geometry="geometry",
        crs="EPSG:27700",
    )
    if nodes.empty:
        nodes = gpd.GeoDataFrame(columns=_road_node_columns(), geometry="geometry", crs="EPSG:27700")
    if edges.empty:
        edges = gpd.GeoDataFrame(columns=_road_edge_columns(), geometry="geometry", crs="EPSG:27700")
    return nodes[_road_node_columns()], edges[_road_edge_columns()]


def _node_record(node_id: str, attrs: dict[str, Any], graph: nx.MultiGraph) -> dict[str, Any]:
    return {
        AREA_ID_COLUMN: graph.graph.get("secondary_area_id"),
        "road_node_id": node_id,
        "geometry": Point(float(attrs["x"]), float(attrs["y"])),
        "x": float(attrs["x"]),
        "y": float(attrs["y"]),
        "source_layer": attrs.get("source_layer", "os_open_roads_london"),
        "source_class": attrs.get("source_class", SOURCE_CLASS),
        "route_truth_status": attrs.get("route_truth_status", ROUTE_TRUTH_STATUS),
    }


def _edge_record(attrs: dict[str, Any], graph: nx.MultiGraph) -> dict[str, Any]:
    return {
        AREA_ID_COLUMN: graph.graph.get("secondary_area_id"),
        "road_edge_id": attrs["road_edge_id"],
        "from_road_node_id": attrs["from_road_node_id"],
        "to_road_node_id": attrs["to_road_node_id"],
        "geometry": attrs["geometry"],
        "length_m": float(attrs["length_m"]),
        "road_class": attrs.get("road_class"),
        "source_layer": attrs.get("source_layer", "os_open_roads_london"),
        "source_class": attrs.get("source_class", SOURCE_CLASS),
        "route_truth_status": attrs.get("route_truth_status", ROUTE_TRUTH_STATUS),
        "water_crossing_penalty": float(attrs.get("water_crossing_penalty", 0.0)),
        "barrier_penalty": float(attrs.get("barrier_penalty", 0.0)),
    }


def _node_records(graph: nx.MultiGraph) -> list[dict[str, Any]]:
    return [
        {
            "road_node_id": node_id,
            "x": float(attrs["x"]),
            "y": float(attrs["y"]),
        }
        for node_id, attrs in graph.nodes(data=True)
        if attrs.get("x") is not None and attrs.get("y") is not None
    ]


def _limit_matrix_points(points: gpd.GeoDataFrame, max_points: int) -> gpd.GeoDataFrame:
    if max_points <= 0 or len(points) <= max_points:
        return points
    ranked = points.copy()
    for column in ("p_ev_capacity_kw", "p_base_kw"):
        if column not in ranked.columns:
            ranked[column] = 0.0
        ranked[column] = pd.to_numeric(ranked[column], errors="coerce").fillna(0.0)
    return ranked.sort_values(["p_ev_capacity_kw", "p_base_kw", "demand_point_id"], ascending=[False, False, True]).head(max_points)


def _area_report(
    area_id: str,
    graph: nx.MultiGraph,
    demand_points: gpd.GeoDataFrame,
    snaps: gpd.GeoDataFrame,
    matrix: pd.DataFrame,
) -> dict[str, Any]:
    return {
        AREA_ID_COLUMN: area_id,
        "graph_status": graph.graph.get("status", "unknown"),
        "node_count": int(graph.number_of_nodes()),
        "edge_count": int(graph.number_of_edges()),
        "demand_point_count": int(len(demand_points)),
        "snap_point_count": int(len(snaps)),
        "snap_review_count": int(snaps["review_required"].sum()) if not snaps.empty else 0,
        "route_matrix_row_count": int(len(matrix)),
        "component_count_before_filter": int(graph.graph.get("component_count_before_filter", 0)),
        "dropped_component_count": int(graph.graph.get("dropped_component_count", 0)),
        "dropped_node_count": int(graph.graph.get("dropped_node_count", 0)),
    }


def _concat_gdf(parts: list[gpd.GeoDataFrame], columns: list[str], geometry: str) -> gpd.GeoDataFrame:
    if not parts:
        return gpd.GeoDataFrame(columns=columns, geometry=geometry, crs="EPSG:27700")
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry=geometry, crs="EPSG:27700")[columns]


def _empty_graph(area_id: str, status: str) -> nx.MultiGraph:
    graph = nx.MultiGraph()
    graph.graph.update(
        {
            "secondary_area_id": area_id,
            "status": status,
            "component_count_before_filter": 0,
            "dropped_component_count": 0,
            "dropped_node_count": 0,
        }
    )
    return graph


def _empty_snap_points() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(columns=_snap_point_columns(), geometry="geometry", crs="EPSG:27700")


def _empty_route_matrix() -> pd.DataFrame:
    return pd.DataFrame(columns=_route_matrix_columns())


def _road_node_columns() -> list[str]:
    return [
        AREA_ID_COLUMN,
        "road_node_id",
        "geometry",
        "x",
        "y",
        "source_layer",
        "source_class",
        "route_truth_status",
    ]


def _road_edge_columns() -> list[str]:
    return [
        AREA_ID_COLUMN,
        "road_edge_id",
        "from_road_node_id",
        "to_road_node_id",
        "geometry",
        "length_m",
        "road_class",
        "source_layer",
        "source_class",
        "route_truth_status",
        "water_crossing_penalty",
        "barrier_penalty",
    ]


def _snap_point_columns() -> list[str]:
    return [
        "demand_point_id",
        AREA_ID_COLUMN,
        "nearest_road_node_id",
        "geometry",
        "snap_distance_m",
        "snap_method",
        "review_required",
        "review_reason",
    ]


def _route_matrix_columns() -> list[str]:
    return [
        AREA_ID_COLUMN,
        "from_demand_point_id",
        "to_demand_point_id",
        "route_distance_m",
        "road_path_distance_m",
        "straight_line_distance_m",
        "route_method",
        "review_required",
    ]


def _parquet_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.parquet"))
    return [path] if path.exists() else []


def _safe_text(value: Any, default: str) -> str:
    if value is None or pd.isna(value):
        return default
    return str(value)


def _finite_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if isfinite(parsed) else 0.0


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
