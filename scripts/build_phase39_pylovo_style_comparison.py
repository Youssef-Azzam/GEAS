"""Build Phase 3.9 RNM-lite versus PyLoVo-style street-tree overlays.

The local PyLoVo package is DB-backed and cannot be imported in this workspace
without its PostgreSQL/InfDB dependency stack. This script implements the
dashboard comparison layer we need now: it follows the same modelling principle
PyLoVo documents for LV grid generation, namely snap loads to the street graph
and route a low-voltage tree along street/cadastral corridors instead of drawing
straight demand-to-demand chords.
"""

from __future__ import annotations

import argparse
import json
import math
from numbers import Integral
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DASHBOARD_DATA = REPO_ROOT / "dashboard" / "public" / "data" / "phase39_rehearsal_1000"
DEFAULT_AREA_WORK = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=phase39_rehearsal_1000_topology_001"
    / "area_work"
)
DEFAULT_CANDIDATES = [
    "phase3_9_topology_phase3_9_secondary_area_LPN-S000000031961_dedicated_ev_transformer_repair",
    "phase3_9_topology_phase3_9_secondary_area_LPN-S000000044114_dedicated_ev_transformer_repair",
    "phase3_9_topology_phase3_9_secondary_area_LPN-S000000006033_average_brownfield",
]
WGS84 = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)


@dataclass(frozen=True)
class AreaRoutingFiles:
    area_slug: str
    routing_dir: Path
    road_nodes: Path
    road_edges: Path
    road_snaps: Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-data", type=Path, default=DEFAULT_DASHBOARD_DATA)
    parser.add_argument("--area-work", type=Path, default=DEFAULT_AREA_WORK)
    parser.add_argument("--candidate", action="append", dest="candidates")
    args = parser.parse_args()

    dashboard_data = args.dashboard_data.resolve()
    area_work = args.area_work.resolve()
    candidates = args.candidates or DEFAULT_CANDIDATES
    output_dir = dashboard_data / "pylovo_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    for safe_candidate_id in candidates:
        candidate_path = dashboard_data / "candidates" / safe_candidate_id / "topology.json"
        if not candidate_path.exists():
            print(f"skip missing candidate {safe_candidate_id}")
            continue
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        comparison = build_comparison_payload(payload, safe_candidate_id, area_work)
        output_path = output_dir / f"{safe_candidate_id}.json"
        output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        manifest_rows.append(
            {
                "safe_candidate_id": safe_candidate_id,
                "topology_candidate_id": comparison["topology_candidate_id"],
                "secondary_area_id": comparison["secondary_area_id"],
                "comparison_path": f"pylovo_comparison/{safe_candidate_id}.json",
                "metrics": comparison["metrics"],
            }
        )
        print(f"wrote {output_path}")

    manifest = {
        "artifact": "phase3_9_pylovo_style_comparison_manifest",
        "comparison_count": len(manifest_rows),
        "comparisons": manifest_rows,
        "direct_pylovo_status": direct_pylovo_status(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_comparison_payload(topology: dict[str, Any], safe_candidate_id: str, area_work: Path) -> dict[str, Any]:
    candidate = topology.get("candidate") or {}
    topology_candidate_id = str(candidate.get("topology_candidate_id") or safe_candidate_id)
    secondary_area_id = str(candidate.get("secondary_area_id") or topology_candidate_id.split(":")[1])
    routing_files = resolve_area_routing_files(secondary_area_id, area_work)

    road_nodes = gpd.read_parquet(routing_files.road_nodes).to_crs("EPSG:27700")
    road_edges = gpd.read_parquet(routing_files.road_edges).to_crs("EPSG:27700")
    road_snaps = gpd.read_parquet(routing_files.road_snaps).to_crs("EPSG:27700")
    graph = build_road_graph(road_nodes, road_edges)

    transformer_point = choose_transformer_point(topology)
    terminal_nodes = choose_terminal_nodes(topology)
    snap_lookup = {
        str(row.demand_point_id): str(row.nearest_road_node_id)
        for row in road_snaps.itertuples(index=False)
        if getattr(row, "nearest_road_node_id", None)
    }
    nearest_index, nearest_geoms = build_nearest_node_index(road_nodes)
    root_road_node = nearest_road_node(transformer_point, road_nodes, nearest_index, nearest_geoms)

    used_edge_ids: set[str] = set()
    unreachable_terminals: list[str] = []
    terminal_snap_rows: list[dict[str, Any]] = []
    for terminal in terminal_nodes:
        demand_id = str(terminal.get("linked_demand_point_id") or "")
        terminal_point = Point(float(terminal["x"]), float(terminal["y"]))
        target_road_node = snap_lookup.get(demand_id) or nearest_road_node(terminal_point, road_nodes, nearest_index, nearest_geoms)
        if not root_road_node or not target_road_node:
            unreachable_terminals.append(demand_id)
            continue
        try:
            path_nodes = nx.shortest_path(graph, root_road_node, target_road_node, weight="weight_m")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            unreachable_terminals.append(demand_id)
            continue
        for left, right in zip(path_nodes, path_nodes[1:]):
            edge_data = best_edge_between(graph, left, right)
            if edge_data:
                used_edge_ids.add(str(edge_data["road_edge_id"]))
        terminal_snap_rows.append(
            {
                "demand_point_id": demand_id,
                "terminal_latitude": terminal.get("latitude"),
                "terminal_longitude": terminal.get("longitude"),
                "nearest_road_node_id": target_road_node,
                "road_snap_distance_m": distance_to_road_node(terminal_point, road_nodes, target_road_node),
            }
        )

    selected_road_edges = road_edges[road_edges["road_edge_id"].astype(str).isin(used_edge_ids)].copy()
    comparison_edges = street_tree_edges(selected_road_edges, safe_candidate_id)
    comparison_edges.extend(transformer_connector_edges(transformer_point, root_road_node, road_nodes, safe_candidate_id))
    comparison_edges.extend(service_connector_edges(terminal_snap_rows, road_nodes, safe_candidate_id))

    rnm_stats = rnm_lite_stats(topology)
    pylovo_stats = {
        "pylovo_street_tree_edge_count": int(len(selected_road_edges)),
        "pylovo_service_connector_count": int(len(terminal_snap_rows)),
        "pylovo_terminal_count": int(len(terminal_nodes)),
        "pylovo_unreachable_terminal_count": int(len(unreachable_terminals)),
        "pylovo_total_road_length_m": round(float(selected_road_edges["length_m"].fillna(0).sum()), 3)
        if "length_m" in selected_road_edges.columns
        else round(float(selected_road_edges.length.sum()), 3),
    }

    return {
        "artifact": "phase3_9_rnm_lite_vs_pylovo_style_street_tree",
        "comparison_kind": "pylovo_style_street_tree_overlay",
        "generator": "scripts/build_phase39_pylovo_style_comparison.py",
        "direct_pylovo_status": direct_pylovo_status(),
        "safe_candidate_id": safe_candidate_id,
        "topology_candidate_id": topology_candidate_id,
        "secondary_area_id": secondary_area_id,
        "candidate_type": candidate.get("candidate_type"),
        "edges": comparison_edges,
        "terminal_snaps": terminal_snap_rows[:300],
        "unreachable_terminal_ids": unreachable_terminals[:100],
        "metrics": {**rnm_stats, **pylovo_stats},
        "interpretation": [
            "RNM-lite Phase 3.9 currently connects ordered demand buses with straight endpoint geometry.",
            "This comparison tree connects the same terminal demand buses to a transformer root through the retained OS road graph.",
            "The comparison is not observed UKPN LV cable truth; it is a PyLoVo-style route-geometry sanity check.",
        ],
    }


def resolve_area_routing_files(secondary_area_id: str, area_work: Path) -> AreaRoutingFiles:
    tail = secondary_area_id.split(":")[-1]
    area_slug = f"phase3_9_secondary_area_{tail}"
    routing_dir = area_work / area_slug / "routing"
    files = AreaRoutingFiles(
        area_slug=area_slug,
        routing_dir=routing_dir,
        road_nodes=routing_dir / "road_graph_nodes.parquet",
        road_edges=routing_dir / "road_graph_edges.parquet",
        road_snaps=routing_dir / "road_snap_points.parquet",
    )
    missing = [path for path in (files.road_nodes, files.road_edges, files.road_snaps) if not path.exists()]
    if missing:
        joined = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing routing files for {secondary_area_id}: {joined}")
    return files


def build_road_graph(road_nodes: gpd.GeoDataFrame, road_edges: gpd.GeoDataFrame) -> nx.MultiGraph:
    graph = nx.MultiGraph()
    for row in road_nodes.itertuples(index=False):
        graph.add_node(str(row.road_node_id), x=float(row.x), y=float(row.y), geometry=row.geometry)
    for row in road_edges.itertuples(index=False):
        length_m = finite_float(getattr(row, "length_m", None), row.geometry.length)
        graph.add_edge(
            str(row.from_road_node_id),
            str(row.to_road_node_id),
            key=str(row.road_edge_id),
            road_edge_id=str(row.road_edge_id),
            geometry=row.geometry,
            length_m=length_m,
            weight_m=length_m,
        )
    return graph


def choose_transformer_point(topology: dict[str, Any]) -> Point:
    nodes = topology.get("nodes") or []
    preferred_roles = ("lv_transformer_bus", "mv_anchor")
    for role in preferred_roles:
        for node in nodes:
            if node.get("bus_role") == role and finite_float(node.get("x")) is not None and finite_float(node.get("y")) is not None:
                return Point(float(node["x"]), float(node["y"]))
    for node in nodes:
        if finite_float(node.get("x")) is not None and finite_float(node.get("y")) is not None:
            return Point(float(node["x"]), float(node["y"]))
    raise ValueError("Topology has no node with British National Grid coordinates")


def choose_terminal_nodes(topology: dict[str, Any]) -> list[dict[str, Any]]:
    terminals = []
    seen: set[str] = set()
    for node in topology.get("nodes") or []:
        demand_id = node.get("linked_demand_point_id")
        if node.get("bus_role") != "lv_feeder_bus" or not demand_id:
            continue
        if demand_id in seen:
            continue
        if finite_float(node.get("x")) is None or finite_float(node.get("y")) is None:
            continue
        seen.add(str(demand_id))
        terminals.append(node)
    return terminals


def build_nearest_node_index(road_nodes: gpd.GeoDataFrame) -> tuple[STRtree, list[Point]]:
    geoms = list(road_nodes.geometry)
    return STRtree(geoms), geoms


def nearest_road_node(point: Point, road_nodes: gpd.GeoDataFrame, index: STRtree, geoms: list[Point]) -> str | None:
    if road_nodes.empty:
        return None
    nearest = index.nearest(point)
    if isinstance(nearest, Integral):
        geom = geoms[int(nearest)]
    else:
        geom = nearest
    matches = road_nodes[road_nodes.geometry.geom_equals(geom)]
    if matches.empty:
        distances = road_nodes.geometry.distance(point)
        return str(road_nodes.iloc[int(distances.idxmin())].road_node_id)
    return str(matches.iloc[0].road_node_id)


def best_edge_between(graph: nx.MultiGraph, left: str, right: str) -> dict[str, Any] | None:
    data = graph.get_edge_data(left, right)
    if not data:
        return None
    return min(data.values(), key=lambda attrs: float(attrs.get("weight_m", math.inf)))


def distance_to_road_node(point: Point, road_nodes: gpd.GeoDataFrame, road_node_id: str) -> float | None:
    match = road_nodes[road_nodes["road_node_id"].astype(str).eq(str(road_node_id))]
    if match.empty:
        return None
    return round(float(point.distance(match.iloc[0].geometry)), 3)


def street_tree_edges(road_edges: gpd.GeoDataFrame, safe_candidate_id: str) -> list[dict[str, Any]]:
    rows = []
    for row in road_edges.itertuples(index=False):
        rows.append(
            {
                "comparison_edge_id": f"{safe_candidate_id}:pylovo_style:street:{getattr(row, 'road_edge_id')}",
                "display_layer": "pylovo_style_street_tree",
                "edge_role": "street_tree_trunk",
                "route_truth_status": "street_graph_route_prior_not_observed_cable_truth",
                "source_class": "pylovo_style_os_road_graph_shortest_path_tree",
                "length_m": finite_float(getattr(row, "length_m", None), row.geometry.length),
                "positions": line_positions(row.geometry),
            }
        )
    return rows


def transformer_connector_edges(
    transformer_point: Point,
    root_road_node: str | None,
    road_nodes: gpd.GeoDataFrame,
    safe_candidate_id: str,
) -> list[dict[str, Any]]:
    if not root_road_node:
        return []
    target = road_nodes[road_nodes["road_node_id"].astype(str).eq(root_road_node)]
    if target.empty:
        return []
    line = LineString([transformer_point, target.iloc[0].geometry])
    return [
        {
            "comparison_edge_id": f"{safe_candidate_id}:pylovo_style:transformer_connector",
            "display_layer": "pylovo_style_transformer_connector",
            "edge_role": "transformer_to_street_connector",
            "route_truth_status": "snap_connector_not_observed_cable_truth",
            "source_class": "pylovo_style_root_snap_connector",
            "length_m": round(float(line.length), 3),
            "positions": line_positions(line),
        }
    ]


def service_connector_edges(
    terminal_snaps: list[dict[str, Any]],
    road_nodes: gpd.GeoDataFrame,
    safe_candidate_id: str,
) -> list[dict[str, Any]]:
    rows = []
    road_lookup = road_nodes.set_index("road_node_id")
    for row in terminal_snaps:
        road_node_id = row.get("nearest_road_node_id")
        if not road_node_id or road_node_id not in road_lookup.index:
            continue
        lat = finite_float(row.get("terminal_latitude"))
        lon = finite_float(row.get("terminal_longitude"))
        if lat is None or lon is None:
            continue
        terminal_x, terminal_y = transformer_from_wgs84(lon, lat)
        line = LineString([Point(terminal_x, terminal_y), road_lookup.loc[road_node_id].geometry])
        rows.append(
            {
                "comparison_edge_id": f"{safe_candidate_id}:pylovo_style:service:{row.get('demand_point_id')}",
                "display_layer": "pylovo_style_service_connector",
                "edge_role": "terminal_to_street_connector",
                "route_truth_status": "snap_connector_not_observed_cable_truth",
                "source_class": "pylovo_style_demand_snap_connector",
                "length_m": round(float(line.length), 3),
                "positions": line_positions(line),
            }
        )
    return rows


def transformer_from_wgs84(lon: float, lat: float) -> tuple[float, float]:
    reverse = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    return reverse.transform(lon, lat)


def line_positions(line: LineString) -> list[list[float]]:
    positions = []
    for x, y in line.coords:
        lon, lat = WGS84.transform(float(x), float(y))
        if math.isfinite(lat) and math.isfinite(lon):
            positions.append([lat, lon])
    return positions


def rnm_lite_stats(topology: dict[str, Any]) -> dict[str, Any]:
    node_lookup = {str(node.get("electrical_node_id")): node for node in topology.get("nodes") or []}
    feeder_edges = [
        edge
        for edge in topology.get("edges") or []
        if str(edge.get("display_layer") or "").startswith("generated_lv_feeder")
        or str(edge.get("element_type") or "").lower() in {"line", "cable"}
    ]
    lines = []
    for edge in feeder_edges:
        line = edge_line_from_nodes(edge, node_lookup)
        if line is not None and line.length > 0:
            lines.append(line)
    return {
        "rnm_lite_feeder_edge_count": len(feeder_edges),
        "rnm_lite_total_length_m": round(sum((finite_float(edge.get("length_km"), 0.0) or 0.0) * 1000.0 for edge in feeder_edges), 3),
        "rnm_lite_max_edge_length_m": round(max([(finite_float(edge.get("length_km"), 0.0) or 0.0) * 1000.0 for edge in feeder_edges] or [0.0]), 3),
        "rnm_lite_endpoint_chord_crossing_count": count_crossings(lines),
    }


def edge_line_from_nodes(edge: dict[str, Any], node_lookup: dict[str, dict[str, Any]]) -> LineString | None:
    from_node = node_lookup.get(str(edge.get("from_node_id")))
    to_node = node_lookup.get(str(edge.get("to_node_id")))
    if not from_node or not to_node:
        return None
    values = [from_node.get("x"), from_node.get("y"), to_node.get("x"), to_node.get("y")]
    if any(finite_float(value) is None for value in values):
        return None
    return LineString([(float(from_node["x"]), float(from_node["y"])), (float(to_node["x"]), float(to_node["y"]))])


def count_crossings(lines: list[LineString]) -> int:
    count = 0
    for index, left in enumerate(lines):
        for right in lines[index + 1 :]:
            if not left.crosses(right):
                continue
            count += 1
    return count


def finite_float(value: Any, default: float | None = None) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def direct_pylovo_status() -> dict[str, Any]:
    return {
        "attempted": True,
        "ran_direct_package": False,
        "reason": (
            "The checked-out PyLoVo package is a PostgreSQL/InfDB/PostGIS-backed tool. "
            "System Python is 3.10 and fails on typing.override; bundled Python 3.12 "
            "does not have psycopg2/geopandas/networkx/shapely/pyarrow installed."
        ),
        "local_package_path": str(REPO_ROOT / "data" / "pylovo-main" / "pylovo-main"),
        "adapter_used": "pylovo_style_shortest_path_tree_on_phase39_road_graph",
    }


if __name__ == "__main__":
    main()
