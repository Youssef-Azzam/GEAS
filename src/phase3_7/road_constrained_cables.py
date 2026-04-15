"""Phase 3.7 road-constrained representative underground-cable reconstruction.

Phase 3.6 was intentionally honest, but visually and engineering-wise it was
still only a fallback geometric routing layer.  This module patches that by
using OS Open Roads as the civil corridor scaffold.  It still does *not* claim
observed UKPN underground cable truth.  It builds a representative feeder
candidate network whose cable routes follow observed road corridors, whose
electrical topology is radial by default, and whose outputs carry explicit
truth-status and limitation labels for simulation, dashboard, and GNN use.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString

from src.phase3_6.synthetic_cables import UK_CABLE_LIBRARY


PHASE3_7_TABLE_ORDER = [
    "road_constrained_buses",
    "road_constrained_cable_edges",
    "road_constrained_transformer_links",
    "asset_to_road_bus_placements",
    "road_snap_points",
    "road_route_segments",
    "road_routing_review_queue",
    "topology_constructor_scores",
    "candidate_topology_ensemble",
    "gnn_node_features",
    "gnn_edge_index",
    "gnn_edge_features",
    "gnn_graph_manifest",
]

COMPATIBILITY_TABLES = {
    "road_constrained_buses": "synthetic_underground_buses",
    "road_constrained_cable_edges": "synthetic_underground_cable_edges",
    "road_constrained_transformer_links": "synthetic_transformer_links",
    "asset_to_road_bus_placements": "asset_to_synthetic_bus_placements",
}

TRUTH_STATUS = "road_constrained_representative_synthetic_underground_cable_layer"
ROUTE_TRUTH_STATUS = "street_constrained_synthetic_not_observed_ukpn_cable"
ROAD_TRUTH_STATUS = "os_open_roads_observed_road_corridor_not_cable"
ELECTRICAL_TRUTH_STATUS = "representative_radial_feeder_candidate"
ROUTING_SOURCE = "os_open_roads_road_constrained_rnm_candidate"
FALLBACK_ROUTING_SOURCE = "phase3_6_geometry_fallback_no_local_road_path"
POWER_FACTOR = 0.95

ROAD_COLUMNS = [
    "id",
    "fictitious",
    "road_classification",
    "road_function",
    "form_of_way",
    "road_structure",
    "length",
    "start_node",
    "end_node",
]


def run_phase3_7_road_constrained_cables(
    *,
    project_root: Path,
    implementation_root: Path,
    road_gpkg_path: Path,
    topology36_snapshot_id: str | None = None,
    topology37_snapshot_id: str | None = None,
    max_regions: int | None = None,
    max_terminals_per_region: int = 0,
    road_buffer_m: float = 1800.0,
) -> dict[str, Any]:
    """Build a road-constrained representative cable topology from Phase 3.6.

    ``max_terminals_per_region=0`` means route all source buses.  A positive
    value keeps all asset/root/transformer terminals and spatially samples the
    remaining artificial SimBench buses to bound runtime during exploratory
    runs.
    """

    project_root = Path(project_root)
    implementation_root = Path(implementation_root)
    road_gpkg_path = Path(road_gpkg_path)
    if not road_gpkg_path.exists():
        raise FileNotFoundError(f"OS Open Roads GeoPackage not found: {road_gpkg_path}")

    source_meta = _load_phase36_metadata(implementation_root, topology36_snapshot_id)
    topology36_snapshot_id = str(source_meta["topology36_snapshot_id"])
    topology37_snapshot_id = topology37_snapshot_id or _utc_snapshot_id()
    topology_root = implementation_root / "topology" / "phase3_7" / f"snapshot={topology37_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={topology37_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={topology37_snapshot_id}"
    for path in [topology_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    phase36_root = Path(source_meta["topology_root"])
    buses36 = pd.read_parquet(phase36_root / "synthetic_underground_buses.parquet")
    cables36 = pd.read_parquet(phase36_root / "synthetic_underground_cable_edges.parquet")
    transformers36 = pd.read_parquet(phase36_root / "synthetic_transformer_links.parquet")
    placements36 = pd.read_parquet(phase36_root / "asset_to_synthetic_bus_placements.parquet")

    to_bng = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

    buses36 = _attach_bng_coordinates(buses36, to_bng, "longitude", "latitude")
    placements36 = _attach_bng_coordinates(placements36, to_bng, "longitude", "latitude")

    region_ids = _ordered_regions(buses36, placements36, max_regions)
    build = _RoadConstrainedBuild(topology37_snapshot_id, source_meta, road_gpkg_path, to_wgs)

    for ordinal, region_id in enumerate(region_ids, start=1):
        region_buses = buses36[buses36["ukpn_region_id"].astype(str) == region_id].copy()
        region_assets = placements36[placements36["ukpn_region_id"].astype(str) == region_id].copy()
        region_transformers = transformers36[transformers36["ukpn_region_id"].astype(str) == region_id].copy()
        region_cables36 = cables36[cables36["ukpn_region_id"].astype(str) == region_id].copy()
        _build_region_candidate(
            build=build,
            region_id=region_id,
            region_ordinal=ordinal,
            region_buses=region_buses,
            region_assets=region_assets,
            region_transformers=region_transformers,
            region_cables36=region_cables36,
            road_buffer_m=road_buffer_m,
            max_terminals_per_region=max_terminals_per_region,
        )

    tables = build.to_tables()
    tables["gnn_node_features"], tables["gnn_edge_index"], tables["gnn_edge_features"], tables["gnn_graph_manifest"] = _build_gnn_tables(
        tables=tables,
        topology37_snapshot_id=topology37_snapshot_id,
        source_meta=source_meta,
    )
    qa_report = _build_qa_report(tables, topology37_snapshot_id)
    summary = _build_summary(
        topology37_snapshot_id=topology37_snapshot_id,
        source_meta=source_meta,
        tables=tables,
        qa_report=qa_report,
        road_gpkg_path=road_gpkg_path,
        max_regions=max_regions,
        max_terminals_per_region=max_terminals_per_region,
        road_buffer_m=road_buffer_m,
        topology_root=topology_root,
        reports_root=reports_root,
        docs_root=docs_root,
    )
    paths = _write_tables(tables, topology_root)
    _write_compatibility_tables(tables, topology_root, paths)
    _write_reports(summary, qa_report, tables, reports_root, docs_root)

    latest_payload = {
        "topology37_snapshot_id": topology37_snapshot_id,
        "topology_snapshot_id": topology37_snapshot_id,
        "topology36_snapshot_id": topology36_snapshot_id,
        "topology35_snapshot_id": source_meta.get("topology35_snapshot_id", ""),
        "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
        "topology_source": "phase3_7_road_constrained_synthetic_cables",
        "truth_status": TRUTH_STATUS,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "road_truth_status": ROAD_TRUTH_STATUS,
        "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
        "routing_source": ROUTING_SOURCE,
        "road_gpkg_path": str(road_gpkg_path),
    }
    latest_path = implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "topology37_snapshot_id": topology37_snapshot_id,
        "topology36_snapshot_id": topology36_snapshot_id,
        "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
        "summary": summary,
        "qa_report": qa_report,
        "counts": {
            "road_constrained_bus_rows": int(len(tables["road_constrained_buses"])),
            "road_constrained_cable_edge_rows": int(len(tables["road_constrained_cable_edges"])),
            "asset_placement_rows": int(len(tables["asset_to_road_bus_placements"])),
            "review_rows": int(len(tables["road_routing_review_queue"])),
            "gnn_node_rows": int(len(tables["gnn_node_features"])),
            "gnn_edge_rows": int(len(tables["gnn_edge_index"])),
        },
        "paths": paths,
    }


class _RoadConstrainedBuild:
    def __init__(self, snapshot_id: str, source_meta: dict[str, Any], road_gpkg_path: Path, to_wgs: Transformer):
        self.snapshot_id = snapshot_id
        self.source_meta = source_meta
        self.road_gpkg_path = road_gpkg_path
        self.to_wgs = to_wgs
        self.bus_rows: list[dict[str, Any]] = []
        self.edge_rows: list[dict[str, Any]] = []
        self.transformer_rows: list[dict[str, Any]] = []
        self.asset_rows: list[dict[str, Any]] = []
        self.snap_rows: list[dict[str, Any]] = []
        self.segment_rows: list[dict[str, Any]] = []
        self.review_rows: list[dict[str, Any]] = []
        self.score_rows: list[dict[str, Any]] = []
        self.ensemble_rows: list[dict[str, Any]] = []

    def to_tables(self) -> dict[str, pd.DataFrame]:
        tables = {
            "road_constrained_buses": pd.DataFrame(self.bus_rows),
            "road_constrained_cable_edges": pd.DataFrame(self.edge_rows),
            "road_constrained_transformer_links": pd.DataFrame(self.transformer_rows),
            "asset_to_road_bus_placements": pd.DataFrame(self.asset_rows),
            "road_snap_points": pd.DataFrame(self.snap_rows),
            "road_route_segments": pd.DataFrame(self.segment_rows),
            "road_routing_review_queue": pd.DataFrame(self.review_rows),
            "topology_constructor_scores": pd.DataFrame(self.score_rows),
            "candidate_topology_ensemble": pd.DataFrame(self.ensemble_rows),
        }
        return {name: _ensure_columns(name, frame) for name, frame in tables.items()}


def _build_region_candidate(
    *,
    build: _RoadConstrainedBuild,
    region_id: str,
    region_ordinal: int,
    region_buses: pd.DataFrame,
    region_assets: pd.DataFrame,
    region_transformers: pd.DataFrame,
    region_cables36: pd.DataFrame,
    road_buffer_m: float,
    max_terminals_per_region: int,
) -> None:
    if region_buses.empty:
        return
    bbox = _region_bbox(region_buses, region_assets, road_buffer_m)
    roads = _read_road_links(build.road_gpkg_path, bbox)
    if roads.empty:
        _fallback_region(build, region_id, region_buses, region_assets, region_transformers, region_cables36, "no_os_open_roads_links_in_region_bbox")
        return

    graph, node_xy, road_edge_data = _build_road_graph(roads)
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        _fallback_region(build, region_id, region_buses, region_assets, region_transformers, region_cables36, "empty_usable_road_graph_after_filtering")
        return

    snap = _snap_buses_to_roads(region_buses, graph, node_xy, build.snapshot_id)
    for row in snap.to_dict(orient="records"):
        build.snap_rows.append(row)

    root_source_bus = _select_region_root_bus(region_buses)
    root_road_node = str(snap.set_index("source_synthetic_bus_id").loc[root_source_bus, "road_node_id"]) if root_source_bus in set(snap["source_synthetic_bus_id"]) else str(snap.iloc[0]["road_node_id"])
    terminal_source_ids = _select_terminal_source_ids(region_buses, region_assets, root_source_bus, max_terminals_per_region)
    terminal_nodes = (
        snap[snap["source_synthetic_bus_id"].astype(str).isin(terminal_source_ids)]
        .drop_duplicates("road_node_id")
        .copy()
    )

    distances, paths = nx.single_source_dijkstra(graph, root_road_node, weight="weight")
    used_road_nodes: set[str] = {root_road_node}
    edge_stats: dict[tuple[str, str], dict[str, Any]] = {}
    unreachable_terminals = 0
    source_to_road_node = snap.set_index("source_synthetic_bus_id")["road_node_id"].astype(str).to_dict()
    source_to_snap_distance = snap.set_index("source_synthetic_bus_id")["road_snap_distance_m"].astype(float).to_dict()
    terminal_kw = _terminal_kw_by_source(region_assets)

    for _, terminal in terminal_nodes.iterrows():
        target_road_node = str(terminal["road_node_id"])
        if target_road_node not in paths:
            unreachable_terminals += 1
            continue
        path_nodes = [str(value) for value in paths[target_road_node]]
        used_road_nodes.update(path_nodes)
        source_id = str(terminal["source_synthetic_bus_id"])
        path_kw = float(terminal_kw.get(source_id, 8.0))
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            key = _edge_key(a, b)
            data = road_edge_data.get(key)
            if not data:
                continue
            stats = edge_stats.setdefault(
                key,
                {
                    "from_road_node_id": a,
                    "to_road_node_id": b,
                    "road_link_id": data["road_link_id"],
                    "terminal_count": 0,
                    "estimated_downstream_kw": 0.0,
                    "path_weight_sum": 0.0,
                },
            )
            stats["terminal_count"] += 1
            stats["estimated_downstream_kw"] += path_kw
            stats["path_weight_sum"] += float(distances.get(target_road_node, 0.0))

    if not edge_stats:
        _fallback_region(build, region_id, region_buses, region_assets, region_transformers, region_cables36, "no_reachable_road_paths_from_selected_root")
        return

    road_node_to_bus = _emit_region_buses(build, region_id, region_buses, region_assets, snap, used_road_nodes, node_xy, root_road_node)
    source_bus_to_road_bus = {
        source_id: road_node_to_bus.get(str(road_node), "")
        for source_id, road_node in source_to_road_node.items()
    }
    edge_start = len(build.edge_rows)
    _emit_region_edges(build, region_id, edge_stats, road_edge_data, node_xy, road_node_to_bus, region_buses)
    _emit_region_assets(build, region_id, region_assets, source_bus_to_road_bus, source_to_snap_distance)
    _emit_region_transformers(build, region_id, region_transformers, source_bus_to_road_bus)
    _emit_region_route_segments(build, region_id, edge_start)

    road_route_coverage = 1.0 - (float(unreachable_terminals) / max(float(len(terminal_nodes)), 1.0))
    total_length_km = sum(float(row["route_length_km"]) for row in build.edge_rows if row["ukpn_region_id"] == region_id)
    radiality_score = _radiality_score(len(used_road_nodes), len(edge_stats))
    confidence = _bounded(0.35 + 0.35 * road_route_coverage + 0.20 * radiality_score, 0.1, 0.92)
    build.score_rows.append(
        {
            "topology_snapshot_id": build.snapshot_id,
            "constructor_score_id": _stable_id("constructor_score", build.snapshot_id, region_id, "road_spt"),
            "ukpn_region_id": region_id,
            "constructor_name": "road_constrained_root_shortest_path_tree",
            "terminal_count": int(len(terminal_nodes)),
            "road_node_count": int(len(used_road_nodes)),
            "road_edge_count": int(len(edge_stats)),
            "unreachable_terminal_count": int(unreachable_terminals),
            "road_route_coverage": road_route_coverage,
            "radiality_score": radiality_score,
            "road_plausibility_score": _bounded(0.78 - 0.08 * _region_motorway_fraction(roads), 0.1, 0.9),
            "electrical_plausibility_score": confidence,
            "total_route_length_km": total_length_km,
            "selected": True,
            "truth_status": TRUTH_STATUS,
            "route_truth_status": ROUTE_TRUTH_STATUS,
            "limitation_flags": json.dumps(["representative_candidate", "road_corridor_not_cable"], sort_keys=True),
        }
    )
    build.ensemble_rows.append(
        {
            "topology_snapshot_id": build.snapshot_id,
            "candidate_topology_id": _stable_id("candidate_topology", build.snapshot_id, region_id, "rank1"),
            "ukpn_region_id": region_id,
            "candidate_rank": 1,
            "constructor_name": "road_constrained_root_shortest_path_tree",
            "selected_for_phase4": True,
            "selected_for_dashboard": True,
            "selected_for_gnn": True,
            "reason_selected": "Highest Phase 3.7 priority: observed road corridor adherence, radial feeder logic, asset/root terminal coverage.",
            "coverage_score": road_route_coverage,
            "confidence": confidence,
            "truth_status": TRUTH_STATUS,
            "route_truth_status": ROUTE_TRUTH_STATUS,
        }
    )
    if unreachable_terminals:
        build.review_rows.append(
            _review_row(
                build.snapshot_id,
                region_id,
                "unreachable_road_terminals",
                "engineering_review",
                f"{unreachable_terminals} selected terminals were not reachable from the selected root on the OS Open Roads graph.",
                "Inspect local road graph connectivity or enlarge the Phase 3.7 road buffer.",
            )
        )


def _read_road_links(road_gpkg_path: Path, bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    try:
        roads = pyogrio.read_dataframe(
            road_gpkg_path,
            layer="road_link",
            bbox=bbox,
            columns=ROAD_COLUMNS,
            use_arrow=True,
        )
    except TypeError:
        roads = pyogrio.read_dataframe(
            road_gpkg_path,
            layer="road_link",
            bbox=bbox,
            columns=ROAD_COLUMNS,
        )
    if roads.empty:
        return roads
    roads = roads[roads.geometry.notna()].copy()
    if "fictitious" in roads.columns:
        roads = roads[~roads["fictitious"].fillna(False).astype(bool)].copy()
    return roads.reset_index(drop=True)


def _build_road_graph(roads: pd.DataFrame) -> tuple[nx.Graph, dict[str, tuple[float, float]], dict[tuple[str, str], dict[str, Any]]]:
    graph = nx.Graph()
    node_xy: dict[str, tuple[float, float]] = {}
    edge_data: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in roads.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        lines = list(geometry.geoms) if isinstance(geometry, MultiLineString) else [geometry]
        for line_index, line in enumerate(lines):
            if not isinstance(line, LineString) or line.is_empty:
                continue
            coords = [(float(x), float(y)) for x, y in line.coords]
            if len(coords) < 2:
                continue
            start = str(row.get("start_node") or _coord_node_id(coords[0]))
            end = str(row.get("end_node") or _coord_node_id(coords[-1]))
            if line_index > 0:
                start = f"{start}:part{line_index}:a"
                end = f"{end}:part{line_index}:b"
            if start == end:
                continue
            length_m = _positive_float(row.get("length"), _line_length(coords))
            if length_m <= 0:
                continue
            weight = length_m * _road_penalty(row)
            key = _edge_key(start, end)
            existing = edge_data.get(key)
            if existing and existing["weight"] <= weight:
                continue
            node_xy[start] = coords[0]
            node_xy[end] = coords[-1]
            graph.add_node(start)
            graph.add_node(end)
            graph.add_edge(start, end, weight=weight, length_m=length_m)
            edge_data[key] = {
                "road_link_id": str(row.get("id", "")),
                "start_node": start,
                "end_node": end,
                "coords": coords,
                "length_m": length_m,
                "weight": weight,
                "road_classification": str(row.get("road_classification", "")),
                "road_function": str(row.get("road_function", "")),
                "form_of_way": str(row.get("form_of_way", "")),
                "road_structure": str(row.get("road_structure", "")),
            }
    return graph, node_xy, edge_data


def _snap_buses_to_roads(region_buses: pd.DataFrame, graph: nx.Graph, node_xy: dict[str, tuple[float, float]], snapshot_id: str) -> pd.DataFrame:
    nodes = list(graph.nodes)
    xy = np.array([node_xy[node] for node in nodes], dtype=float)
    tree = cKDTree(xy)
    bus_xy = region_buses[["x_bng", "y_bng"]].to_numpy(dtype=float)
    distances, indices = tree.query(bus_xy, k=1)
    rows = []
    for pos, (_, bus) in enumerate(region_buses.iterrows()):
        road_node_id = str(nodes[int(indices[pos])])
        road_x, road_y = node_xy[road_node_id]
        rows.append(
            {
                "topology_snapshot_id": snapshot_id,
                "road_snap_id": _stable_id("roadsnap", snapshot_id, bus.get("synthetic_bus_id")),
                "ukpn_region_id": str(bus.get("ukpn_region_id", "")),
                "source_synthetic_bus_id": str(bus.get("synthetic_bus_id", "")),
                "source_materialized_node_id": str(bus.get("source_materialized_node_id", "")),
                "simbench_node_id": str(bus.get("simbench_node_id", "")),
                "road_node_id": road_node_id,
                "source_x_bng": float(bus.get("x_bng", math.nan)),
                "source_y_bng": float(bus.get("y_bng", math.nan)),
                "road_x_bng": float(road_x),
                "road_y_bng": float(road_y),
                "road_snap_distance_m": float(distances[pos]),
                "snap_truth_status": "source_bus_snapped_to_observed_os_open_roads_node",
                "review_required": bool(float(distances[pos]) > 250.0),
                "review_reason": "snap_distance_over_250m" if float(distances[pos]) > 250.0 else "",
            }
        )
    return pd.DataFrame(rows)
