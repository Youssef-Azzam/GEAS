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


def _emit_region_buses(
    build: _RoadConstrainedBuild,
    region_id: str,
    region_buses: pd.DataFrame,
    region_assets: pd.DataFrame,
    snap: pd.DataFrame,
    used_road_nodes: set[str],
    node_xy: dict[str, tuple[float, float]],
    root_road_node: str,
) -> dict[str, str]:
    bus_by_source = region_buses.set_index("synthetic_bus_id").to_dict(orient="index")
    source_by_road = snap.groupby("road_node_id")["source_synthetic_bus_id"].apply(lambda values: sorted(set(map(str, values)))).to_dict()
    asset_bus_ids = set(region_assets.get("synthetic_bus_id", pd.Series(dtype=str)).astype(str))
    road_node_to_bus: dict[str, str] = {}
    for road_node_id in sorted(used_road_nodes):
        x, y = node_xy[road_node_id]
        lon, lat = build.to_wgs.transform(x, y)
        source_ids = source_by_road.get(road_node_id, [])
        attached_sources = [bus_by_source.get(source_id, {}) for source_id in source_ids]
        voltages = [_positive_float(source.get("nominal_voltage_kv"), math.nan) for source in attached_sources]
        nominal_kv = _first_finite(voltages, 0.4)
        source_conf = [_positive_float(source.get("confidence"), math.nan) for source in attached_sources]
        snap_distances = snap[snap["road_node_id"].astype(str) == road_node_id]["road_snap_distance_m"].astype(float)
        mean_snap = float(snap_distances.mean()) if not snap_distances.empty else 0.0
        road_bus_id = _stable_id("rbus", build.snapshot_id, region_id, road_node_id)
        road_node_to_bus[road_node_id] = road_bus_id
        source_asset_count = int(sum(source_id in asset_bus_ids for source_id in source_ids))
        bus_kind = "road_root_bus" if road_node_id == root_road_node else "road_asset_pcc_bus" if source_asset_count else "road_corridor_junction"
        build.bus_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "road_bus_id": road_bus_id,
                "synthetic_bus_id": road_bus_id,
                "source_synthetic_bus_id": source_ids[0] if source_ids else "",
                "source_synthetic_bus_ids_json": json.dumps(source_ids, sort_keys=True),
                "ukpn_region_id": region_id,
                "road_node_id": road_node_id,
                "simbench_network_id": _mode([source.get("simbench_network_id", "") for source in attached_sources]),
                "simbench_node_id": _mode([source.get("simbench_node_id", "") for source in attached_sources]),
                "bus_kind": bus_kind,
                "node_type": "road_constrained_candidate_bus",
                "nominal_voltage_kv": nominal_kv,
                "latitude": round(float(lat), 7),
                "longitude": round(float(lon), 7),
                "x_bng": round(float(x), 3),
                "y_bng": round(float(y), 3),
                "asset_attached_count": source_asset_count,
                "source_bus_count": int(len(source_ids)),
                "road_snap_distance_m_mean": mean_snap,
                "confidence": _bounded(_first_finite(source_conf, 0.72) - min(mean_snap / 3000.0, 0.18), 0.30, 0.88),
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "routing_source": ROUTING_SOURCE,
                "limitation_flags": json.dumps(["road_node_bus", "not_observed_ukpn_cable_node"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )
    return road_node_to_bus


def _emit_region_edges(
    build: _RoadConstrainedBuild,
    region_id: str,
    edge_stats: dict[tuple[str, str], dict[str, Any]],
    road_edge_data: dict[tuple[str, str], dict[str, Any]],
    node_xy: dict[str, tuple[float, float]],
    road_node_to_bus: dict[str, str],
    region_buses: pd.DataFrame,
) -> None:
    region_voltage = _first_finite(pd.to_numeric(region_buses.get("nominal_voltage_kv", pd.Series([0.4])), errors="coerce").tolist(), 0.4)
    total_terminals = max(sum(int(stats["terminal_count"]) for stats in edge_stats.values()), 1)
    for key, stats in sorted(edge_stats.items()):
        data = road_edge_data[key]
        from_node = str(stats["from_road_node_id"])
        to_node = str(stats["to_road_node_id"])
        from_bus = road_node_to_bus.get(from_node, "")
        to_bus = road_node_to_bus.get(to_node, "")
        if not from_bus or not to_bus:
            continue
        coords = data["coords"]
        if data["start_node"] != from_node:
            coords = list(reversed(coords))
        route_geometry = _coords_to_lat_lon(coords, build.to_wgs)
        length_km = max(float(data["length_m"]) / 1000.0, 0.001)
        estimated_kw = float(stats["estimated_downstream_kw"])
        loading_proxy = min(max(estimated_kw / 5.0, 25.0), 160.0)
        cable_class, cable = _choose_cable_class(region_voltage, length_km, loading_proxy)
        thermal_kva = math.sqrt(3.0) * float(cable["nominal_voltage_kv"]) * float(cable["ampacity_a"])
        r_total = float(cable["r_ohm_per_km"]) * length_km
        x_total = float(cable["x_ohm_per_km"]) * length_km
        terminal_count = int(stats["terminal_count"])
        role = "road_constrained_feeder_trunk" if terminal_count / total_terminals > 0.04 or estimated_kw > 350 else "road_constrained_feeder_lateral"
        review_required = bool("motorway" in data["road_function"].lower() or "trunk" in data["road_classification"].lower())
        review_reason = "road_corridor_uses_major_or_trunk_road" if review_required else ""
        road_cable_id = _stable_id("rcable", build.snapshot_id, region_id, key[0], key[1], data["road_link_id"])
        build.edge_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "road_cable_id": road_cable_id,
                "synthetic_cable_id": road_cable_id,
                "source_phase3_6_cable_id": "",
                "ukpn_region_id": region_id,
                "from_road_bus_id": from_bus,
                "to_road_bus_id": to_bus,
                "from_synthetic_bus_id": from_bus,
                "to_synthetic_bus_id": to_bus,
                "from_road_node_id": from_node,
                "to_road_node_id": to_node,
                "os_open_roads_link_id": data["road_link_id"],
                "road_classification": data["road_classification"],
                "road_function": data["road_function"],
                "form_of_way": data["form_of_way"],
                "cable_role": role,
                "routing_source": ROUTING_SOURCE,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "truth_status": TRUTH_STATUS,
                "route_geometry_json": json.dumps(route_geometry),
                "route_length_km": length_km,
                "electrical_length_km": length_km,
                "display_length_km": length_km,
                "terminal_count_downstream_proxy": terminal_count,
                "estimated_downstream_kw": estimated_kw,
                "uk_cable_class": cable_class,
                "cable_parameter_source": cable["source"],
                "nominal_voltage_kv": float(cable["nominal_voltage_kv"]),
                "r_ohm_per_km": float(cable["r_ohm_per_km"]),
                "x_ohm_per_km": float(cable["x_ohm_per_km"]),
                "r_total_ohm": r_total,
                "x_total_ohm": x_total,
                "ampacity_a": float(cable["ampacity_a"]),
                "thermal_rating_kva": thermal_kva,
                "voltage_drop_proxy_pu_per_mw": _voltage_drop_proxy(r_total, x_total, float(cable["nominal_voltage_kv"])),
                "confidence": _bounded(0.78 - (0.10 if review_required else 0.0), 0.25, 0.86),
                "review_required": review_required,
                "review_reason": review_reason,
                "limitation_flags": json.dumps(["road_constrained_synthetic_route", "not_observed_ukpn_cable", "radial_candidate"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )


def _emit_region_assets(
    build: _RoadConstrainedBuild,
    region_id: str,
    region_assets: pd.DataFrame,
    source_bus_to_road_bus: dict[str, str],
    source_to_snap_distance: dict[str, float],
) -> None:
    for _, asset in region_assets.iterrows():
        source_bus = str(asset.get("synthetic_bus_id", ""))
        road_bus_id = source_bus_to_road_bus.get(source_bus, "")
        if not road_bus_id:
            build.review_rows.append(
                _review_row(
                    build.snapshot_id,
                    region_id,
                    "asset_not_mapped_to_road_bus",
                    "hard_gate",
                    f"Asset {asset.get('asset_id')} did not resolve to a Phase 3.7 road-constrained bus.",
                    "Inspect Phase 3.7 terminal selection and road graph reachability.",
                    asset_id=str(asset.get("asset_id", "")),
                )
            )
            continue
        snap_distance = float(source_to_snap_distance.get(source_bus, 0.0))
        build.asset_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "road_asset_placement_id": _stable_id("rplace", build.snapshot_id, asset.get("synthetic_asset_placement_id")),
                "synthetic_asset_placement_id": _stable_id("rplace", build.snapshot_id, asset.get("synthetic_asset_placement_id")),
                "source_phase3_6_placement_id": str(asset.get("synthetic_asset_placement_id", "")),
                "asset_id": str(asset.get("asset_id", "")),
                "asset_type": str(asset.get("asset_type", "")),
                "asset_node_id": str(asset.get("asset_node_id", "")),
                "ukpn_region_id": region_id,
                "simbench_network_id": str(asset.get("simbench_network_id", "")),
                "simbench_node_id": str(asset.get("simbench_node_id", "")),
                "source_synthetic_bus_id": source_bus,
                "road_bus_id": road_bus_id,
                "synthetic_bus_id": road_bus_id,
                "latitude": _to_float(asset.get("latitude"), math.nan),
                "longitude": _to_float(asset.get("longitude"), math.nan),
                "nominal_voltage_kv": _to_float(asset.get("nominal_voltage_kv"), 0.4),
                "assigned_kw": _to_float(asset.get("assigned_kw"), 0.0),
                "assigned_fraction": _to_float(asset.get("assigned_fraction"), 1.0),
                "placement_mode": "single_physical_pcc_road_constrained",
                "source_placement_mode": str(asset.get("placement_mode", "")),
                "placement_truth_status": "road_constrained_single_pcc_synthetic_assignment",
                "road_snap_distance_m": snap_distance,
                "confidence": _bounded(_to_float(asset.get("confidence"), 0.72) - min(snap_distance / 2500.0, 0.20), 0.25, 0.88),
                "review_required": bool(snap_distance > 250.0 or str(asset.get("review_required", "")).lower() == "true"),
                "review_reason": "asset_snap_distance_over_250m" if snap_distance > 250.0 else str(asset.get("review_reason", "")),
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "limitation_flags": json.dumps(["asset_attachment_inferred", "road_constrained_pcc", "not_observed_service_cable"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )


def _emit_region_transformers(
    build: _RoadConstrainedBuild,
    region_id: str,
    region_transformers: pd.DataFrame,
    source_bus_to_road_bus: dict[str, str],
) -> None:
    for _, transformer in region_transformers.iterrows():
        hv_source = str(transformer.get("hv_synthetic_bus_id", ""))
        lv_source = str(transformer.get("lv_synthetic_bus_id", ""))
        hv_bus = source_bus_to_road_bus.get(hv_source, "")
        lv_bus = source_bus_to_road_bus.get(lv_source, "")
        if not hv_bus or not lv_bus:
            continue
        build.transformer_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "road_transformer_link_id": _stable_id("rstrafo", build.snapshot_id, transformer.get("synthetic_transformer_link_id")),
                "synthetic_transformer_link_id": _stable_id("rstrafo", build.snapshot_id, transformer.get("synthetic_transformer_link_id")),
                "source_phase3_6_transformer_link_id": str(transformer.get("synthetic_transformer_link_id", "")),
                "ukpn_region_id": region_id,
                "simbench_network_id": str(transformer.get("simbench_network_id", "")),
                "hv_road_bus_id": hv_bus,
                "lv_road_bus_id": lv_bus,
                "hv_synthetic_bus_id": hv_bus,
                "lv_synthetic_bus_id": lv_bus,
                "rated_power_mva": _to_float(transformer.get("rated_power_mva"), 0.0),
                "rated_hv_kv": _to_float(transformer.get("rated_hv_kv"), 0.0),
                "rated_lv_kv": _to_float(transformer.get("rated_lv_kv"), 0.0),
                "short_circuit_voltage_percent": _to_float(transformer.get("short_circuit_voltage_percent"), 0.0),
                "confidence": _to_float(transformer.get("confidence"), 0.72),
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "limitation_flags": json.dumps(["synthetic_transformer_link", "road_constrained_bus_mapping"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )


def _emit_region_route_segments(build: _RoadConstrainedBuild, region_id: str, edge_start: int = 0) -> None:
    for edge in build.edge_rows[edge_start:]:
        if edge["ukpn_region_id"] != region_id:
            continue
        coords = json.loads(str(edge.get("route_geometry_json", "[]")) or "[]")
        for index, (start, end) in enumerate(zip(coords[:-1], coords[1:])):
            build.segment_rows.append(
                {
                    "topology_snapshot_id": build.snapshot_id,
                    "road_route_segment_id": _stable_id("rsegment", edge.get("road_cable_id"), index),
                    "road_cable_id": str(edge.get("road_cable_id", "")),
                    "synthetic_cable_id": str(edge.get("synthetic_cable_id", "")),
                    "ukpn_region_id": region_id,
                    "segment_index": int(index),
                    "from_latitude": start[0],
                    "from_longitude": start[1],
                    "to_latitude": end[0],
                    "to_longitude": end[1],
                    "segment_length_km": _display_distance_km((start[0], start[1]), (end[0], end[1])),
                    "route_truth_status": ROUTE_TRUTH_STATUS,
                    "road_truth_status": ROAD_TRUTH_STATUS,
                    "routing_source": ROUTING_SOURCE,
                }
            )


def _fallback_region(
    build: _RoadConstrainedBuild,
    region_id: str,
    region_buses: pd.DataFrame,
    region_assets: pd.DataFrame,
    region_transformers: pd.DataFrame,
    region_cables36: pd.DataFrame,
    reason: str,
) -> None:
    source_to_road_bus: dict[str, str] = {}
    for _, bus in region_buses.iterrows():
        road_bus_id = _stable_id("rbus_fallback", build.snapshot_id, bus.get("synthetic_bus_id"))
        source_to_road_bus[str(bus.get("synthetic_bus_id", ""))] = road_bus_id
        build.bus_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "road_bus_id": road_bus_id,
                "synthetic_bus_id": road_bus_id,
                "source_synthetic_bus_id": str(bus.get("synthetic_bus_id", "")),
                "source_synthetic_bus_ids_json": json.dumps([str(bus.get("synthetic_bus_id", ""))]),
                "ukpn_region_id": region_id,
                "road_node_id": "",
                "simbench_network_id": str(bus.get("simbench_network_id", "")),
                "simbench_node_id": str(bus.get("simbench_node_id", "")),
                "bus_kind": "fallback_phase3_6_bus",
                "node_type": "fallback_candidate_bus",
                "nominal_voltage_kv": _to_float(bus.get("nominal_voltage_kv"), 0.4),
                "latitude": _to_float(bus.get("latitude"), 0.0),
                "longitude": _to_float(bus.get("longitude"), 0.0),
                "x_bng": _to_float(bus.get("x_bng"), 0.0),
                "y_bng": _to_float(bus.get("y_bng"), 0.0),
                "asset_attached_count": _to_int(bus.get("asset_attached_count"), 0),
                "source_bus_count": 1,
                "road_snap_distance_m_mean": math.nan,
                "confidence": 0.35,
                "truth_status": TRUTH_STATUS,
                "route_truth_status": "fallback_not_road_constrained_synthetic_not_observed_ukpn_cable",
                "road_truth_status": "no_road_corridor_available",
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "routing_source": FALLBACK_ROUTING_SOURCE,
                "limitation_flags": json.dumps(["fallback_phase3_6_geometry", reason], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )
    for _, edge in region_cables36[region_cables36["cable_role"].astype(str) != "synthetic_connectivity_stitch"].head(max(len(region_buses), 1)).iterrows():
        from_bus = source_to_road_bus.get(str(edge.get("from_synthetic_bus_id", "")), "")
        to_bus = source_to_road_bus.get(str(edge.get("to_synthetic_bus_id", "")), "")
        if not from_bus or not to_bus:
            continue
        route_geometry = str(edge.get("route_geometry_json", "[]"))
        road_cable_id = _stable_id("rcable_fallback", build.snapshot_id, edge.get("synthetic_cable_id"))
        build.edge_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "road_cable_id": road_cable_id,
                "synthetic_cable_id": road_cable_id,
                "source_phase3_6_cable_id": str(edge.get("synthetic_cable_id", "")),
                "ukpn_region_id": region_id,
                "from_road_bus_id": from_bus,
                "to_road_bus_id": to_bus,
                "from_synthetic_bus_id": from_bus,
                "to_synthetic_bus_id": to_bus,
                "from_road_node_id": "",
                "to_road_node_id": "",
                "os_open_roads_link_id": "",
                "road_classification": "",
                "road_function": "",
                "form_of_way": "",
                "cable_role": "fallback_phase3_6_cable",
                "routing_source": FALLBACK_ROUTING_SOURCE,
                "route_truth_status": "fallback_not_road_constrained_synthetic_not_observed_ukpn_cable",
                "road_truth_status": "no_road_corridor_available",
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "truth_status": TRUTH_STATUS,
                "route_geometry_json": route_geometry,
                "route_length_km": _to_float(edge.get("route_length_km"), 0.01),
                "electrical_length_km": _to_float(edge.get("electrical_length_km"), 0.01),
                "display_length_km": _to_float(edge.get("display_length_km"), 0.01),
                "terminal_count_downstream_proxy": 1,
                "estimated_downstream_kw": 0.0,
                "uk_cable_class": str(edge.get("uk_cable_class", "")),
                "cable_parameter_source": str(edge.get("cable_parameter_source", "")),
                "nominal_voltage_kv": _to_float(edge.get("nominal_voltage_kv"), 0.4),
                "r_ohm_per_km": _to_float(edge.get("r_ohm_per_km"), 0.1),
                "x_ohm_per_km": _to_float(edge.get("x_ohm_per_km"), 0.08),
                "r_total_ohm": _to_float(edge.get("r_total_ohm"), 0.0),
                "x_total_ohm": _to_float(edge.get("x_total_ohm"), 0.0),
                "ampacity_a": _to_float(edge.get("ampacity_a"), 0.0),
                "thermal_rating_kva": _to_float(edge.get("thermal_rating_kva"), 0.0),
                "voltage_drop_proxy_pu_per_mw": _to_float(edge.get("voltage_drop_proxy_pu_per_mw"), 0.0),
                "confidence": 0.32,
                "review_required": True,
                "review_reason": reason,
                "limitation_flags": json.dumps(["fallback_phase3_6_geometry", reason], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )
    _emit_region_assets(build, region_id, region_assets, source_to_road_bus, {})
    _emit_region_transformers(build, region_id, region_transformers, source_to_road_bus)
    build.review_rows.append(_review_row(build.snapshot_id, region_id, "phase3_7_fallback", "engineering_review", reason, "Use a larger road buffer or inspect OS Open Roads coverage."))
    build.score_rows.append(
        {
            "topology_snapshot_id": build.snapshot_id,
            "constructor_score_id": _stable_id("constructor_score", build.snapshot_id, region_id, "fallback"),
            "ukpn_region_id": region_id,
            "constructor_name": "phase3_6_fallback_geometry",
            "terminal_count": int(len(region_buses)),
            "road_node_count": 0,
            "road_edge_count": 0,
            "unreachable_terminal_count": int(len(region_buses)),
            "road_route_coverage": 0.0,
            "radiality_score": 0.0,
            "road_plausibility_score": 0.0,
            "electrical_plausibility_score": 0.20,
            "total_route_length_km": 0.0,
            "selected": True,
            "truth_status": TRUTH_STATUS,
            "route_truth_status": "fallback_not_road_constrained_synthetic_not_observed_ukpn_cable",
            "limitation_flags": json.dumps(["fallback_phase3_6_geometry", reason], sort_keys=True),
        }
    )
    build.ensemble_rows.append(
        {
            "topology_snapshot_id": build.snapshot_id,
            "candidate_topology_id": _stable_id("candidate_topology", build.snapshot_id, region_id, "fallback"),
            "ukpn_region_id": region_id,
            "candidate_rank": 1,
            "constructor_name": "phase3_6_fallback_geometry",
            "selected_for_phase4": True,
            "selected_for_dashboard": False,
            "selected_for_gnn": True,
            "reason_selected": reason,
            "coverage_score": 0.0,
            "confidence": 0.20,
            "truth_status": TRUTH_STATUS,
            "route_truth_status": "fallback_not_road_constrained_synthetic_not_observed_ukpn_cable",
        }
    )


def _build_gnn_tables(
    *,
    tables: dict[str, pd.DataFrame],
    topology37_snapshot_id: str,
    source_meta: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    buses = tables["road_constrained_buses"].copy().reset_index(drop=True)
    edges = tables["road_constrained_cable_edges"].copy().reset_index(drop=True)
    buses["bus_index"] = np.arange(len(buses), dtype=int)
    index_lookup = dict(zip(buses["road_bus_id"].astype(str), buses["bus_index"].astype(int)))
    node_features = buses[
        [
            "topology_snapshot_id",
            "road_bus_id",
            "synthetic_bus_id",
            "bus_index",
            "ukpn_region_id",
            "bus_kind",
            "nominal_voltage_kv",
            "latitude",
            "longitude",
            "asset_attached_count",
            "source_bus_count",
            "road_snap_distance_m_mean",
            "confidence",
            "truth_status",
            "route_truth_status",
            "road_truth_status",
            "electrical_truth_status",
        ]
    ].copy()
    edge_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    for _, edge in edges.iterrows():
        source = index_lookup.get(str(edge.get("from_road_bus_id", "")))
        target = index_lookup.get(str(edge.get("to_road_bus_id", "")))
        if source is None or target is None:
            continue
        for direction, a, b in [("forward", source, target), ("reverse", target, source)]:
            edge_id = f"{edge.get('road_cable_id')}:{direction}"
            edge_rows.append(
                {
                    "topology_snapshot_id": topology37_snapshot_id,
                    "edge_id": edge_id,
                    "source_node_index": int(a),
                    "target_node_index": int(b),
                    "edge_type": str(edge.get("cable_role", "")),
                    "ukpn_region_id": str(edge.get("ukpn_region_id", "")),
                    "truth_status": str(edge.get("truth_status", "")),
                    "route_truth_status": str(edge.get("route_truth_status", "")),
                }
            )
            feature_rows.append(
                {
                    "topology_snapshot_id": topology37_snapshot_id,
                    "edge_id": edge_id,
                    "road_cable_id": str(edge.get("road_cable_id", "")),
                    "edge_type": str(edge.get("cable_role", "")),
                    "route_length_km": _to_float(edge.get("route_length_km"), 0.0),
                    "r_total_ohm": _to_float(edge.get("r_total_ohm"), 0.0),
                    "x_total_ohm": _to_float(edge.get("x_total_ohm"), 0.0),
                    "thermal_rating_kva": _to_float(edge.get("thermal_rating_kva"), 0.0),
                    "voltage_drop_proxy_pu_per_mw": _to_float(edge.get("voltage_drop_proxy_pu_per_mw"), 0.0),
                    "estimated_downstream_kw": _to_float(edge.get("estimated_downstream_kw"), 0.0),
                    "confidence": _to_float(edge.get("confidence"), 0.0),
                }
            )
    manifest = pd.DataFrame(
        [
            {
                "topology_snapshot_id": topology37_snapshot_id,
                "gnn_graph_id": _stable_id("gnn_phase3_7", topology37_snapshot_id),
                "node_count": int(len(node_features)),
                "directed_edge_count": int(len(edge_rows)),
                "undirected_cable_count": int(len(edges)),
                "region_count": int(node_features["ukpn_region_id"].nunique()) if not node_features.empty else 0,
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
                "split_policy": "region_group_split_hints_are_generated_in_phase5_gnn_export",
            }
        ]
    )
    return node_features, pd.DataFrame(edge_rows), pd.DataFrame(feature_rows), manifest


def _build_qa_report(tables: dict[str, pd.DataFrame], topology37_snapshot_id: str) -> pd.DataFrame:
    buses = tables["road_constrained_buses"]
    edges = tables["road_constrained_cable_edges"]
    placements = tables["asset_to_road_bus_placements"]
    reviews = tables["road_routing_review_queue"]
    gnn_nodes = tables["gnn_node_features"]
    gnn_edges = tables["gnn_edge_index"]
    bus_ids = set(buses["road_bus_id"].astype(str))
    edge_ids = set(edges["from_road_bus_id"].astype(str)).union(set(edges["to_road_bus_id"].astype(str)))
    placement_ids = set(placements["road_bus_id"].astype(str))
    gnn_indices = set(pd.to_numeric(gnn_nodes["bus_index"], errors="coerce").dropna().astype(int))
    checks = [
        _qa_row("road_constrained_buses_nonempty", len(buses) > 0, len(buses), "Road-constrained bus table must be non-empty."),
        _qa_row("road_constrained_edges_nonempty", len(edges) > 0, len(edges), "Road-constrained cable edge table must be non-empty."),
        _qa_row("cable_endpoints_resolve", edge_ids.issubset(bus_ids), len(edge_ids.difference(bus_ids)), "Every Phase 3.7 cable endpoint must resolve to a road bus."),
        _qa_row("asset_placements_resolve", placement_ids.issubset(bus_ids), len(placement_ids.difference(bus_ids)), "Every asset placement must resolve to a road bus."),
        _qa_row("no_depot_split_as_physical_truth", not placements[placements["asset_type"].astype(str) == "depot"].duplicated(["asset_type", "asset_id"]).any(), int(placements[placements["asset_type"].astype(str) == "depot"].duplicated(["asset_type", "asset_id"]).sum()), "Each depot has one accepted physical PCC in Phase 3.7."),
        _qa_row("road_route_truth_labeled", ROUTE_TRUTH_STATUS in set(edges["route_truth_status"].astype(str)), sorted(set(edges["route_truth_status"].astype(str)))[:5], "Phase 3.7 road routes must carry explicit synthetic-not-observed labels."),
        _qa_row("no_default_connectivity_stitch_edges", "synthetic_connectivity_stitch" not in set(edges["cable_role"].astype(str)), sorted(set(edges["cable_role"].astype(str)))[:10], "The default Phase 3.7 map must not render Phase 3.6 stitch edges."),
        _qa_row("impedance_fields_present", edges[["r_total_ohm", "x_total_ohm", "thermal_rating_kva"]].notna().all().all(), len(edges), "Cable impedance and thermal fields are required."),
        _qa_row("gnn_edge_index_valid", set(pd.to_numeric(gnn_edges["source_node_index"], errors="coerce").dropna().astype(int)).union(set(pd.to_numeric(gnn_edges["target_node_index"], errors="coerce").dropna().astype(int))).issubset(gnn_indices), len(gnn_edges), "GNN edge indices must reference valid node indices."),
        _qa_row("review_queue_materialized", "review_scope" in reviews.columns, len(reviews), "Review queue is materialized even when no hard failures exist."),
    ]
    report = pd.DataFrame(checks)
    report["phase"] = "phase3_7"
    report["topology_snapshot_id"] = topology37_snapshot_id
    return report


def _build_summary(
    *,
    topology37_snapshot_id: str,
    source_meta: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    qa_report: pd.DataFrame,
    road_gpkg_path: Path,
    max_regions: int | None,
    max_terminals_per_region: int,
    road_buffer_m: float,
    topology_root: Path,
    reports_root: Path,
    docs_root: Path,
) -> dict[str, Any]:
    edges = tables["road_constrained_cable_edges"]
    scores = tables["topology_constructor_scores"]
    qa_pass = bool((qa_report["status"] == "pass").all())
    return {
        "topology37_snapshot_id": topology37_snapshot_id,
        "topology_snapshot_id": topology37_snapshot_id,
        "topology36_snapshot_id": source_meta.get("topology36_snapshot_id", ""),
        "topology35_snapshot_id": source_meta.get("topology35_snapshot_id", ""),
        "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
        "road_gpkg_path": str(road_gpkg_path),
        "road_buffer_m": float(road_buffer_m),
        "max_regions": max_regions,
        "max_terminals_per_region": int(max_terminals_per_region),
        "road_constrained_bus_count": int(len(tables["road_constrained_buses"])),
        "road_constrained_cable_edge_count": int(len(edges)),
        "road_constrained_transformer_link_count": int(len(tables["road_constrained_transformer_links"])),
        "asset_placement_count": int(len(tables["asset_to_road_bus_placements"])),
        "region_count": int(tables["road_constrained_buses"]["ukpn_region_id"].nunique()) if not tables["road_constrained_buses"].empty else 0,
        "fallback_region_count": int(scores["constructor_name"].astype(str).eq("phase3_6_fallback_geometry").sum()) if not scores.empty else 0,
        "mean_road_route_coverage": float(pd.to_numeric(scores.get("road_route_coverage", pd.Series(dtype=float)), errors="coerce").mean()) if not scores.empty else 0.0,
        "cable_role_counts": {str(k): int(v) for k, v in edges.get("cable_role", pd.Series(dtype=str)).value_counts(dropna=False).to_dict().items()},
        "routing_source": ROUTING_SOURCE,
        "truth_status": TRUTH_STATUS,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "road_truth_status": ROAD_TRUTH_STATUS,
        "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
        "qa_status_counts": {str(k): int(v) for k, v in qa_report["status"].value_counts(dropna=False).to_dict().items()},
        "overall_status": "pass" if qa_pass else "fail",
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }


def _write_tables(tables: dict[str, pd.DataFrame], topology_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name in PHASE3_7_TABLE_ORDER:
        frame = _normalize_for_storage(tables[name].copy())
        parquet_path = topology_root / f"{name}.parquet"
        frame.to_parquet(parquet_path, index=False)
        paths[f"{name}_parquet"] = parquet_path
        if len(frame) <= 250_000:
            csv_path = topology_root / f"{name}.csv"
            frame.to_csv(csv_path, index=False)
            paths[f"{name}_csv"] = csv_path
        else:
            sample_path = topology_root / f"{name}.sample.csv"
            frame.head(10_000).to_csv(sample_path, index=False)
            paths[f"{name}_sample_csv"] = sample_path
    paths["topology_root"] = topology_root
    return paths


def _write_compatibility_tables(tables: dict[str, pd.DataFrame], topology_root: Path, paths: dict[str, Path]) -> None:
    for source_name, compat_name in COMPATIBILITY_TABLES.items():
        frame = _normalize_for_storage(tables[source_name].copy())
        parquet_path = topology_root / f"{compat_name}.parquet"
        frame.to_parquet(parquet_path, index=False)
        paths[f"{compat_name}_parquet"] = parquet_path


def _write_reports(summary: dict[str, Any], qa_report: pd.DataFrame, tables: dict[str, pd.DataFrame], reports_root: Path, docs_root: Path) -> None:
    (reports_root / "phase3_7_road_constrained_cables_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    qa_report.to_csv(reports_root / "phase3_7_road_constrained_cables_qa_report.csv", index=False)
    qa_report.to_parquet(reports_root / "phase3_7_road_constrained_cables_qa_report.parquet", index=False)
    (reports_root / "phase3_7_road_constrained_cables_qa_report.md").write_text(
        "\n".join(["# Phase 3.7 Road-Constrained Cable QA Report", "", qa_report.to_markdown(index=False)]),
        encoding="utf-8",
    )
    lines = ["# Phase 3.7 Road-Constrained Cable Data Dictionary", ""]
    for name in PHASE3_7_TABLE_ORDER:
        frame = tables[name]
        lines.extend([f"## `{name}`", "", f"- rows: `{len(frame)}`", "- purpose: road-constrained representative feeder/cable artefact.", "- columns:"])
        for column in frame.columns:
            lines.append(f"  - `{column}`")
        lines.append("")
    (docs_root / "phase3_7_road_constrained_cables_data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
    status = f"""# Phase 3.7 Road-Constrained Cable Status

Phase 3.7 built topology snapshot `{summary['topology37_snapshot_id']}` from Phase 3.6 snapshot `{summary['topology36_snapshot_id']}` using OS Open Roads `{summary['road_gpkg_path']}`.

The layer contains `{summary['road_constrained_bus_count']}` road-constrained buses, `{summary['road_constrained_cable_edge_count']}` cable corridor edges, `{summary['asset_placement_count']}` asset placements, and `{summary['region_count']}` represented UKPN regions.

Truth boundary: the roads are observed OS Open Roads civil corridors, but the underground cable routes are `{summary['route_truth_status']}`. This layer is a representative candidate suitable for visualization, simulation handoff, and GNN feature export, not an observed hidden UKPN LV cable map.

Electrical construction rule: Phase 3.7 prioritizes radial feeder trees rooted at region transformer/root buses, uses road-corridor shortest-path unions for cable geometry, carries UK-style cable parameters, and flags major-road/fallback/unreachable cases for review.

Overall status: `{summary['overall_status']}`.
"""
    (docs_root / "phase3_7_road_constrained_cables_status_statement.md").write_text(status, encoding="utf-8")


def _load_phase36_metadata(implementation_root: Path, snapshot_id: str | None) -> dict[str, Any]:
    if snapshot_id:
        latest = implementation_root / "topology" / "phase3_6" / f"snapshot={snapshot_id}"
        reports = implementation_root / "reports" / f"snapshot={snapshot_id}"
        summary_path = reports / "phase3_6_synthetic_cables_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Phase 3.6 summary not found: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return {
            "topology36_snapshot_id": snapshot_id,
            "topology_snapshot_id": snapshot_id,
            "topology35_snapshot_id": summary.get("topology35_snapshot_id", ""),
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(latest),
            "reports_root": str(reports),
        }
    latest_path = implementation_root / "topology" / "phase3_6" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3.6 latest snapshot found. Run phase3_6_build_synthetic_cables.py first.")
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    latest["topology36_snapshot_id"] = latest.get("topology36_snapshot_id", latest.get("topology_snapshot_id", ""))
    return latest


def _ordered_regions(buses: pd.DataFrame, placements: pd.DataFrame, max_regions: int | None) -> list[str]:
    asset_counts = placements.groupby("ukpn_region_id", dropna=False).size().rename("asset_count")
    bus_counts = buses.groupby("ukpn_region_id", dropna=False).size().rename("bus_count")
    index = bus_counts.to_frame().join(asset_counts, how="left").fillna(0).reset_index()
    index["ukpn_region_id"] = index["ukpn_region_id"].astype(str)
    index = index.sort_values(["asset_count", "bus_count", "ukpn_region_id"], ascending=[False, False, True])
    regions = index["ukpn_region_id"].tolist()
    return regions[: int(max_regions)] if max_regions else regions


def _attach_bng_coordinates(frame: pd.DataFrame, transformer: Transformer, lon_col: str, lat_col: str) -> pd.DataFrame:
    result = frame.copy()
    lon = pd.to_numeric(result[lon_col], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(result[lat_col], errors="coerce").to_numpy(dtype=float)
    x, y = transformer.transform(lon, lat)
    result["x_bng"] = x
    result["y_bng"] = y
    return result


def _region_bbox(region_buses: pd.DataFrame, region_assets: pd.DataFrame, buffer_m: float) -> tuple[float, float, float, float]:
    points = region_buses[["x_bng", "y_bng"]].copy()
    if not region_assets.empty and {"x_bng", "y_bng"}.issubset(region_assets.columns):
        points = pd.concat([points, region_assets[["x_bng", "y_bng"]]], ignore_index=True)
    x = pd.to_numeric(points["x_bng"], errors="coerce")
    y = pd.to_numeric(points["y_bng"], errors="coerce")
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.empty or y.empty:
        return (0.0, 0.0, 1.0, 1.0)
    minx, maxx = float(x.min()), float(x.max())
    miny, maxy = float(y.min()), float(y.max())
    span = max(maxx - minx, maxy - miny)
    buffer = max(float(buffer_m), min(4500.0, span * 0.35))
    return (minx - buffer, miny - buffer, maxx + buffer, maxy + buffer)


def _select_region_root_bus(region_buses: pd.DataFrame) -> str:
    candidates = region_buses.copy()
    candidates["root_score"] = 0.0
    candidates.loc[candidates["bus_kind"].astype(str).str.contains("busbar", case=False, na=False), "root_score"] += 1000
    candidates.loc[candidates["bus_kind"].astype(str).str.contains("transformer", case=False, na=False), "root_score"] += 500
    candidates["root_score"] += pd.to_numeric(candidates.get("nominal_voltage_kv", 0.0), errors="coerce").fillna(0.0) * 10
    candidates["root_score"] += pd.to_numeric(candidates.get("asset_attached_count", 0.0), errors="coerce").fillna(0.0)
    return str(candidates.sort_values(["root_score", "synthetic_bus_id"], ascending=[False, True]).iloc[0]["synthetic_bus_id"])


def _select_terminal_source_ids(region_buses: pd.DataFrame, region_assets: pd.DataFrame, root_source_bus: str, max_terminals_per_region: int) -> set[str]:
    required = {root_source_bus}
    if not region_assets.empty and "synthetic_bus_id" in region_assets.columns:
        required.update(region_assets["synthetic_bus_id"].astype(str))
    transformer_like = region_buses[region_buses["bus_kind"].astype(str).str.contains("busbar|transformer", case=False, na=False)]
    required.update(transformer_like["synthetic_bus_id"].astype(str))
    if not max_terminals_per_region or len(region_buses) <= max_terminals_per_region:
        return set(region_buses["synthetic_bus_id"].astype(str))
    remaining = region_buses[~region_buses["synthetic_bus_id"].astype(str).isin(required)].copy()
    take = max(int(max_terminals_per_region) - len(required), 0)
    if take <= 0 or remaining.empty:
        return required
    remaining["spatial_key"] = (
        (pd.to_numeric(remaining["x_bng"], errors="coerce") // 120).astype("Int64").astype(str)
        + ":"
        + (pd.to_numeric(remaining["y_bng"], errors="coerce") // 120).astype("Int64").astype(str)
    )
    sampled = (
        remaining.sort_values(["asset_attached_count", "confidence"], ascending=[False, False])
        .drop_duplicates("spatial_key")
        .head(take)
    )
    required.update(sampled["synthetic_bus_id"].astype(str))
    return required


def _terminal_kw_by_source(region_assets: pd.DataFrame) -> dict[str, float]:
    if region_assets.empty or "synthetic_bus_id" not in region_assets.columns:
        return {}
    grouped = (
        region_assets.groupby("synthetic_bus_id", dropna=False)["assigned_kw"]
        .apply(lambda values: float(pd.to_numeric(values, errors="coerce").fillna(0.0).sum()))
        .to_dict()
    )
    return {str(key): max(float(value), 8.0) for key, value in grouped.items()}


def _road_penalty(row: pd.Series) -> float:
    text = " ".join(str(row.get(col, "")).lower() for col in ["road_classification", "road_function", "form_of_way", "road_structure"])
    penalty = 1.0
    if "motorway" in text:
        penalty *= 5.0
    if "trunk" in text:
        penalty *= 3.0
    if "primary" in text or "a road" in text:
        penalty *= 1.7
    if "restricted" in text or "secondary access" in text:
        penalty *= 1.25
    if "roundabout" in text:
        penalty *= 1.15
    if "tunnel" in text or "bridge" in text:
        penalty *= 1.4
    return penalty


def _region_motorway_fraction(roads: pd.DataFrame) -> float:
    if roads.empty:
        return 0.0
    text = (
        roads.get("road_function", pd.Series(dtype=str)).astype(str).str.lower()
        + " "
        + roads.get("road_classification", pd.Series(dtype=str)).astype(str).str.lower()
    )
    return float(text.str.contains("motorway|trunk", regex=True, na=False).mean())


def _choose_cable_class(nominal_voltage_kv: Any, length_km: float, loading_max_percent: Any) -> tuple[str, dict[str, float | str]]:
    kv = _to_float(nominal_voltage_kv, 0.4)
    loading = _to_float(loading_max_percent, 100.0)
    if kv >= 25:
        key = "UK_33KV_XLPE_300_AL"
    elif kv >= 3:
        key = "UK_11KV_XLPE_300_AL" if loading > 90 or length_km > 0.8 else "UK_11KV_XLPE_185_AL"
    else:
        key = "UK_LV_WAVEFORM_300_AL" if loading > 90 or length_km > 0.25 else "UK_LV_WAVEFORM_185_AL"
    return key, UK_CABLE_LIBRARY[key]


def _voltage_drop_proxy(r_total: float, x_total: float, nominal_voltage_kv: float) -> float:
    kv = max(float(nominal_voltage_kv), 0.4)
    q_factor = math.tan(math.acos(POWER_FACTOR))
    return float(max((r_total + x_total * q_factor) / max(kv * kv * 1000.0, 1.0), 0.0))


def _radiality_score(node_count: int, edge_count: int) -> float:
    if node_count <= 1:
        return 1.0
    tree_edges = max(node_count - 1, 1)
    return _bounded(1.0 - abs(edge_count - tree_edges) / max(tree_edges, 1), 0.0, 1.0)


def _coords_to_lat_lon(coords: list[tuple[float, float]], transformer: Transformer) -> list[list[float]]:
    if not coords:
        return []
    x = [point[0] for point in coords]
    y = [point[1] for point in coords]
    lon, lat = transformer.transform(x, y)
    return [[round(float(la), 7), round(float(lo), 7)] for lo, la in zip(lon, lat)]


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def _coord_node_id(coord: tuple[float, float]) -> str:
    return f"coord:{coord[0]:.1f}:{coord[1]:.1f}"


def _line_length(coords: list[tuple[float, float]]) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(coords[:-1], coords[1:])))


def _source_snapshot_ids(source_meta: dict[str, Any]) -> dict[str, str]:
    return {
        "canonical_snapshot_id": str(source_meta.get("canonical_snapshot_id", "")),
        "graph_snapshot_id": str(source_meta.get("graph_snapshot_id", "")),
        "bridge_snapshot_id": str(source_meta.get("bridge_snapshot_id", "")),
        "topology35_snapshot_id": str(source_meta.get("topology35_snapshot_id", "")),
        "topology36_snapshot_id": str(source_meta.get("topology36_snapshot_id", source_meta.get("topology_snapshot_id", ""))),
    }


def _review_row(snapshot_id: str, region_id: str, scope: str, severity: str, reason: str, action: str, asset_id: str = "") -> dict[str, Any]:
    return {
        "topology_snapshot_id": snapshot_id,
        "review_item_id": _stable_id("rreview", snapshot_id, region_id, scope, reason, asset_id),
        "review_scope": scope,
        "ukpn_region_id": region_id,
        "asset_id": asset_id,
        "road_cable_id": "",
        "severity": severity,
        "review_reason": reason,
        "recommended_action": action,
    }


def _ensure_columns(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "road_constrained_buses": [
            "topology_snapshot_id", "road_bus_id", "synthetic_bus_id", "source_synthetic_bus_id", "source_synthetic_bus_ids_json",
            "ukpn_region_id", "road_node_id", "simbench_network_id", "simbench_node_id", "bus_kind", "node_type",
            "nominal_voltage_kv", "latitude", "longitude", "x_bng", "y_bng", "asset_attached_count", "source_bus_count",
            "road_snap_distance_m_mean", "confidence", "truth_status", "route_truth_status", "road_truth_status",
            "electrical_truth_status", "routing_source", "limitation_flags", "source_snapshot_ids",
        ],
        "road_constrained_cable_edges": [
            "topology_snapshot_id", "road_cable_id", "synthetic_cable_id", "source_phase3_6_cable_id", "ukpn_region_id",
            "from_road_bus_id", "to_road_bus_id", "from_synthetic_bus_id", "to_synthetic_bus_id", "from_road_node_id",
            "to_road_node_id", "os_open_roads_link_id", "road_classification", "road_function", "form_of_way", "cable_role",
            "routing_source", "route_truth_status", "road_truth_status", "electrical_truth_status", "truth_status",
            "route_geometry_json", "route_length_km", "electrical_length_km", "display_length_km", "terminal_count_downstream_proxy",
            "estimated_downstream_kw", "uk_cable_class", "cable_parameter_source", "nominal_voltage_kv", "r_ohm_per_km",
            "x_ohm_per_km", "r_total_ohm", "x_total_ohm", "ampacity_a", "thermal_rating_kva",
            "voltage_drop_proxy_pu_per_mw", "confidence", "review_required", "review_reason", "limitation_flags", "source_snapshot_ids",
        ],
        "road_constrained_transformer_links": [
            "topology_snapshot_id", "road_transformer_link_id", "synthetic_transformer_link_id", "source_phase3_6_transformer_link_id",
            "ukpn_region_id", "simbench_network_id", "hv_road_bus_id", "lv_road_bus_id", "hv_synthetic_bus_id", "lv_synthetic_bus_id",
            "rated_power_mva", "rated_hv_kv", "rated_lv_kv", "short_circuit_voltage_percent", "confidence", "truth_status",
            "route_truth_status", "road_truth_status", "electrical_truth_status", "limitation_flags", "source_snapshot_ids",
        ],
        "asset_to_road_bus_placements": [
            "topology_snapshot_id", "road_asset_placement_id", "synthetic_asset_placement_id", "source_phase3_6_placement_id",
            "asset_id", "asset_type", "asset_node_id", "ukpn_region_id", "simbench_network_id", "simbench_node_id",
            "source_synthetic_bus_id", "road_bus_id", "synthetic_bus_id", "latitude", "longitude", "nominal_voltage_kv",
            "assigned_kw", "assigned_fraction", "placement_mode", "source_placement_mode", "placement_truth_status",
            "road_snap_distance_m", "confidence", "review_required", "review_reason", "truth_status", "route_truth_status",
            "road_truth_status", "electrical_truth_status", "limitation_flags", "source_snapshot_ids",
        ],
        "road_snap_points": [
            "topology_snapshot_id", "road_snap_id", "ukpn_region_id", "source_synthetic_bus_id", "source_materialized_node_id",
            "simbench_node_id", "road_node_id", "source_x_bng", "source_y_bng", "road_x_bng", "road_y_bng",
            "road_snap_distance_m", "snap_truth_status", "review_required", "review_reason",
        ],
        "road_route_segments": [
            "topology_snapshot_id", "road_route_segment_id", "road_cable_id", "synthetic_cable_id", "ukpn_region_id",
            "segment_index", "from_latitude", "from_longitude", "to_latitude", "to_longitude", "segment_length_km",
            "route_truth_status", "road_truth_status", "routing_source",
        ],
        "road_routing_review_queue": [
            "topology_snapshot_id", "review_item_id", "review_scope", "ukpn_region_id", "asset_id", "road_cable_id",
            "severity", "review_reason", "recommended_action",
        ],
        "topology_constructor_scores": [
            "topology_snapshot_id", "constructor_score_id", "ukpn_region_id", "constructor_name", "terminal_count",
            "road_node_count", "road_edge_count", "unreachable_terminal_count", "road_route_coverage", "radiality_score",
            "road_plausibility_score", "electrical_plausibility_score", "total_route_length_km", "selected", "truth_status",
            "route_truth_status", "limitation_flags",
        ],
        "candidate_topology_ensemble": [
            "topology_snapshot_id", "candidate_topology_id", "ukpn_region_id", "candidate_rank", "constructor_name",
            "selected_for_phase4", "selected_for_dashboard", "selected_for_gnn", "reason_selected", "coverage_score",
            "confidence", "truth_status", "route_truth_status",
        ],
    }.get(name, [])
    for column in required:
        if column not in frame.columns:
            frame[column] = None
    return frame[required] if required else frame


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: "" if value is None else value)
    return frame


def _qa_row(check_name: str, passed: bool, observed_value: Any, description: str) -> dict[str, Any]:
    return {
        "check_name": check_name,
        "status": "pass" if passed else "fail",
        "observed_value": str(observed_value),
        "blocking_severity": "hard_gate",
        "owner_module": "road_constrained_cables",
        "description": description,
    }


def _display_distance_km(a: tuple[Any, Any], b: tuple[Any, Any]) -> float:
    lat1, lon1 = _to_float(a[0], math.nan), _to_float(a[1], math.nan)
    lat2, lon2 = _to_float(b[0], math.nan), _to_float(b[1], math.nan)
    if not all(math.isfinite(value) for value in [lat1, lon1, lat2, lon2]):
        return 0.0
    radius = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return float(2 * radius * math.asin(min(math.sqrt(h), 1.0)))


def _positive_float(value: Any, default: float) -> float:
    parsed = _to_float(value, math.nan)
    return parsed if math.isfinite(parsed) and parsed > 0 else default


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except Exception:
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def _first_finite(values: Any, default: float) -> float:
    for value in values:
        parsed = _to_float(value, math.nan)
        if math.isfinite(parsed):
            return float(parsed)
    return default


def _mode(values: list[Any]) -> str:
    cleaned = [str(value) for value in values if str(value)]
    if not cleaned:
        return ""
    counts: dict[str, int] = defaultdict(int)
    for value in cleaned:
        counts[value] += 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _bounded(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _stable_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha1("||".join(str(part) for part in parts).encode("utf-8")).hexdigest()[:18]
    return f"{prefix}:{digest}"


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
