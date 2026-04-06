"""Phase 3.8 electrical-node topology compression and PCC service layer.

Phase 3.7 made cable geometry follow OS Open Roads, which was a necessary
visual correction, but it still exposed road vertices as if they were
electrical nodes.  This module separates the two concepts:

* road vertices remain route geometry;
* electrical nodes are roots, branch/link-box candidates, feeder endpoints, and
  explicit asset PCCs;
* every depot/public EV station receives a short service edge from the nearest
  electrical feeder/PCC node to the asset coordinate.

The output remains a representative synthetic cable layer.  It never claims
observed hidden UKPN cable truth.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.phase3_6.synthetic_cables import UK_CABLE_LIBRARY


PHASE3_8_TABLE_ORDER = [
    "electrical_nodes",
    "electrical_edges",
    "asset_service_connections",
    "electrical_route_segments",
    "electrical_topology_review_queue",
    "electrical_topology_summary_by_region",
    "synthetic_transformer_links",
    "asset_to_synthetic_bus_placements",
    "gnn_node_features",
    "gnn_edge_index",
    "gnn_edge_features",
    "gnn_graph_manifest",
]

COMPATIBILITY_TABLES = {
    "electrical_nodes": "synthetic_underground_buses",
    "electrical_edges": "synthetic_underground_cable_edges",
}

TRUTH_STATUS = "phase3_8_electrical_node_representative_hybrid_topology"
ROUTE_TRUTH_STATUS = "electrical_topology_edge_routed_on_os_open_roads_not_observed_ukpn_cable"
SERVICE_ROUTE_TRUTH_STATUS = "synthetic_service_connection_not_observed_ukpn_cable"
ROAD_TRUTH_STATUS = "os_open_roads_observed_road_corridor_not_cable"
SERVICE_ROAD_TRUTH_STATUS = "direct_asset_service_stub_not_observed_road_or_cable"
ELECTRICAL_TRUTH_STATUS = "representative_electrical_feeder_candidate"
ROUTING_SOURCE = "phase3_8_electrical_node_compression_over_phase3_7"
SERVICE_ROUTING_SOURCE = "phase3_8_asset_service_pcc_stub"
POWER_FACTOR = 0.95


def run_phase3_8_electrical_topology(
    *,
    implementation_root: Path,
    topology37_snapshot_id: str | None = None,
    topology38_snapshot_id: str | None = None,
    max_regions: int | None = None,
) -> dict[str, Any]:
    """Build the electrical-node topology from the latest Phase 3.7 output."""

    implementation_root = Path(implementation_root)
    source_meta = _load_phase37_metadata(implementation_root, topology37_snapshot_id)
    topology37_snapshot_id = str(source_meta["topology37_snapshot_id"])
    topology38_snapshot_id = topology38_snapshot_id or _utc_snapshot_id()

    topology_root = implementation_root / "topology" / "phase3_8" / f"snapshot={topology38_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={topology38_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={topology38_snapshot_id}"
    for path in [topology_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    phase37_root = Path(str(source_meta["topology_root"]))
    buses37 = pd.read_parquet(phase37_root / "road_constrained_buses.parquet")
    edges37 = pd.read_parquet(phase37_root / "road_constrained_cable_edges.parquet")
    transformers37 = pd.read_parquet(phase37_root / "road_constrained_transformer_links.parquet")
    assets37 = pd.read_parquet(phase37_root / "asset_to_road_bus_placements.parquet")

    region_ids = _ordered_regions(buses37, assets37, max_regions)
    build = _ElectricalBuild(topology38_snapshot_id, source_meta)

    bus_lookup = buses37.set_index("road_bus_id", drop=False).to_dict(orient="index")
    for region_id in region_ids:
        region_edges = edges37[edges37["ukpn_region_id"].astype(str) == region_id].copy()
        region_buses = buses37[buses37["ukpn_region_id"].astype(str) == region_id].copy()
        region_assets = assets37[assets37["ukpn_region_id"].astype(str) == region_id].copy()
        region_transformers = transformers37[transformers37["ukpn_region_id"].astype(str) == region_id].copy()
        _build_region_electrical_topology(
            build=build,
            region_id=region_id,
            buses=region_buses,
            edges=region_edges,
            transformers=region_transformers,
            assets=region_assets,
            global_bus_lookup=bus_lookup,
        )

    tables = build.to_tables()
    tables["gnn_node_features"], tables["gnn_edge_index"], tables["gnn_edge_features"], tables["gnn_graph_manifest"] = _build_gnn_tables(
        topology38_snapshot_id=topology38_snapshot_id,
        source_meta=source_meta,
        nodes=tables["electrical_nodes"],
        edges=tables["electrical_edges"],
    )
    qa_report = _build_qa_report(tables, topology38_snapshot_id)
    summary = _build_summary(
        topology38_snapshot_id=topology38_snapshot_id,
        source_meta=source_meta,
        tables=tables,
        qa_report=qa_report,
        topology_root=topology_root,
        reports_root=reports_root,
        docs_root=docs_root,
        max_regions=max_regions,
    )
    paths = _write_tables(tables, topology_root)
    _write_compatibility_tables(tables, topology_root, paths)
    _write_reports(summary, qa_report, tables, reports_root, docs_root)

    latest_payload = {
        "topology38_snapshot_id": topology38_snapshot_id,
        "topology_snapshot_id": topology38_snapshot_id,
        "topology37_snapshot_id": topology37_snapshot_id,
        "topology36_snapshot_id": source_meta.get("topology36_snapshot_id", ""),
        "topology35_snapshot_id": source_meta.get("topology35_snapshot_id", ""),
        "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
        "topology_source": "phase3_8_electrical_node_topology",
        "truth_status": TRUTH_STATUS,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "service_route_truth_status": SERVICE_ROUTE_TRUTH_STATUS,
        "road_truth_status": ROAD_TRUTH_STATUS,
        "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
        "routing_source": ROUTING_SOURCE,
    }
    latest_path = implementation_root / "topology" / "phase3_8" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "topology38_snapshot_id": topology38_snapshot_id,
        "topology37_snapshot_id": topology37_snapshot_id,
        "summary": summary,
        "qa_report": qa_report,
        "counts": {
            "electrical_node_rows": int(len(tables["electrical_nodes"])),
            "electrical_edge_rows": int(len(tables["electrical_edges"])),
            "asset_service_connection_rows": int(len(tables["asset_service_connections"])),
            "asset_placement_rows": int(len(tables["asset_to_synthetic_bus_placements"])),
            "review_rows": int(len(tables["electrical_topology_review_queue"])),
            "gnn_node_rows": int(len(tables["gnn_node_features"])),
            "gnn_edge_rows": int(len(tables["gnn_edge_index"])),
        },
        "paths": paths,
    }


class _ElectricalBuild:
    def __init__(self, snapshot_id: str, source_meta: dict[str, Any]):
        self.snapshot_id = snapshot_id
        self.source_meta = source_meta
        self.node_rows: list[dict[str, Any]] = []
        self.edge_rows: list[dict[str, Any]] = []
        self.service_rows: list[dict[str, Any]] = []
        self.segment_rows: list[dict[str, Any]] = []
        self.review_rows: list[dict[str, Any]] = []
        self.summary_rows: list[dict[str, Any]] = []
        self.transformer_rows: list[dict[str, Any]] = []
        self.asset_rows: list[dict[str, Any]] = []

    def to_tables(self) -> dict[str, pd.DataFrame]:
        tables = {
            "electrical_nodes": pd.DataFrame(self.node_rows),
            "electrical_edges": pd.DataFrame(self.edge_rows),
            "asset_service_connections": pd.DataFrame(self.service_rows),
            "electrical_route_segments": pd.DataFrame(self.segment_rows),
            "electrical_topology_review_queue": pd.DataFrame(self.review_rows),
            "electrical_topology_summary_by_region": pd.DataFrame(self.summary_rows),
            "synthetic_transformer_links": pd.DataFrame(self.transformer_rows),
            "asset_to_synthetic_bus_placements": pd.DataFrame(self.asset_rows),
        }
        return {name: _ensure_columns(name, frame) for name, frame in tables.items()}


def _build_region_electrical_topology(
    *,
    build: _ElectricalBuild,
    region_id: str,
    buses: pd.DataFrame,
    edges: pd.DataFrame,
    transformers: pd.DataFrame,
    assets: pd.DataFrame,
    global_bus_lookup: dict[str, dict[str, Any]],
) -> None:
    road_edges = edges[
        edges["route_truth_status"].astype(str).str.contains("street_constrained", case=False, regex=False, na=False)
        & ~edges["cable_role"].astype(str).str.contains("fallback", case=False, regex=False, na=False)
    ].copy()

    adjacency, edge_lookup = _build_adjacency(road_edges)
    transformer_road_buses = set(transformers.get("hv_road_bus_id", pd.Series(dtype=str)).astype(str)).union(
        set(transformers.get("lv_road_bus_id", pd.Series(dtype=str)).astype(str))
    )
    asset_road_buses = set(assets.get("road_bus_id", pd.Series(dtype=str)).astype(str))
    critical = _critical_road_buses(buses, adjacency, asset_road_buses, transformer_road_buses)
    for component in _components(adjacency):
        if component and not (component & critical):
            critical.add(sorted(component)[0])

    road_to_electrical = _emit_critical_electrical_nodes(
        build=build,
        region_id=region_id,
        critical=critical,
        buses=buses,
        adjacency=adjacency,
        asset_road_buses=asset_road_buses,
        transformer_road_buses=transformer_road_buses,
    )
    emitted_pairs = _emit_compressed_feeder_edges(
        build=build,
        region_id=region_id,
        adjacency=adjacency,
        edge_lookup=edge_lookup,
        critical=critical,
        road_to_electrical=road_to_electrical,
    )
    _emit_transformer_links(build, region_id, transformers, road_to_electrical)
    _emit_assets_and_service_edges(
        build=build,
        region_id=region_id,
        assets=assets,
        road_to_electrical=road_to_electrical,
        global_bus_lookup=global_bus_lookup,
    )
    _emit_region_summary(build, region_id, buses, road_edges, assets, critical, emitted_pairs)


def _build_adjacency(edges: pd.DataFrame) -> tuple[dict[str, set[str]], dict[tuple[str, str], dict[str, Any]]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, edge in edges.iterrows():
        a = str(edge.get("from_road_bus_id") or edge.get("from_synthetic_bus_id") or "")
        b = str(edge.get("to_road_bus_id") or edge.get("to_synthetic_bus_id") or "")
        if not a or not b or a == b:
            continue
        key = _edge_key(a, b)
        existing = edge_lookup.get(key)
        length = _to_float(edge.get("route_length_km"), 0.0)
        if existing is not None and _to_float(existing.get("route_length_km"), math.inf) <= length:
            continue
        row = edge.to_dict()
        row["_from"] = a
        row["_to"] = b
        edge_lookup[key] = row
        adjacency[a].add(b)
        adjacency[b].add(a)
    return adjacency, edge_lookup


def _critical_road_buses(
    buses: pd.DataFrame,
    adjacency: dict[str, set[str]],
    asset_road_buses: set[str],
    transformer_road_buses: set[str],
) -> set[str]:
    critical = set(asset_road_buses).union(transformer_road_buses)
    for _, row in buses.iterrows():
        road_bus_id = str(row.get("road_bus_id") or row.get("synthetic_bus_id") or "")
        if not road_bus_id:
            continue
        degree = len(adjacency.get(road_bus_id, set()))
        kind = str(row.get("bus_kind", "")).lower()
        if degree != 2 or any(token in kind for token in ["root", "asset", "transformer", "busbar", "pcc"]):
            critical.add(road_bus_id)
    return critical


def _components(adjacency: dict[str, set[str]]) -> list[set[str]]:
    seen: set[str] = set()
    components: list[set[str]] = []
    for start in adjacency:
        if start in seen:
            continue
        component: set[str] = set()
        queue: deque[str] = deque([start])
        seen.add(start)
        while queue:
            node = queue.popleft()
            component.add(node)
            for neighbor in adjacency.get(node, set()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(component)
    return components


def _emit_critical_electrical_nodes(
    *,
    build: _ElectricalBuild,
    region_id: str,
    critical: set[str],
    buses: pd.DataFrame,
    adjacency: dict[str, set[str]],
    asset_road_buses: set[str],
    transformer_road_buses: set[str],
) -> dict[str, str]:
    bus_lookup = buses.set_index("road_bus_id", drop=False).to_dict(orient="index") if not buses.empty else {}
    road_to_electrical: dict[str, str] = {}
    for road_bus_id in sorted(critical):
        row = bus_lookup.get(road_bus_id, {})
        if not row:
            continue
        electrical_node_id = _stable_id("enode", build.snapshot_id, road_bus_id)
        road_to_electrical[road_bus_id] = electrical_node_id
        degree = len(adjacency.get(road_bus_id, set()))
        bus_kind = _electrical_node_kind(row, degree, road_bus_id in asset_road_buses, road_bus_id in transformer_road_buses)
        build.node_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "electrical_node_id": electrical_node_id,
                "synthetic_bus_id": electrical_node_id,
                "source_road_bus_id": road_bus_id,
                "road_bus_id": road_bus_id,
                "source_synthetic_bus_id": str(row.get("source_synthetic_bus_id", "")),
                "source_synthetic_bus_ids_json": str(row.get("source_synthetic_bus_ids_json", "[]")),
                "ukpn_region_id": region_id,
                "road_node_id": str(row.get("road_node_id", "")),
                "simbench_network_id": str(row.get("simbench_network_id", "")),
                "simbench_node_id": str(row.get("simbench_node_id", "")),
                "asset_id": "",
                "asset_type": "",
                "bus_kind": bus_kind,
                "node_type": "electrical_topology_node",
                "nominal_voltage_kv": _to_float(row.get("nominal_voltage_kv"), 0.4),
                "latitude": _to_float(row.get("latitude"), math.nan),
                "longitude": _to_float(row.get("longitude"), math.nan),
                "x_bng": _to_float(row.get("x_bng"), math.nan),
                "y_bng": _to_float(row.get("y_bng"), math.nan),
                "asset_attached_count": 0,
                "source_bus_count": _to_int(row.get("source_bus_count"), 0),
                "electrical_degree": degree,
                "road_node_compressed": False,
                "confidence": _bounded(_to_float(row.get("confidence"), 0.65) + 0.04, 0.2, 0.92),
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "routing_source": ROUTING_SOURCE,
                "limitation_flags": json.dumps(["electrical_node_candidate", "road_geometry_not_electrical_asset_truth"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )
    return road_to_electrical


def _emit_compressed_feeder_edges(
    *,
    build: _ElectricalBuild,
    region_id: str,
    adjacency: dict[str, set[str]],
    edge_lookup: dict[tuple[str, str], dict[str, Any]],
    critical: set[str],
    road_to_electrical: dict[str, str],
) -> set[tuple[str, str]]:
    visited: set[tuple[str, str]] = set()
    emitted_pairs: set[tuple[str, str]] = set()
    for start in sorted(critical):
        for neighbor in sorted(adjacency.get(start, set())):
            first_key = _edge_key(start, neighbor)
            if first_key in visited:
                continue
            path_nodes, path_edges = _walk_chain(start, neighbor, adjacency, edge_lookup, critical, visited)
            if len(path_nodes) < 2 or not path_edges:
                continue
            end = path_nodes[-1]
            from_node = road_to_electrical.get(start)
            to_node = road_to_electrical.get(end)
            if not from_node or not to_node or from_node == to_node:
                continue
            pair = _edge_key(from_node, to_node)
            if pair in emitted_pairs:
                continue
            emitted_pairs.add(pair)
            _emit_compressed_edge(build, region_id, from_node, to_node, path_nodes, path_edges)
    return emitted_pairs


def _walk_chain(
    start: str,
    first_neighbor: str,
    adjacency: dict[str, set[str]],
    edge_lookup: dict[tuple[str, str], dict[str, Any]],
    critical: set[str],
    visited: set[tuple[str, str]],
) -> tuple[list[str], list[dict[str, Any]]]:
    path_nodes = [start]
    path_edges: list[dict[str, Any]] = []
    prev = start
    current = first_neighbor
    while True:
        key = _edge_key(prev, current)
        if key in visited:
            break
        visited.add(key)
        edge = edge_lookup.get(key)
        if edge:
            edge = dict(edge)
            edge["_path_from"] = prev
            edge["_path_to"] = current
            path_edges.append(edge)
        path_nodes.append(current)
        if current in critical:
            break
        next_nodes = sorted(node for node in adjacency.get(current, set()) if node != prev)
        if not next_nodes:
            break
        # If a road-only vertex has more than one forward option, promote the
        # current vertex implicitly by stopping the chain here.
        if len(next_nodes) > 1:
            break
        prev, current = current, next_nodes[0]
    return path_nodes, path_edges
