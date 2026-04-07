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


def _emit_compressed_edge(
    build: _ElectricalBuild,
    region_id: str,
    from_node: str,
    to_node: str,
    path_nodes: list[str],
    path_edges: list[dict[str, Any]],
) -> None:
    length_km = max(sum(_to_float(edge.get("route_length_km"), 0.0) for edge in path_edges), 0.001)
    r_total = sum(_to_float(edge.get("r_total_ohm"), 0.0) for edge in path_edges)
    x_total = sum(_to_float(edge.get("x_total_ohm"), 0.0) for edge in path_edges)
    rating = _finite_min([_to_float(edge.get("thermal_rating_kva"), math.nan) for edge in path_edges], 0.0)
    ampacity = _finite_min([_to_float(edge.get("ampacity_a"), math.nan) for edge in path_edges], 0.0)
    nominal_voltage = _mode_number([edge.get("nominal_voltage_kv") for edge in path_edges], 0.4)
    if r_total <= 0 or x_total <= 0 or rating <= 0:
        cable_class, cable = _choose_cable_class(nominal_voltage, length_km, _to_float(path_edges[0].get("estimated_downstream_kw"), 80.0))
        r_total = float(cable["r_ohm_per_km"]) * length_km
        x_total = float(cable["x_ohm_per_km"]) * length_km
        ampacity = float(cable["ampacity_a"])
        rating = math.sqrt(3.0) * float(cable["nominal_voltage_kv"]) * ampacity
    else:
        cable_class = _mode_text([edge.get("uk_cable_class", "") for edge in path_edges]) or "mixed_aggregated_uk_cable_classes"
        cable = {
            "r_ohm_per_km": r_total / length_km,
            "x_ohm_per_km": x_total / length_km,
            "ampacity_a": ampacity,
            "nominal_voltage_kv": nominal_voltage,
            "source": "aggregated Phase 3.7 road-constrained cable parameters",
        }
    estimated_kw = sum(_to_float(edge.get("estimated_downstream_kw"), 0.0) for edge in path_edges)
    terminal_count = sum(_to_int(edge.get("terminal_count_downstream_proxy"), 0) for edge in path_edges)
    confidence = _bounded(float(np.nanmean([_to_float(edge.get("confidence"), math.nan) for edge in path_edges])), 0.2, 0.9)
    review_required = any(_bool(edge.get("review_required")) for edge in path_edges)
    edge_id = _stable_id("eedge", build.snapshot_id, region_id, from_node, to_node, "|".join(path_nodes))
    geometry = _combine_geometries(path_edges)
    role = "electrical_feeder_trunk" if terminal_count >= 8 or estimated_kw >= 350 else "electrical_feeder_lateral"
    row = {
        "topology_snapshot_id": build.snapshot_id,
        "electrical_edge_id": edge_id,
        "synthetic_cable_id": edge_id,
        "source_road_cable_ids_json": json.dumps([str(edge.get("road_cable_id", "")) for edge in path_edges], sort_keys=True),
        "source_phase3_7_path_nodes_json": json.dumps(path_nodes),
        "ukpn_region_id": region_id,
        "from_synthetic_bus_id": from_node,
        "to_synthetic_bus_id": to_node,
        "from_electrical_node_id": from_node,
        "to_electrical_node_id": to_node,
        "from_road_bus_id": path_nodes[0],
        "to_road_bus_id": path_nodes[-1],
        "cable_role": role,
        "edge_class": "compressed_electrical_feeder",
        "is_service_connection": False,
        "edge_visibility": "default_dashboard",
        "routing_source": ROUTING_SOURCE,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "road_truth_status": ROAD_TRUTH_STATUS,
        "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
        "truth_status": TRUTH_STATUS,
        "route_geometry_json": json.dumps(geometry),
        "route_length_km": length_km,
        "electrical_length_km": length_km,
        "display_length_km": length_km,
        "terminal_count_downstream_proxy": int(terminal_count),
        "estimated_downstream_kw": estimated_kw,
        "uk_cable_class": str(cable_class),
        "cable_parameter_source": str(cable.get("source", "aggregated Phase 3.7 cable parameters")),
        "nominal_voltage_kv": float(cable["nominal_voltage_kv"]),
        "r_ohm_per_km": float(cable["r_ohm_per_km"]),
        "x_ohm_per_km": float(cable["x_ohm_per_km"]),
        "r_total_ohm": float(r_total),
        "x_total_ohm": float(x_total),
        "ampacity_a": float(ampacity),
        "thermal_rating_kva": float(rating),
        "voltage_drop_proxy_pu_per_mw": _voltage_drop_proxy(r_total, x_total, float(cable["nominal_voltage_kv"])),
        "confidence": confidence,
        "review_required": review_required,
        "review_reason": "one_or_more_constituent_edges_review_required" if review_required else "",
        "limitation_flags": json.dumps(
            ["compressed_electrical_edge", "route_geometry_follows_road_corridor", "not_observed_ukpn_cable"],
            sort_keys=True,
        ),
        "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
    }
    build.edge_rows.append(row)
    _emit_segments(build, row)


def _emit_transformer_links(
    build: _ElectricalBuild,
    region_id: str,
    transformers: pd.DataFrame,
    road_to_electrical: dict[str, str],
) -> None:
    for _, row in transformers.iterrows():
        hv = road_to_electrical.get(str(row.get("hv_road_bus_id", "")), "")
        lv = road_to_electrical.get(str(row.get("lv_road_bus_id", "")), "")
        build.transformer_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "synthetic_transformer_link_id": _stable_id("estrafo", build.snapshot_id, row.get("synthetic_transformer_link_id", "")),
                "electrical_transformer_link_id": _stable_id("estrafo", build.snapshot_id, row.get("synthetic_transformer_link_id", "")),
                "source_phase3_7_transformer_link_id": str(row.get("road_transformer_link_id", "")),
                "source_phase3_6_transformer_link_id": str(row.get("source_phase3_6_transformer_link_id", "")),
                "ukpn_region_id": region_id,
                "simbench_network_id": str(row.get("simbench_network_id", "")),
                "hv_synthetic_bus_id": hv,
                "lv_synthetic_bus_id": lv,
                "hv_electrical_node_id": hv,
                "lv_electrical_node_id": lv,
                "hv_road_bus_id": str(row.get("hv_road_bus_id", "")),
                "lv_road_bus_id": str(row.get("lv_road_bus_id", "")),
                "rated_power_mva": _to_float(row.get("rated_power_mva"), 0.0),
                "rated_hv_kv": _to_float(row.get("rated_hv_kv"), 0.0),
                "rated_lv_kv": _to_float(row.get("rated_lv_kv"), 0.0),
                "short_circuit_voltage_percent": _to_float(row.get("short_circuit_voltage_percent"), 0.0),
                "confidence": _bounded(_to_float(row.get("confidence"), 0.65), 0.2, 0.95),
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "road_truth_status": ROAD_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "limitation_flags": json.dumps(["synthetic_transformer_link", "phase3_8_electrical_node_mapping"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )


def _emit_assets_and_service_edges(
    *,
    build: _ElectricalBuild,
    region_id: str,
    assets: pd.DataFrame,
    road_to_electrical: dict[str, str],
    global_bus_lookup: dict[str, dict[str, Any]],
) -> None:
    for _, asset in assets.iterrows():
        road_bus_id = str(asset.get("road_bus_id", ""))
        feeder_node = road_to_electrical.get(road_bus_id, "")
        if not feeder_node:
            build.review_rows.append(_review_row(build.snapshot_id, region_id, "asset_without_electrical_feeder_node", "hard_gate", str(asset.get("asset_id", "")), "Asset road bus did not survive electrical-node compression."))
            continue
        asset_id = str(asset.get("asset_id", ""))
        asset_type = str(asset.get("asset_type", ""))
        asset_node_id = _stable_id("enode_asset", build.snapshot_id, asset_type, asset_id)
        feeder = _node_row_by_id(build.node_rows, feeder_node)
        asset_lat = _to_float(asset.get("latitude"), math.nan)
        asset_lon = _to_float(asset.get("longitude"), math.nan)
        feeder_lat = _to_float(feeder.get("latitude"), asset_lat)
        feeder_lon = _to_float(feeder.get("longitude"), asset_lon)
        assigned_kw = _to_float(asset.get("assigned_kw"), 7.4)
        nominal_kv = _service_nominal_voltage(asset_type, assigned_kw, _to_float(asset.get("nominal_voltage_kv"), 0.4))
        service_km = max(_haversine_km(feeder_lat, feeder_lon, asset_lat, asset_lon), 0.001)
        cable_class, cable = _choose_cable_class(nominal_kv, service_km, max(assigned_kw, 8.0))
        confidence = _bounded(_to_float(asset.get("confidence"), 0.65) - min(service_km / 2.0, 0.25), 0.15, 0.88)
        review_required = bool(service_km > 0.35 or not math.isfinite(asset_lat) or not math.isfinite(asset_lon))
        review_reason = "long_or_invalid_service_connection" if review_required else ""
        source_bus = global_bus_lookup.get(road_bus_id, {})

        build.node_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "electrical_node_id": asset_node_id,
                "synthetic_bus_id": asset_node_id,
                "source_road_bus_id": road_bus_id,
                "road_bus_id": road_bus_id,
                "source_synthetic_bus_id": str(asset.get("source_synthetic_bus_id", "")),
                "source_synthetic_bus_ids_json": json.dumps([str(asset.get("source_synthetic_bus_id", ""))]),
                "ukpn_region_id": region_id,
                "road_node_id": str(source_bus.get("road_node_id", "")),
                "simbench_network_id": str(asset.get("simbench_network_id", "")),
                "simbench_node_id": str(asset.get("simbench_node_id", "")),
                "asset_id": asset_id,
                "asset_type": asset_type,
                "bus_kind": "electrical_asset_pcc",
                "node_type": "asset_pcc_service_node",
                "nominal_voltage_kv": nominal_kv,
                "latitude": asset_lat,
                "longitude": asset_lon,
                "x_bng": math.nan,
                "y_bng": math.nan,
                "asset_attached_count": 1,
                "source_bus_count": 1,
                "electrical_degree": 1,
                "road_node_compressed": False,
                "confidence": confidence,
                "truth_status": TRUTH_STATUS,
                "route_truth_status": SERVICE_ROUTE_TRUTH_STATUS,
                "road_truth_status": SERVICE_ROAD_TRUTH_STATUS,
                "electrical_truth_status": "representative_asset_pcc_service_node",
                "routing_source": SERVICE_ROUTING_SOURCE,
                "limitation_flags": json.dumps(["asset_pcc_node", "service_stub_not_observed_ukpn_cable"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
            }
        )
        service_edge = _service_edge_row(
            build=build,
            region_id=region_id,
            asset=asset,
            feeder_node=feeder_node,
            asset_node=asset_node_id,
            feeder_lat=feeder_lat,
            feeder_lon=feeder_lon,
            asset_lat=asset_lat,
            asset_lon=asset_lon,
            service_km=service_km,
            cable_class=cable_class,
            cable=cable,
            confidence=confidence,
            review_required=review_required,
            review_reason=review_reason,
            nominal_kv=nominal_kv,
        )
        build.edge_rows.append(service_edge)
        build.service_rows.append(service_edge.copy())
        _emit_segments(build, service_edge)
        build.asset_rows.append(_asset_row(asset, build, asset_node_id, feeder_node, service_edge, confidence, review_required, review_reason))
        if review_required:
            build.review_rows.append(_review_row(build.snapshot_id, region_id, "asset_service_connection_review", "engineering_review", asset_id, review_reason))


def _service_edge_row(
    *,
    build: _ElectricalBuild,
    region_id: str,
    asset: pd.Series,
    feeder_node: str,
    asset_node: str,
    feeder_lat: float,
    feeder_lon: float,
    asset_lat: float,
    asset_lon: float,
    service_km: float,
    cable_class: str,
    cable: dict[str, Any],
    confidence: float,
    review_required: bool,
    review_reason: str,
    nominal_kv: float,
) -> dict[str, Any]:
    edge_id = _stable_id("eservice", build.snapshot_id, asset.get("asset_type", ""), asset.get("asset_id", ""), feeder_node, asset_node)
    r_total = float(cable["r_ohm_per_km"]) * service_km
    x_total = float(cable["x_ohm_per_km"]) * service_km
    ampacity = float(cable["ampacity_a"])
    rating = math.sqrt(3.0) * float(cable["nominal_voltage_kv"]) * ampacity
    return {
        "topology_snapshot_id": build.snapshot_id,
        "electrical_edge_id": edge_id,
        "synthetic_cable_id": edge_id,
        "source_road_cable_ids_json": json.dumps([]),
        "source_phase3_7_path_nodes_json": json.dumps([str(asset.get("road_bus_id", "")), str(asset.get("asset_node_id", ""))]),
        "ukpn_region_id": region_id,
        "from_synthetic_bus_id": feeder_node,
        "to_synthetic_bus_id": asset_node,
        "from_electrical_node_id": feeder_node,
        "to_electrical_node_id": asset_node,
        "from_road_bus_id": str(asset.get("road_bus_id", "")),
        "to_road_bus_id": str(asset.get("road_bus_id", "")),
        "cable_role": "electrical_service_connection",
        "edge_class": "asset_service_connection",
        "is_service_connection": True,
        "edge_visibility": "default_dashboard",
        "routing_source": SERVICE_ROUTING_SOURCE,
        "route_truth_status": SERVICE_ROUTE_TRUTH_STATUS,
        "road_truth_status": SERVICE_ROAD_TRUTH_STATUS,
        "electrical_truth_status": "representative_asset_service_connection",
        "truth_status": TRUTH_STATUS,
        "route_geometry_json": json.dumps([[round(asset_lat, 7), round(asset_lon, 7)], [round(feeder_lat, 7), round(feeder_lon, 7)]]),
        "route_length_km": service_km,
        "electrical_length_km": service_km,
        "display_length_km": service_km,
        "terminal_count_downstream_proxy": 1,
        "estimated_downstream_kw": _to_float(asset.get("assigned_kw"), 7.4),
        "uk_cable_class": cable_class,
        "cable_parameter_source": str(cable.get("source", "representative service cable")),
        "nominal_voltage_kv": float(cable["nominal_voltage_kv"]),
        "r_ohm_per_km": float(cable["r_ohm_per_km"]),
        "x_ohm_per_km": float(cable["x_ohm_per_km"]),
        "r_total_ohm": r_total,
        "x_total_ohm": x_total,
        "ampacity_a": ampacity,
        "thermal_rating_kva": rating,
        "voltage_drop_proxy_pu_per_mw": _voltage_drop_proxy(r_total, x_total, nominal_kv),
        "confidence": confidence,
        "review_required": review_required,
        "review_reason": review_reason,
        "limitation_flags": json.dumps(["explicit_asset_service_connection", "not_observed_ukpn_cable"], sort_keys=True),
        "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
    }


def _asset_row(
    asset: pd.Series,
    build: _ElectricalBuild,
    asset_node_id: str,
    feeder_node: str,
    service_edge: dict[str, Any],
    confidence: float,
    review_required: bool,
    review_reason: str,
) -> dict[str, Any]:
    row = asset.to_dict()
    row.update(
        {
            "topology_snapshot_id": build.snapshot_id,
            "synthetic_asset_placement_id": _stable_id("eplace", build.snapshot_id, asset.get("synthetic_asset_placement_id", "")),
            "source_phase3_7_placement_id": str(asset.get("road_asset_placement_id", "")),
            "source_phase3_6_placement_id": str(asset.get("source_phase3_6_placement_id", "")),
            "source_road_bus_id": str(asset.get("road_bus_id", "")),
            "road_bus_id": str(asset.get("road_bus_id", "")),
            "feeder_synthetic_bus_id": feeder_node,
            "asset_pcc_synthetic_bus_id": asset_node_id,
            "synthetic_bus_id": asset_node_id,
            "service_edge_id": service_edge["synthetic_cable_id"],
            "service_connection_length_km": service_edge["route_length_km"],
            "placement_mode": "single_physical_pcc_with_explicit_service_connection",
            "source_placement_mode": str(asset.get("placement_mode", "")),
            "placement_truth_status": "phase3_8_single_pcc_with_synthetic_service_connection",
            "confidence": confidence,
            "review_required": review_required,
            "review_reason": review_reason,
            "truth_status": TRUTH_STATUS,
            "route_truth_status": SERVICE_ROUTE_TRUTH_STATUS,
            "road_truth_status": SERVICE_ROAD_TRUTH_STATUS,
            "electrical_truth_status": "representative_asset_pcc_service_node",
            "limitation_flags": json.dumps(["asset_pcc_service_connection", "not_observed_ukpn_cable"], sort_keys=True),
            "source_snapshot_ids": json.dumps(_source_snapshot_ids(build.source_meta), sort_keys=True),
        }
    )
    return row


def _emit_region_summary(
    build: _ElectricalBuild,
    region_id: str,
    buses: pd.DataFrame,
    road_edges: pd.DataFrame,
    assets: pd.DataFrame,
    critical: set[str],
    emitted_pairs: set[tuple[str, str]],
) -> None:
    region_nodes = [row for row in build.node_rows if row["ukpn_region_id"] == region_id]
    region_edges = [row for row in build.edge_rows if row["ukpn_region_id"] == region_id]
    service_edges = [row for row in region_edges if row.get("is_service_connection")]
    feeder_edges = [row for row in region_edges if not row.get("is_service_connection")]
    asset_count = int(len(assets))
    served_assets = int(len(service_edges))
    build.summary_rows.append(
        {
            "topology_snapshot_id": build.snapshot_id,
            "ukpn_region_id": region_id,
            "source_road_bus_count": int(len(buses)),
            "source_road_constrained_edge_count": int(len(road_edges)),
            "critical_electrical_road_node_count": int(len(critical)),
            "electrical_node_count": int(len(region_nodes)),
            "electrical_feeder_edge_count": int(len(feeder_edges)),
            "asset_service_edge_count": int(len(service_edges)),
            "asset_count": asset_count,
            "asset_service_coverage": float(served_assets / max(asset_count, 1)),
            "compressed_edge_pair_count": int(len(emitted_pairs)),
            "mean_confidence": float(np.nanmean([_to_float(row.get("confidence"), math.nan) for row in region_edges])) if region_edges else 0.0,
            "truth_status": TRUTH_STATUS,
            "route_truth_status": ROUTE_TRUTH_STATUS,
            "limitation_flags": json.dumps(["representative_electrical_topology", "not_observed_ukpn_cable"], sort_keys=True),
        }
    )


def _emit_segments(build: _ElectricalBuild, edge: dict[str, Any]) -> None:
    coords = _parse_geometry(edge.get("route_geometry_json", "[]"))
    for index, (a, b) in enumerate(zip(coords[:-1], coords[1:])):
        build.segment_rows.append(
            {
                "topology_snapshot_id": build.snapshot_id,
                "electrical_route_segment_id": _stable_id("eseg", edge["synthetic_cable_id"], index),
                "synthetic_cable_id": edge["synthetic_cable_id"],
                "electrical_edge_id": edge["electrical_edge_id"],
                "ukpn_region_id": edge["ukpn_region_id"],
                "segment_index": index,
                "from_latitude": _to_float(a[0], math.nan),
                "from_longitude": _to_float(a[1], math.nan),
                "to_latitude": _to_float(b[0], math.nan),
                "to_longitude": _to_float(b[1], math.nan),
                "segment_length_km": _haversine_km(_to_float(a[0], math.nan), _to_float(a[1], math.nan), _to_float(b[0], math.nan), _to_float(b[1], math.nan)),
                "route_truth_status": edge["route_truth_status"],
                "road_truth_status": edge["road_truth_status"],
                "routing_source": edge["routing_source"],
            }
        )


def _build_gnn_tables(
    *,
    topology38_snapshot_id: str,
    source_meta: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gnn_nodes = nodes.copy().reset_index(drop=True)
    gnn_nodes["bus_index"] = range(len(gnn_nodes))
    index_by_bus = gnn_nodes.set_index("synthetic_bus_id")["bus_index"].astype(int).to_dict()
    gnn_nodes = gnn_nodes[
        [
            "synthetic_bus_id",
            "bus_index",
            "ukpn_region_id",
            "simbench_network_id",
            "simbench_node_id",
            "bus_kind",
            "node_type",
            "asset_id",
            "asset_type",
            "nominal_voltage_kv",
            "asset_attached_count",
            "source_bus_count",
            "electrical_degree",
            "confidence",
            "truth_status",
            "route_truth_status",
            "limitation_flags",
        ]
    ].copy()
    gnn_nodes["source_snapshot_ids"] = json.dumps(_source_snapshot_ids(source_meta), sort_keys=True)

    edge_index_rows: list[dict[str, Any]] = []
    edge_feature_rows: list[dict[str, Any]] = []
    for _, edge in edges.iterrows():
        source = index_by_bus.get(str(edge.get("from_synthetic_bus_id", "")))
        target = index_by_bus.get(str(edge.get("to_synthetic_bus_id", "")))
        if source is None or target is None:
            continue
        for direction, a, b in [("forward", source, target), ("reverse", target, source)]:
            directed_id = f"{edge['synthetic_cable_id']}:{direction}"
            edge_index_rows.append(
                {
                    "edge_id": directed_id,
                    "source_node_index": int(a),
                    "target_node_index": int(b),
                    "edge_type": str(edge.get("edge_class", edge.get("cable_role", ""))),
                    "ukpn_region_id": str(edge.get("ukpn_region_id", "")),
                    "source_synthetic_cable_id": str(edge.get("synthetic_cable_id", "")),
                    "direction": direction,
                }
            )
            edge_feature_rows.append(
                {
                    "edge_id": directed_id,
                    "source_synthetic_cable_id": str(edge.get("synthetic_cable_id", "")),
                    "edge_type": str(edge.get("edge_class", edge.get("cable_role", ""))),
                    "cable_role": str(edge.get("cable_role", "")),
                    "ukpn_region_id": str(edge.get("ukpn_region_id", "")),
                    "route_length_km": _to_float(edge.get("route_length_km"), 0.0),
                    "r_total_ohm": _to_float(edge.get("r_total_ohm"), 0.0),
                    "x_total_ohm": _to_float(edge.get("x_total_ohm"), 0.0),
                    "thermal_rating_kva": _to_float(edge.get("thermal_rating_kva"), 0.0),
                    "nominal_voltage_kv": _to_float(edge.get("nominal_voltage_kv"), 0.4),
                    "is_service_connection": bool(edge.get("is_service_connection", False)),
                    "confidence": _to_float(edge.get("confidence"), 0.0),
                    "route_truth_status": str(edge.get("route_truth_status", "")),
                    "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
                }
            )
    gnn_edge_index = pd.DataFrame(edge_index_rows)
    gnn_edge_features = pd.DataFrame(edge_feature_rows)
    manifest = pd.DataFrame(
        [
            {
                "topology38_snapshot_id": topology38_snapshot_id,
                "topology37_snapshot_id": source_meta.get("topology37_snapshot_id", ""),
                "node_count": int(len(gnn_nodes)),
                "directed_edge_count": int(len(gnn_edge_index)),
                "edge_feature_count": int(len(gnn_edge_features)),
                "is_bidirectional_edge_index": True,
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
            }
        ]
    )
    return gnn_nodes, gnn_edge_index, gnn_edge_features, manifest


def _build_qa_report(tables: dict[str, pd.DataFrame], topology38_snapshot_id: str) -> pd.DataFrame:
    nodes = tables["electrical_nodes"]
    edges = tables["electrical_edges"]
    assets = tables["asset_to_synthetic_bus_placements"]
    services = tables["asset_service_connections"]
    reviews = tables["electrical_topology_review_queue"]
    gnn_nodes = tables["gnn_node_features"]
    gnn_edges = tables["gnn_edge_index"]

    node_ids = set(nodes.get("synthetic_bus_id", pd.Series(dtype=str)).astype(str))
    edge_ids = set(edges.get("from_synthetic_bus_id", pd.Series(dtype=str)).astype(str)).union(
        set(edges.get("to_synthetic_bus_id", pd.Series(dtype=str)).astype(str))
    )
    asset_bus_ids = set(assets.get("synthetic_bus_id", pd.Series(dtype=str)).astype(str))
    service_asset_ids = set(services.get("to_synthetic_bus_id", pd.Series(dtype=str)).astype(str))
    gnn_indices = set(pd.to_numeric(gnn_nodes.get("bus_index", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
    gnn_edge_indices = set(pd.to_numeric(gnn_edges.get("source_node_index", pd.Series(dtype=float)), errors="coerce").dropna().astype(int)).union(
        set(pd.to_numeric(gnn_edges.get("target_node_index", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
    )
    physical_depots = assets[assets.get("asset_type", pd.Series(dtype=str)).astype(str).eq("depot")]
    route_labels = set(edges.get("route_truth_status", pd.Series(dtype=str)).astype(str))
    checks = [
        _qa_row("electrical_nodes_nonempty", len(nodes) > 0, len(nodes), "Phase 3.8 electrical node table must be non-empty."),
        _qa_row("electrical_edges_nonempty", len(edges) > 0, len(edges), "Phase 3.8 electrical edge table must be non-empty."),
        _qa_row("edge_endpoints_resolve_to_electrical_nodes", edge_ids.issubset(node_ids), len(edge_ids.difference(node_ids)), "Every edge endpoint must resolve to an electrical node."),
        _qa_row("all_assets_have_asset_pcc_node", asset_bus_ids.issubset(node_ids), len(asset_bus_ids.difference(node_ids)), "Every accepted asset placement must resolve to its explicit asset PCC node."),
        _qa_row("all_assets_have_service_connection", asset_bus_ids.issubset(service_asset_ids), len(asset_bus_ids.difference(service_asset_ids)), "Every accepted asset must have a service/PCC connection edge."),
        _qa_row("no_depot_split_as_physical_truth", not physical_depots.duplicated(["asset_type", "asset_id"]).any(), int(physical_depots.duplicated(["asset_type", "asset_id"]).sum()), "Each depot must have one physical PCC unless explicitly reviewed as multi-PCC."),
        _qa_row("route_truth_labels_are_not_observed_ukpn_cable", all("not_observed_ukpn_cable" in label for label in route_labels), sorted(route_labels), "Every visible route label must state it is not observed UKPN cable truth."),
        _qa_row("service_edges_materialized", len(services) == len(assets) and len(services) > 0, f"{len(services)}/{len(assets)}", "There must be one service edge per accepted asset."),
        _qa_row("impedance_fields_present", edges[["r_total_ohm", "x_total_ohm", "thermal_rating_kva"]].notna().all().all(), len(edges), "Cable impedance and thermal fields are required."),
        _qa_row("gnn_edge_index_valid", gnn_edge_indices.issubset(gnn_indices), len(gnn_edges), "GNN edge indices must reference valid electrical node indices."),
        _qa_row("review_queue_materialized", "review_scope" in reviews.columns, len(reviews), "Review queue must be materialized even if empty."),
    ]
    report = pd.DataFrame(checks)
    report["phase"] = "phase3_8"
    report["topology_snapshot_id"] = topology38_snapshot_id
    return report


def _build_summary(
    *,
    topology38_snapshot_id: str,
    source_meta: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    qa_report: pd.DataFrame,
    topology_root: Path,
    reports_root: Path,
    docs_root: Path,
    max_regions: int | None,
) -> dict[str, Any]:
    edges = tables["electrical_edges"]
    nodes = tables["electrical_nodes"]
    services = tables["asset_service_connections"]
    region_summary = tables["electrical_topology_summary_by_region"]
    qa_pass = bool((qa_report["status"] == "pass").all())
    return {
        "topology38_snapshot_id": topology38_snapshot_id,
        "topology_snapshot_id": topology38_snapshot_id,
        "topology37_snapshot_id": source_meta.get("topology37_snapshot_id", ""),
        "topology36_snapshot_id": source_meta.get("topology36_snapshot_id", ""),
        "topology35_snapshot_id": source_meta.get("topology35_snapshot_id", ""),
        "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
        "max_regions": max_regions,
        "electrical_node_count": int(len(nodes)),
        "electrical_edge_count": int(len(edges)),
        "electrical_feeder_edge_count": int((~edges.get("is_service_connection", pd.Series(dtype=bool)).astype(bool)).sum()) if not edges.empty else 0,
        "asset_service_edge_count": int(len(services)),
        "asset_placement_count": int(len(tables["asset_to_synthetic_bus_placements"])),
        "region_count": int(nodes["ukpn_region_id"].nunique()) if not nodes.empty else 0,
        "asset_service_coverage_mean": float(pd.to_numeric(region_summary.get("asset_service_coverage", pd.Series(dtype=float)), errors="coerce").mean()) if not region_summary.empty else 0.0,
        "edge_role_counts": {str(k): int(v) for k, v in edges.get("cable_role", pd.Series(dtype=str)).value_counts(dropna=False).to_dict().items()},
        "truth_status": TRUTH_STATUS,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "service_route_truth_status": SERVICE_ROUTE_TRUTH_STATUS,
        "road_truth_status": ROAD_TRUTH_STATUS,
        "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
        "routing_source": ROUTING_SOURCE,
        "qa_status_counts": {str(k): int(v) for k, v in qa_report["status"].value_counts(dropna=False).to_dict().items()},
        "overall_status": "pass" if qa_pass else "fail",
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }


def _write_tables(tables: dict[str, pd.DataFrame], topology_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {"topology_root": topology_root}
    for name in PHASE3_8_TABLE_ORDER:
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
    return paths


def _write_compatibility_tables(tables: dict[str, pd.DataFrame], topology_root: Path, paths: dict[str, Path]) -> None:
    for source_name, compat_name in COMPATIBILITY_TABLES.items():
        frame = _normalize_for_storage(tables[source_name].copy())
        parquet_path = topology_root / f"{compat_name}.parquet"
        frame.to_parquet(parquet_path, index=False)
        paths[f"{compat_name}_parquet"] = parquet_path


def _write_reports(
    summary: dict[str, Any],
    qa_report: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    reports_root: Path,
    docs_root: Path,
) -> None:
    (reports_root / "phase3_8_electrical_topology_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    qa_report.to_csv(reports_root / "phase3_8_electrical_topology_qa_report.csv", index=False)
    qa_report.to_parquet(reports_root / "phase3_8_electrical_topology_qa_report.parquet", index=False)
    (reports_root / "phase3_8_electrical_topology_qa_report.md").write_text(
        "\n".join(["# Phase 3.8 Electrical-Node Topology QA Report", "", qa_report.to_markdown(index=False)]),
        encoding="utf-8",
    )
    lines = ["# Phase 3.8 Electrical-Node Topology Data Dictionary", ""]
    for name in PHASE3_8_TABLE_ORDER:
        frame = tables[name]
        lines.extend([f"## `{name}`", "", f"- rows: `{len(frame)}`", "- purpose: electrical-node representative feeder and service-PCC artefact.", "- columns:"])
        for column in frame.columns:
            lines.append(f"  - `{column}`")
        lines.append("")
    (docs_root / "phase3_8_electrical_topology_data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
    status = f"""# Phase 3.8 Electrical-Node Topology Status

Phase 3.8 built topology snapshot `{summary['topology38_snapshot_id']}` from Phase 3.7 snapshot `{summary['topology37_snapshot_id']}`.

The layer contains `{summary['electrical_node_count']}` electrical nodes, `{summary['electrical_feeder_edge_count']}` compressed feeder edges, `{summary['asset_service_edge_count']}` explicit service/PCC edges, and `{summary['asset_placement_count']}` accepted asset placements.

Truth boundary: Phase 3.8 is an electrical-node representative topology. Road data is used as route geometry, but underground cable routes remain explicitly labelled synthetic and not observed UKPN cable truth.

Electrical construction rule: road-only degree-2 corridor vertices are compressed into route geometry; branch/root/transformer/asset PCC nodes are retained as electrical nodes; every accepted EV station/depot receives one asset PCC node and one service connection edge.

Overall status: `{summary['overall_status']}`.
"""
    (docs_root / "phase3_8_electrical_topology_status_statement.md").write_text(status, encoding="utf-8")


def _load_phase37_metadata(implementation_root: Path, snapshot_id: str | None) -> dict[str, Any]:
    if snapshot_id:
        topology_root = implementation_root / "topology" / "phase3_7" / f"snapshot={snapshot_id}"
        reports_root = implementation_root / "reports" / f"snapshot={snapshot_id}"
        summary = _load_json_if_exists(reports_root / "phase3_7_road_constrained_cables_summary.json")
        return {
            "topology37_snapshot_id": snapshot_id,
            "topology_snapshot_id": snapshot_id,
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
            **summary,
        }
    latest_path = implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3.7 latest snapshot found. Run phase3_7_build_road_constrained_cables.py first.")
    return json.loads(latest_path.read_text(encoding="utf-8"))


def _ordered_regions(buses: pd.DataFrame, placements: pd.DataFrame, max_regions: int | None) -> list[str]:
    asset_counts = placements.groupby("ukpn_region_id", dropna=False).size().rename("asset_count")
    bus_counts = buses.groupby("ukpn_region_id", dropna=False).size().rename("bus_count")
    index = bus_counts.to_frame().join(asset_counts, how="left").fillna(0).reset_index()
    index["ukpn_region_id"] = index["ukpn_region_id"].astype(str)
    index = index.sort_values(["asset_count", "bus_count", "ukpn_region_id"], ascending=[False, False, True])
    regions = index["ukpn_region_id"].tolist()
    return regions[: int(max_regions)] if max_regions else regions


def _electrical_node_kind(row: dict[str, Any], degree: int, has_asset: bool, has_transformer: bool) -> str:
    kind = str(row.get("bus_kind", "")).lower()
    if "root" in kind or "busbar" in kind:
        return "electrical_root_bus"
    if has_transformer or "transformer" in kind:
        return "electrical_transformer_terminal"
    if has_asset or "asset" in kind or "pcc" in kind:
        return "electrical_feeder_asset_tap"
    if degree > 2:
        return "electrical_branch_or_link_box"
    return "electrical_feeder_endpoint"


def _combine_geometries(path_edges: list[dict[str, Any]]) -> list[list[float]]:
    combined: list[list[float]] = []
    for edge in path_edges:
        coords = _parse_geometry(edge.get("route_geometry_json", "[]"))
        if str(edge.get("_path_from")) != str(edge.get("_from")):
            coords = list(reversed(coords))
        if not coords:
            continue
        if combined and _same_coord(combined[-1], coords[0]):
            combined.extend(coords[1:])
        else:
            combined.extend(coords)
    return combined


def _parse_geometry(value: Any) -> list[list[float]]:
    try:
        if isinstance(value, str):
            parsed = json.loads(value)
        else:
            parsed = value
        return [[_to_float(point[0], math.nan), _to_float(point[1], math.nan)] for point in parsed if len(point) >= 2]
    except Exception:
        return []


def _node_row_by_id(rows: list[dict[str, Any]], node_id: str) -> dict[str, Any]:
    for row in reversed(rows):
        if str(row.get("synthetic_bus_id")) == str(node_id):
            return row
    return {}


def _service_nominal_voltage(asset_type: str, assigned_kw: float, source_kv: float) -> float:
    if str(asset_type).lower() == "depot":
        return max(source_kv if source_kv > 0 else 11.0, 11.0)
    if assigned_kw >= 500:
        return max(source_kv if source_kv > 0 else 11.0, 11.0)
    if assigned_kw >= 120:
        return max(source_kv if source_kv > 0 else 0.4, 0.4)
    return 0.4


def _choose_cable_class(nominal_voltage_kv: Any, length_km: float, loading_kw: Any) -> tuple[str, dict[str, float | str]]:
    kv = _to_float(nominal_voltage_kv, 0.4)
    loading = _to_float(loading_kw, 100.0)
    if kv >= 25:
        key = "UK_33KV_XLPE_300_AL"
    elif kv >= 3:
        key = "UK_11KV_XLPE_300_AL" if loading > 500 or length_km > 0.8 else "UK_11KV_XLPE_185_AL"
    else:
        key = "UK_LV_WAVEFORM_300_AL" if loading > 120 or length_km > 0.25 else "UK_LV_WAVEFORM_185_AL"
    return key, UK_CABLE_LIBRARY[key]


def _voltage_drop_proxy(r_total: float, x_total: float, nominal_voltage_kv: float) -> float:
    kv = max(float(nominal_voltage_kv), 0.4)
    q_factor = math.tan(math.acos(POWER_FACTOR))
    return float(max((r_total + x_total * q_factor) / max(kv * kv * 1000.0, 1.0), 0.0))


def _review_row(snapshot_id: str, region_id: str, scope: str, severity: str, asset_id: str, reason: str) -> dict[str, Any]:
    return {
        "topology_snapshot_id": snapshot_id,
        "review_item_id": _stable_id("ereview", snapshot_id, region_id, scope, asset_id, reason),
        "review_scope": scope,
        "ukpn_region_id": region_id,
        "asset_id": asset_id,
        "synthetic_cable_id": "",
        "severity": severity,
        "review_reason": reason,
        "recommended_action": "Inspect Phase 3.8 electrical-node compression and asset PCC placement.",
    }


def _ensure_columns(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "electrical_nodes": [
            "topology_snapshot_id", "electrical_node_id", "synthetic_bus_id", "source_road_bus_id", "road_bus_id",
            "source_synthetic_bus_id", "source_synthetic_bus_ids_json", "ukpn_region_id", "road_node_id",
            "simbench_network_id", "simbench_node_id", "asset_id", "asset_type", "bus_kind", "node_type",
            "nominal_voltage_kv", "latitude", "longitude", "x_bng", "y_bng", "asset_attached_count",
            "source_bus_count", "electrical_degree", "road_node_compressed", "confidence", "truth_status",
            "route_truth_status", "road_truth_status", "electrical_truth_status", "routing_source",
            "limitation_flags", "source_snapshot_ids",
        ],
        "electrical_edges": [
            "topology_snapshot_id", "electrical_edge_id", "synthetic_cable_id", "source_road_cable_ids_json",
            "source_phase3_7_path_nodes_json", "ukpn_region_id", "from_synthetic_bus_id", "to_synthetic_bus_id",
            "from_electrical_node_id", "to_electrical_node_id", "from_road_bus_id", "to_road_bus_id",
            "cable_role", "edge_class", "is_service_connection", "edge_visibility", "routing_source",
            "route_truth_status", "road_truth_status", "electrical_truth_status", "truth_status",
            "route_geometry_json", "route_length_km", "electrical_length_km", "display_length_km",
            "terminal_count_downstream_proxy", "estimated_downstream_kw", "uk_cable_class",
            "cable_parameter_source", "nominal_voltage_kv", "r_ohm_per_km", "x_ohm_per_km",
            "r_total_ohm", "x_total_ohm", "ampacity_a", "thermal_rating_kva",
            "voltage_drop_proxy_pu_per_mw", "confidence", "review_required", "review_reason",
            "limitation_flags", "source_snapshot_ids",
        ],
        "asset_service_connections": [
            "topology_snapshot_id", "electrical_edge_id", "synthetic_cable_id", "source_road_cable_ids_json",
            "source_phase3_7_path_nodes_json", "ukpn_region_id", "from_synthetic_bus_id", "to_synthetic_bus_id",
            "from_electrical_node_id", "to_electrical_node_id", "from_road_bus_id", "to_road_bus_id",
            "cable_role", "edge_class", "is_service_connection", "edge_visibility", "routing_source",
            "route_truth_status", "road_truth_status", "electrical_truth_status", "truth_status",
            "route_geometry_json", "route_length_km", "electrical_length_km", "display_length_km",
            "terminal_count_downstream_proxy", "estimated_downstream_kw", "uk_cable_class",
            "cable_parameter_source", "nominal_voltage_kv", "r_ohm_per_km", "x_ohm_per_km",
            "r_total_ohm", "x_total_ohm", "ampacity_a", "thermal_rating_kva",
            "voltage_drop_proxy_pu_per_mw", "confidence", "review_required", "review_reason",
            "limitation_flags", "source_snapshot_ids",
        ],
        "electrical_route_segments": [
            "topology_snapshot_id", "electrical_route_segment_id", "synthetic_cable_id", "electrical_edge_id",
            "ukpn_region_id", "segment_index", "from_latitude", "from_longitude", "to_latitude",
            "to_longitude", "segment_length_km", "route_truth_status", "road_truth_status", "routing_source",
        ],
        "electrical_topology_review_queue": [
            "topology_snapshot_id", "review_item_id", "review_scope", "ukpn_region_id", "asset_id",
            "synthetic_cable_id", "severity", "review_reason", "recommended_action",
        ],
        "electrical_topology_summary_by_region": [
            "topology_snapshot_id", "ukpn_region_id", "source_road_bus_count", "source_road_constrained_edge_count",
            "critical_electrical_road_node_count", "electrical_node_count", "electrical_feeder_edge_count",
            "asset_service_edge_count", "asset_count", "asset_service_coverage", "compressed_edge_pair_count",
            "mean_confidence", "truth_status", "route_truth_status", "limitation_flags",
        ],
        "synthetic_transformer_links": [
            "topology_snapshot_id", "synthetic_transformer_link_id", "electrical_transformer_link_id",
            "source_phase3_7_transformer_link_id", "source_phase3_6_transformer_link_id", "ukpn_region_id",
            "simbench_network_id", "hv_synthetic_bus_id", "lv_synthetic_bus_id", "hv_electrical_node_id",
            "lv_electrical_node_id", "hv_road_bus_id", "lv_road_bus_id", "rated_power_mva", "rated_hv_kv",
            "rated_lv_kv", "short_circuit_voltage_percent", "confidence", "truth_status", "route_truth_status",
            "road_truth_status", "electrical_truth_status", "limitation_flags", "source_snapshot_ids",
        ],
    }.get(name, [])
    if name == "asset_to_synthetic_bus_placements":
        required = [
            "topology_snapshot_id", "synthetic_asset_placement_id", "source_phase3_7_placement_id",
            "source_phase3_6_placement_id", "asset_id", "asset_type", "asset_node_id", "ukpn_region_id",
            "simbench_network_id", "simbench_node_id", "source_synthetic_bus_id", "source_road_bus_id",
            "road_bus_id", "feeder_synthetic_bus_id", "asset_pcc_synthetic_bus_id", "synthetic_bus_id",
            "service_edge_id", "latitude", "longitude", "nominal_voltage_kv", "assigned_kw", "assigned_fraction",
            "placement_mode", "source_placement_mode", "placement_truth_status", "road_snap_distance_m",
            "service_connection_length_km", "confidence", "review_required", "review_reason", "truth_status",
            "route_truth_status", "road_truth_status", "electrical_truth_status", "limitation_flags",
            "source_snapshot_ids",
        ]
    if name == "gnn_node_features":
        required = [
            "synthetic_bus_id", "bus_index", "ukpn_region_id", "simbench_network_id", "simbench_node_id",
            "bus_kind", "node_type", "asset_id", "asset_type", "nominal_voltage_kv", "asset_attached_count",
            "source_bus_count", "electrical_degree", "confidence", "truth_status", "route_truth_status",
            "limitation_flags", "source_snapshot_ids",
        ]
    if name == "gnn_edge_index":
        required = ["edge_id", "source_node_index", "target_node_index", "edge_type", "ukpn_region_id", "source_synthetic_cable_id", "direction"]
    if name == "gnn_edge_features":
        required = [
            "edge_id", "source_synthetic_cable_id", "edge_type", "cable_role", "ukpn_region_id",
            "route_length_km", "r_total_ohm", "x_total_ohm", "thermal_rating_kva", "nominal_voltage_kv",
            "is_service_connection", "confidence", "route_truth_status", "source_snapshot_ids",
        ]
    if name == "gnn_graph_manifest":
        required = [
            "topology38_snapshot_id", "topology37_snapshot_id", "node_count", "directed_edge_count",
            "edge_feature_count", "is_bidirectional_edge_index", "truth_status", "route_truth_status",
            "source_snapshot_ids",
        ]
    for column in required:
        if column not in frame.columns:
            frame[column] = None
    return frame[required] if required else frame


def _qa_row(check_name: str, passed: bool, observed_value: Any, description: str) -> dict[str, Any]:
    return {
        "check_name": check_name,
        "status": "pass" if passed else "fail",
        "observed_value": str(observed_value),
        "blocking_severity": "hard_gate",
        "owner_module": "phase3_8_electrical_topology",
        "description": description,
    }


def _source_snapshot_ids(source_meta: dict[str, Any]) -> dict[str, str]:
    return {
        "canonical_snapshot_id": str(source_meta.get("canonical_snapshot_id", "")),
        "graph_snapshot_id": str(source_meta.get("graph_snapshot_id", "")),
        "bridge_snapshot_id": str(source_meta.get("bridge_snapshot_id", "")),
        "topology35_snapshot_id": str(source_meta.get("topology35_snapshot_id", "")),
        "topology36_snapshot_id": str(source_meta.get("topology36_snapshot_id", "")),
        "topology37_snapshot_id": str(source_meta.get("topology37_snapshot_id", source_meta.get("topology_snapshot_id", ""))),
    }


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def _same_coord(a: list[float], b: list[float]) -> bool:
    return len(a) >= 2 and len(b) >= 2 and abs(_to_float(a[0], 0.0) - _to_float(b[0], 1.0)) < 1e-7 and abs(_to_float(a[1], 0.0) - _to_float(b[1], 1.0)) < 1e-7


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    if not all(math.isfinite(value) for value in [lat1, lon1, lat2, lon2]):
        return 0.0
    radius = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return float(2 * radius * math.asin(min(math.sqrt(h), 1.0)))


def _finite_min(values: list[float], default: float) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value)) and float(value) > 0]
    return min(finite) if finite else default


def _mode_text(values: list[Any]) -> str:
    cleaned = [str(value) for value in values if str(value)]
    if not cleaned:
        return ""
    counts: dict[str, int] = defaultdict(int)
    for value in cleaned:
        counts[value] += 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _mode_number(values: list[Any], default: float) -> float:
    text = _mode_text([str(_to_float(value, math.nan)) for value in values if math.isfinite(_to_float(value, math.nan))])
    return _to_float(text, default)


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


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _bounded(value: float, lower: float, upper: float) -> float:
    if not math.isfinite(value):
        value = lower
    return float(min(max(value, lower), upper))


def _stable_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha1("||".join(str(part) for part in parts).encode("utf-8")).hexdigest()[:18]
    return f"{prefix}:{digest}"


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: "" if value is None else value)
    return frame


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
