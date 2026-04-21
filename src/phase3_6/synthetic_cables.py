"""Phase 3.6 synthetic underground cable and GNN graph materialization.

This module is the critique patch between Phase 3.5 and Phase 4.  Phase 3.5
materializes a representative SimBench feeder copy; Phase 3.6 turns that copy
into an explicitly labelled synthetic underground-cable layer with UK-style
cable parameters, route geometry, one-PCC asset placement semantics, and graph
neural network export tables.

The implementation deliberately does not claim observed UKPN cable truth.  When
no local OSM/street-network extract is available, routing falls back to a
deterministic RNM-style geometric route and labels every route as
``synthetic_not_observed_ukpn_cable``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PHASE3_6_TABLE_ORDER = [
    "synthetic_underground_buses",
    "synthetic_underground_cable_edges",
    "synthetic_transformer_links",
    "asset_to_synthetic_bus_placements",
    "cable_route_segments",
    "cable_route_review_queue",
    "gnn_node_features",
    "gnn_edge_index",
    "gnn_edge_features",
    "gnn_graph_manifest",
]

ROUTE_TRUTH_STATUS = "synthetic_not_observed_ukpn_cable"
TRUTH_STATUS = "synthetic_representative_underground_cable_layer"
ROUTING_SOURCE_FALLBACK = "deterministic_rnm_synthetic_fallback_no_local_osm"
ROUTING_SOURCE_OSM = "local_osm_or_street_network_extract"
POWER_FACTOR = 0.95

UK_CABLE_LIBRARY = {
    "UK_LV_WAVEFORM_185_AL": {
        "nominal_voltage_kv": 0.4,
        "r_ohm_per_km": 0.164,
        "x_ohm_per_km": 0.08,
        "ampacity_a": 335.0,
        "source": "representative UK LV aluminum waveform class",
    },
    "UK_LV_WAVEFORM_300_AL": {
        "nominal_voltage_kv": 0.4,
        "r_ohm_per_km": 0.100,
        "x_ohm_per_km": 0.075,
        "ampacity_a": 430.0,
        "source": "representative UK LV aluminum waveform class",
    },
    "UK_11KV_XLPE_185_AL": {
        "nominal_voltage_kv": 11.0,
        "r_ohm_per_km": 0.164,
        "x_ohm_per_km": 0.095,
        "ampacity_a": 365.0,
        "source": "representative UK 11kV XLPE aluminum class",
    },
    "UK_11KV_XLPE_300_AL": {
        "nominal_voltage_kv": 11.0,
        "r_ohm_per_km": 0.100,
        "x_ohm_per_km": 0.090,
        "ampacity_a": 475.0,
        "source": "representative UK 11kV XLPE aluminum class",
    },
    "UK_33KV_XLPE_300_AL": {
        "nominal_voltage_kv": 33.0,
        "r_ohm_per_km": 0.100,
        "x_ohm_per_km": 0.110,
        "ampacity_a": 520.0,
        "source": "representative UK 33kV XLPE aluminum class",
    },
}


def run_phase3_6_synthetic_cables(
    *,
    implementation_root: Path,
    topology35_snapshot_id: str | None = None,
    topology36_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Build the synthetic underground cable/RNM patch from Phase 3.5."""
    implementation_root = Path(implementation_root)
    source_meta = _load_phase35_metadata(implementation_root, topology35_snapshot_id)
    topology35_snapshot_id = str(source_meta["topology_snapshot_id"])
    bridge_snapshot_id = str(source_meta["bridge_snapshot_id"])
    graph_snapshot_id = str(source_meta["graph_snapshot_id"])
    canonical_snapshot_id = str(source_meta["canonical_snapshot_id"])
    topology36_snapshot_id = topology36_snapshot_id or _utc_snapshot_id()

    topology_root = implementation_root / "topology" / "phase3_6" / f"snapshot={topology36_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={topology36_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={topology36_snapshot_id}"
    for path in [topology_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    source_root = Path(source_meta["topology_root"])
    plan = pd.read_parquet(source_root / "region_topology_materialization_plan.parquet")
    nodes35 = pd.read_parquet(source_root / "materialized_feeder_nodes.parquet")
    lines35 = pd.read_parquet(source_root / "materialized_feeder_lines.parquet")
    transformers35 = pd.read_parquet(source_root / "materialized_feeder_transformers.parquet")
    placements35 = pd.read_parquet(source_root / "asset_to_materialized_bus_placements.parquet")

    routing_source = _detect_routing_source(implementation_root)
    buses = _build_synthetic_buses(nodes35, plan, topology36_snapshot_id, source_meta, routing_source)
    bus_lookup = dict(zip(buses["source_materialized_node_id"].astype(str), buses["synthetic_bus_id"].astype(str)))
    cable_edges = _build_cable_edges(lines35, buses, bus_lookup, topology36_snapshot_id, source_meta, routing_source)
    transformer_links = _build_transformer_links(transformers35, buses, bus_lookup, topology36_snapshot_id, source_meta)
    cable_edges, connectivity_review = _ensure_region_connectivity(cable_edges, buses, topology36_snapshot_id, source_meta)
    asset_placements, placement_review = _build_asset_placements(
        placements35,
        buses,
        bus_lookup,
        topology36_snapshot_id,
        source_meta,
    )
    route_segments = _build_route_segments(cable_edges, topology36_snapshot_id)
    review_queue = _build_review_queue(plan, cable_edges, asset_placements, connectivity_review, placement_review, topology36_snapshot_id)
    gnn_nodes, gnn_edges, gnn_edge_features, gnn_manifest = _build_gnn_tables(
        buses=buses,
        cable_edges=cable_edges,
        transformer_links=transformer_links,
        asset_placements=asset_placements,
        topology36_snapshot_id=topology36_snapshot_id,
        source_meta=source_meta,
    )

    tables = {
        "synthetic_underground_buses": buses,
        "synthetic_underground_cable_edges": cable_edges,
        "synthetic_transformer_links": transformer_links,
        "asset_to_synthetic_bus_placements": asset_placements,
        "cable_route_segments": route_segments,
        "cable_route_review_queue": review_queue,
        "gnn_node_features": gnn_nodes,
        "gnn_edge_index": gnn_edges,
        "gnn_edge_features": gnn_edge_features,
        "gnn_graph_manifest": gnn_manifest,
    }
    paths = _write_tables(tables, topology_root)
    qa_report = _build_qa_report(tables, topology36_snapshot_id)
    summary = _build_summary(
        topology36_snapshot_id=topology36_snapshot_id,
        source_meta=source_meta,
        tables=tables,
        qa_report=qa_report,
        routing_source=routing_source,
        topology_root=topology_root,
        reports_root=reports_root,
        docs_root=docs_root,
    )
    _write_reports(summary=summary, qa_report=qa_report, tables=tables, reports_root=reports_root, docs_root=docs_root)

    latest_payload = {
        "topology36_snapshot_id": topology36_snapshot_id,
        "topology_snapshot_id": topology36_snapshot_id,
        "topology35_snapshot_id": topology35_snapshot_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
        "topology_source": "phase3_6_synthetic_underground_cables",
        "truth_status": TRUTH_STATUS,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "routing_source": routing_source,
    }
    latest_path = implementation_root / "topology" / "phase3_6" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "topology36_snapshot_id": topology36_snapshot_id,
        "topology_snapshot_id": topology36_snapshot_id,
        "topology35_snapshot_id": topology35_snapshot_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "summary": summary,
        "qa_report": qa_report,
        "counts": {
            "synthetic_bus_rows": int(len(buses)),
            "synthetic_cable_edge_rows": int(len(cable_edges)),
            "synthetic_transformer_link_rows": int(len(transformer_links)),
            "asset_placement_rows": int(len(asset_placements)),
            "route_segment_rows": int(len(route_segments)),
            "review_rows": int(len(review_queue)),
            "gnn_node_rows": int(len(gnn_nodes)),
            "gnn_edge_rows": int(len(gnn_edges)),
        },
        "paths": paths,
    }


def _load_phase35_metadata(implementation_root: Path, snapshot_id: str | None) -> dict[str, Any]:
    if snapshot_id:
        topology_root = implementation_root / "topology" / "phase3_5" / f"snapshot={snapshot_id}"
        reports_root = implementation_root / "reports" / f"snapshot={snapshot_id}"
        summary_path = reports_root / "phase3_5_topology_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Phase 3.5 summary not found: {summary_path}")
        summary = _load_json(summary_path)
        return {
            "topology_snapshot_id": snapshot_id,
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
        }
    latest_path = implementation_root / "topology" / "phase3_5" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3.5 latest snapshot found. Run phase3_5_materialize_topology.py first.")
    return _load_json(latest_path)


def _detect_routing_source(implementation_root: Path) -> str:
    candidates = []
    for pattern in ["*osm*", "*road*", "*street*"]:
        candidates.extend((implementation_root / "routing").glob(pattern))
        candidates.extend((implementation_root / "topology").glob(pattern))
    return ROUTING_SOURCE_OSM if any(path.exists() for path in candidates) else ROUTING_SOURCE_FALLBACK


def _build_synthetic_buses(
    nodes35: pd.DataFrame,
    plan: pd.DataFrame,
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
    routing_source: str,
) -> pd.DataFrame:
    plan_fields = plan[
        [
            "ukpn_region_id",
            "region_voltage_class",
            "candidate_voltage_class",
            "uk_voltage_compatibility_status",
            "phase3_selection_confidence",
            "truth_status",
        ]
    ].drop_duplicates("ukpn_region_id")
    buses = nodes35.merge(plan_fields, on="ukpn_region_id", how="left")
    buses["synthetic_bus_id"] = [
        _stable_id("sbus", topology36_snapshot_id, value)
        for value in buses["materialized_node_id"].astype(str)
    ]
    buses["bus_index"] = np.arange(len(buses), dtype=np.int64)
    buses["source_materialized_node_id"] = buses["materialized_node_id"].astype(str)
    buses["latitude"] = pd.to_numeric(buses["display_latitude"], errors="coerce")
    buses["longitude"] = pd.to_numeric(buses["display_longitude"], errors="coerce")
    buses["nominal_voltage_kv"] = pd.to_numeric(buses["nominal_voltage_kv"], errors="coerce").fillna(0.4)
    buses["bus_kind"] = buses["node_type"].map(_bus_kind)
    buses["asset_attached_count"] = 0
    buses["source_snapshot_ids"] = json.dumps(_source_snapshot_ids(source_meta), sort_keys=True)
    buses["truth_status"] = TRUTH_STATUS
    buses["route_truth_status"] = ROUTE_TRUTH_STATUS
    buses["routing_source"] = routing_source
    buses["confidence"] = buses["phase3_selection_confidence"].map(lambda value: _bounded(_to_float(value, 0.72), 0.25, 0.92))
    buses["limitation_flags"] = buses.apply(_bus_limitation_flags, axis=1)
    return buses[
        [
            "topology_snapshot_id",
            "synthetic_bus_id",
            "bus_index",
            "source_materialized_node_id",
            "ukpn_region_id",
            "simbench_network_id",
            "simbench_node_id",
            "bus_kind",
            "node_type",
            "nominal_voltage_kv",
            "latitude",
            "longitude",
            "region_voltage_class",
            "candidate_voltage_class",
            "uk_voltage_compatibility_status",
            "asset_attached_count",
            "confidence",
            "truth_status",
            "route_truth_status",
            "routing_source",
            "limitation_flags",
            "source_snapshot_ids",
        ]
    ].assign(topology_snapshot_id=topology36_snapshot_id)


def _build_cable_edges(
    lines35: pd.DataFrame,
    buses: pd.DataFrame,
    bus_lookup: dict[str, str],
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
    routing_source: str,
) -> pd.DataFrame:
    positions = buses.set_index("synthetic_bus_id")[["latitude", "longitude", "nominal_voltage_kv", "confidence"]].to_dict(orient="index")
    rows: list[dict[str, Any]] = []
    for _, line in lines35.iterrows():
        from_bus = bus_lookup.get(str(line.get("from_materialized_node_id", "")), "")
        to_bus = bus_lookup.get(str(line.get("to_materialized_node_id", "")), "")
        if not from_bus or not to_bus:
            continue
        pos_a = positions.get(from_bus, {})
        pos_b = positions.get(to_bus, {})
        length_km = _positive_or(
            line.get("electrical_length_km"),
            _display_distance_km(
                (pos_a.get("latitude", math.nan), pos_a.get("longitude", math.nan)),
                (pos_b.get("latitude", math.nan), pos_b.get("longitude", math.nan)),
            ),
            0.01,
        )
        nominal_kv = _positive_or(pos_a.get("nominal_voltage_kv"), pos_b.get("nominal_voltage_kv"), 0.4)
        cable_class, cable = _choose_cable_class(nominal_kv, length_km, line.get("loading_max_percent"))
        route_geometry = _route_geometry(
            pos_a.get("latitude", math.nan),
            pos_a.get("longitude", math.nan),
            pos_b.get("latitude", math.nan),
            pos_b.get("longitude", math.nan),
            str(line.get("materialized_line_id", "")),
        )
        r_total = float(cable["r_ohm_per_km"]) * length_km
        x_total = float(cable["x_ohm_per_km"]) * length_km
        thermal_kva = math.sqrt(3.0) * float(cable["nominal_voltage_kv"]) * float(cable["ampacity_a"])
        rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "synthetic_cable_id": _stable_id("scable", topology36_snapshot_id, line.get("materialized_line_id")),
                "source_materialized_line_id": str(line.get("materialized_line_id", "")),
                "ukpn_region_id": str(line.get("ukpn_region_id", "")),
                "simbench_network_id": str(line.get("simbench_network_id", "")),
                "from_synthetic_bus_id": from_bus,
                "to_synthetic_bus_id": to_bus,
                "from_simbench_node_id": str(line.get("from_simbench_node_id", "")),
                "to_simbench_node_id": str(line.get("to_simbench_node_id", "")),
                "cable_role": "synthetic_feeder_cable",
                "routing_source": routing_source,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "truth_status": TRUTH_STATUS,
                "route_geometry_json": json.dumps(route_geometry),
                "route_length_km": length_km,
                "electrical_length_km": length_km,
                "display_length_km": _display_distance_km(route_geometry[0], route_geometry[-1]),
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
                "confidence": min(_to_float(pos_a.get("confidence"), 0.68), _to_float(pos_b.get("confidence"), 0.68), 0.82),
                "review_required": routing_source == ROUTING_SOURCE_FALLBACK,
                "review_reason": "synthetic_rnm_route_no_observed_ukpn_cable_or_osm_route",
                "limitation_flags": json.dumps(
                    [
                        "synthetic_route",
                        "not_observed_ukpn_cable",
                        "balanced_solver_parameter_proxy",
                    ],
                    sort_keys=True,
                ),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def _build_transformer_links(
    transformers35: pd.DataFrame,
    buses: pd.DataFrame,
    bus_lookup: dict[str, str],
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
) -> pd.DataFrame:
    positions = buses.set_index("synthetic_bus_id")[["latitude", "longitude", "confidence"]].to_dict(orient="index")
    rows: list[dict[str, Any]] = []
    for _, transformer in transformers35.iterrows():
        hv_bus = bus_lookup.get(str(transformer.get("hv_materialized_node_id", "")), "")
        lv_bus = bus_lookup.get(str(transformer.get("lv_materialized_node_id", "")), "")
        if not hv_bus or not lv_bus:
            continue
        rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "synthetic_transformer_link_id": _stable_id(
                    "strafo",
                    topology36_snapshot_id,
                    transformer.get("materialized_transformer_id"),
                ),
                "source_materialized_transformer_id": str(transformer.get("materialized_transformer_id", "")),
                "ukpn_region_id": str(transformer.get("ukpn_region_id", "")),
                "simbench_network_id": str(transformer.get("simbench_network_id", "")),
                "hv_synthetic_bus_id": hv_bus,
                "lv_synthetic_bus_id": lv_bus,
                "transformer_type_id": str(transformer.get("transformer_type_id", "")),
                "rated_power_mva": _to_float(transformer.get("rated_power_mva"), 0.0),
                "rated_hv_kv": _to_float(transformer.get("rated_hv_kv"), 0.0),
                "rated_lv_kv": _to_float(transformer.get("rated_lv_kv"), 0.0),
                "short_circuit_voltage_percent": _to_float(transformer.get("short_circuit_voltage_percent"), 0.0),
                "confidence": min(
                    _to_float(positions.get(hv_bus, {}).get("confidence"), 0.68),
                    _to_float(positions.get(lv_bus, {}).get("confidence"), 0.68),
                    0.82,
                ),
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "limitation_flags": json.dumps(["synthetic_transformer_link", "simbench_parameter_proxy"], sort_keys=True),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def _ensure_region_connectivity(
    cable_edges: pd.DataFrame,
    buses: pd.DataFrame,
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cable_edges.empty:
        return cable_edges, pd.DataFrame()
    bus_positions = buses.set_index("synthetic_bus_id")[["ukpn_region_id", "latitude", "longitude", "nominal_voltage_kv"]].to_dict(orient="index")
    additional_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    for region_id, region_buses in buses.groupby("ukpn_region_id", sort=False):
        region_bus_ids = set(region_buses["synthetic_bus_id"].astype(str))
        region_edges = cable_edges[cable_edges["ukpn_region_id"].astype(str) == str(region_id)]
        parent = {bus_id: bus_id for bus_id in region_bus_ids}

        def find(value: str) -> str:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(a: str, b: str) -> None:
            if a in parent and b in parent:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

        for _, edge in region_edges.iterrows():
            union(str(edge["from_synthetic_bus_id"]), str(edge["to_synthetic_bus_id"]))
        components: dict[str, list[str]] = defaultdict(list)
        for bus_id in region_bus_ids:
            components[find(bus_id)].append(bus_id)
        if len(components) <= 1:
            continue
        root_bus = _select_region_root_bus(region_buses)
        root_pos = bus_positions.get(root_bus, {})
        for index, members in enumerate(components.values(), start=1):
            if root_bus in members:
                continue
            target_bus = members[0]
            target_pos = bus_positions.get(target_bus, {})
            length_km = max(
                _display_distance_km(
                    (root_pos.get("latitude", math.nan), root_pos.get("longitude", math.nan)),
                    (target_pos.get("latitude", math.nan), target_pos.get("longitude", math.nan)),
                ),
                0.01,
            )
            cable_class, cable = _choose_cable_class(root_pos.get("nominal_voltage_kv", 11.0), length_km, 100)
            synthetic_cable_id = _stable_id("scable_stitch", topology36_snapshot_id, region_id, root_bus, target_bus, index)
            additional_rows.append(
                {
                    "topology_snapshot_id": topology36_snapshot_id,
                    "synthetic_cable_id": synthetic_cable_id,
                    "source_materialized_line_id": "",
                    "ukpn_region_id": str(region_id),
                    "simbench_network_id": str(region_buses["simbench_network_id"].iloc[0]),
                    "from_synthetic_bus_id": root_bus,
                    "to_synthetic_bus_id": target_bus,
                    "from_simbench_node_id": "",
                    "to_simbench_node_id": "",
                    "cable_role": "synthetic_connectivity_stitch",
                    "routing_source": ROUTING_SOURCE_FALLBACK,
                    "route_truth_status": ROUTE_TRUTH_STATUS,
                    "truth_status": TRUTH_STATUS,
                    "route_geometry_json": json.dumps(
                        _route_geometry(
                            root_pos.get("latitude", math.nan),
                            root_pos.get("longitude", math.nan),
                            target_pos.get("latitude", math.nan),
                            target_pos.get("longitude", math.nan),
                            synthetic_cable_id,
                        )
                    ),
                    "route_length_km": length_km,
                    "electrical_length_km": length_km,
                    "display_length_km": length_km,
                    "uk_cable_class": cable_class,
                    "cable_parameter_source": cable["source"],
                    "nominal_voltage_kv": float(cable["nominal_voltage_kv"]),
                    "r_ohm_per_km": float(cable["r_ohm_per_km"]),
                    "x_ohm_per_km": float(cable["x_ohm_per_km"]),
                    "r_total_ohm": float(cable["r_ohm_per_km"]) * length_km,
                    "x_total_ohm": float(cable["x_ohm_per_km"]) * length_km,
                    "ampacity_a": float(cable["ampacity_a"]),
                    "thermal_rating_kva": math.sqrt(3.0) * float(cable["nominal_voltage_kv"]) * float(cable["ampacity_a"]),
                    "voltage_drop_proxy_pu_per_mw": _voltage_drop_proxy(
                        float(cable["r_ohm_per_km"]) * length_km,
                        float(cable["x_ohm_per_km"]) * length_km,
                        float(cable["nominal_voltage_kv"]),
                    ),
                    "confidence": 0.45,
                    "review_required": True,
                    "review_reason": "synthetic_connectivity_stitch_added_to_make_region_graph_connected",
                    "limitation_flags": json.dumps(["synthetic_connectivity_stitch", "review_required"], sort_keys=True),
                    "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
                }
            )
            review_rows.append(
                {
                    "topology_snapshot_id": topology36_snapshot_id,
                    "review_item_id": _stable_id("review", topology36_snapshot_id, synthetic_cable_id),
                    "review_scope": "region_connectivity_stitch",
                    "ukpn_region_id": str(region_id),
                    "asset_id": "",
                    "synthetic_cable_id": synthetic_cable_id,
                    "severity": "engineering_review",
                    "review_reason": "Synthetic stitch edge was required to make the representative region graph connected.",
                    "recommended_action": "Replace with road-constrained RNM or DNO-validated topology when available.",
                }
            )
    if additional_rows:
        cable_edges = pd.concat([cable_edges, pd.DataFrame(additional_rows)], ignore_index=True)
    return cable_edges, pd.DataFrame(review_rows)


def _build_asset_placements(
    placements35: pd.DataFrame,
    buses: pd.DataFrame,
    bus_lookup: dict[str, str],
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bus_fields = buses.set_index("synthetic_bus_id")[
        ["latitude", "longitude", "nominal_voltage_kv", "confidence", "uk_voltage_compatibility_status"]
    ]
    placements = placements35.copy()
    placements["synthetic_bus_id"] = placements["materialized_node_id"].astype(str).map(bus_lookup).fillna("")
    placements["rank_score"] = (
        pd.to_numeric(placements["assigned_fraction"], errors="coerce").fillna(0.0) * 10.0
        + pd.to_numeric(placements["confidence"], errors="coerce").fillna(0.0)
        + pd.to_numeric(placements["node_headroom_kva_proxy"], errors="coerce").fillna(0.0) / 100000.0
    )
    selected = (
        placements.sort_values(["asset_type", "asset_id", "rank_score"], ascending=[True, True, False])
        .drop_duplicates(["asset_type", "asset_id"], keep="first")
        .copy()
    )
    review_rows: list[dict[str, Any]] = []
    discarded = placements.merge(
        selected[["asset_type", "asset_id", "phase3_placement_id"]].rename(columns={"phase3_placement_id": "selected_phase3_placement_id"}),
        on=["asset_type", "asset_id"],
        how="left",
    )
    discarded = discarded[discarded["phase3_placement_id"].astype(str) != discarded["selected_phase3_placement_id"].astype(str)]
    for _, row in discarded[discarded["asset_type"].astype(str) == "depot"].iterrows():
        review_rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "review_item_id": _stable_id("review", topology36_snapshot_id, row.get("phase3_placement_id")),
                "review_scope": "depot_split_pcc_collapsed",
                "ukpn_region_id": str(row.get("ukpn_region_id", "")),
                "asset_id": str(row.get("asset_id", "")),
                "synthetic_cable_id": "",
                "severity": "engineering_review",
                "review_reason": "Phase 3.6 enforces one physical PCC per depot and moved discarded split/multi-node rows to review.",
                "recommended_action": "Use discarded rows only as explicit reinforcement or multi-PCC scenario alternatives.",
            }
        )
    rows: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        synthetic_bus_id = str(row.get("synthetic_bus_id", ""))
        bus = bus_fields.loc[synthetic_bus_id] if synthetic_bus_id in bus_fields.index else pd.Series(dtype=object)
        inherited_review = _to_bool(row.get("review_required", False))
        forced_review = not synthetic_bus_id
        placement_mode = str(row.get("placement_mode", ""))
        rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "synthetic_asset_placement_id": _stable_id("splace", topology36_snapshot_id, row.get("asset_type"), row.get("asset_id")),
                "source_phase3_5_placement_id": str(row.get("materialized_placement_id", row.get("phase3_placement_id", ""))),
                "asset_id": str(row.get("asset_id", "")),
                "asset_type": str(row.get("asset_type", "")),
                "asset_node_id": str(row.get("asset_node_id", "")),
                "ukpn_region_id": str(row.get("ukpn_region_id", "")),
                "simbench_network_id": str(row.get("simbench_network_id", "")),
                "simbench_node_id": str(row.get("simbench_node_id", "")),
                "materialized_node_id": str(row.get("materialized_node_id", "")),
                "synthetic_bus_id": synthetic_bus_id,
                "latitude": _to_float(bus.get("latitude"), math.nan),
                "longitude": _to_float(bus.get("longitude"), math.nan),
                "nominal_voltage_kv": _to_float(bus.get("nominal_voltage_kv"), math.nan),
                "assigned_kw": _to_float(row.get("assigned_kw"), 0.0),
                "assigned_fraction": 1.0,
                "placement_mode": "single_physical_pcc_enforced",
                "source_placement_mode": placement_mode,
                "placement_truth_status": "single_pcc_synthetic_assignment" if not forced_review else "unresolved_synthetic_bus_review",
                "confidence": min(_to_float(row.get("confidence"), 0.7), _to_float(bus.get("confidence"), 0.7), 0.88),
                "review_required": bool(inherited_review or forced_review),
                "review_reason": str(row.get("review_reason", "")) if inherited_review else "synthetic_bus_missing" if forced_review else "",
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "limitation_flags": json.dumps(
                    [
                        "single_pcc_enforced",
                        "asset_attachment_inferred",
                        "synthetic_bus_assignment",
                    ],
                    sort_keys=True,
                ),
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(review_rows)


def _build_route_segments(cable_edges: pd.DataFrame, topology36_snapshot_id: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, edge in cable_edges.iterrows():
        coords = json.loads(str(edge.get("route_geometry_json", "[]")) or "[]")
        for index in range(max(len(coords) - 1, 0)):
            start = coords[index]
            end = coords[index + 1]
            rows.append(
                {
                    "topology_snapshot_id": topology36_snapshot_id,
                    "route_segment_id": _stable_id("route_segment", edge.get("synthetic_cable_id"), index),
                    "synthetic_cable_id": str(edge.get("synthetic_cable_id", "")),
                    "ukpn_region_id": str(edge.get("ukpn_region_id", "")),
                    "segment_index": index,
                    "from_latitude": start[0],
                    "from_longitude": start[1],
                    "to_latitude": end[0],
                    "to_longitude": end[1],
                    "segment_length_km": _display_distance_km((start[0], start[1]), (end[0], end[1])),
                    "route_truth_status": ROUTE_TRUTH_STATUS,
                    "routing_source": str(edge.get("routing_source", "")),
                }
            )
    return pd.DataFrame(rows)


def _build_review_queue(
    plan: pd.DataFrame,
    cable_edges: pd.DataFrame,
    placements: pd.DataFrame,
    connectivity_review: pd.DataFrame,
    placement_review: pd.DataFrame,
    topology36_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    voltage_review = plan[plan["uk_voltage_compatibility_status"].astype(str) != "compatible"]
    for _, row in voltage_review.iterrows():
        rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "review_item_id": _stable_id("review", topology36_snapshot_id, row.get("ukpn_region_id"), "voltage"),
                "review_scope": "uk_voltage_compatibility",
                "ukpn_region_id": str(row.get("ukpn_region_id", "")),
                "asset_id": "",
                "synthetic_cable_id": "",
                "severity": "engineering_review",
                "review_reason": str(row.get("uk_voltage_compatibility_status", "")),
                "recommended_action": "Validate with UK-specific feeder data or road-constrained RNM before planning-grade claims.",
            }
        )
    cable_review = cable_edges[cable_edges["review_required"].astype(bool)].head(5000)
    for _, row in cable_review.iterrows():
        rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "review_item_id": _stable_id("review", topology36_snapshot_id, row.get("synthetic_cable_id"), "route"),
                "review_scope": "synthetic_route",
                "ukpn_region_id": str(row.get("ukpn_region_id", "")),
                "asset_id": "",
                "synthetic_cable_id": str(row.get("synthetic_cable_id", "")),
                "severity": "model_limitation",
                "review_reason": str(row.get("review_reason", "")),
                "recommended_action": "Use local OSM/street-network extract or DNO-validated route when available.",
            }
        )
    placement_reviews = placements[placements["review_required"].astype(bool)]
    for _, row in placement_reviews.iterrows():
        rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "review_item_id": _stable_id("review", topology36_snapshot_id, row.get("synthetic_asset_placement_id")),
                "review_scope": "asset_to_synthetic_bus",
                "ukpn_region_id": str(row.get("ukpn_region_id", "")),
                "asset_id": str(row.get("asset_id", "")),
                "synthetic_cable_id": "",
                "severity": "engineering_review",
                "review_reason": str(row.get("review_reason", "")),
                "recommended_action": "Review asset PCC evidence or keep as synthetic scenario assignment.",
            }
        )
    for frame in [connectivity_review, placement_review]:
        if not frame.empty:
            rows.extend(frame.to_dict(orient="records"))
    return pd.DataFrame(rows).drop_duplicates("review_item_id") if rows else pd.DataFrame(columns=[
        "topology_snapshot_id",
        "review_item_id",
        "review_scope",
        "ukpn_region_id",
        "asset_id",
        "synthetic_cable_id",
        "severity",
        "review_reason",
        "recommended_action",
    ])


def _build_gnn_tables(
    *,
    buses: pd.DataFrame,
    cable_edges: pd.DataFrame,
    transformer_links: pd.DataFrame,
    asset_placements: pd.DataFrame,
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    node_features = buses[
        [
            "synthetic_bus_id",
            "bus_index",
            "ukpn_region_id",
            "simbench_network_id",
            "bus_kind",
            "nominal_voltage_kv",
            "latitude",
            "longitude",
            "asset_attached_count",
            "confidence",
        ]
    ].copy()
    asset_counts = asset_placements.groupby("synthetic_bus_id").size().rename("asset_attached_count_new").reset_index()
    node_features = node_features.merge(asset_counts, on="synthetic_bus_id", how="left")
    node_features["asset_attached_count"] = pd.to_numeric(
        node_features["asset_attached_count_new"],
        errors="coerce",
    ).fillna(pd.to_numeric(node_features["asset_attached_count"], errors="coerce").fillna(0)).astype(int)
    node_features = node_features.drop(columns=["asset_attached_count_new"])
    for kind in ["busbar", "junction", "load_bus", "transformer_bus", "other"]:
        node_features[f"is_{kind}"] = (node_features["bus_kind"] == kind).astype(int)
    node_features["topology_snapshot_id"] = topology36_snapshot_id
    node_features["truth_status"] = TRUTH_STATUS
    node_features["route_truth_status"] = ROUTE_TRUTH_STATUS
    node_index_lookup = dict(zip(node_features["synthetic_bus_id"].astype(str), node_features["bus_index"].astype(int)))

    edge_rows: list[dict[str, Any]] = []
    edge_feature_rows: list[dict[str, Any]] = []
    for _, edge in cable_edges.iterrows():
        src = node_index_lookup.get(str(edge.get("from_synthetic_bus_id", "")))
        dst = node_index_lookup.get(str(edge.get("to_synthetic_bus_id", "")))
        if src is None or dst is None:
            continue
        edge_id = str(edge.get("synthetic_cable_id", ""))
        edge_rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "edge_id": edge_id,
                "source_node_index": int(src),
                "target_node_index": int(dst),
                "edge_type": "synthetic_cable",
                "ukpn_region_id": str(edge.get("ukpn_region_id", "")),
            }
        )
        edge_rows.append(
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "edge_id": f"{edge_id}__reverse",
                "source_node_index": int(dst),
                "target_node_index": int(src),
                "edge_type": "synthetic_cable",
                "ukpn_region_id": str(edge.get("ukpn_region_id", "")),
            }
        )
        feature = {
            "topology_snapshot_id": topology36_snapshot_id,
            "edge_id": edge_id,
            "edge_type": "synthetic_cable",
            "route_length_km": _to_float(edge.get("route_length_km"), 0.0),
            "r_total_ohm": _to_float(edge.get("r_total_ohm"), 0.0),
            "x_total_ohm": _to_float(edge.get("x_total_ohm"), 0.0),
            "thermal_rating_kva": _to_float(edge.get("thermal_rating_kva"), 0.0),
            "voltage_drop_proxy_pu_per_mw": _to_float(edge.get("voltage_drop_proxy_pu_per_mw"), 0.0),
            "confidence": _to_float(edge.get("confidence"), 0.0),
            "truth_status": TRUTH_STATUS,
            "route_truth_status": ROUTE_TRUTH_STATUS,
        }
        edge_feature_rows.append(feature)
        reverse = dict(feature)
        reverse["edge_id"] = f"{edge_id}__reverse"
        edge_feature_rows.append(reverse)

    manifest = pd.DataFrame(
        [
            {
                "topology_snapshot_id": topology36_snapshot_id,
                "topology35_snapshot_id": source_meta.get("topology_snapshot_id", ""),
                "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
                "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
                "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
                "node_count": int(len(node_features)),
                "directed_edge_count": int(len(edge_rows)),
                "undirected_cable_count": int(len(cable_edges)),
                "transformer_link_count": int(len(transformer_links)),
                "asset_placement_count": int(len(asset_placements)),
                "feature_version": "gnn_phase1_v1",
                "label_source": "phase4_solver_region_labels_joined_by_export_gnn_training_graph",
                "split_policy": "deterministic_region_hash_train_val_test",
                "truth_status": TRUTH_STATUS,
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "source_snapshot_ids": json.dumps(_source_snapshot_ids(source_meta), sort_keys=True),
            }
        ]
    )
    return node_features, pd.DataFrame(edge_rows), pd.DataFrame(edge_feature_rows), manifest


def _write_tables(tables: dict[str, pd.DataFrame], topology_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name in PHASE3_6_TABLE_ORDER:
        frame = _normalize_for_storage(tables[name].copy())
        csv_path = topology_root / f"{name}.csv"
        parquet_path = topology_root / f"{name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{name}_csv"] = csv_path
        paths[f"{name}_parquet"] = parquet_path
    paths["topology_root"] = topology_root
    return paths


def _build_qa_report(tables: dict[str, pd.DataFrame], topology36_snapshot_id: str) -> pd.DataFrame:
    buses = tables["synthetic_underground_buses"]
    edges = tables["synthetic_underground_cable_edges"]
    placements = tables["asset_to_synthetic_bus_placements"]
    gnn_nodes = tables["gnn_node_features"]
    gnn_edges = tables["gnn_edge_index"]
    bus_ids = set(buses["synthetic_bus_id"].astype(str))
    edge_bus_ids = set(edges["from_synthetic_bus_id"].astype(str)).union(set(edges["to_synthetic_bus_id"].astype(str)))
    placement_bus_ids = set(placements["synthetic_bus_id"].astype(str))
    gnn_indices = set(gnn_nodes["bus_index"].astype(int))
    checks = [
        _qa_row("synthetic_buses_nonempty", len(buses) > 0, len(buses), "Synthetic underground bus table must be non-empty."),
        _qa_row("synthetic_cable_edges_nonempty", len(edges) > 0, len(edges), "Synthetic underground cable edge table must be non-empty."),
        _qa_row("cable_endpoints_resolve", edge_bus_ids.issubset(bus_ids), len(edge_bus_ids.difference(bus_ids)), "Every cable endpoint must resolve to a synthetic bus."),
        _qa_row("asset_placements_resolve", placement_bus_ids.issubset(bus_ids), len(placement_bus_ids.difference(bus_ids)), "Every asset placement must resolve to a synthetic bus."),
        _qa_row("one_physical_pcc_per_asset", not placements.duplicated(["asset_type", "asset_id"]).any(), int(placements.duplicated(["asset_type", "asset_id"]).sum()), "Each physical asset has one accepted synthetic PCC placement."),
        _qa_row("route_truth_labeled", set(edges["route_truth_status"]) == {ROUTE_TRUTH_STATUS}, len(edges), "Every cable route must be labelled synthetic, not observed UKPN cable truth."),
        _qa_row("impedance_fields_present", edges[["r_total_ohm", "x_total_ohm", "thermal_rating_kva"]].notna().all().all(), len(edges), "Cable impedance and thermal fields are required."),
        _qa_row("gnn_node_features_align", len(gnn_nodes) == len(buses), len(gnn_nodes), "GNN node features must align with synthetic buses."),
        _qa_row("gnn_edge_index_valid", set(gnn_edges["source_node_index"].astype(int)).union(set(gnn_edges["target_node_index"].astype(int))).issubset(gnn_indices), len(gnn_edges), "GNN edge indices must reference valid node indices."),
        _qa_row("no_nan_gnn_numeric_features", _gnn_numeric_ok(gnn_nodes, tables["gnn_edge_features"]), 1, "Required GNN numeric features cannot contain NaN or infinity."),
    ]
    report = pd.DataFrame(checks)
    report["phase"] = "phase3_6"
    report["topology_snapshot_id"] = topology36_snapshot_id
    return report


def _build_summary(
    *,
    topology36_snapshot_id: str,
    source_meta: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    qa_report: pd.DataFrame,
    routing_source: str,
    topology_root: Path,
    reports_root: Path,
    docs_root: Path,
) -> dict[str, Any]:
    edges = tables["synthetic_underground_cable_edges"]
    placements = tables["asset_to_synthetic_bus_placements"]
    qa_pass = bool((qa_report["status"] == "pass").all())
    return {
        "topology36_snapshot_id": topology36_snapshot_id,
        "topology_snapshot_id": topology36_snapshot_id,
        "topology35_snapshot_id": source_meta.get("topology_snapshot_id", ""),
        "bridge_snapshot_id": source_meta.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": source_meta.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": source_meta.get("canonical_snapshot_id", ""),
        "synthetic_bus_count": int(len(tables["synthetic_underground_buses"])),
        "synthetic_cable_edge_count": int(len(edges)),
        "synthetic_transformer_link_count": int(len(tables["synthetic_transformer_links"])),
        "asset_placement_count": int(len(placements)),
        "unique_region_count": int(tables["synthetic_underground_buses"]["ukpn_region_id"].nunique()),
        "route_segment_count": int(len(tables["cable_route_segments"])),
        "review_queue_count": int(len(tables["cable_route_review_queue"])),
        "gnn_node_count": int(len(tables["gnn_node_features"])),
        "gnn_directed_edge_count": int(len(tables["gnn_edge_index"])),
        "routing_source": routing_source,
        "truth_status": TRUTH_STATUS,
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "asset_type_counts": {str(k): int(v) for k, v in placements["asset_type"].value_counts(dropna=False).to_dict().items()},
        "cable_role_counts": {str(k): int(v) for k, v in edges["cable_role"].value_counts(dropna=False).to_dict().items()},
        "qa_status_counts": {str(k): int(v) for k, v in qa_report["status"].value_counts(dropna=False).to_dict().items()},
        "overall_status": "pass" if qa_pass else "fail",
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }


def _write_reports(
    *,
    summary: dict[str, Any],
    qa_report: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    reports_root: Path,
    docs_root: Path,
) -> None:
    (reports_root / "phase3_6_synthetic_cables_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    qa_report.to_csv(reports_root / "phase3_6_synthetic_cables_qa_report.csv", index=False)
    qa_report.to_parquet(reports_root / "phase3_6_synthetic_cables_qa_report.parquet", index=False)
    _write_markdown_table(qa_report, reports_root / "phase3_6_synthetic_cables_qa_report.md", "Phase 3.6 Synthetic Cable QA Report")
    _write_data_dictionary(tables, docs_root / "phase3_6_synthetic_cables_data_dictionary.md")
    _write_status_statement(summary, docs_root / "phase3_6_synthetic_cables_status_statement.md")


def _write_markdown_table(frame: pd.DataFrame, path: Path, title: str) -> None:
    path.write_text("\n".join([f"# {title}", "", frame.to_markdown(index=False)]), encoding="utf-8")


def _write_data_dictionary(tables: dict[str, pd.DataFrame], path: Path) -> None:
    lines = ["# Phase 3.6 Synthetic Underground Cable Data Dictionary", ""]
    for name in PHASE3_6_TABLE_ORDER:
        frame = tables[name]
        lines.append(f"## `{name}`")
        lines.append("")
        lines.append(f"- rows: `{len(frame)}`")
        lines.append("- purpose: Phase 3.6 synthetic underground-cable/GNN artefact.")
        lines.append("- columns:")
        for column in frame.columns:
            lines.append(f"  - `{column}`")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_status_statement(summary: dict[str, Any], path: Path) -> None:
    text = f"""# Phase 3.6 Synthetic Underground Cable Status

Phase 3.6 built topology snapshot `{summary['topology36_snapshot_id']}` from Phase 3.5 snapshot `{summary['topology35_snapshot_id']}`.

The layer contains `{summary['synthetic_bus_count']}` synthetic buses, `{summary['synthetic_cable_edge_count']}` synthetic underground cable edges, `{summary['synthetic_transformer_link_count']}` transformer links, and `{summary['asset_placement_count']}` one-PCC asset placements.

Truth boundary: this layer is `{summary['truth_status']}` and every cable route is `{summary['route_truth_status']}`. It is suitable for representative simulation, dashboard exploration, and GNN prototyping. It is not an observed UKPN underground-cable map.

Routing source: `{summary['routing_source']}`. If a local OSM/street-network extract is added later, this phase can replace fallback geometric RNM routing with road-constrained routing while keeping the same output contracts.

Overall status: `{summary['overall_status']}`.
"""
    path.write_text(text, encoding="utf-8")


def _qa_row(check_name: str, passed: bool, observed_value: Any, description: str) -> dict[str, Any]:
    return {
        "check_name": check_name,
        "status": "pass" if passed else "fail",
        "observed_value": str(observed_value),
        "blocking_severity": "hard_gate",
        "owner_module": "synthetic_cables",
        "description": description,
    }


def _bus_kind(node_type: Any) -> str:
    text = str(node_type).lower()
    if "busbar" in text:
        return "busbar"
    if "transform" in text:
        return "transformer_bus"
    if "load" in text or "consumer" in text:
        return "load_bus"
    if "node" in text or "bus" in text:
        return "junction"
    return "other"


def _bus_limitation_flags(row: pd.Series) -> str:
    flags = ["synthetic_bus", "not_observed_ukpn_cable"]
    if str(row.get("uk_voltage_compatibility_status", "")) != "compatible":
        flags.append("voltage_transposition_review")
    return json.dumps(flags, sort_keys=True)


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


def _route_geometry(lat1: Any, lon1: Any, lat2: Any, lon2: Any, salt: str) -> list[list[float]]:
    a = (_to_float(lat1, math.nan), _to_float(lon1, math.nan))
    b = (_to_float(lat2, math.nan), _to_float(lon2, math.nan))
    if not all(math.isfinite(value) for value in [a[0], a[1], b[0], b[1]]):
        return [[0.0, 0.0], [0.0, 0.0]]
    # A small deterministic dog-leg makes the route visibly cable-like without
    # implying a road-constrained route.
    offset = ((_stable_int(salt) % 2000) / 2000.0 - 0.5) * 0.0006
    mid = [(a[0] + b[0]) / 2.0 + offset, (a[1] + b[1]) / 2.0 - offset]
    return [[round(a[0], 7), round(a[1], 7)], [round(mid[0], 7), round(mid[1], 7)], [round(b[0], 7), round(b[1], 7)]]


def _voltage_drop_proxy(r_total: float, x_total: float, nominal_voltage_kv: float) -> float:
    kv = max(float(nominal_voltage_kv), 0.4)
    q_factor = math.tan(math.acos(POWER_FACTOR))
    return float(max((r_total + x_total * q_factor) / max(kv * kv * 1000.0, 1.0), 0.0))


def _select_region_root_bus(region_buses: pd.DataFrame) -> str:
    busbars = region_buses[region_buses["bus_kind"] == "busbar"]
    if not busbars.empty:
        return str(busbars.iloc[0]["synthetic_bus_id"])
    high_voltage = region_buses.sort_values("nominal_voltage_kv", ascending=False)
    return str(high_voltage.iloc[0]["synthetic_bus_id"])


def _gnn_numeric_ok(nodes: pd.DataFrame, edges: pd.DataFrame) -> bool:
    node_columns = ["bus_index", "nominal_voltage_kv", "latitude", "longitude", "asset_attached_count", "confidence"]
    edge_columns = ["route_length_km", "r_total_ohm", "x_total_ohm", "thermal_rating_kva", "voltage_drop_proxy_pu_per_mw", "confidence"]
    for frame, columns in [(nodes, node_columns), (edges, edge_columns)]:
        if frame.empty:
            return False
        values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            return False
    return True


def _source_snapshot_ids(source_meta: dict[str, Any]) -> dict[str, str]:
    return {
        "canonical_snapshot_id": str(source_meta.get("canonical_snapshot_id", "")),
        "graph_snapshot_id": str(source_meta.get("graph_snapshot_id", "")),
        "bridge_snapshot_id": str(source_meta.get("bridge_snapshot_id", "")),
        "topology35_snapshot_id": str(source_meta.get("topology_snapshot_id", "")),
    }


def _display_distance_km(a: tuple[Any, Any], b: tuple[Any, Any]) -> float:
    lat1, lon1 = _to_float(a[0], math.nan), _to_float(a[1], math.nan)
    lat2, lon2 = _to_float(b[0], math.nan), _to_float(b[1], math.nan)
    if not all(math.isfinite(value) for value in [lat1, lon1, lat2, lon2]):
        return 0.0
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return float(2 * r * math.asin(min(math.sqrt(h), 1.0)))


def _positive_or(*values: Any) -> float:
    for value in values:
        parsed = _to_float(value, math.nan)
        if math.isfinite(parsed) and parsed > 0:
            return float(parsed)
    return 0.0


def _bounded(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _stable_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha1("||".join(str(part) for part in parts).encode("utf-8")).hexdigest()[:18]
    return f"{prefix}:{digest}"


def _stable_int(text: str) -> int:
    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:12], 16)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value) or str(value).upper() == "NULL":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: "" if value is None else value)
    return frame


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
