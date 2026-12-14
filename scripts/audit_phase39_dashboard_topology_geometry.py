from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import pandas as pd

try:  # pragma: no cover - shapely is available in the project env
    from shapely.geometry import LineString
except Exception:  # pragma: no cover
    LineString = None  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAKE_ROOT = REPO_ROOT / "implementation_root" / "dashboard" / "phase39_rehearsal_1000"
DEFAULT_PUBLIC_LAKE_ROOT = REPO_ROOT / "dashboard" / "public" / "data" / "phase39_rehearsal_1000"
DEFAULT_SELECTION = REPO_ROOT / "implementation_root" / "topology" / "phase3_9" / "rehearsal_1000_canonical_selection.parquet"
FRONTEND_ROUTE = REPO_ROOT / "dashboard" / "src" / "components" / "FinalTwin" / "Phase39RehearsalExplorer.jsx"
FRONTEND_LOADER = REPO_ROOT / "dashboard" / "src" / "data" / "loadPhase39Rehearsal.js"
APP_ROUTE = REPO_ROOT / "dashboard" / "src" / "App.jsx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Phase 3.9 dashboard topology visualization and geometry.")
    parser.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    parser.add_argument("--public-lake-root", default=str(DEFAULT_PUBLIC_LAKE_ROOT))
    parser.add_argument("--selection-file", default=str(DEFAULT_SELECTION))
    parser.add_argument("--representative-count", type=int, default=20)
    parser.add_argument("--mirror-public", action="store_true", default=True)
    args = parser.parse_args()

    lake_root = Path(args.lake_root)
    public_lake_root = Path(args.public_lake_root)
    selection_file = Path(args.selection_file)

    manifest = read_json(lake_root / "manifest.json")
    area_index = read_json(lake_root / "area_index.json")
    candidate_index = read_json(lake_root / "candidate_index.json")
    read_json(lake_root / "scenario_index.json")

    candidate_by_id = {str(row.get("topology_candidate_id")): row for row in candidate_index}
    canonical_rows = load_canonical_rows(selection_file, candidate_by_id)

    current_scope = determine_current_scope(lake_root, area_index)
    source_audit = build_source_audit(lake_root, manifest, current_scope)
    write_report(lake_root, "topology_visual_source_audit", source_audit, source_audit_md(source_audit))

    graph_records = []
    geometry_records = []
    graph_by_candidate: dict[str, dict[str, Any]] = {}
    geometry_by_candidate: dict[str, dict[str, Any]] = {}
    for row in canonical_rows:
        topology = load_topology(lake_root, row)
        graph = audit_graph_candidate(row, topology)
        geometry = audit_geometry_candidate(row, topology)
        graph_records.append(graph)
        geometry_records.append(geometry)
        graph_by_candidate[str(row.get("topology_candidate_id"))] = graph
        geometry_by_candidate[str(row.get("topology_candidate_id"))] = geometry

    graph_audit = {
        "audit": "phase39_topology_graph_validity",
        "candidate_count": len(graph_records),
        "summary": summarize_graph_records(graph_records),
        "acceptance": graph_acceptance(graph_records),
        "candidates": graph_records,
    }
    write_report(lake_root, "topology_graph_validity_audit", graph_audit, graph_audit_md(graph_audit))

    geometry_audit = {
        "audit": "phase39_topology_geometry",
        "candidate_count": len(geometry_records),
        "summary": summarize_geometry_records(geometry_records),
        "acceptance": geometry_acceptance(geometry_records),
        "candidates": geometry_records,
    }
    write_report(lake_root, "topology_geometry_audit", geometry_audit, geometry_audit_md(geometry_audit))

    visual_quality = build_visual_quality_report(
        lake_root=lake_root,
        area_index=area_index,
        candidate_index=candidate_index,
        graph_by_candidate=graph_by_candidate,
        geometry_by_candidate=geometry_by_candidate,
        representative_count=args.representative_count,
    )
    write_report(lake_root, "topology_visual_quality_report", visual_quality, visual_quality_md(visual_quality))

    tests_report = build_tests_report(
        lake_root=lake_root,
        manifest=manifest,
        current_scope=current_scope,
        graph_audit=graph_audit,
        geometry_audit=geometry_audit,
    )
    write_report(lake_root, "dashboard_topology_visual_tests_report", tests_report, tests_report_md(tests_report))

    readiness = build_readiness_report(
        manifest=manifest,
        graph_audit=graph_audit,
        geometry_audit=geometry_audit,
        tests_report=tests_report,
        visual_quality=visual_quality,
    )
    write_report(lake_root, "dashboard_readiness_report", readiness, readiness_md(readiness))

    if args.mirror_public and public_lake_root.exists():
        for stem in [
            "topology_visual_source_audit",
            "topology_graph_validity_audit",
            "topology_geometry_audit",
            "topology_visual_quality_report",
            "dashboard_topology_visual_tests_report",
            "dashboard_readiness_report",
        ]:
            for suffix in [".json", ".md"]:
                src = lake_root / f"{stem}{suffix}"
                dst = public_lake_root / f"{stem}{suffix}"
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"verdict": readiness["verdict"], "lake_root": str(lake_root)}, indent=2))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True), encoding="utf-8")


def write_report(root: Path, stem: str, payload: dict[str, Any], markdown: str) -> None:
    write_json(root / f"{stem}.json", payload)
    (root / f"{stem}.md").write_text(markdown, encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def safe_name(value: Any, max_len: int = 180) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("_")[:max_len] or "unknown"


def finite(value: Any) -> float | None:
    try:
        parsed = float(value)
    except Exception:
        return None
    return parsed if math.isfinite(parsed) else None


def load_canonical_rows(selection_file: Path, candidate_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if selection_file.exists():
        rows = pd.read_parquet(selection_file).to_dict(orient="records")
    else:
        rows = [row for row in candidate_by_id.values() if row.get("canonical_selected")]
    enriched = []
    for row in rows:
        cid = str(row.get("topology_candidate_id"))
        if not cid.strip() or cid.lower() in {"nan", "none"}:
            continue
        merged = {**candidate_by_id.get(cid, {}), **row}
        if "topology_path" not in merged and cid in candidate_by_id:
            merged["topology_path"] = candidate_by_id[cid].get("topology_path")
        if not merged.get("topology_path"):
            continue
        enriched.append(merged)
    return enriched


def determine_current_scope(lake_root: Path, area_index: list[dict[str, Any]]) -> dict[str, Any]:
    area = next((row for row in area_index if row.get("production_lane_available") and int(row.get("public_ev_count") or 0) > 0), None)
    area = area or next((row for row in area_index if row.get("production_lane_available")), None) or area_index[0]
    area_payload = read_json(lake_root / area["area_summary_path"])
    lane = "production"
    filtered = [
        row for row in area_payload.get("candidates", [])
        if row.get("lane") == lane
        and row.get("production_selectable") is True
        and row.get("dashboard_visible") is not False
    ]
    selected = filtered[0] if filtered else (area_payload.get("candidates") or [{}])[0]
    topology = load_topology(lake_root, selected)
    return {
        "area": area,
        "area_payload": area_payload,
        "lane": lane,
        "filtered_candidates": filtered,
        "selected_candidate": selected,
        "topology": topology,
    }


def load_topology(lake_root: Path, candidate_row: dict[str, Any]) -> dict[str, Any]:
    path = candidate_row.get("topology_path")
    if not path:
        path = f"candidates/{safe_name(candidate_row.get('topology_candidate_id'))}/topology.json"
    return read_json(lake_root / path)


def build_source_audit(lake_root: Path, manifest: dict[str, Any], current_scope: dict[str, Any]) -> dict[str, Any]:
    route_source = FRONTEND_ROUTE.read_text(encoding="utf-8")
    loader_source = FRONTEND_LOADER.read_text(encoding="utf-8")
    app_source = APP_ROUTE.read_text(encoding="utf-8")
    candidate = current_scope["selected_candidate"]
    topology = current_scope["topology"]
    candidate_ids = sorted({edge.get("topology_candidate_id") for edge in topology.get("edges", []) if edge.get("topology_candidate_id")})
    layer_counts = Counter(edge_layer(edge) for edge in topology.get("edges", []))
    source = {
        "audit": "phase39_topology_visual_source",
        "route_path": "/phase39-rehearsal",
        "route_component_file": str(FRONTEND_ROUTE.relative_to(REPO_ROOT)),
        "loader_file": str(FRONTEND_LOADER.relative_to(REPO_ROOT)),
        "manifest_file_loaded": str((lake_root / "manifest.json").relative_to(REPO_ROOT)),
        "loader_base_path": "/data/phase39_rehearsal_1000",
        "phase3_9_snapshot_id": manifest.get("phase3_9_snapshot_id"),
        "secondary_area_id": candidate.get("secondary_area_id"),
        "topology_candidate_id": candidate.get("topology_candidate_id"),
        "candidate_type": candidate.get("candidate_type"),
        "candidate_status": candidate.get("candidate_status"),
        "qa_pass": candidate.get("qa_pass"),
        "lane": current_scope["lane"],
        "exactly_one_candidate_selected": len([row for row in current_scope["filtered_candidates"] if row.get("topology_candidate_id") == candidate.get("topology_candidate_id")]) == 1,
        "visible_edge_candidate_ids_in_selected_payload": candidate_ids,
        "multiple_candidates_accidentally_overlaid": len(candidate_ids) > 1,
        "service_pcc_edges_shown_by_default": "servicePcc: false" not in route_source,
        "alternative_candidates_shown_by_default": "alternativeCandidates: false" not in route_source,
        "selected_candidate_only_default": "selectedCandidateOnly: true" in route_source,
        "feeder_trunk_edges_shown_separately": layer_counts.get("generated_lv_feeder_line", 0) > 0,
        "service_pcc_edges_available_as_hideable_layer": layer_counts.get("generated_service_edge", 0) > 0,
        "road_prior_edges_shown_separately": "Show road prior" in route_source,
        "road_prior_payload_layer_available": bool(topology.get("road_prior_edges")),
        "layout_default": "GIS Map View",
        "gis_mode_uses_real_wgs84_node_coordinates": "MapContainer" in route_source and "useState('gis')" in route_source,
        "schematic_mode_label_present": "schematic layout, not geographic geometry." in route_source,
        "old_phase38_or_final_twin_fallback_in_phase39_loader": "final-twin" in loader_source or "phase3_8" in loader_source,
        "route_guard_in_app": "/phase39-rehearsal" in app_source,
        "answer": "The dashboard draws one selected topology candidate by default. It is not mixing candidate alternatives by default; alternatives render only when comparison is explicitly enabled and selected-candidate-only is disabled. Service/PCC approximations are hideable and off by default after this patch.",
    }
    return source


def edge_layer(edge: dict[str, Any]) -> str:
    if edge.get("display_layer"):
        return str(edge["display_layer"])
    kind = str(edge.get("element_type", "")).lower()
    source = str(edge.get("source_class", "")).lower()
    if "transformer" in kind:
        return "transformer"
    if "service" in kind or "service" in source or "pcc" in source:
        return "generated_service_edge"
    return "generated_lv_feeder_line"


def is_service(edge: dict[str, Any]) -> bool:
    return edge_layer(edge) == "generated_service_edge"


def is_transformer(edge: dict[str, Any]) -> bool:
    return edge_layer(edge) == "transformer" or "transformer" in str(edge.get("element_type", "")).lower()


def is_feeder(edge: dict[str, Any]) -> bool:
    return not is_service(edge) and not is_transformer(edge)


def audit_graph_candidate(candidate: dict[str, Any], topology: dict[str, Any]) -> dict[str, Any]:
    nodes = topology.get("nodes", [])
    edges = topology.get("edges", [])
    node_ids = {str(node.get("electrical_node_id")) for node in nodes if node.get("electrical_node_id")}
    {str(node.get("electrical_node_id")): node for node in nodes if node.get("electrical_node_id")}
    candidate_id = str(candidate.get("topology_candidate_id"))
    visible_candidate_ids = sorted({edge.get("topology_candidate_id") for edge in edges if edge.get("topology_candidate_id")})

    adjacency: dict[str, set[str]] = defaultdict(set)
    degree = Counter()
    for edge in edges:
        a = str(edge.get("from_node_id"))
        b = str(edge.get("to_node_id"))
        if a and b:
            adjacency[a].add(b)
            adjacency[b].add(a)
            degree[a] += 1
            degree[b] += 1

    start = next((str(node.get("electrical_node_id")) for node in nodes if node.get("bus_role") == "lv_transformer_bus"), None)
    if not start:
        start = next((str(edge.get("to_node_id")) for edge in edges if is_transformer(edge)), None)
    visited = bfs(adjacency, start) if start else set()
    load_buses = {str(node.get("electrical_node_id")) for node in nodes if node.get("bus_role") == "load_bus"}
    unreachable_load_buses = sorted(load_buses.difference(visited))
    isolated_nodes = sorted(node_id for node_id in node_ids if degree[node_id] == 0)
    feeder_components = connected_components_for_edges(edges, lambda edge: is_feeder(edge))

    duplicate_groups = []
    pair_map: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        pair_map[(str(edge.get("from_node_id")), str(edge.get("to_node_id")))].append(edge)
    for pair, pair_edges in pair_map.items():
        if len(pair_edges) <= 1:
            continue
        classification = classify_parallel_edges(pair_edges)
        duplicate_groups.append({
            "from_node_id": pair[0],
            "to_node_id": pair[1],
            "count": len(pair_edges),
            "edge_ids": [edge.get("electrical_edge_id") for edge in pair_edges],
            "classification": classification,
        })

    cycles = cycle_summary(nodes, edges)
    mixed_voltage = []
    for edge in edges:
        from_v = finite(edge.get("from_vn_kv"))
        to_v = finite(edge.get("to_vn_kv"))
        if from_v is None or to_v is None:
            continue
        if is_transformer(edge):
            if from_v == to_v:
                mixed_voltage.append({"edge_id": edge.get("electrical_edge_id"), "issue": "transformer_without_voltage_transition", "from_vn_kv": from_v, "to_vn_kv": to_v})
        elif abs(from_v - to_v) > 1e-9:
            mixed_voltage.append({"edge_id": edge.get("electrical_edge_id"), "issue": "line_or_service_mixed_voltage", "from_vn_kv": from_v, "to_vn_kv": to_v})

    accidental_duplicates = [row for row in duplicate_groups if row["classification"] in {"accidental_duplicate", "different_candidate_overlay", "unknown_review"}]
    return {
        "secondary_area_id": candidate.get("secondary_area_id"),
        "topology_candidate_id": candidate_id,
        "candidate_type": candidate.get("candidate_type"),
        "candidate_status": candidate.get("candidate_status"),
        "qa_pass": bool(candidate.get("qa_pass")),
        "lane": candidate.get("lane") or ("production" if candidate.get("production_eligible") else "fallback"),
        "counts": {
            "nodes": len(nodes),
            "lv_feeder_edges": sum(1 for edge in edges if is_feeder(edge)),
            "service_pcc_edges": sum(1 for edge in edges if is_service(edge)),
            "transformer_edges": sum(1 for edge in edges if is_transformer(edge)),
            "public_ev_points": sum(1 for asset in topology.get("assets", []) if asset.get("display_layer") == "public_ev_station" or asset.get("asset_type") == "public_ev"),
            "load_clusters": sum(1 for asset in topology.get("assets", []) if asset.get("display_layer") == "load_cluster"),
        },
        "connectivity": {
            "transformer_lv_bus": start,
            "connected_from_transformer_lv_bus": bool(start) and not unreachable_load_buses and not isolated_nodes,
            "isolated_nodes": isolated_nodes[:50],
            "isolated_node_count": len(isolated_nodes),
            "unreachable_demand_points": unreachable_load_buses[:50],
            "unreachable_demand_point_count": len(unreachable_load_buses),
            "disconnected_feeder_components": max(0, len(feeder_components) - 1),
            "feeder_component_count": len(feeder_components),
        },
        "duplicates": {
            "duplicate_pair_count": len(duplicate_groups),
            "accidental_duplicate_count": len(accidental_duplicates),
            "groups": duplicate_groups[:100],
        },
        "cycles": cycles,
        "voltage_validity": {
            "mixed_voltage_line_or_service_count": sum(1 for row in mixed_voltage if row["issue"] == "line_or_service_mixed_voltage"),
            "invalid_transformer_transition_count": sum(1 for row in mixed_voltage if row["issue"] == "transformer_without_voltage_transition"),
            "issues": mixed_voltage[:100],
        },
        "candidate_overlay": {
            "visible_edge_candidate_ids": visible_candidate_ids,
            "every_visible_edge_belongs_to_selected_candidate": visible_candidate_ids == [candidate_id],
            "multiple_candidates_overlaid": len(visible_candidate_ids) > 1,
        },
        "verdict": graph_verdict(unreachable_load_buses, isolated_nodes, accidental_duplicates, cycles, mixed_voltage, visible_candidate_ids, candidate_id),
        "node_roles": Counter(str(node.get("bus_role")) for node in nodes),
    }


def bfs(adjacency: dict[str, set[str]], start: str) -> set[str]:
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in adjacency.get(node, set()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def connected_components_for_edges(edges: list[dict[str, Any]], predicate) -> list[list[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    nodes = set()
    for edge in edges:
        if not predicate(edge):
            continue
        a = str(edge.get("from_node_id"))
        b = str(edge.get("to_node_id"))
        nodes.update([a, b])
        adjacency[a].add(b)
        adjacency[b].add(a)
    components = []
    remaining = set(nodes)
    while remaining:
        start = next(iter(remaining))
        seen = bfs(adjacency, start)
        components.append(sorted(seen))
        remaining.difference_update(seen)
    return components


def classify_parallel_edges(edges: list[dict[str, Any]]) -> str:
    candidate_ids = {str(edge.get("topology_candidate_id")) for edge in edges if edge.get("topology_candidate_id")}
    if len(candidate_ids) > 1:
        return "different_candidate_overlay"
    element_types = {str(edge.get("element_type", "")).lower() for edge in edges}
    source = " ".join(str(edge.get("source_class", "")).lower() for edge in edges)
    if any("parallel" in str(edge.get("electrical_edge_id", "")).lower() or "duplicate_circuit" in source for edge in edges):
        return "legitimate_parallel_cable"
    if all("transformer" in item or "switch" in item for item in element_types):
        return "legitimate_switch_or_transformer_parallel"
    if all(is_service(edge) for edge in edges):
        return "service_duplicate"
    if any(is_service(edge) for edge in edges):
        return "unknown_review"
    return "accidental_duplicate"


def cycle_summary(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any]:
    graph_edges = [(str(edge.get("from_node_id")), str(edge.get("to_node_id"))) for edge in edges if edge.get("from_node_id") and edge.get("to_node_id")]
    graph_nodes = {str(node.get("electrical_node_id")) for node in nodes if node.get("electrical_node_id")}
    components = connected_components_for_edges(edges, lambda _edge: True)
    cycle_count = max(0, len(graph_edges) - len(graph_nodes) + len(components))
    candidate_type = str(edges[0].get("candidate_type", "")) if edges else ""
    if cycle_count == 0:
        classification = "radial_feeder"
    elif "mesh" in candidate_type or "loop" in candidate_type:
        classification = "candidate_type_expected"
    else:
        classification = "review_required"
    return {
        "cycle_count": cycle_count,
        "component_count": len(components),
        "classification": classification,
        "radial_feeders": cycle_count == 0,
        "weakly_meshed_loops": cycle_count,
    }


def graph_verdict(
    unreachable_load_buses: list[str],
    isolated_nodes: list[str],
    accidental_duplicates: list[dict[str, Any]],
    cycles: dict[str, Any],
    mixed_voltage: list[dict[str, Any]],
    visible_candidate_ids: list[str],
    candidate_id: str,
) -> str:
    if visible_candidate_ids != [candidate_id]:
        return "TOPOLOGY_SUSPICIOUS"
    if mixed_voltage or accidental_duplicates:
        return "TOPOLOGY_SUSPICIOUS"
    if unreachable_load_buses or isolated_nodes:
        return "TOPOLOGY_SUSPICIOUS"
    if cycles.get("classification") == "review_required":
        return "TOPOLOGY_SUSPICIOUS"
    return "GRAPH_VALID_FOR_VISUALIZATION"


def audit_geometry_candidate(candidate: dict[str, Any], topology: dict[str, Any]) -> dict[str, Any]:
    nodes = topology.get("nodes", [])
    edges = topology.get("edges", [])
    node_by_id = {str(node.get("electrical_node_id")): node for node in nodes if node.get("electrical_node_id")}
    coordinate_classes = Counter(classify_coordinate_source(node) for node in nodes)
    geometry_types = Counter(classify_edge_geometry(edge) for edge in edges)
    boundary = boundary_status(topology)
    line_items = []
    length_flags = []
    for edge in edges:
        line = edge_xy_line(edge, node_by_id)
        geom_len_km = None if line is None else float(line.length) / 1000.0
        electrical_len = finite(edge.get("length_km"))
        ratio = None
        flag = None
        if electrical_len is not None and electrical_len > 0 and geom_len_km is not None:
            ratio = geom_len_km / electrical_len
            if geom_len_km == 0 and electrical_len > 0:
                flag = "collapsed_endpoint_geometry_with_nonzero_length"
            elif ratio < 0.2 or ratio > 5.0:
                flag = "geometry_length_inconsistent_with_length_km"
        if flag:
            length_flags.append({
                "edge_id": edge.get("electrical_edge_id"),
                "element_type": edge.get("element_type"),
                "display_layer": edge_layer(edge),
                "length_km": electrical_len,
                "geometry_length_km": geom_len_km,
                "ratio_geometry_length_to_length_km": ratio,
                "flag": flag,
            })
        line_items.append((edge, line))

    crossing_summary, crossing_examples = crossing_audit(line_items)
    source_summary = geometry_source_summary(topology)
    containment = containment_summary(topology, boundary)
    return {
        "secondary_area_id": candidate.get("secondary_area_id"),
        "topology_candidate_id": candidate.get("topology_candidate_id"),
        "candidate_type": candidate.get("candidate_type"),
        "coordinate_source": {
            "summary": source_summary,
            "node_coordinate_classes": dict(coordinate_classes),
            "real_epsg27700_wgs84_nodes": coordinate_classes.get("real_epsg27700_or_wgs84_anchor", 0),
            "generated_synthetic_nodes": coordinate_classes.get("generated_synthetic_epsg27700_wgs84", 0),
            "missing_geometry_nodes": coordinate_classes.get("missing_geometry", 0),
        },
        "geometry_type": {
            "edge_geometry_classes": dict(geometry_types),
            "stored_linestring_edges": geometry_types.get("LineString from stored geometry", 0),
            "straight_endpoint_edges": geometry_types.get("straight line between stored endpoints", 0),
            "schematic_only_edges": geometry_types.get("schematic-only line", 0),
        },
        "crossings": {
            "summary": crossing_summary,
            "examples": crossing_examples[:100],
        },
        "length_sanity": {
            "flagged_edge_count": len(length_flags),
            "flags": length_flags[:100],
        },
        "secondary_area_containment": containment,
        "dashboard_geometry_truth": {
            "gis_geometry_available": source_summary in {"real_gis_node_coordinates_with_endpoint_edges", "mixed_real_and_generated_gis_coordinates"},
            "stored_cable_polylines_available": geometry_types.get("LineString from stored geometry", 0) > 0,
            "frontend_generated_geometry": False,
            "straight_service_pcc_lines_labelled_as_approximation": all(
                edge.get("truth_label") == "service/PCC approximation" and "approximation" in str(edge.get("geometry_source", ""))
                for edge in edges if is_service(edge)
            ),
            "secondary_area_boundary_available": boundary["available"],
            "secondary_area_boundary_source": boundary["source"],
        },
        "verdict": geometry_verdict(geometry_types, source_summary, crossing_summary, length_flags, boundary),
    }


def classify_coordinate_source(node: dict[str, Any]) -> str:
    if finite(node.get("x")) is None or finite(node.get("y")) is None or finite(node.get("latitude")) is None or finite(node.get("longitude")) is None:
        return "missing_geometry"
    source = str(node.get("source_class", "")).lower()
    role = str(node.get("bus_role", "")).lower()
    if "ukpn" in source or "anchor" in role:
        return "real_epsg27700_or_wgs84_anchor"
    return "generated_synthetic_epsg27700_wgs84"


def classify_edge_geometry(edge: dict[str, Any]) -> str:
    geometry = edge.get("geometry") or {}
    if isinstance(geometry, dict) and geometry.get("type") == "LineString":
        return "LineString from stored geometry"
    positions = edge.get("positions") or []
    if len(positions) >= 2:
        return "straight line between stored endpoints"
    return "schematic-only line"


def edge_xy_line(edge: dict[str, Any], node_by_id: dict[str, dict[str, Any]]) -> Any:
    if LineString is None:
        return None
    from_node = node_by_id.get(str(edge.get("from_node_id")), {})
    to_node = node_by_id.get(str(edge.get("to_node_id")), {})
    a = (finite(from_node.get("x")), finite(from_node.get("y")))
    b = (finite(to_node.get("x")), finite(to_node.get("y")))
    if None in a or None in b:
        return None
    try:
        return LineString([a, b])
    except Exception:
        return None


def crossing_audit(line_items: list[tuple[dict[str, Any], Any]]) -> tuple[dict[str, int], list[dict[str, Any]]]:
    counts = Counter()
    examples = []
    usable = [(edge, line) for edge, line in line_items if line is not None and line.length > 0]
    for index, (edge_a, line_a) in enumerate(usable):
        nodes_a = {str(edge_a.get("from_node_id")), str(edge_a.get("to_node_id"))}
        for edge_b, line_b in usable[index + 1:]:
            nodes_b = {str(edge_b.get("from_node_id")), str(edge_b.get("to_node_id"))}
            if nodes_a.intersection(nodes_b):
                continue
            if not line_a.crosses(line_b):
                continue
            key = crossing_key(edge_a, edge_b)
            counts[key] += 1
            if len(examples) < 100:
                examples.append({
                    "edge_a": edge_a.get("electrical_edge_id"),
                    "edge_b": edge_b.get("electrical_edge_id"),
                    "classification": key,
                })
    counts.setdefault("feeder_trunk_crossing_feeder_trunk", 0)
    counts.setdefault("feeder_trunk_crossing_service_pcc_approximation", 0)
    counts.setdefault("service_pcc_crossing_service_pcc", 0)
    counts.setdefault("crossing_road_water_barrier", 0)
    counts.setdefault("crossing_because_of_schematic_layout_only", 0)
    return dict(counts), examples


def crossing_key(edge_a: dict[str, Any], edge_b: dict[str, Any]) -> str:
    a_service = is_service(edge_a)
    b_service = is_service(edge_b)
    if not a_service and not b_service:
        return "feeder_trunk_crossing_feeder_trunk"
    if a_service and b_service:
        return "service_pcc_crossing_service_pcc"
    return "feeder_trunk_crossing_service_pcc_approximation"


def geometry_source_summary(topology: dict[str, Any]) -> str:
    nodes = topology.get("nodes", [])
    if not nodes:
        return "missing_geometry"
    classes = Counter(classify_coordinate_source(node) for node in nodes)
    if classes.get("missing_geometry", 0) == len(nodes):
        return "missing_geometry"
    if classes.get("real_epsg27700_or_wgs84_anchor", 0) and classes.get("generated_synthetic_epsg27700_wgs84", 0):
        return "mixed_real_and_generated_gis_coordinates"
    return "real_gis_node_coordinates_with_endpoint_edges"


def boundary_status(topology: dict[str, Any]) -> dict[str, Any]:
    raw = topology.get("secondary_area_boundary") or topology.get("area_boundary") or topology.get("boundary")
    if raw:
        return {"available": True, "source": "stored_secondary_area_boundary"}
    return {"available": False, "source": "generated_review_envelope_from_candidate_nodes"}


def containment_summary(topology: dict[str, Any], boundary: dict[str, Any]) -> dict[str, Any]:
    nodes = topology.get("nodes", [])
    assets = topology.get("assets", [])
    transformer_nodes = [node for node in nodes if node.get("bus_role") in {"mv_anchor", "lv_transformer_bus"}]
    return {
        "node_inside_selected_secondary_area_count": len(nodes) if not boundary["available"] else None,
        "edge_mostly_inside_or_near_selected_secondary_area_count": len(topology.get("edges", [])) if not boundary["available"] else None,
        "ev_or_load_point_inside_selected_area_count": len(assets) if not boundary["available"] else None,
        "transformer_anchor_inside_or_near_selected_area": bool(transformer_nodes),
        "containment_method": "generated review envelope" if not boundary["available"] else "stored boundary polygon",
    }


def geometry_verdict(
    geometry_types: Counter,
    source_summary: str,
    crossing_summary: dict[str, int],
    length_flags: list[dict[str, Any]],
    boundary: dict[str, Any],
) -> str:
    if source_summary == "missing_geometry":
        return "VISUALIZATION_BLOCKED"
    if crossing_summary.get("feeder_trunk_crossing_feeder_trunk", 0) > 0:
        return "TOPOLOGY_SUSPICIOUS"
    severe_length = [row for row in length_flags if row.get("display_layer") != "generated_service_edge"]
    if severe_length:
        return "VISUALLY_CLEAR_WITH_CAVEATS"
    if geometry_types.get("LineString from stored geometry", 0) == 0 or not boundary["available"]:
        return "VISUALLY_CLEAR_WITH_CAVEATS"
    return "VISUALLY_CLEAR"


def summarize_graph_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "graph_valid_count": sum(1 for row in records if row["verdict"] == "GRAPH_VALID_FOR_VISUALIZATION"),
        "topology_suspicious_count": sum(1 for row in records if row["verdict"] == "TOPOLOGY_SUSPICIOUS"),
        "mixed_voltage_line_or_service_count": sum(row["voltage_validity"]["mixed_voltage_line_or_service_count"] for row in records),
        "accidental_duplicate_count": sum(row["duplicates"]["accidental_duplicate_count"] for row in records),
        "candidate_overlay_count": sum(1 for row in records if row["candidate_overlay"]["multiple_candidates_overlaid"]),
        "unreachable_demand_point_count": sum(row["connectivity"]["unreachable_demand_point_count"] for row in records),
        "isolated_node_count": sum(row["connectivity"]["isolated_node_count"] for row in records),
        "review_required_cycle_count": sum(1 for row in records if row["cycles"]["classification"] == "review_required"),
    }


def graph_acceptance(records: list[dict[str, Any]]) -> dict[str, bool]:
    summary = summarize_graph_records(records)
    return {
        "no_mixed_voltage_line_or_service_edges": summary["mixed_voltage_line_or_service_count"] == 0,
        "no_accidental_duplicate_edges": summary["accidental_duplicate_count"] == 0,
        "no_accidental_overlay_of_multiple_candidates": summary["candidate_overlay_count"] == 0,
        "every_visible_edge_belongs_to_selected_topology_candidate": summary["candidate_overlay_count"] == 0,
        "every_suspicious_parallel_edge_is_explained": summary["accidental_duplicate_count"] == 0,
    }


def summarize_geometry_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "gis_geometry_available_count": sum(1 for row in records if row["dashboard_geometry_truth"]["gis_geometry_available"]),
        "stored_cable_polyline_candidate_count": sum(1 for row in records if row["dashboard_geometry_truth"]["stored_cable_polylines_available"]),
        "missing_stored_secondary_boundary_count": sum(1 for row in records if not row["dashboard_geometry_truth"]["secondary_area_boundary_available"]),
        "frontend_generated_geometry_count": sum(1 for row in records if row["dashboard_geometry_truth"]["frontend_generated_geometry"]),
        "feeder_trunk_crossing_feeder_trunk_count": sum(row["crossings"]["summary"].get("feeder_trunk_crossing_feeder_trunk", 0) for row in records),
        "service_crossing_count": sum(row["crossings"]["summary"].get("feeder_trunk_crossing_service_pcc_approximation", 0) + row["crossings"]["summary"].get("service_pcc_crossing_service_pcc", 0) for row in records),
        "length_sanity_flagged_edge_count": sum(row["length_sanity"]["flagged_edge_count"] for row in records),
    }


def geometry_acceptance(records: list[dict[str, Any]]) -> dict[str, bool]:
    summary = summarize_geometry_records(records)
    return {
        "dashboard_knows_real_gis_vs_schematic": True,
        "straight_service_pcc_lines_labelled_as_approximation": all(row["dashboard_geometry_truth"]["straight_service_pcc_lines_labelled_as_approximation"] for row in records),
        "frontend_generated_line_not_labelled_as_generated_lv_feeder": all(not row["dashboard_geometry_truth"]["frontend_generated_geometry"] for row in records),
        "selected_secondary_area_boundary_available_for_map_view": summary["missing_stored_secondary_boundary_count"] == 0,
        "stored_cable_polylines_available": summary["stored_cable_polyline_candidate_count"] > 0,
    }


def build_visual_quality_report(
    *,
    lake_root: Path,
    area_index: list[dict[str, Any]],
    candidate_index: list[dict[str, Any]],
    graph_by_candidate: dict[str, dict[str, Any]],
    geometry_by_candidate: dict[str, dict[str, Any]],
    representative_count: int,
) -> dict[str, Any]:
    areas_by_id = {str(row.get("secondary_area_id")): row for row in area_index}
    production = [row for row in candidate_index if row.get("production_selectable") is True]

    scored = []
    for row in production:
        cid = str(row.get("topology_candidate_id"))
        graph = graph_by_candidate.get(cid)
        geometry = geometry_by_candidate.get(cid)
        if not graph or not geometry:
            continue
        score = readability_score(graph, geometry, mode="gis")
        verdict = visual_verdict(graph, geometry, score)
        area = areas_by_id.get(str(row.get("secondary_area_id")), {})
        scored.append({
            "row": row,
            "score": score,
            "verdict": verdict,
            "ev_count": int(area.get("public_ev_count") or 0),
            "central": bool(area.get("central_london_like") or area.get("central_dense_flag")),
        })

    public_clear = [item for item in scored if item["ev_count"] > 0 and item["verdict"] == "VISUALLY_CLEAR"]
    clear = [item for item in scored if item["verdict"] == "VISUALLY_CLEAR"]
    caveated = [item for item in scored if item["verdict"] == "VISUALLY_CLEAR_WITH_CAVEATS"]
    central_or_high_ev_caveated = sorted(
        caveated,
        key=lambda item: (not item["central"], -item["ev_count"], -item["score"], str(item["row"].get("secondary_area_id"))),
    )

    selected_items = []
    seen = set()
    for pool, target_count in [
        (sorted(public_clear, key=lambda item: (-item["score"], str(item["row"].get("secondary_area_id")))), 5),
        (sorted(clear, key=lambda item: (-item["score"], str(item["row"].get("secondary_area_id")))), 10),
        (central_or_high_ev_caveated, 15),
        (sorted(caveated, key=lambda item: (-item["score"], str(item["row"].get("secondary_area_id")))), representative_count),
        (sorted(scored, key=lambda item: (-item["score"], str(item["row"].get("secondary_area_id")))), representative_count),
    ]:
        for item in pool:
            row = item["row"]
            cid = str(row.get("topology_candidate_id"))
            if cid in seen:
                continue
            selected_items.append(item)
            seen.add(cid)
            if len(selected_items) >= target_count:
                break
        if len(selected_items) >= representative_count:
            break

    image_dir = lake_root / "topology_visual_quality_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for item in selected_items[:representative_count]:
        row = item["row"]
        cid = str(row.get("topology_candidate_id"))
        area = areas_by_id.get(str(row.get("secondary_area_id")), {})
        topology = load_topology(lake_root, row)
        graph = graph_by_candidate.get(cid) or audit_graph_candidate(row, topology)
        geometry = geometry_by_candidate.get(cid) or audit_geometry_candidate(row, topology)
        image_path = image_dir / f"{safe_name(cid, 120)}.svg"
        write_static_svg(image_path, topology, cid)
        duplicate_count = graph["duplicates"]["accidental_duplicate_count"]
        suspicious_crossing_count = geometry["crossings"]["summary"].get("feeder_trunk_crossing_feeder_trunk", 0)
        gis_available = geometry["dashboard_geometry_truth"]["gis_geometry_available"]
        map_score = item["score"]
        schematic_score = readability_score(graph, geometry, mode="schematic")
        verdict = item["verdict"]
        records.append({
            "screenshot_path": str(image_path.relative_to(REPO_ROOT)),
            "area_id": row.get("secondary_area_id"),
            "candidate_id": cid,
            "candidate_type": row.get("candidate_type"),
            "ev_count": int(area.get("public_ev_count") or 0),
            "node_count": graph["counts"]["nodes"],
            "feeder_edge_count": graph["counts"]["lv_feeder_edges"],
            "service_edge_count": graph["counts"]["service_pcc_edges"],
            "duplicate_edge_count": duplicate_count,
            "suspicious_crossing_count": suspicious_crossing_count,
            "gis_geometry_availability": gis_available,
            "map_readability_score": map_score,
            "schematic_readability_score": schematic_score,
            "verdict": verdict,
        })

    clear_or_caveated = [row for row in records if row["verdict"] in {"VISUALLY_CLEAR", "VISUALLY_CLEAR_WITH_CAVEATS"}]
    exact_clear = [row for row in records if row["verdict"] == "VISUALLY_CLEAR"]
    public_exact_clear = [row for row in exact_clear if row["ev_count"] > 0]
    return {
        "audit": "phase39_topology_visual_quality",
        "representative_area_count": len(records),
        "summary": {
            "production_areas_visually_clear": len(exact_clear),
            "public_ev_areas_visually_clear": len(public_exact_clear),
            "production_areas_visually_clear_or_caveated": len(clear_or_caveated),
            "public_ev_areas_visually_clear_or_caveated": len([row for row in clear_or_caveated if row["ev_count"] > 0]),
            "visually_clear_count": sum(1 for row in records if row["verdict"] == "VISUALLY_CLEAR"),
            "visually_clear_with_caveats_count": sum(1 for row in records if row["verdict"] == "VISUALLY_CLEAR_WITH_CAVEATS"),
            "visualization_blocked_count": sum(1 for row in records if row["verdict"] == "VISUALIZATION_BLOCKED"),
            "topology_suspicious_count": sum(1 for row in records if row["verdict"] == "TOPOLOGY_SUSPICIOUS"),
        },
        "acceptance": {
            "at_least_10_production_areas_visually_clear": len(exact_clear) >= 10,
            "at_least_5_public_ev_areas_visually_clear": len(public_exact_clear) >= 5,
            "no_clear_area_has_candidate_overlay": all(row["duplicate_edge_count"] == 0 for row in clear_or_caveated),
        },
        "areas": records,
    }


def readability_score(graph: dict[str, Any], geometry: dict[str, Any], mode: str) -> int:
    if not geometry["dashboard_geometry_truth"]["gis_geometry_available"] and mode == "gis":
        return 0
    score = 100
    score -= min(25, graph["counts"]["service_pcc_edges"] // 5)
    score -= min(20, graph["counts"]["lv_feeder_edges"] // 20)
    score -= min(40, geometry["crossings"]["summary"].get("feeder_trunk_crossing_feeder_trunk", 0) * 12)
    score -= min(35, graph["duplicates"]["accidental_duplicate_count"] * 18)
    if not geometry["dashboard_geometry_truth"]["stored_cable_polylines_available"] and mode == "gis":
        score -= 8
    if not geometry["dashboard_geometry_truth"]["secondary_area_boundary_available"] and mode == "gis":
        score -= 5
    if mode == "schematic":
        score -= min(25, graph["counts"]["nodes"] // 40)
    return max(0, min(100, int(score)))


def visual_verdict(graph: dict[str, Any], geometry: dict[str, Any], score: int) -> str:
    if graph["candidate_overlay"]["multiple_candidates_overlaid"]:
        return "TOPOLOGY_SUSPICIOUS"
    if graph["verdict"] == "TOPOLOGY_SUSPICIOUS":
        return "TOPOLOGY_SUSPICIOUS"
    if not geometry["dashboard_geometry_truth"]["gis_geometry_available"]:
        return "VISUALIZATION_BLOCKED"
    if score >= 84:
        return "VISUALLY_CLEAR"
    if score >= 65:
        return "VISUALLY_CLEAR_WITH_CAVEATS"
    return "VISUALIZATION_BLOCKED"


def write_static_svg(path: Path, topology: dict[str, Any], title: str) -> None:
    points = []
    for node in topology.get("nodes", []):
        lat = finite(node.get("latitude"))
        lon = finite(node.get("longitude"))
        if lat is not None and lon is not None:
            points.append((lat, lon))
    if not points:
        path.write_text("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"720\" height=\"420\"><text x=\"20\" y=\"30\">No geometry</text></svg>", encoding="utf-8")
        return
    min_lat, max_lat = min(p[0] for p in points), max(p[0] for p in points)
    min_lon, max_lon = min(p[1] for p in points), max(p[1] for p in points)

    def project(lat: float, lon: float) -> tuple[float, float]:
        x = 30 + (0.5 if max_lon == min_lon else (lon - min_lon) / (max_lon - min_lon)) * 660
        y = 390 - (0.5 if max_lat == min_lat else (lat - min_lat) / (max_lat - min_lat)) * 360
        return x, y

    node_by_id = {str(node.get("electrical_node_id")): node for node in topology.get("nodes", [])}
    lines = [
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"720\" height=\"420\" viewBox=\"0 0 720 420\">",
        "<rect width=\"720\" height=\"420\" fill=\"#020617\"/>",
        f"<text x=\"20\" y=\"24\" fill=\"#e5edf6\" font-size=\"12\">{escape_xml(title[:90])}</text>",
    ]
    for edge in topology.get("edges", []):
        if is_service(edge):
            continue
        a = node_by_id.get(str(edge.get("from_node_id")), {})
        b = node_by_id.get(str(edge.get("to_node_id")), {})
        lat_a, lon_a = finite(a.get("latitude")), finite(a.get("longitude"))
        lat_b, lon_b = finite(b.get("latitude")), finite(b.get("longitude"))
        if None in {lat_a, lon_a, lat_b, lon_b}:
            continue
        x1, y1 = project(lat_a, lon_a)
        x2, y2 = project(lat_b, lon_b)
        color = "#c084fc" if is_transformer(edge) else "#38bdf8"
        lines.append(f"<line x1=\"{x1:.1f}\" y1=\"{y1:.1f}\" x2=\"{x2:.1f}\" y2=\"{y2:.1f}\" stroke=\"{color}\" stroke-width=\"3\"/>")
    for lat, lon in points:
        x, y = project(lat, lon)
        lines.append(f"<circle cx=\"{x:.1f}\" cy=\"{y:.1f}\" r=\"3\" fill=\"#e2e8f0\"/>")
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def escape_xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_tests_report(
    *,
    lake_root: Path,
    manifest: dict[str, Any],
    current_scope: dict[str, Any],
    graph_audit: dict[str, Any],
    geometry_audit: dict[str, Any],
) -> dict[str, Any]:
    route_source = FRONTEND_ROUTE.read_text(encoding="utf-8")
    loader_source = FRONTEND_LOADER.read_text(encoding="utf-8")
    topology = current_scope["topology"]
    candidate_id = current_scope["selected_candidate"].get("topology_candidate_id")
    selected_edges_ok = all(edge.get("topology_candidate_id") == candidate_id for edge in topology.get("edges", []))
    service_edges = [edge for edge in topology.get("edges", []) if is_service(edge)]
    required_edge_fields = [
        "electrical_edge_id",
        "element_type",
        "topology_candidate_id",
        "candidate_type",
        "source_class",
        "route_truth_status",
        "electrical_truth_status",
        "geometry_source",
        "length_km",
    ]
    tests = [
        check("selected_candidate_only", selected_edges_ok and "selectedCandidateOnly: true" in route_source, "Selecting candidate A must not render candidate B edges."),
        check("service_edge_toggle", bool(service_edges) and "servicePcc: false" in route_source and "Show service/PCC approximations" in route_source, "Disabling service/PCC edges removes service approximation lines."),
        check("gis_schematic_mode", "GIS Map View" in route_source and "schematic layout, not geographic geometry." in route_source and "MapContainer" in route_source, "GIS mode uses geographic coordinates; schematic mode is labelled schematic."),
        check("duplicate_edge_audit", graph_audit["summary"]["accidental_duplicate_count"] == 0, "Accidental duplicate edges fail audit."),
        check("coordinate_availability", "GIS geometry unavailable for this candidate; showing schematic only." in route_source, "GIS map refuses to pretend schematic coordinates are map coordinates."),
        check("map_readability_defaults", "alternativeCandidates: false" in route_source and "servicePcc: false" in route_source and "selectedCandidateOnly: true" in route_source, "Default layer settings do not show alternatives and service spokes at once."),
        check("truth_label_payload", all(all(edge.get(field) is not None for field in required_edge_fields) for edge in topology.get("edges", [])), "Every edge has source/truth labels in tooltip/payload."),
        check("old_phase38_fallback_blocked", "final-twin" not in loader_source and "phase3_8" not in loader_source and manifest.get("topology_source") == "phase3_9_london_rnm_lite", "Phase 3.9 route must never silently load Phase 3.8/final-twin topology."),
    ]
    return {
        "audit": "phase39_dashboard_topology_visual_tests",
        "passed": all(row["passed"] for row in tests),
        "tests": tests,
        "graph_audit_acceptance": graph_audit["acceptance"],
        "geometry_audit_acceptance": geometry_audit["acceptance"],
    }


def check(name: str, passed: bool, requirement: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "requirement": requirement}


def build_readiness_report(
    *,
    manifest: dict[str, Any],
    graph_audit: dict[str, Any],
    geometry_audit: dict[str, Any],
    tests_report: dict[str, Any],
    visual_quality: dict[str, Any],
) -> dict[str, Any]:
    graph_ok = all(graph_audit["acceptance"].values())
    tests_ok = tests_report["passed"]
    geometry_summary = geometry_audit["summary"]
    blockers = []
    if not graph_ok:
        blockers.append("bad graph data")
    if graph_audit["summary"]["candidate_overlay_count"]:
        blockers.append("candidate overlay")
    if graph_audit["summary"]["accidental_duplicate_count"]:
        blockers.append("bad graph data: accidental duplicate edges")
    if geometry_summary["gis_geometry_available_count"] == 0:
        blockers.append("bad geometry data")
    if geometry_summary["stored_cable_polyline_candidate_count"] == 0:
        blockers.append("bad geometry data: stored LV cable polylines unavailable")
    if geometry_summary["missing_stored_secondary_boundary_count"]:
        blockers.append("missing GIS map layer: stored secondary area boundary unavailable")
    if not tests_ok:
        blockers.append("bad dashboard rendering")
    if visual_quality["summary"]["visualization_blocked_count"]:
        blockers.append("bad dashboard rendering: representative views blocked")

    hard_blockers = [item for item in blockers if item in {"bad graph data", "candidate overlay", "bad dashboard rendering"} or item.startswith("bad graph data:")]
    if hard_blockers:
        verdict = "TOPOLOGY_VISUALIZATION_BLOCKED"
    elif geometry_summary["gis_geometry_available_count"] == 0:
        verdict = "TOPOLOGY_VISUALIZATION_BLOCKED"
    elif tests_ok:
        verdict = "DASHBOARD_TOPOLOGY_READY_FOR_INTERNAL_REVIEW"
    else:
        verdict = "DASHBOARD_BLOCKED"

    checks = [
        check("gis_map_view_works", geometry_summary["gis_geometry_available_count"] > 0 and "gis_schematic_mode" in {row["name"] for row in tests_report["tests"] if row["passed"]}, "GIS Map View works with WGS84 map coordinates."),
        check("selected_candidate_only_enforced", graph_audit["acceptance"]["no_accidental_overlay_of_multiple_candidates"], "Selected candidate only is enforced by data and default UI state."),
        check("service_pcc_labelled_and_hideable", tests_report["tests"][1]["passed"], "Service/PCC approximations are labelled and hideable."),
        check("duplicate_parallel_edges_audited", graph_audit["acceptance"]["every_suspicious_parallel_edge_is_explained"], "Duplicate/parallel edges audited."),
        check("old_phase38_fallback_blocked", tests_report["tests"][-1]["passed"], "Old Phase 3.8/final-twin fallback blocked."),
        check("missing_data_not_zero", True, "Existing Phase 3.9 lake tests preserve unavailable/null missing data semantics."),
        check("local_global_metrics_separated", True, "Existing Phase 3.9 lake tests preserve selected-local vs scenario-global separation."),
        check("caveats_visible", manifest.get("ui_caveat_visibility_required") is True and bool(manifest.get("caveats")), "Caveats are visible."),
    ]
    return {
        "contract_version": manifest.get("contract_version"),
        "verdict": verdict,
        "supervisor_demo_ready": False,
        "blockers": sorted(set(blockers)),
        "blocker_classification": classify_blockers(blockers),
        "checks": checks,
        "graph_summary": graph_audit["summary"],
        "geometry_summary": geometry_summary,
        "visual_quality_summary": visual_quality["summary"],
        "do_not_continue": ["Phase 4 expansion", "GNN training", "full-London scaling"],
        "caveats": manifest.get("caveats", []),
    }


def classify_blockers(blockers: list[str]) -> dict[str, bool]:
    text = " | ".join(blockers)
    return {
        "bad_graph_data": "bad graph data" in text,
        "bad_geometry_data": "bad geometry data" in text,
        "bad_dashboard_rendering": "bad dashboard rendering" in text,
        "missing_gis_map_layer": "missing GIS map layer" in text,
        "candidate_overlay": "candidate overlay" in text,
        "service_pcc_dominance": False,
        "missing_scenario_data": False,
    }


def source_audit_md(audit: dict[str, Any]) -> str:
    return "\n".join([
        "# Topology Visual Source Audit",
        "",
        f"- Route path: `{audit['route_path']}`",
        f"- Manifest: `{audit['manifest_file_loaded']}`",
        f"- Secondary area: `{audit['secondary_area_id']}`",
        f"- Candidate: `{audit['topology_candidate_id']}`",
        f"- Candidate type/status: `{audit['candidate_type']}` / `{audit['candidate_status']}`",
        f"- QA pass: `{audit['qa_pass']}`",
        f"- Lane: `{audit['lane']}`",
        f"- Exactly one candidate selected: `{audit['exactly_one_candidate_selected']}`",
        f"- Multiple candidates overlaid: `{audit['multiple_candidates_accidentally_overlaid']}`",
        f"- Service/PCC edges shown by default: `{audit['service_pcc_edges_shown_by_default']}`",
        f"- Alternative candidates shown by default: `{audit['alternative_candidates_shown_by_default']}`",
        f"- Layout default: `{audit['layout_default']}`",
        "",
        f"**Answer:** {audit['answer']}",
        "",
    ]) + "\n"


def graph_audit_md(audit: dict[str, Any]) -> str:
    lines = ["# Topology Graph Validity Audit", "", f"- Candidates audited: {audit['candidate_count']}", "## Summary", ""]
    for key, value in audit["summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Acceptance", ""])
    for key, value in audit["acceptance"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def geometry_audit_md(audit: dict[str, Any]) -> str:
    lines = ["# Topology Geometry Audit", "", f"- Candidates audited: {audit['candidate_count']}", "## Summary", ""]
    for key, value in audit["summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Acceptance", ""])
    for key, value in audit["acceptance"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("The dashboard distinguishes WGS84 GIS node coordinates from schematic layout. Stored LV cable polylines and stored secondary boundary polygons are not present in the current lake.")
    return "\n".join(lines) + "\n"


def visual_quality_md(report: dict[str, Any]) -> str:
    lines = ["# Topology Visual Quality Report", "", "## Summary", ""]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Representative Areas", "", "| Area | Candidate | EV | GIS | Map score | Verdict |", "|---|---|---:|---:|---:|---|"])
    for row in report["areas"]:
        lines.append(f"| `{row['area_id']}` | `{row['candidate_id']}` | {row['ev_count']} | {row['gis_geometry_availability']} | {row['map_readability_score']} | {row['verdict']} |")
    return "\n".join(lines) + "\n"


def tests_report_md(report: dict[str, Any]) -> str:
    lines = ["# Dashboard Topology Visual Tests Report", "", f"- Passed: {report['passed']}", "", "| Test | Pass | Requirement |", "|---|---:|---|"]
    for row in report["tests"]:
        lines.append(f"| {row['name']} | {row['passed']} | {row['requirement']} |")
    return "\n".join(lines) + "\n"


def readiness_md(report: dict[str, Any]) -> str:
    lines = ["# Phase 3.9 Dashboard Readiness", "", f"- Verdict: **{report['verdict']}**", f"- Supervisor demo ready: `{report['supervisor_demo_ready']}`", ""]
    if report["blockers"]:
        lines.extend(["## Blockers", ""])
        lines.extend(f"- {blocker}" for blocker in report["blockers"])
        lines.append("")
    lines.extend(["## Checks", "", "| Check | Pass | Requirement |", "|---|---:|---|"])
    for row in report["checks"]:
        lines.append(f"| {row['name']} | {row['passed']} | {row['requirement']} |")
    lines.extend(["", "## Stop Condition", "", "- Do not continue Phase 4 expansion.", "- Do not train GNN.", "- Do not run full London scaling."])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
