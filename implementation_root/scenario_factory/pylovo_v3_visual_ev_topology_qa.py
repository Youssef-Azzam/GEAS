"""Visual and geospatial QA for PyLoVo v3 EV assignment scenarios.

This module keeps GIS assignment views separate from topology schematic views.
It renders screenshots for all 20 pilot areas and computes machine-checkable
metrics so visually impossible EV assignments cannot leak into trainable labels.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shapely import wkb
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry


REPO_ROOT = Path(__file__).resolve().parents[2]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
V3_SNAPSHOT_ID = "phase39_pylovo_v3_topology_ready_020"
V3_ROOT = PHASE39_ROOT / f"snapshot={V3_SNAPSHOT_ID}"
SCENARIO_ROOT = IMPLEMENTATION_ROOT / "scenario_factory"
DEFAULT_OUTPUT_ROOT = SCENARIO_ROOT / "snapshot=pylovo_v3_ev_schedules_020"
DEFAULT_VISUAL_ROOT = DEFAULT_OUTPUT_ROOT / "visual_qa"
POLYGON_PATH = IMPLEMENTATION_ROOT / "dashboard" / "phase39_pylovo_v2_comparison" / "topology_layers" / "ukpn_secondary_feeding_area_polygons.parquet"
PROMPT3_LABELS = IMPLEMENTATION_ROOT / "solver" / "snapshot=pylovo_v3_pf_labels_020" / "labels.parquet"
SELECTION_PATH = PHASE39_ROOT / "pylovo_v3_valid_case_selection.parquet"
ROADS_PATHS = [
    REPO_ROOT / "data" / "processed" / "os" / "london" / "roads_london.parquet",
    REPO_ROOT / "data" / "processed" / "os" / "london" / "open_roads_road_link.parquet",
]

WARNING_ASSIGNMENT_DISTANCE_M = 250.0
HARD_ASSIGNMENT_DISTANCE_M = 500.0
LONG_SERVICE_WARNING_M = 250.0
EXTREME_CHORD_HARD_M = 1000.0

_ROAD_CACHE: list[dict[str, Any]] | None = None


def main() -> None:
    selection = pd.read_parquet(SELECTION_PATH)
    nodes = pd.read_parquet(V3_ROOT / "electrical_nodes.parquet")
    edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
    polygons = pd.read_parquet(POLYGON_PATH) if POLYGON_PATH.exists() else pd.DataFrame()
    ev_path = DEFAULT_OUTPUT_ROOT / "ev_assignment_table.parquet"
    ev_assignment = pd.read_parquet(ev_path) if ev_path.exists() else pd.DataFrame()
    labels = pd.read_parquet(PROMPT3_LABELS) if PROMPT3_LABELS.exists() else pd.DataFrame()
    report = run_visual_qa(
        selection=selection,
        nodes=nodes,
        edges=edges,
        polygons=polygons,
        ev_assignment=ev_assignment,
        prompt3_labels=labels,
        output_root=DEFAULT_VISUAL_ROOT,
    )
    print(json.dumps({"verdict": report["verdict"], "summary": report["summary"]}, indent=2))


def run_visual_qa(
    *,
    selection: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    polygons: pd.DataFrame,
    ev_assignment: pd.DataFrame,
    prompt3_labels: pd.DataFrame,
    output_root: Path = DEFAULT_VISUAL_ROOT,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "screenshots" / "gis_assignment").mkdir(parents=True, exist_ok=True)
    (output_root / "screenshots" / "topology_schematic").mkdir(parents=True, exist_ok=True)

    polygon_by_secondary = build_polygon_lookup(polygons)
    critical_by_candidate = build_critical_lookup(prompt3_labels)
    roads_available = any(path.exists() for path in ROADS_PATHS)

    rows: list[dict[str, Any]] = []
    for item in selection.sort_values("area_functional_location").to_dict(orient="records"):
        candidate_id = str(item["topology_candidate_id"])
        secondary_area_id = str(item["secondary_area_id"])
        area = area_name(item)
        eligible = bool(item.get("label_valid_for_gnn")) and str(item.get("candidate_class")) not in {
            "quarantined_connector_artifact",
            "topology_only_no_load",
            "no_load_review_only",
            "invalid_unusable",
            "infeasible_or_nonconverged",
            "valid_repaired_connector",
        }
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        polygon = polygon_by_secondary.get(secondary_area_id)
        candidate_ev = filter_ev_for_area(ev_assignment, secondary_area_id, area)
        critical = critical_by_candidate.get(candidate_id, {})

        audit = audit_candidate(
            selection_row=item,
            nodes=candidate_nodes,
            edges=candidate_edges,
            polygon=polygon,
            ev_assignment=candidate_ev,
            critical=critical,
            roads_available=roads_available,
            eligible_for_labels=eligible,
        )

        gis_path = output_root / "screenshots" / "gis_assignment" / f"{safe_name(area)}.png"
        schematic_path = output_root / "screenshots" / "topology_schematic" / f"{safe_name(area)}.png"
        try:
            render_gis_assignment_view(
                path=gis_path,
                selection_row=item,
                nodes=candidate_nodes,
                edges=candidate_edges,
                polygon=polygon,
                ev_assignment=candidate_ev,
                critical=critical,
                audit=audit,
            )
        except Exception as exc:
            audit["hard_issues"].append(f"gis_screenshot_generation_failed:{type(exc).__name__}:{exc}")
        try:
            render_topology_schematic_view(
                path=schematic_path,
                selection_row=item,
                nodes=candidate_nodes,
                edges=candidate_edges,
                ev_assignment=candidate_ev,
                critical=critical,
                audit=audit,
            )
        except Exception as exc:
            audit["hard_issues"].append(f"schematic_screenshot_generation_failed:{type(exc).__name__}:{exc}")

        audit["gis_screenshot_path"] = relpath(gis_path)
        audit["topology_schematic_screenshot_path"] = relpath(schematic_path)
        audit["gis_screenshot_exists"] = gis_path.exists()
        audit["topology_schematic_screenshot_exists"] = schematic_path.exists()
        audit["gis_screenshot_bytes"] = gis_path.stat().st_size if gis_path.exists() else 0
        audit["topology_schematic_screenshot_bytes"] = schematic_path.stat().st_size if schematic_path.exists() else 0
        if audit["gis_screenshot_bytes"] <= 0:
            audit["hard_issues"].append("gis_screenshot_missing_or_empty")
        if audit["topology_schematic_screenshot_bytes"] <= 0:
            audit["hard_issues"].append("topology_schematic_screenshot_missing_or_empty")
        audit["visual_hard_issue_count"] = len(audit["hard_issues"])
        audit["visual_warning_count"] = len(audit["warnings"])
        rows.append(clean(audit))

    audit_df = pd.DataFrame(rows)
    parquet_path = output_root / "ev_assignment_visual_audit.parquet"
    json_path = output_root / "ev_assignment_visual_audit.json"
    md_path = output_root / "ev_assignment_visual_audit.md"
    audit_df.to_parquet(parquet_path, index=False)
    report = build_visual_report(audit_df, output_root)
    write_json(json_path, report)
    md_path.write_text(render_visual_report_md(report), encoding="utf-8")
    return report


def audit_candidate(
    *,
    selection_row: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    polygon: BaseGeometry | None,
    ev_assignment: pd.DataFrame,
    critical: dict[str, Any],
    roads_available: bool,
    eligible_for_labels: bool,
) -> dict[str, Any]:
    hard: list[str] = []
    warnings: list[str] = []
    candidate_id = str(selection_row["topology_candidate_id"])
    area = area_name(selection_row)
    secondary_area_id = str(selection_row["secondary_area_id"])

    node_xy = node_xy_lookup(nodes)
    transformer_points = transformer_xy(nodes)
    if eligible_for_labels and polygon is None:
        hard.append("missing_ukpn_secondary_polygon_for_eligible_case")
    if eligible_for_labels and not transformer_points:
        hard.append("missing_transformer_coordinate_for_eligible_case")
    if eligible_for_labels and polygon is not None and transformer_points:
        transformer_ok = any(polygon.contains(Point(xy)) or polygon.distance(Point(xy)) <= HARD_ASSIGNMENT_DISTANCE_M for xy in transformer_points)
        if not transformer_ok:
            hard.append("transformer_not_inside_or_near_polygon_for_eligible_case")

    if nodes.empty and eligible_for_labels:
        hard.append("missing_topology_nodes_for_eligible_case")
    finite_node_count = sum(1 for xy in node_xy.values() if finite(xy[0]) and finite(xy[1]))
    missing_geometry_count = int(len(nodes) - finite_node_count)
    if missing_geometry_count and eligible_for_labels:
        hard.append(f"missing_node_geometry_count:{missing_geometry_count}")

    edge_lines = build_edge_lines(nodes, edges)
    feeder_lines = [row for row in edge_lines if row["element_type"] == "line"]
    if eligible_for_labels and not feeder_lines:
        hard.append("feeder_backbone_geometry_missing_for_eligible_case")

    service_lengths = pd.to_numeric(
        edges.loc[edges.get("element_type", pd.Series(dtype=str)).astype(str).eq("service"), "service_connector_length_m"]
        if "service_connector_length_m" in edges.columns
        else pd.Series(dtype=float),
        errors="coerce",
    ).dropna()
    if service_lengths.empty and "geometry_length_m" in edges.columns:
        service_lengths = pd.to_numeric(
            edges.loc[edges.get("element_type", pd.Series(dtype=str)).astype(str).eq("service"), "geometry_length_m"],
            errors="coerce",
        ).dropna()
    long_service_count = int(service_lengths.gt(LONG_SERVICE_WARNING_M).sum()) if not service_lengths.empty else 0
    if long_service_count:
        warnings.append(f"long_service_connector_count_gt_{int(LONG_SERVICE_WARNING_M)}m:{long_service_count}")

    crossing_count = edge_crossing_count([row["geometry"] for row in feeder_lines if row.get("geometry") is not None])
    if crossing_count >= 8:
        warnings.append(f"high_feeder_backbone_crossing_count:{crossing_count}")

    long_chords = [
        row
        for row in feeder_lines
        if numeric_or_none(row.get("length_m")) is not None
        and float(row["length_m"]) > EXTREME_CHORD_HARD_M
        and float(row.get("directness") or 0.0) >= 0.95
    ]
    if eligible_for_labels and long_chords:
        hard.append(f"extreme_chord_geometry_comparable_to_deprecated_rnm_lite:{len(long_chords)}")

    if not roads_available:
        warnings.append("roads_unavailable_route_plausibility_not_checked")

    ev_inside = bool_count(ev_assignment.get("station_inside_polygon", pd.Series(dtype=bool)))
    ev_outside_count = int(len(ev_assignment) - ev_inside) if not ev_assignment.empty else 0
    invalid_cross_polygon_count = int(
        ev_assignment.get("cross_polygon_assignment", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool).sum()
    ) if not ev_assignment.empty else 0
    production_invalid = ev_assignment[
        ev_assignment.get("assignment_valid_for_labels", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool)
        & (
            ~ev_assignment.get("station_inside_polygon", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool)
            | ev_assignment.get("cross_polygon_assignment", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool)
        )
    ] if not ev_assignment.empty else pd.DataFrame()
    if eligible_for_labels and not production_invalid.empty:
        hard.append(f"ev_production_assignment_outside_or_cross_polygon:{len(production_invalid)}")

    distances = pd.to_numeric(ev_assignment.get("station_to_bus_distance_m", pd.Series(dtype=float)), errors="coerce").dropna()
    warning_distance_count = int(((distances > WARNING_ASSIGNMENT_DISTANCE_M) & (distances <= HARD_ASSIGNMENT_DISTANCE_M)).sum()) if not distances.empty else 0
    if warning_distance_count:
        warnings.append(f"station_to_bus_distance_warning_count_gt_{int(WARNING_ASSIGNMENT_DISTANCE_M)}m:{warning_distance_count}")

    boundary_near_count = int(
        ev_assignment.get("station_near_polygon_boundary", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool).sum()
    ) if not ev_assignment.empty else 0
    if boundary_near_count:
        warnings.append(f"ev_station_close_to_polygon_boundary:{boundary_near_count}")

    critical_asset_id = str(critical.get("critical_asset_id") or "")
    critical_asset_type = str(critical.get("critical_asset_type") or "")
    edge_by_id = edges.set_index("electrical_edge_id").to_dict(orient="index") if "electrical_edge_id" in edges.columns and not edges.empty else {}
    critical_edge = edge_by_id.get(critical_asset_id, {})
    critical_source = str(critical_edge.get("source_class") or critical_edge.get("truth_status") or "")
    critical_is_synthetic = (
        "transformer_to_feeder" in critical_source
        or "synthetic_repaired_connector" in critical_source
        or bool(critical_edge.get("repaired_connector_flag"))
    )
    critical_warning = ""
    if critical_asset_type in {"line", "service"} and (
        "service_connector" in critical_source or "pcc_approximation" in critical_source or "service" in critical_source
    ):
        critical_warning = "critical_asset_is_service_or_pcc_approximation"
        warnings.append(critical_warning)
    if critical_is_synthetic:
        critical_warning = "critical_asset_is_synthetic_connector"
        warnings.append(critical_warning)
    if eligible_for_labels and "quarantined" in critical_source:
        hard.append("critical_asset_is_quarantined_connector_but_case_label_valid")

    transformer_inside_or_near = None
    if polygon is not None and transformer_points:
        transformer_inside_or_near = any(polygon.contains(Point(xy)) or polygon.distance(Point(xy)) <= HARD_ASSIGNMENT_DISTANCE_M for xy in transformer_points)
    warning_caveat = (
        "visual warnings recorded; retained only with caveat and hard-issue label gate"
        if warnings
        else ""
    )

    return clean(
        {
            "topology_candidate_id": candidate_id,
            "secondary_area_id": secondary_area_id,
            "area_functional_location": area,
            "candidate_class": selection_row.get("candidate_class"),
            "eligible_for_gnn_labels": eligible_for_labels,
            "node_count": int(len(nodes)),
            "edge_count": int(len(edges)),
            "public_ev_station_count": int(len(ev_assignment)),
            "public_ev_station_valid_for_labels_count": int(
                ev_assignment.get("assignment_valid_for_labels", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool).sum()
            ) if not ev_assignment.empty else 0,
            "edge_crossing_count": int(crossing_count),
            "long_straight_chord_count": int(len(long_chords)),
            "long_service_connector_count": int(long_service_count),
            "max_service_connector_length_m": max_nullable(service_lengths),
            "median_service_connector_length_m": median_nullable(service_lengths),
            "transformer_inside_or_near_polygon": transformer_inside_or_near,
            "ev_station_outside_polygon_count": int(ev_outside_count),
            "invalid_cross_polygon_assignment_count": int(invalid_cross_polygon_count),
            "missing_geometry_count": int(missing_geometry_count),
            "station_to_bus_distance_p95_m": quantile_nullable(distances, 0.95),
            "station_to_bus_distance_max_m": max_nullable(distances),
            "critical_asset_id": critical_asset_id,
            "critical_asset_type": critical_asset_type,
            "critical_asset_visual_type": critical_asset_type or "unknown",
            "critical_asset_is_synthetic_connector": critical_is_synthetic,
            "critical_asset_visual_warning": critical_warning,
            "visual_warning_caveat": warning_caveat,
            "hard_issues": hard,
            "warnings": unique_list(warnings),
            "visual_hard_issue_count": len(hard),
            "visual_warning_count": len(unique_list(warnings)),
        }
    )


def render_gis_assignment_view(
    *,
    path: Path,
    selection_row: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    polygon: BaseGeometry | None,
    ev_assignment: pd.DataFrame,
    critical: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    if polygon is not None:
        plot_geometry(ax, polygon, color="#111827", linewidth=1.6, alpha=1.0, fill=False, zorder=1)
        minx, miny, maxx, maxy = polygon.bounds
        pad = max(30.0, 0.05 * max(maxx - minx, maxy - miny))
        view_bounds = (minx - pad, miny - pad, maxx + pad, maxy + pad)
    else:
        view_bounds = bounds_from_nodes_and_ev(nodes, ev_assignment)

    roads = roads_for_bounds(view_bounds)
    for geom in roads[:450]:
        plot_geometry(ax, geom, color="#cbd5e1", linewidth=0.35, alpha=0.55, fill=False, zorder=0)

    draw_edges(ax, nodes, edges, critical_asset_id=str(critical.get("critical_asset_id") or ""), gis=True)
    draw_nodes(ax, nodes, compact=True)
    draw_ev_assignments(ax, ev_assignment, show_links=True)

    area = area_name(selection_row)
    ax.set_title(
        f"{area} | GIS EV assignment | {selection_row.get('candidate_class')} | GNN-valid EVs={audit.get('public_ev_station_valid_for_labels_count', 0)}",
        fontsize=10,
    )
    set_axis_bounds(ax, view_bounds)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#e5e7eb", linewidth=0.5)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def render_topology_schematic_view(
    *,
    path: Path,
    selection_row: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    ev_assignment: pd.DataFrame,
    critical: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    draw_edges(ax, nodes, edges, critical_asset_id=str(critical.get("critical_asset_id") or ""), gis=False)
    draw_nodes(ax, nodes, compact=False)
    draw_ev_assignments(ax, ev_assignment, show_links=False)
    annotate_repaired_connectors(ax, nodes, edges)
    area = area_name(selection_row)
    ax.set_title(
        f"{area} | topology schematic | hard={audit.get('visual_hard_issue_count', 0)} warning={audit.get('visual_warning_count', 0)}",
        fontsize=10,
    )
    bounds = bounds_from_nodes_and_ev(nodes, ev_assignment)
    set_axis_bounds(ax, bounds)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#e5e7eb", linewidth=0.6)
    ax.set_xlabel("Synthetic topology X")
    ax.set_ylabel("Synthetic topology Y")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def draw_edges(ax: Any, nodes: pd.DataFrame, edges: pd.DataFrame, *, critical_asset_id: str, gis: bool) -> None:
    node_xy = node_xy_lookup(nodes)
    styles = {
        "transformer": {"color": "#111827", "linewidth": 2.4, "linestyle": "--", "alpha": 0.95, "zorder": 4},
        "line": {"color": "#2563eb", "linewidth": 1.35, "linestyle": "-", "alpha": 0.85, "zorder": 3},
        "service": {"color": "#16a34a", "linewidth": 0.75, "linestyle": "-", "alpha": 0.18 if gis else 0.28, "zorder": 2},
    }
    for edge in edges.to_dict(orient="records"):
        start = node_xy.get(str(edge.get("from_node_id")))
        end = node_xy.get(str(edge.get("to_node_id")))
        if start is None or end is None:
            continue
        element_type = str(edge.get("element_type") or "line")
        style = styles.get(element_type, styles["line"]).copy()
        if str(edge.get("electrical_edge_id") or "") == critical_asset_id:
            style.update({"color": "#f97316", "linewidth": 3.0, "alpha": 1.0, "zorder": 6})
        if bool(edge.get("repaired_connector_flag")):
            style.update({"color": "#ef4444", "linewidth": 2.2, "alpha": 0.95})
        ax.plot([start[0], end[0]], [start[1], end[1]], **style)


def draw_nodes(ax: Any, nodes: pd.DataFrame, *, compact: bool) -> None:
    style_by_role = {
        "mv_anchor": ("^", 72, "#dc2626"),
        "lv_transformer_bus": ("s", 68, "#111827"),
        "lv_feeder_bus": ("o", 22 if compact else 30, "#2563eb"),
        "load_bus": ("o", 30 if compact else 45, "#7c3aed"),
    }
    for role, (marker, size, color) in style_by_role.items():
        subset = nodes[nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq(role)]
        if subset.empty:
            continue
        ax.scatter(
            pd.to_numeric(subset["x"], errors="coerce"),
            pd.to_numeric(subset["y"], errors="coerce"),
            marker=marker,
            s=size,
            c=color,
            edgecolors="white",
            linewidths=0.7,
            zorder=7,
        )


def draw_ev_assignments(ax: Any, ev_assignment: pd.DataFrame, *, show_links: bool) -> None:
    if ev_assignment.empty:
        return
    valid = ev_assignment.get("assignment_valid_for_labels", pd.Series(False, index=ev_assignment.index)).fillna(False).astype(bool)
    invalid = ~valid
    for mask, color, marker, size, zorder in [
        (valid, "#06b6d4", "P", 48, 8),
        (invalid, "#ef4444", "x", 44, 9),
    ]:
        subset = ev_assignment[mask]
        if subset.empty:
            continue
        ax.scatter(
            pd.to_numeric(subset["station_x"], errors="coerce"),
            pd.to_numeric(subset["station_y"], errors="coerce"),
            marker=marker,
            s=size,
            c=color,
            linewidths=1.0,
            zorder=zorder,
        )
    bus_rows = ev_assignment[valid & ev_assignment.get("assigned_bus_x", pd.Series(dtype=float)).notna()]
    if not bus_rows.empty:
        ax.scatter(
            pd.to_numeric(bus_rows["assigned_bus_x"], errors="coerce"),
            pd.to_numeric(bus_rows["assigned_bus_y"], errors="coerce"),
            marker="o",
            s=22,
            c="#0f172a",
            edgecolors="white",
            linewidths=0.5,
            zorder=8,
        )
    if show_links:
        for row in ev_assignment.to_dict(orient="records"):
            if not all(finite(row.get(col)) for col in ["station_x", "station_y", "assigned_bus_x", "assigned_bus_y"]):
                continue
            color = "#0891b2" if bool(row.get("assignment_valid_for_labels")) else "#f97316"
            ax.plot(
                [float(row["station_x"]), float(row["assigned_bus_x"])],
                [float(row["station_y"]), float(row["assigned_bus_y"])],
                color=color,
                linewidth=0.65,
                alpha=0.55,
                linestyle=":",
                zorder=5,
            )


def annotate_repaired_connectors(ax: Any, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    node_xy = node_xy_lookup(nodes)
    repaired = edges[edges.get("repaired_connector_flag", pd.Series(False, index=edges.index)).fillna(False).astype(bool)]
    for edge in repaired.head(3).to_dict(orient="records"):
        start = node_xy.get(str(edge.get("from_node_id")))
        end = node_xy.get(str(edge.get("to_node_id")))
        if start is None or end is None:
            continue
        x = (start[0] + end[0]) / 2.0
        y = (start[1] + end[1]) / 2.0
        ax.text(x, y, "synthetic LV-main", fontsize=6.5, color="#b91c1c", zorder=10)


def build_edge_lines(nodes: pd.DataFrame, edges: pd.DataFrame) -> list[dict[str, Any]]:
    node_xy = node_xy_lookup(nodes)
    rows: list[dict[str, Any]] = []
    for edge in edges.to_dict(orient="records"):
        geom = parse_geometry(edge.get("geometry"))
        start = node_xy.get(str(edge.get("from_node_id")))
        end = node_xy.get(str(edge.get("to_node_id")))
        if geom is None and start is not None and end is not None:
            geom = LineString([start, end])
        if geom is None:
            continue
        length_m = numeric_or_none(edge.get("geometry_length_m"))
        if length_m is None and hasattr(geom, "length"):
            length_m = float(geom.length)
        rows.append(
            {
                "electrical_edge_id": str(edge.get("electrical_edge_id") or ""),
                "element_type": str(edge.get("element_type") or ""),
                "geometry": geom,
                "length_m": length_m,
                "directness": numeric_or_none(edge.get("edge_directness")) or 0.0,
            }
        )
    return rows


def edge_crossing_count(lines: list[BaseGeometry]) -> int:
    count = 0
    for i, first in enumerate(lines):
        for second in lines[i + 1 :]:
            try:
                if first.crosses(second):
                    count += 1
            except Exception:
                continue
    return count


def roads_for_bounds(bounds: tuple[float, float, float, float] | None) -> list[BaseGeometry]:
    if bounds is None:
        return []
    roads = load_road_cache()
    if not roads:
        return []
    query = box(*bounds)
    selected: list[BaseGeometry] = []
    for item in roads:
        geom = item["geometry"]
        try:
            if query.intersects(geom):
                selected.append(geom)
        except Exception:
            continue
        if len(selected) >= 500:
            break
    return selected


def load_road_cache() -> list[dict[str, Any]]:
    global _ROAD_CACHE
    if _ROAD_CACHE is not None:
        return _ROAD_CACHE
    path = next((item for item in ROADS_PATHS if item.exists()), None)
    if path is None:
        _ROAD_CACHE = []
        return _ROAD_CACHE
    try:
        frame = pd.read_parquet(path, columns=["geometry"])
    except Exception:
        _ROAD_CACHE = []
        return _ROAD_CACHE
    cache: list[dict[str, Any]] = []
    for value in frame["geometry"].to_list():
        geom = parse_geometry(value)
        if geom is None:
            continue
        cache.append({"geometry": geom, "bounds": geom.bounds})
    _ROAD_CACHE = cache
    return _ROAD_CACHE


def build_polygon_lookup(polygons: pd.DataFrame) -> dict[str, BaseGeometry]:
    lookup: dict[str, BaseGeometry] = {}
    if polygons.empty:
        return lookup
    geometry_col = "geometry" if "geometry" in polygons.columns else "area_geometry"
    for row in polygons.to_dict(orient="records"):
        geom = parse_geometry(row.get(geometry_col)) or parse_geometry(row.get("area_geometry"))
        if geom is None:
            continue
        keys = [
            str(row.get("secondary_area_id") or ""),
            f"phase3_9_secondary_area:{row.get('area_functional_location')}",
            str(row.get("area_functional_location") or ""),
        ]
        for key in keys:
            if key and key != "phase3_9_secondary_area:None":
                lookup[key] = geom
    return lookup


def build_critical_lookup(labels: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if labels.empty or "topology_candidate_id" not in labels.columns:
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for candidate_id, group in labels.groupby("topology_candidate_id"):
        ordered = group.copy()
        ordered["sigma_max"] = pd.to_numeric(ordered["sigma_max"], errors="coerce")
        row = ordered.sort_values("sigma_max", ascending=False).iloc[0].to_dict()
        rows[str(candidate_id)] = row
    return rows


def filter_ev_for_area(ev_assignment: pd.DataFrame, secondary_area_id: str, area: str) -> pd.DataFrame:
    if ev_assignment.empty:
        return ev_assignment.copy()
    columns = ev_assignment.columns
    if "assigned_secondary_area_id" in columns:
        mask = ev_assignment["assigned_secondary_area_id"].astype(str).isin([secondary_area_id, area])
    elif "secondary_area_id" in columns:
        mask = ev_assignment["secondary_area_id"].astype(str).isin([secondary_area_id, area])
    else:
        mask = pd.Series(False, index=ev_assignment.index)
    if "area_functional_location" in columns:
        mask = mask | ev_assignment["area_functional_location"].astype(str).eq(area)
    return ev_assignment[mask].copy()


def plot_geometry(ax: Any, geom: BaseGeometry, *, color: str, linewidth: float, alpha: float, fill: bool, zorder: int) -> None:
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        xs, ys = geom.exterior.xy
        if fill:
            ax.fill(xs, ys, color=color, alpha=alpha, zorder=zorder)
        else:
            ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)
        for interior in geom.interiors:
            ix, iy = interior.xy
            ax.plot(ix, iy, color=color, linewidth=max(0.3, linewidth * 0.6), alpha=alpha, zorder=zorder)
    elif geom.geom_type == "MultiPolygon":
        for part in geom.geoms:
            plot_geometry(ax, part, color=color, linewidth=linewidth, alpha=alpha, fill=fill, zorder=zorder)
    elif geom.geom_type == "LineString":
        xs, ys = geom.xy
        ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)
    elif geom.geom_type == "MultiLineString":
        for part in geom.geoms:
            plot_geometry(ax, part, color=color, linewidth=linewidth, alpha=alpha, fill=fill, zorder=zorder)


def node_xy_lookup(nodes: pd.DataFrame) -> dict[str, tuple[float, float]]:
    if nodes.empty:
        return {}
    lookup: dict[str, tuple[float, float]] = {}
    for row in nodes.to_dict(orient="records"):
        if finite(row.get("x")) and finite(row.get("y")):
            lookup[str(row.get("electrical_node_id"))] = (float(row["x"]), float(row["y"]))
    return lookup


def transformer_xy(nodes: pd.DataFrame) -> list[tuple[float, float]]:
    if nodes.empty:
        return []
    roles = nodes.get("bus_role", pd.Series(dtype=str)).astype(str)
    subset = nodes[roles.isin(["mv_anchor", "lv_transformer_bus"])]
    result: list[tuple[float, float]] = []
    for row in subset.to_dict(orient="records"):
        if finite(row.get("x")) and finite(row.get("y")):
            result.append((float(row["x"]), float(row["y"])))
    return result


def bounds_from_nodes_and_ev(nodes: pd.DataFrame, ev_assignment: pd.DataFrame) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for frame, x_col, y_col in [
        (nodes, "x", "y"),
        (ev_assignment, "station_x", "station_y"),
        (ev_assignment, "assigned_bus_x", "assigned_bus_y"),
    ]:
        if frame.empty or x_col not in frame.columns or y_col not in frame.columns:
            continue
        x = pd.to_numeric(frame[x_col], errors="coerce").dropna()
        y = pd.to_numeric(frame[y_col], errors="coerce").dropna()
        xs.extend(x.astype(float).tolist())
        ys.extend(y.astype(float).tolist())
    if not xs or not ys:
        return None
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    pad = max(30.0, 0.08 * max(maxx - minx, maxy - miny, 1.0))
    return (minx - pad, miny - pad, maxx + pad, maxy + pad)


def set_axis_bounds(ax: Any, bounds: tuple[float, float, float, float] | None) -> None:
    if bounds is None:
        return
    minx, miny, maxx, maxy = bounds
    if math.isfinite(minx) and math.isfinite(maxx) and maxx > minx:
        ax.set_xlim(minx, maxx)
    if math.isfinite(miny) and math.isfinite(maxy) and maxy > miny:
        ax.set_ylim(miny, maxy)


def build_visual_report(audit: pd.DataFrame, output_root: Path) -> dict[str, Any]:
    hard_total = int(audit["visual_hard_issue_count"].sum()) if not audit.empty else 0
    warning_total = int(audit["visual_warning_count"].sum()) if not audit.empty else 0
    screenshot_count = int(
        audit.get("gis_screenshot_exists", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        + audit.get("topology_schematic_screenshot_exists", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
    ) if not audit.empty else 0
    eligible = audit[audit.get("eligible_for_gnn_labels", pd.Series(False, index=audit.index)).fillna(False).astype(bool)] if not audit.empty else pd.DataFrame()
    eligible_hard = int(eligible["visual_hard_issue_count"].sum()) if not eligible.empty else 0
    acceptance = {
        "every_area_has_gis_and_schematic_screenshots": bool(
            not audit.empty
            and audit.get("gis_screenshot_exists", pd.Series(dtype=bool)).fillna(False).astype(bool).all()
            and audit.get("topology_schematic_screenshot_exists", pd.Series(dtype=bool)).fillna(False).astype(bool).all()
        ),
        "no_eligible_visual_hard_issue": eligible_hard == 0,
        "visual_warnings_have_records": True,
    }
    verdict = "VISUAL_EV_TOPOLOGY_QA_PASS" if all(acceptance.values()) else "VISUAL_EV_TOPOLOGY_QA_PARTIAL"
    return clean(
        {
            "artifact": "pylovo_v3_ev_assignment_visual_audit",
            "snapshot_id": "pylovo_v3_ev_schedules_020",
            "topology_snapshot_id": V3_SNAPSHOT_ID,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "verdict": verdict,
            "summary": {
                "area_count": int(len(audit)),
                "eligible_area_count": int(len(eligible)),
                "screenshot_count": screenshot_count,
                "visual_hard_issue_count": hard_total,
                "eligible_visual_hard_issue_count": eligible_hard,
                "visual_warning_count": warning_total,
            },
            "acceptance_gates": acceptance,
            "outputs": {
                "visual_audit_parquet": relpath(output_root / "ev_assignment_visual_audit.parquet"),
                "visual_audit_json": relpath(output_root / "ev_assignment_visual_audit.json"),
                "visual_audit_md": relpath(output_root / "ev_assignment_visual_audit.md"),
                "gis_assignment_screenshots": relpath(output_root / "screenshots" / "gis_assignment"),
                "topology_schematic_screenshots": relpath(output_root / "screenshots" / "topology_schematic"),
            },
            "records": audit.to_dict(orient="records"),
        }
    )


def render_visual_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 EV Assignment Visual QA",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Outputs", ""])
    for key, value in report["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines)


def parse_geometry(value: Any) -> BaseGeometry | None:
    if value is None:
        return None
    if isinstance(value, BaseGeometry):
        return value
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        if isinstance(value, memoryview):
            value = value.tobytes()
        if isinstance(value, bytearray):
            value = bytes(value)
        if isinstance(value, bytes):
            return wkb.loads(value)
    except Exception:
        return None
    return None


def area_name(row: dict[str, Any]) -> str:
    return str(row.get("area_functional_location") or str(row.get("secondary_area_id", "")).split(":")[-1])


def bool_count(values: pd.Series) -> int:
    if values.empty:
        return 0
    return int(values.fillna(False).astype(bool).sum())


def quantile_nullable(values: pd.Series, q: float) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.quantile(q)) if not values.empty else None


def max_nullable(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.max()) if not values.empty else None


def median_nullable(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.median()) if not values.empty else None


def numeric_or_none(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        number = float(value)
    except Exception:
        return None
    return number if math.isfinite(number) else None


def finite(value: Any) -> bool:
    number = numeric_or_none(value)
    return number is not None and math.isfinite(number)


def unique_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def safe_name(value: Any) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8")


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(val) for key, val in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, tuple):
        return [clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [clean(item) for item in value.tolist()]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


if __name__ == "__main__":
    main()
