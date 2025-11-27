"""Build the bounded Phase 3.9 RNM-lite vs PyLoVo-backed audit artifacts.

This script deliberately reads only the 20-area PyLoVo-backed pilot snapshot.
It does not run topology generation, Phase 4 expansion, London scaling, or any
GNN work.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from shapely import wkb
from shapely.geometry import LineString, Point


REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE39_ROOT = REPO_ROOT / "implementation_root" / "topology" / "phase3_9"
PILOT_ROOT = PHASE39_ROOT / "snapshot=phase39_pylovo_backed_pilot_020"
AREA_WORK = PILOT_ROOT / "area_work"

COMPARISON_MD = PHASE39_ROOT / "pylovo_vs_rnm_comparison_020.md"
COMPARISON_JSON = PHASE39_ROOT / "pylovo_vs_rnm_comparison_020.json"
COMPARISON_PARQUET = PHASE39_ROOT / "pylovo_vs_rnm_comparison_020.parquet"
DECISION_MD = PHASE39_ROOT / "pylovo_replacement_decision.md"
DECISION_JSON = PHASE39_ROOT / "pylovo_replacement_decision.json"


AREA_BUCKETS = {
    "LPN-S000000022145": "no_low_ev_control",
    "LPN-S000000060457": "no_low_ev_control",
    "LPN-S000000070022": "no_low_ev_control",
    "LPN-S000000007357": "no_low_ev_control",
    "LPN-S000000045316": "no_low_ev_control",
    "LPN-S000000021073": "normal_public_ev",
    "LPN-S000000008099": "normal_public_ev",
    "LPN-S000000024872": "normal_public_ev",
    "LPN-S000000090707": "normal_public_ev",
    "LPN-S000000099557": "normal_public_ev",
    "LPN-S000000064056": "moderate_ev_available_band",
    "LPN-S000000044194": "moderate_ev_available_band",
    "LPN-S000000010201": "moderate_ev_available_band",
    "LPN-S000000030013": "moderate_ev_available_band",
    "LPN-S000000030257": "moderate_ev_available_band",
    "LPN-S000000027119": "dense_central",
    "LPN-S000000024018": "dense_central",
    "LPN-S000000034697": "dense_central",
    "LPN-S000000031961": "high_ev_reinforcement_risk",
    "LPN-S000000044114": "high_ev_reinforcement_risk",
}

REQUIRED_EXPORTS = [
    "pylovo_nodes.parquet",
    "pylovo_edges.parquet",
    "pylovo_service_connectors.parquet",
    "pylovo_transformer_links.parquet",
    "pylovo_candidate_summary.parquet",
    "pylovo_run_report.json",
    "pylovo_run_report.md",
    "rnm_lite_vs_original_pylovo_adapter.png",
]


@dataclass(frozen=True)
class CrossingBreakdown:
    feeder_backbone_non_endpoint_crossings: int
    service_non_endpoint_crossings: int
    transformer_link_non_endpoint_crossings: int
    synthetic_straight_transformer_links: int
    long_service_connectors: int


def main() -> None:
    reports = load_reports()
    rows = []
    export_gaps: list[dict[str, Any]] = []
    for report in reports:
        area_id = report["area_id"]
        area_dir = AREA_WORK / f"phase3_9_secondary_area_{area_id}"
        missing = [name for name in REQUIRED_EXPORTS if not (area_dir / name).exists()]
        if missing:
            export_gaps.append({"area_id": area_id, "missing_exports": missing})
        row = flatten_report(report, area_dir)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["bucket", "area_id"]).reset_index(drop=True)
    aggregate = build_aggregate(df, export_gaps)
    comparison = {
        "artifact": "pylovo_vs_rnm_comparison_020",
        "status": "completed_bounded_20_area_audit",
        "pilot_snapshot": str(PILOT_ROOT),
        "source_snapshot": "implementation_root/topology/phase3_9/snapshot=phase39_rehearsal_1000_topology_001",
        "scope_constraints": [
            "No full London scaling was run.",
            "No Phase 4 expansion was run.",
            "No GNN training or inference was run.",
            "RNM-lite chord topology remains visible as a suspect historical comparator.",
            "PyLoVo-backed topology is not claimed to be exact UKPN hidden cable truth.",
        ],
        "metric_notes": {
            "edge_directness": "straight_line_distance / routed_geometry_distance; values near 1 can be fine for short service or road segments but are suspicious for long feeder chords.",
            "rnm_chord_crossing_count": "Existing RNM-lite endpoint chord crossing count for generated feeder edges.",
            "pylovo_chord_crossing_count": "Feeder/backbone non-endpoint crossings measured only on PyLoVo-backed road-retained feeder edges. This is the comparable LV feeder geometry metric.",
            "pylovo_raw_route_segment_intersection_count": "Original raw counter from the per-area run report. It counts all line segments, including repeated transformer-to-feeder routed paths, and is retained as a warning metric rather than used for replacement acceptance.",
        },
        "area_bucket_note": "The 1000-area snapshot had 0, 1, 2, then 25+ public-EV counts; the moderate bucket therefore uses the available 25-43 EV band rather than a 6-20 EV band.",
        "aggregate": aggregate,
        "rows": df.to_dict(orient="records"),
    }

    PHASE39_ROOT.mkdir(parents=True, exist_ok=True)
    COMPARISON_JSON.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    df.to_parquet(COMPARISON_PARQUET, index=False)
    COMPARISON_MD.write_text(render_comparison_md(df, aggregate), encoding="utf-8")

    decision = build_decision(df, aggregate)
    DECISION_JSON.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    DECISION_MD.write_text(render_decision_md(decision), encoding="utf-8")

    print(f"wrote {COMPARISON_MD}")
    print(f"wrote {COMPARISON_JSON}")
    print(f"wrote {COMPARISON_PARQUET}")
    print(f"wrote {DECISION_MD}")
    print(f"wrote {DECISION_JSON}")


def load_reports() -> list[dict[str, Any]]:
    reports = []
    for area_id in AREA_BUCKETS:
        path = AREA_WORK / f"phase3_9_secondary_area_{area_id}" / "pylovo_run_report.json"
        if not path.exists():
            raise FileNotFoundError(f"missing PyLoVo run report for {area_id}: {path}")
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    if len(reports) != 20:
        raise RuntimeError(f"expected 20 reports, found {len(reports)}")
    return reports


def flatten_report(report: dict[str, Any], area_dir: Path) -> dict[str, Any]:
    area_id = report["area_id"]
    rnm = report["rnm_lite"]
    pylovo = report["pylovo"]
    crossing = compute_crossing_breakdown(area_dir)
    connected = as_number(pylovo.get("connected_demand_count"))
    total = as_number(pylovo.get("total_demand_count"))
    coverage = connected / total if total else None
    rnm_crossings = as_number(rnm.get("endpoint_chord_crossing_count"))
    pylovo_crossings = crossing.feeder_backbone_non_endpoint_crossings
    reduction = None
    if rnm_crossings is not None and rnm_crossings > 0:
        reduction = (rnm_crossings - pylovo_crossings) / rnm_crossings

    pylovo_converged = as_bool(pylovo.get("pandapower_converged"))
    row = {
        "area_id": area_id,
        "bucket": AREA_BUCKETS[area_id],
        "status": report.get("status"),
        "candidate_path": rnm.get("candidate_path"),
        "transformer_anchor_source": report.get("input", {}).get("transformer_anchor_source"),
        "road_node_count": report.get("input", {}).get("road_node_count"),
        "road_edge_count": report.get("input", {}).get("road_edge_count"),
        "rnm_node_count": rnm.get("node_count"),
        "rnm_feeder_edge_count": rnm.get("feeder_line_count"),
        "rnm_service_edge_count": rnm.get("service_edge_count"),
        "rnm_total_feeder_length_m": rnm.get("feeder_length_m"),
        "rnm_chord_crossing_count": rnm.get("endpoint_chord_crossing_count"),
        "rnm_average_edge_directness": rnm.get("average_edge_directness"),
        "rnm_max_edge_directness": rnm.get("max_edge_directness"),
        "rnm_disconnected_demand_count": rnm.get("disconnected_demand_count"),
        "rnm_pandapower_converged": as_bool(rnm.get("pandapower_converged")),
        "rnm_min_voltage_pu": rnm.get("min_voltage_pu"),
        "rnm_max_line_loading_percent": rnm.get("max_line_loading_percent"),
        "rnm_max_transformer_loading_percent": rnm.get("max_transformer_loading_percent"),
        "pylovo_connected_demand_count": pylovo.get("connected_demand_count"),
        "pylovo_total_demand_count": pylovo.get("total_demand_count"),
        "pylovo_demand_coverage_ratio": round(coverage, 6) if coverage is not None else None,
        "pylovo_feeder_backbone_edge_count": pylovo.get("feeder_line_count"),
        "pylovo_service_connector_count": pylovo.get("service_line_count"),
        "pylovo_retained_road_edges_used": pylovo.get("retained_road_edges_used"),
        "pylovo_total_feeder_length_m": pylovo.get("feeder_length_m"),
        "pylovo_chord_crossing_count": pylovo_crossings,
        "pylovo_raw_route_segment_intersection_count": pylovo.get("chord_crossing_count"),
        "pylovo_service_connector_crossing_count": crossing.service_non_endpoint_crossings,
        "pylovo_transformer_link_intersection_count": crossing.transformer_link_non_endpoint_crossings,
        "pylovo_synthetic_straight_transformer_link_count": crossing.synthetic_straight_transformer_links,
        "pylovo_long_service_connector_count": crossing.long_service_connectors,
        "pylovo_average_edge_directness": pylovo.get("average_edge_directness"),
        "pylovo_max_edge_directness": pylovo.get("max_edge_directness"),
        "pylovo_disconnected_demand_count": pylovo.get("disconnected_demand_count"),
        "pylovo_pandapower_converged": pylovo_converged,
        "pylovo_min_voltage_pu": pylovo.get("min_voltage_pu"),
        "pylovo_max_line_loading_percent": pylovo.get("max_line_loading_percent"),
        "pylovo_max_transformer_loading_percent": pylovo.get("max_transformer_loading_percent"),
        "crossing_reduction_ratio": round(reduction, 6) if reduction is not None else None,
        "accepted_for_geometry": bool(coverage is not None and coverage >= 0.95 and pylovo_crossings <= max(10, 0.25 * (rnm_crossings or 0))),
        "accepted_for_electrical_candidate": bool(coverage is not None and coverage >= 0.95 and pylovo_converged is True),
        "unconnected_terminal_reason": "none" if pylovo.get("disconnected_demand_count") == 0 else "review required; adapter did not connect every demand terminal",
        "comparison_image": str(area_dir / "rnm_lite_vs_original_pylovo_adapter.png"),
    }
    return row


def compute_crossing_breakdown(area_dir: Path) -> CrossingBreakdown:
    feeder_lines = load_lines(area_dir / "pylovo_edges.parquet")
    service_lines = load_lines(area_dir / "pylovo_service_connectors.parquet")
    transformer_lines = load_lines(area_dir / "pylovo_transformer_links.parquet")
    synthetic_transformers = 0
    for item in transformer_lines:
        line = item["line"]
        if item["length_m"] and item["length_m"] > 50 and item["edge_directness"] is not None and item["edge_directness"] >= 0.98 and len(line.coords) <= 2:
            synthetic_transformers += 1
    long_services = sum(1 for item in service_lines if item["length_m"] is not None and item["length_m"] > 100)
    return CrossingBreakdown(
        feeder_backbone_non_endpoint_crossings=count_non_endpoint_crossings([item["line"] for item in feeder_lines]),
        service_non_endpoint_crossings=count_non_endpoint_crossings([item["line"] for item in service_lines]),
        transformer_link_non_endpoint_crossings=count_non_endpoint_crossings([item["line"] for item in transformer_lines]),
        synthetic_straight_transformer_links=synthetic_transformers,
        long_service_connectors=long_services,
    )


def load_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_parquet(path)
    lines: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        geom = wkb.loads(row["geometry"])
        if isinstance(geom, LineString) and not geom.is_empty:
            lines.append(
                {
                    "line": geom,
                    "length_m": as_number(row.get("geometry_length_m")),
                    "edge_directness": as_number(row.get("edge_directness")),
                }
            )
    return lines


def count_non_endpoint_crossings(lines: list[LineString]) -> int:
    count = 0
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            if not bbox_intersects(a.bounds, b.bounds):
                continue
            inter = a.intersection(b)
            if inter.is_empty:
                continue
            if inter.geom_type == "Point":
                if touches_any_endpoint(inter, a, b):
                    continue
                count += 1
            elif inter.geom_type == "MultiPoint":
                for point in inter.geoms:
                    if not touches_any_endpoint(point, a, b):
                        count += 1
            else:
                # Shared road-path overlaps are tracked visually but are not
                # chord crossings; they often arise from repeated transformer
                # routes to separate PyLoVo branch starts.
                continue
    return count


def bbox_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def touches_any_endpoint(point: Point, a: LineString, b: LineString) -> bool:
    endpoints = [Point(a.coords[0]), Point(a.coords[-1]), Point(b.coords[0]), Point(b.coords[-1])]
    return any(point.distance(endpoint) < 1e-6 for endpoint in endpoints)


def as_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
    return bool(value)


def build_aggregate(df: pd.DataFrame, export_gaps: list[dict[str, Any]]) -> dict[str, Any]:
    total_rnm_crossings = int(df["rnm_chord_crossing_count"].fillna(0).sum())
    total_pylovo_crossings = int(df["pylovo_chord_crossing_count"].fillna(0).sum())
    crossing_reduction = None
    if total_rnm_crossings:
        crossing_reduction = (total_rnm_crossings - total_pylovo_crossings) / total_rnm_crossings
    normal = df[df["bucket"] == "normal_public_ev"]
    return {
        "area_count": int(len(df)),
        "bucket_counts": df["bucket"].value_counts().sort_index().to_dict(),
        "all_required_exports_present": len(export_gaps) == 0,
        "export_gaps": export_gaps,
        "total_rnm_chord_crossings": total_rnm_crossings,
        "total_pylovo_feeder_backbone_crossings": total_pylovo_crossings,
        "total_crossing_reduction_ratio": round(crossing_reduction, 6) if crossing_reduction is not None else None,
        "pylovo_min_coverage_ratio": round(float(df["pylovo_demand_coverage_ratio"].min()), 6),
        "pylovo_mean_coverage_ratio": round(float(df["pylovo_demand_coverage_ratio"].mean()), 6),
        "pylovo_normal_area_min_coverage_ratio": round(float(normal["pylovo_demand_coverage_ratio"].min()), 6),
        "pylovo_converged_count": int(df["pylovo_pandapower_converged"].fillna(False).sum()),
        "pylovo_nonconverged_areas": df.loc[~df["pylovo_pandapower_converged"].fillna(False), "area_id"].tolist(),
        "accepted_for_geometry_count": int(df["accepted_for_geometry"].sum()),
        "accepted_for_electrical_candidate_count": int(df["accepted_for_electrical_candidate"].sum()),
        "areas_with_unconnected_terminals": df.loc[df["pylovo_disconnected_demand_count"].fillna(0) > 0, "area_id"].tolist(),
        "areas_with_synthetic_straight_transformer_links": df.loc[df["pylovo_synthetic_straight_transformer_link_count"].fillna(0) > 0, "area_id"].tolist(),
        "areas_with_long_service_connectors": df.loc[df["pylovo_long_service_connector_count"].fillna(0) > 0, "area_id"].tolist(),
    }


def build_decision(df: pd.DataFrame, aggregate: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact": "pylovo_replacement_decision",
        "status": "decision_record_created_no_scale_run",
        "verdict": "USE_PYLOVO_BACKED_FOR_GEOMETRY_AND_RNM_FOR_ELECTRICAL_SIZING",
        "rnm_lite_chord_topology_status": "deprecated_for_lv_geometry_pending_review",
        "decision_summary": (
            "Replace RNM-lite chord geometry for new Phase 3.9 LV route geometry with the PyLoVo-backed road-graph path, "
            "but keep RNM/pandapower electrical sizing as the controlled sizing comparator until PyLoVo cable sizing, "
            "transformer anchoring, and service connector assumptions are validated."
        ),
        "evidence": {
            "tested_area_count": aggregate["area_count"],
            "total_rnm_chord_crossings": aggregate["total_rnm_chord_crossings"],
            "total_pylovo_feeder_backbone_crossings": aggregate["total_pylovo_feeder_backbone_crossings"],
            "total_crossing_reduction_ratio": aggregate["total_crossing_reduction_ratio"],
            "pylovo_min_coverage_ratio": aggregate["pylovo_min_coverage_ratio"],
            "pylovo_converged_count": aggregate["pylovo_converged_count"],
            "pylovo_nonconverged_areas": aggregate["pylovo_nonconverged_areas"],
            "accepted_for_geometry_count": aggregate["accepted_for_geometry_count"],
            "accepted_for_electrical_candidate_count": aggregate["accepted_for_electrical_candidate_count"],
        },
        "why_not_full_replace_yet": [
            "This was original PyLoVo GridGenerator.install_cables()/CableInstaller with a Phase 3.9 parquet-backed adapter, not the full official PyLoVo PostGIS/pgRouting workflow.",
            "Three of twenty PyLoVo-backed candidates did not converge in pandapower under the current adapter and cable sizing assumptions.",
            "Some transformer-to-feeder paths are repeated routed trunk paths to PyLoVo branch starts; these must be rendered and stored as shared road-backed route geometry, not interpreted as multiple observed UKPN cables.",
            "Service connectors are straight road-node-to-demand approximations and are not observed cut-out or service cable truth.",
            "Secondary-area membership and transformer anchor assignment still need an explicit audit against source authority data before any production scale run.",
        ],
        "policy": {
            "rnm_lite_chord_topology": "historical_comparison_only",
            "new_lv_geometry_generation": "pylovo_backed_road_graph_adapter_after_gate_fixes",
            "electrical_sizing": "keep_rnm_and_pandapower_comparator_until_pylovo_sizing_validated",
            "phase4_expansion": "blocked_until_replacement_decision_and_gate_fixes_are_reviewed",
            "gnn_work": "out_of_scope_for_this_decision",
        },
        "required_gates_before_scaling": [
            "Fix or explain the nonconverged PyLoVo-backed candidates.",
            "Separate shared transformer-to-feeder routed trunks from independent cable claims in parquet and dashboard layers.",
            "Label all straight service and transformer connectors as synthetic unless explicitly road-routed.",
            "Audit secondary-area to EV/demand membership and transformer anchor source per selected area.",
            "Add a regression check that blocks long RNM-style straight feeder chords from production LV geometry.",
        ],
        "comparison_artifacts": {
            "comparison_md": str(COMPARISON_MD),
            "comparison_json": str(COMPARISON_JSON),
            "comparison_parquet": str(COMPARISON_PARQUET),
            "pilot_snapshot": str(PILOT_ROOT),
        },
    }


def render_comparison_md(df: pd.DataFrame, aggregate: dict[str, Any]) -> str:
    table_cols = [
        "area_id",
        "bucket",
        "rnm_chord_crossing_count",
        "pylovo_chord_crossing_count",
        "crossing_reduction_ratio",
        "pylovo_demand_coverage_ratio",
        "pylovo_pandapower_converged",
        "accepted_for_geometry",
        "accepted_for_electrical_candidate",
    ]
    table = df[table_cols].copy()
    table["crossing_reduction_ratio"] = table["crossing_reduction_ratio"].map(format_ratio)
    table["pylovo_demand_coverage_ratio"] = table["pylovo_demand_coverage_ratio"].map(format_ratio)
    lines = [
        "# Phase 3.9 PyLoVo-backed vs RNM-lite comparison (20-area audit)",
        "",
        "Status: bounded audit complete. No full London scaling, Phase 4 expansion, dashboard demo claim, or GNN work was run.",
        "",
        "## Interpretation guardrail",
        "",
        "RNM-lite chord topology connects generated demand/load buses in assignment order. Those buses are not cable joints, link boxes, cut-outs, or road-route vertices, so dense areas can create implausible long feeder chords. PyLoVo-backed geometry below uses the original PyLoVo cable installer with the Phase 3.9 retained road graph adapter. It is still not observed UKPN hidden cable truth.",
        "",
        "The PyLoVo raw per-area intersection counter is retained in JSON/parquet as `pylovo_raw_route_segment_intersection_count`, but it counts all routed line segments including repeated transformer-to-feeder paths. The table uses `pylovo_chord_crossing_count`, measured only on PyLoVo-backed feeder/backbone road edges, as the comparable LV geometry crossing metric.",
        "",
        "## Aggregate results",
        "",
        f"- Areas tested: {aggregate['area_count']}",
        f"- RNM-lite feeder chord crossings: {aggregate['total_rnm_chord_crossings']}",
        f"- PyLoVo-backed feeder/backbone crossings: {aggregate['total_pylovo_feeder_backbone_crossings']}",
        f"- Crossing reduction: {format_ratio(aggregate['total_crossing_reduction_ratio'])}",
        f"- PyLoVo demand coverage: min {format_ratio(aggregate['pylovo_min_coverage_ratio'])}, mean {format_ratio(aggregate['pylovo_mean_coverage_ratio'])}",
        f"- PyLoVo pandapower convergence: {aggregate['pylovo_converged_count']} / {aggregate['area_count']}",
        f"- Nonconverged PyLoVo-backed areas: {', '.join(aggregate['pylovo_nonconverged_areas']) or 'none'}",
        f"- Areas with unconnected terminals: {', '.join(aggregate['areas_with_unconnected_terminals']) or 'none'}",
        f"- Areas with synthetic straight transformer links: {', '.join(aggregate['areas_with_synthetic_straight_transformer_links']) or 'none'}",
        f"- Areas with long service connectors over 100 m: {', '.join(aggregate['areas_with_long_service_connectors']) or 'none'}",
        f"- Areas accepted for geometry: {aggregate['accepted_for_geometry_count']} / {aggregate['area_count']}",
        f"- Areas accepted as electrical candidates: {aggregate['accepted_for_electrical_candidate_count']} / {aggregate['area_count']}",
        "",
        "## Area results",
        "",
        markdown_table(table),
        "",
        "## Known limitations from this audit",
        "",
        "- The moderate bucket uses the available 25-43 EV band because the 1000-area source snapshot did not contain 6-20 public-EV areas.",
        "- `LPN-S000000022145`, `LPN-S000000021073`, and `LPN-S000000008099` connected all terminals but did not converge electrically under the current PyLoVo adapter assumptions.",
        "- Transformer-to-feeder links are road-routed adapter paths unless explicitly labelled synthetic; they must not be read as exact UKPN cable truth.",
        "- Service connectors remain straight road-node-to-demand approximations and need explicit labelling in downstream dashboard layers.",
    ]
    return "\n".join(lines) + "\n"


def render_decision_md(decision: dict[str, Any]) -> str:
    evidence = decision["evidence"]
    lines = [
        "# Phase 3.9 PyLoVo replacement decision",
        "",
        f"Verdict: `{decision['verdict']}`",
        "",
        f"RNM-lite chord topology status: `{decision['rnm_lite_chord_topology_status']}`",
        "",
        "## Decision",
        "",
        decision["decision_summary"],
        "",
        "## Evidence",
        "",
        f"- Tested areas: {evidence['tested_area_count']}",
        f"- RNM-lite chord crossings: {evidence['total_rnm_chord_crossings']}",
        f"- PyLoVo-backed feeder/backbone crossings: {evidence['total_pylovo_feeder_backbone_crossings']}",
        f"- Crossing reduction: {format_ratio(evidence['total_crossing_reduction_ratio'])}",
        f"- PyLoVo minimum demand coverage: {format_ratio(evidence['pylovo_min_coverage_ratio'])}",
        f"- PyLoVo pandapower convergence: {evidence['pylovo_converged_count']} / {evidence['tested_area_count']}",
        f"- Nonconverged PyLoVo-backed areas: {', '.join(evidence['pylovo_nonconverged_areas']) or 'none'}",
        "",
        "## Why this is not a full replacement yet",
        "",
        *[f"- {item}" for item in decision["why_not_full_replace_yet"]],
        "",
        "## Policy",
        "",
        *[f"- `{key}`: `{value}`" for key, value in decision["policy"].items()],
        "",
        "## Gates before scaling",
        "",
        *[f"- {item}" for item in decision["required_gates_before_scaling"]],
    ]
    return "\n".join(lines) + "\n"


def markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = []
    for _, row in df.iterrows():
        rows.append([markdown_cell(row[col]) for col in headers])
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator, *body])


def markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).replace("|", "\\|")


def format_ratio(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value) * 100:.1f}%"


if __name__ == "__main__":
    main()
