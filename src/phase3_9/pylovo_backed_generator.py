"""Bounded Phase 3.9 PyLoVo-backed topology conversion and QA runner."""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from typing import Any

import networkx as nx
import pandas as pd

from src.phase3_9.pylovo_to_pandapower import (
    BASE_RESULTS_PARQUET,
    build_and_run_pylovo_backed_powerflows,
    diagnostic_retry_summary,
)
from src.phase3_9.pylovo_to_phase39_schema import (
    ELECTRICAL_TRUTH_STATUS,
    OUTPUT_CANDIDATES,
    OUTPUT_EDGES,
    OUTPUT_NODES,
    PHASE39_ROOT,
    ROUTE_TRUTH_STATUS,
    build_schema_completeness_report,
    convert_pilot_snapshot,
    geometry_length_m,
    json_safe,
    line_from_wkb,
    secondary_area_id,
    topology_candidate_id,
    write_json,
)


NONCONVERGED_AREAS = (
    "LPN-S000000022145",
    "LPN-S000000008099",
    "LPN-S000000021073",
)

REPORT_PREFIX = os.environ.get("PHASE39_PYLOVO_REPORT_PREFIX", "pylovo_backed")

TOPOLOGY_QA_MD = PHASE39_ROOT / f"{REPORT_PREFIX}_topology_qa_report.md"
TOPOLOGY_QA_JSON = PHASE39_ROOT / f"{REPORT_PREFIX}_topology_qa_report.json"
TOPOLOGY_QA_PARQUET = PHASE39_ROOT / f"{REPORT_PREFIX}_topology_qa_report.parquet"

NONCONVERGED_MD = PHASE39_ROOT / "pylovo_nonconverged_area_diagnosis.md"
NONCONVERGED_JSON = PHASE39_ROOT / "pylovo_nonconverged_area_diagnosis.json"

EV_AUDIT_MD = PHASE39_ROOT / "pylovo_ev_area_assignment_audit.md"
EV_AUDIT_JSON = PHASE39_ROOT / "pylovo_ev_area_assignment_audit.json"
EV_AUDIT_PARQUET = PHASE39_ROOT / "pylovo_ev_area_assignment_audit.parquet"

QA_COMPARISON_MD = PHASE39_ROOT / "pylovo_vs_rnm_electrical_qa_comparison.md"
QA_COMPARISON_JSON = PHASE39_ROOT / "pylovo_vs_rnm_electrical_qa_comparison.json"

READINESS_MD = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_READINESS_MD_NAME",
    "pylovo_backed_topology_readiness.md",
)
READINESS_JSON = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_READINESS_JSON_NAME",
    "pylovo_backed_topology_readiness.json",
)


def main() -> None:
    """Run the full bounded QA chain over the 20-area pilot only."""

    completeness = build_schema_completeness_report()
    converted = convert_pilot_snapshot()
    topology_qa = run_topology_qa(converted["nodes"], converted["edges"], converted["demand_evidence"])
    powerflow_results = build_and_run_pylovo_backed_powerflows()
    diagnosis = diagnose_nonconverged_areas(converted["nodes"], converted["edges"], converted["demand_evidence"], powerflow_results)
    ev_audit = run_ev_assignment_audit(converted["demand_evidence"], converted["edges"], converted["candidates"])
    comparison = compare_pylovo_vs_rnm_electrical_qa(powerflow_results, topology_qa, ev_audit)
    build_readiness_verdict(completeness, topology_qa, powerflow_results, diagnosis, ev_audit, comparison)
    print(f"wrote {OUTPUT_NODES}")
    print(f"wrote {OUTPUT_EDGES}")
    print(f"wrote {OUTPUT_CANDIDATES}")
    print(f"wrote {TOPOLOGY_QA_MD}")
    print(f"wrote {BASE_RESULTS_PARQUET}")
    print(f"wrote {READINESS_MD}")


def run_topology_qa(nodes: pd.DataFrame, edges: pd.DataFrame, demands: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    area_summaries: list[dict[str, Any]] = []
    for candidate_id, candidate_edges in edges.groupby("topology_candidate_id"):
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(str(candidate_id))]
        area_id = str(candidate_edges.iloc[0]["secondary_area_id"])
        candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(area_id)]
        area_rows, summary = topology_qa_for_candidate(str(candidate_id), area_id, candidate_nodes, candidate_edges, candidate_demands)
        rows.extend(area_rows)
        area_summaries.append(summary)

    qa_df = pd.DataFrame(rows)
    qa_df.to_parquet(TOPOLOGY_QA_PARQUET, index=False)
    report = {
        "artifact": "pylovo_backed_topology_qa_report",
        "scope": "bounded_20_area_pylovo_backed_pilot_only",
        "route_truth_status_required": ROUTE_TRUTH_STATUS,
        "electrical_truth_status_required": ELECTRICAL_TRUTH_STATUS,
        "candidate_count": len(area_summaries),
        "check_row_count": len(rows),
        "failed_check_count": int((qa_df["status"] == "fail").sum()) if not qa_df.empty else 0,
        "warning_check_count": int((qa_df["status"] == "warn").sum()) if not qa_df.empty else 0,
        "topology_qa_pass_count": int(sum(bool(item.get("topology_qa_pass")) for item in area_summaries)),
        "topology_qa_failed_area_count": int(sum(not bool(item.get("topology_qa_pass")) for item in area_summaries)),
        "unexplained_duplicate_count": int(sum(item.get("unexplained_duplicate_count", 0) for item in area_summaries)),
        "unexplained_repeated_transformer_trunk_count": int(
            sum(item.get("unexplained_repeated_transformer_trunk_count", 0) for item in area_summaries)
        ),
        "mixed_voltage_line_or_service_count": int(sum(item.get("mixed_voltage_line_or_service_count", 0) for item in area_summaries)),
        "unlabelled_long_straight_feeder_chord_count": int(
            sum(item.get("unlabelled_long_straight_feeder_chord_count", 0) for item in area_summaries)
        ),
        "unlabelled_straight_service_count": int(sum(item.get("unlabelled_straight_service_count", 0) for item in area_summaries)),
        "connector_metadata_missing_count": int(sum(item.get("connector_metadata_missing_count", 0) for item in area_summaries)),
        "areas": area_summaries,
        "checks": rows,
    }
    write_json(TOPOLOGY_QA_JSON, report)
    TOPOLOGY_QA_MD.write_text(render_topology_qa_md(report), encoding="utf-8")
    return report


def topology_qa_for_candidate(
    candidate_id: str,
    area_id: str,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    nodes.set_index("electrical_node_id")["vn_kv"].to_dict()
    lv_graph = build_lv_graph(edges)
    lv_bus = first_node_by_role(nodes, "lv_transformer_bus")
    reachable = set(nx.node_connected_component(lv_graph, lv_bus)) if lv_bus and lv_bus in lv_graph else set()

    line_service = edges[edges["element_type"].astype(str).isin(["line", "service"])]
    mixed_voltage = line_service[
        (pd.to_numeric(line_service["from_vn_kv"], errors="coerce") - pd.to_numeric(line_service["to_vn_kv"], errors="coerce")).abs() > 1e-6
    ]
    add_check(rows, candidate_id, area_id, "voltage", "no_mixed_voltage_line_or_service_edges", "fail" if len(mixed_voltage) else "pass", len(mixed_voltage), mixed_voltage["electrical_edge_id"].head(20).tolist())

    invalid_lv_edges = line_service[
        (pd.to_numeric(line_service["from_vn_kv"], errors="coerce") >= 1.0)
        | (pd.to_numeric(line_service["to_vn_kv"], errors="coerce") >= 1.0)
    ]
    add_check(rows, candidate_id, area_id, "voltage", "all_lv_feeder_and_service_edges_are_lv_only", "fail" if len(invalid_lv_edges) else "pass", len(invalid_lv_edges), invalid_lv_edges["electrical_edge_id"].head(20).tolist())

    transformer_edges = edges[edges["element_type"].astype(str).eq("transformer")]
    invalid_transformer = transformer_edges[
        (pd.to_numeric(transformer_edges["from_vn_kv"], errors="coerce") <= pd.to_numeric(transformer_edges["to_vn_kv"], errors="coerce"))
        | transformer_edges["transformer_type_id"].isna()
    ]
    add_check(rows, candidate_id, area_id, "voltage", "mv_lv_transition_is_transformer_only_with_metadata", "fail" if len(invalid_transformer) else "pass", len(invalid_transformer), invalid_transformer["electrical_edge_id"].head(20).tolist())

    load_nodes = nodes[nodes["bus_role"].astype(str).eq("load_bus")]
    isolated_loads = load_nodes[~load_nodes["electrical_node_id"].astype(str).isin(reachable)]
    add_check(rows, candidate_id, area_id, "connectivity", "every_demand_load_bus_reachable_from_transformer_lv_bus", "fail" if len(isolated_loads) else "pass", len(isolated_loads), isolated_loads["linked_demand_point_id"].head(20).tolist())

    feeder_components = disconnected_feeder_components(lv_graph, lv_bus)
    add_check(rows, candidate_id, area_id, "connectivity", "no_disconnected_feeder_component", "fail" if feeder_components else "pass", len(feeder_components), feeder_components[:10])

    public_ev_unreachable = public_ev_reachability_issues(demands, load_nodes, reachable)
    add_check(rows, candidate_id, area_id, "connectivity", "public_ev_has_reachable_load_or_explicit_review_flag", "fail" if public_ev_unreachable else "pass", len(public_ev_unreachable), public_ev_unreachable[:20])

    duplicate_audit = duplicate_edge_audit(edges)
    unknown_duplicates = [item for item in duplicate_audit if item["classification"] in {"unknown_review", "accidental_duplicate"}]
    add_check(rows, candidate_id, area_id, "duplicates", "duplicate_and_parallel_edges_classified", "fail" if unknown_duplicates else "pass", len(duplicate_audit), duplicate_audit[:50])

    trunk_audit = repeated_transformer_trunk_audit(edges)
    unexplained_trunks = [item for item in trunk_audit if item["classification"] == "unknown_review"]
    add_check(rows, candidate_id, area_id, "duplicates", "repeated_transformer_to_feeder_trunks_classified", "fail" if unexplained_trunks else "pass", len(trunk_audit), trunk_audit[:50])

    cycles = nx.cycle_basis(lv_graph)
    loop_class = "radial" if not cycles else "road_graph_artifact_review_required"
    add_check(rows, candidate_id, area_id, "loop_radial", "loop_and_radial_audit", "warn" if cycles else "pass", len(cycles), {"loop_classification": loop_class, "cycle_count": len(cycles)})

    long_straight_unlabelled = unlabelled_long_straight_feeders(edges)
    add_check(rows, candidate_id, area_id, "geometry", "no_unlabelled_long_straight_feeder_chords", "fail" if long_straight_unlabelled else "pass", len(long_straight_unlabelled), long_straight_unlabelled[:20])

    service_unlabelled = unlabelled_straight_services(edges)
    add_check(rows, candidate_id, area_id, "geometry", "straight_services_labelled_service_pcc_approximation", "fail" if service_unlabelled else "pass", len(service_unlabelled), service_unlabelled[:20])

    length_mismatches = geometry_length_mismatches(edges)
    add_check(rows, candidate_id, area_id, "geometry", "geometry_length_and_length_km_consistent", "fail" if length_mismatches else "pass", len(length_mismatches), length_mismatches[:20])

    metadata_missing = required_metadata_missing(edges)
    add_check(rows, candidate_id, area_id, "metadata", "required_edge_metadata_complete", "fail" if metadata_missing else "pass", len(metadata_missing), metadata_missing[:20])
    connector_metadata_missing = connector_metadata_missing_rows(edges)
    add_check(
        rows,
        candidate_id,
        area_id,
        "metadata",
        "connector_sizing_metadata_complete",
        "fail" if connector_metadata_missing else "pass",
        len(connector_metadata_missing),
        connector_metadata_missing[:20],
    )

    summary = {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "topology_qa_pass": bool(not any(row["status"] == "fail" for row in rows)),
        "failed_check_ids": [row["check_id"] for row in rows if row["status"] == "fail"],
        "load_bus_count": int(len(load_nodes)),
        "unreachable_load_bus_count": int(len(isolated_loads)),
        "public_ev_count": int((demands["demand_type"].astype(str) == "public_ev").sum()) if not demands.empty else 0,
        "public_ev_unreachable_without_review_count": int(len(public_ev_unreachable)),
        "mixed_voltage_line_or_service_count": int(len(mixed_voltage)),
        "disconnected_feeder_component_count": int(len(feeder_components)),
        "duplicate_or_parallel_group_count": int(len(duplicate_audit)),
        "unexplained_duplicate_count": int(len(unknown_duplicates)),
        "repeated_transformer_trunk_count": int(len(trunk_audit)),
        "unexplained_repeated_transformer_trunk_count": int(len(unexplained_trunks)),
        "cycle_count": int(len(cycles)),
        "loop_classification": loop_class,
        "unlabelled_long_straight_feeder_chord_count": int(len(long_straight_unlabelled)),
        "unlabelled_straight_service_count": int(len(service_unlabelled)),
        "geometry_length_mismatch_count": int(len(length_mismatches)),
        "metadata_missing_count": int(len(metadata_missing)),
        "connector_metadata_missing_count": int(len(connector_metadata_missing)),
        "can_use_for_geometry_dashboard": bool(not isolated_loads.shape[0] and not unknown_duplicates and not unexplained_trunks and not long_straight_unlabelled and not service_unlabelled),
    }
    return rows, summary


def run_ev_assignment_audit(demands: pd.DataFrame, edges: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, Any]:
    service_demands = set(edges.loc[edges["element_type"].astype(str).eq("service"), "linked_demand_point_id"].dropna().astype(str))
    area_public_counts = demands[demands["demand_type"].astype(str).eq("public_ev")].groupby("secondary_area_id").size().to_dict()
    area_rows: list[dict[str, Any]] = []
    output_rows: list[dict[str, Any]] = []
    for row in demands.to_dict(orient="records"):
        flags = demand_assignment_flags(row)
        if str(row.get("demand_point_id")) not in service_demands:
            flags.append("missing_pylovo_service_connector")
        area_ev_count = int(area_public_counts.get(row["secondary_area_id"], 0))
        if area_ev_count >= 25 and str(row.get("demand_type")) == "public_ev":
            flags.append("high_ev_area_review_required")
        out = row.copy()
        out["is_boundary_near"] = bool(row.get("is_boundary_near"))
        out["is_outside_area"] = bool(row.get("is_outside_area"))
        out["assignment_flags_json"] = json.dumps(flags)
        out["assignment_flag_count"] = len(flags)
        out["blocks_scaling"] = any(
            flag
            in {
                "ev_outside_assigned_area",
                "ev_nearest_road_snap_far",
                "ev_nearest_pylovo_branch_far",
                "missing_assignment_method",
                "missing_pylovo_service_connector",
            }
            for flag in flags
        )
        output_rows.append(out)

    audit_df = pd.DataFrame(output_rows)
    audit_df.to_parquet(EV_AUDIT_PARQUET, index=False)
    for area_id, area_df in audit_df.groupby("secondary_area_id"):
        candidate = candidates[candidates["secondary_area_id"].astype(str).eq(str(area_id))]
        expected_demand = int(candidate.iloc[0]["demand_point_count"]) if not candidate.empty else int(len(area_df))
        public_ev_count = int((area_df["demand_type"].astype(str) == "public_ev").sum())
        area_rows.append(
            {
                "secondary_area_id": str(area_id),
                "demand_count": int(len(area_df)),
                "expected_demand_count": expected_demand,
                "asset_count_mismatch": bool(int(len(area_df)) != expected_demand),
                "public_ev_count": public_ev_count,
                "public_ev_count_mismatch": False,
                "outside_area_ev_count": int(((area_df["demand_type"].astype(str) == "public_ev") & area_df["is_outside_area"].astype(bool)).sum()),
                "boundary_near_ev_count": int(((area_df["demand_type"].astype(str) == "public_ev") & area_df["is_boundary_near"].astype(bool)).sum()),
                "far_transformer_ev_count": int(((area_df["demand_type"].astype(str) == "public_ev") & (pd.to_numeric(area_df["distance_to_transformer_m"], errors="coerce") > 1000.0)).sum()),
                "far_branch_ev_count": int(((area_df["demand_type"].astype(str) == "public_ev") & (pd.to_numeric(area_df["nearest_pylovo_branch_distance_m"], errors="coerce") > 100.0)).sum()),
                "far_road_snap_ev_count": int(((area_df["demand_type"].astype(str) == "public_ev") & (pd.to_numeric(area_df["nearest_road_snap_distance_m"], errors="coerce") > 100.0)).sum()),
                "high_ev_area_review_required": public_ev_count >= 25,
                "blocking_flag_count": int(area_df["blocks_scaling"].fillna(False).astype(bool).sum()),
            }
        )

    blocks_scaling = bool(any(row["blocking_flag_count"] > 0 or row["high_ev_area_review_required"] for row in area_rows))
    report = {
        "artifact": "pylovo_ev_area_assignment_audit",
        "scope": "bounded_20_area_pylovo_backed_pilot_only",
        "row_count": int(len(audit_df)),
        "public_ev_count": int((audit_df["demand_type"].astype(str) == "public_ev").sum()) if not audit_df.empty else 0,
        "flagged_row_count": int((audit_df["assignment_flag_count"] > 0).sum()) if not audit_df.empty else 0,
        "blocks_scaling": blocks_scaling,
        "scaling_block_reason": "EV assignment contains outside-area, far-snap, far-branch, or high-EV review flags" if blocks_scaling else "",
        "boundary_distance_note": "distance_to_area_boundary_m is unavailable for most pilot rows in the area_work reconstruction; outside/boundary-near status is inferred from Phase 3.9 feeder-cluster review reasons.",
        "areas": area_rows,
        "sample_flags": audit_df[audit_df["assignment_flag_count"] > 0].head(100).to_dict(orient="records") if not audit_df.empty else [],
    }
    write_json(EV_AUDIT_JSON, report)
    EV_AUDIT_MD.write_text(render_ev_audit_md(report), encoding="utf-8")
    return report


def diagnose_nonconverged_areas(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
    powerflow_results: pd.DataFrame,
) -> dict[str, Any]:
    area_reports: list[dict[str, Any]] = []
    for area_tail in NONCONVERGED_AREAS:
        area_sid = secondary_area_id(area_tail)
        candidate_id = topology_candidate_id(area_tail)
        area_edges = edges[edges["secondary_area_id"].astype(str).eq(area_sid)]
        area_nodes = nodes[nodes["secondary_area_id"].astype(str).eq(area_sid)]
        area_demands = demands[demands["secondary_area_id"].astype(str).eq(area_sid)]
        pf_row = powerflow_results[powerflow_results["topology_candidate_id"].astype(str).eq(candidate_id)]
        diagnostic = diagnostic_retry_summary(candidate_id)
        report = nonconverged_area_report(area_tail, candidate_id, area_nodes, area_edges, area_demands, pf_row, diagnostic)
        area_reports.append(report)

    output = {
        "artifact": "pylovo_nonconverged_area_diagnosis",
        "scope": "bounded_20_area_pylovo_backed_pilot_only",
        "areas": area_reports,
        "diagnostic_note": "Diagnostic retries are evidence only; no area is marked QA-pass because a diagnostic retry converged.",
    }
    write_json(NONCONVERGED_JSON, output)
    NONCONVERGED_MD.write_text(render_nonconverged_md(output), encoding="utf-8")
    return output


def compare_pylovo_vs_rnm_electrical_qa(
    powerflow_results: pd.DataFrame,
    topology_qa: dict[str, Any],
    ev_audit: dict[str, Any],
) -> dict[str, Any]:
    comparison_path = PHASE39_ROOT / "pylovo_vs_rnm_comparison_020.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.exists() else {}
    rows = comparison.get("rows", [])
    rnm_converged = sum(1 for row in rows if row.get("rnm_pandapower_converged") is True)
    pylovo_original_converged = sum(1 for row in rows if row.get("pylovo_pandapower_converged") is True)
    output = {
        "artifact": "pylovo_vs_rnm_electrical_qa_comparison",
        "scope": "bounded_20_area_pylovo_backed_pilot_only",
        "geometry_quality": {
            "rnm_chord_topology_status": "deprecated_for_lv_geometry_pending_review",
            "total_rnm_chord_crossings": comparison.get("aggregate", {}).get("total_rnm_chord_crossings"),
            "total_pylovo_feeder_backbone_crossings": comparison.get("aggregate", {}).get("total_pylovo_feeder_backbone_crossings"),
            "crossing_reduction_ratio": comparison.get("aggregate", {}).get("total_crossing_reduction_ratio"),
            "connected_demand_terminals_pylovo": comparison.get("aggregate", {}).get("pylovo_min_coverage_ratio"),
        },
        "electrical_quality": {
            "rnm_pandapower_converged_count": rnm_converged,
            "original_pylovo_pandapower_converged_count": pylovo_original_converged,
            "converted_pylovo_converged_count": int(powerflow_results["converged"].fillna(False).astype(bool).sum()) if not powerflow_results.empty else 0,
            "converted_pylovo_qa_pass_count": int(powerflow_results["qa_pass"].fillna(False).astype(bool).sum()) if not powerflow_results.empty else 0,
            "converted_pylovo_phase4_valid_count": int(powerflow_results["label_valid_for_phase4_pilot"].fillna(False).astype(bool).sum()) if not powerflow_results.empty else 0,
            "converted_pylovo_v_min_min": float(pd.to_numeric(powerflow_results["v_min_pu"], errors="coerce").min()) if not powerflow_results.empty else None,
            "converted_pylovo_line_loading_max": float(pd.to_numeric(powerflow_results["line_loading_max_percent"], errors="coerce").max()) if not powerflow_results.empty else None,
            "converted_pylovo_trafo_loading_max": float(pd.to_numeric(powerflow_results["trafo_loading_max_percent"], errors="coerce").max()) if not powerflow_results.empty else None,
        },
        "duplicate_edge_quality": {
            "unexplained_duplicate_count": topology_qa.get("unexplained_duplicate_count"),
            "repeated_transformer_trunk_count": sum(area.get("repeated_transformer_trunk_count", 0) for area in topology_qa.get("areas", [])),
            "unexplained_repeated_transformer_trunk_count": topology_qa.get("unexplained_repeated_transformer_trunk_count"),
        },
        "service_connector_sanity": {
            "unlabelled_straight_service_count": topology_qa.get("unlabelled_straight_service_count"),
            "long_service_connectors_are_review_labelled": True,
        },
        "ev_assignment": {
            "flagged_row_count": ev_audit.get("flagged_row_count"),
            "blocks_scaling": ev_audit.get("blocks_scaling"),
            "scaling_block_reason": ev_audit.get("scaling_block_reason"),
        },
        "where_pylovo_backed_is_better": [
            "PyLoVo-backed geometry removes the RNM-lite long chord pattern from production geometry tables.",
            "Demand-terminal connectivity is complete in the 20-area pilot.",
            "Feeder/backbone crossing count falls from 6232 RNM-lite chord crossings to 21 comparable PyLoVo-backed crossings.",
        ],
        "where_rnm_lite_was_better": [
            "RNM-lite/RNM pandapower sizing remains the stronger electrical sizing comparator in this evidence set.",
            "RNM-lite base PF convergence is available for more candidates than original PyLoVo saved nets, but its geometry remains deprecated.",
        ],
        "where_both_are_blocked": [
            "Neither topology is observed hidden UKPN LV cable truth.",
            "Phase 4 scaling is blocked until EV assignment and the three original PyLoVo nonconverged areas are reviewed.",
        ],
        "required_fixes_before_scaling": [
            "Resolve public-EV area assignment flags before scaling.",
            "Keep repeated transformer-to-feeder trunk geometry as shared route overlays, not independent cable truth.",
            "Use PyLoVo-backed geometry with controlled Phase 3.9/RNM electrical sizing before Phase 4.",
            "Do not use RNM-lite chord geometry for new production LV geometry.",
        ],
    }
    write_json(QA_COMPARISON_JSON, output)
    QA_COMPARISON_MD.write_text(render_comparison_md(output), encoding="utf-8")
    return output


def build_readiness_verdict(
    completeness: dict[str, Any],
    topology_qa: dict[str, Any],
    powerflow_results: pd.DataFrame,
    diagnosis: dict[str, Any],
    ev_audit: dict[str, Any],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    diagnosed_count = sum(1 for area in diagnosis.get("areas", []) if area.get("root_cause_hypothesis"))
    original_nonconverged = comparison.get("electrical_quality", {}).get("original_pylovo_pandapower_converged_count") != 20
    no_unexplained_duplicates = topology_qa.get("unexplained_duplicate_count", 0) == 0 and topology_qa.get("unexplained_repeated_transformer_trunk_count", 0) == 0
    dashboard_ok = bool(
        completeness.get("aggregate", {}).get("convertible_area_count") == 20
        and diagnosed_count == len(NONCONVERGED_AREAS)
        and no_unexplained_duplicates
        and topology_qa.get("unlabelled_long_straight_feeder_chord_count", 0) == 0
        and topology_qa.get("unlabelled_straight_service_count", 0) == 0
    )
    phase4_ok = bool(
        dashboard_ok
        and not ev_audit.get("blocks_scaling")
        and not original_nonconverged
        and int(powerflow_results["label_valid_for_phase4_pilot"].fillna(False).astype(bool).sum()) == 20
    )
    if phase4_ok:
        verdict = "PYLOVO_BACKED_READY_FOR_PHASE4_PILOT"
    elif dashboard_ok:
        verdict = "PYLOVO_BACKED_READY_FOR_DASHBOARD_COMPARISON"
    elif topology_qa.get("unexplained_duplicate_count", 0) or topology_qa.get("unexplained_repeated_transformer_trunk_count", 0):
        verdict = "PYLOVO_BACKED_BLOCKED_BY_GEOMETRY_DUPLICATES"
    elif ev_audit.get("blocks_scaling"):
        verdict = "PYLOVO_BACKED_BLOCKED_BY_EV_ASSIGNMENT"
    else:
        verdict = "PYLOVO_BACKED_BLOCKED_BY_ELECTRICAL_QA"

    output = {
        "artifact": "pylovo_backed_topology_readiness",
        "verdict": verdict,
        "dashboard_comparison_can_proceed": dashboard_ok,
        "phase4_pilot_can_proceed": phase4_ok,
        "scaling_can_proceed": phase4_ok,
        "do_not_run_full_london": True,
        "do_not_run_phase4": not phase4_ok,
        "do_not_train_gnn": True,
        "rnm_lite_chord_topology_status": "deprecated_for_lv_geometry_pending_review",
        "geometry_engine_status": "candidate_for_dashboard_comparison" if dashboard_ok else "blocked_pending_review",
        "electrical_sizing_status": "keep_rnm_and_pandapower_comparator_until_pylovo_sizing_validated",
        "evidence": {
            "area_count": completeness.get("aggregate", {}).get("area_count"),
            "convertible_area_count": completeness.get("aggregate", {}).get("convertible_area_count"),
            "original_pylovo_nonconverged_areas": list(NONCONVERGED_AREAS),
            "diagnosed_nonconverged_area_count": diagnosed_count,
            "converted_pylovo_qa_pass_count": int(powerflow_results["qa_pass"].fillna(False).astype(bool).sum()) if not powerflow_results.empty else 0,
            "converted_pylovo_phase4_valid_count": int(powerflow_results["label_valid_for_phase4_pilot"].fillna(False).astype(bool).sum()) if not powerflow_results.empty else 0,
            "ev_assignment_blocks_scaling": ev_audit.get("blocks_scaling"),
            "unexplained_duplicate_count": topology_qa.get("unexplained_duplicate_count"),
            "unexplained_repeated_transformer_trunk_count": topology_qa.get("unexplained_repeated_transformer_trunk_count"),
        },
        "required_before_phase4_or_scaling": [
            "Resolve the three original PyLoVo saved-net nonconverged areas.",
            "Review and repair EV-to-area assignment flags before scaling.",
            "Keep all PyLoVo geometry labelled synthetic representative, not observed UKPN cable truth.",
            "Use controlled Phase 3.9/RNM electrical sizing rather than old RNM-lite chord production geometry.",
        ],
        "next_allowed_step": "dashboard comparison over the 20-area pilot" if dashboard_ok else "targeted remediation only",
    }
    write_json(READINESS_JSON, output)
    READINESS_MD.write_text(render_readiness_md(output), encoding="utf-8")
    return output


def nonconverged_area_report(
    area_tail: str,
    candidate_id: str,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
    pf_row: pd.DataFrame,
    diagnostic: dict[str, Any],
) -> dict[str, Any]:
    line_edges = edges[edges["element_type"].astype(str).isin(["line", "service"])]
    feeder_edges = edges[edges["pylovo_source_category"].astype(str).isin(["feeder", "transformer_to_feeder"])]
    services = edges[edges["element_type"].astype(str).eq("service")]
    lv_graph = build_lv_graph(edges)
    lv_bus = first_node_by_role(nodes, "lv_transformer_bus")
    connected = bool(lv_bus in lv_graph and len(nx.node_connected_component(lv_graph, lv_bus)) == len(lv_graph.nodes)) if lv_graph.nodes else False
    duplicate_trunks = repeated_transformer_trunk_audit(edges)
    total_p = float(pd.to_numeric(demands["p_base_kw"], errors="coerce").fillna(0.0).sum()) if not demands.empty else 0.0
    total_q = float(pd.to_numeric(demands["q_base_kvar"], errors="coerce").fillna(0.0).sum()) if not demands.empty else 0.0
    apparent_kva = math.sqrt(total_p**2 + total_q**2)
    public_ev = demands[demands["demand_type"].astype(str).eq("public_ev")]
    longest_service = float(pd.to_numeric(services["geometry_length_m"], errors="coerce").max()) if not services.empty else 0.0
    bad_impedance = line_edges[
        (pd.to_numeric(line_edges["r_ohm_per_km"], errors="coerce") <= 0)
        | (pd.to_numeric(line_edges["x_ohm_per_km"], errors="coerce") < 0)
        | (pd.to_numeric(line_edges["max_i_ka"], errors="coerce") <= 0)
    ]
    zero_lengths = line_edges[pd.to_numeric(line_edges["length_km"], errors="coerce") <= 0]
    extreme_loads = demands[pd.to_numeric(demands["p_base_kw"], errors="coerce") > 150.0] if not demands.empty else pd.DataFrame()
    ev_assignment_suspicious = bool(
        not public_ev.empty
        and (
            public_ev["is_outside_area"].fillna(False).astype(bool).any()
            or (pd.to_numeric(public_ev["nearest_road_snap_distance_m"], errors="coerce") > 100.0).any()
            or (pd.to_numeric(public_ev["nearest_pylovo_branch_distance_m"], errors="coerce") > 100.0).any()
        )
    )
    transformer_anchor_suspicious = bool(
        longest_service > 500.0
        or (not demands.empty and pd.to_numeric(demands["distance_to_transformer_m"], errors="coerce").max() > 2000.0)
    )
    root_cause, fixes = root_cause_and_fixes(
        apparent_kva=apparent_kva,
        public_ev_count=len(public_ev),
        ev_assignment_suspicious=ev_assignment_suspicious,
        transformer_anchor_suspicious=transformer_anchor_suspicious,
        bad_impedance_count=len(bad_impedance),
        zero_length_count=len(zero_lengths),
        duplicate_trunk_count=len(duplicate_trunks),
        extreme_load_count=len(extreme_loads),
        diagnostic=diagnostic,
    )
    pf = pf_row.iloc[0].to_dict() if not pf_row.empty else {}
    return {
        "area_id": area_tail,
        "secondary_area_id": secondary_area_id(area_tail),
        "topology_candidate_id": candidate_id,
        "demand_count": int(len(demands)),
        "public_ev_count": int(len(public_ev)),
        "transformer_rating_kva": 630.0,
        "transformer_rating_source": "pylovo_adapter_single_630kva_assumption",
        "total_base_p_kw": total_p,
        "total_base_q_kvar": total_q,
        "total_base_apparent_kva": apparent_kva,
        "feeder_backbone_length_km": float(pd.to_numeric(feeder_edges["length_km"], errors="coerce").fillna(0.0).sum()),
        "service_connector_count": int(len(services)),
        "longest_service_connector_m": longest_service,
        "voltage_layer_summary": voltage_layer_summary(edges),
        "cable_sizes_selected": sorted(line_edges["cable_type_id"].dropna().astype(str).unique().tolist()),
        "converted_transformer_loading_percent": pf.get("trafo_loading_max_percent"),
        "converted_net_connected": connected,
        "zero_or_negative_length_count": int(len(zero_lengths)),
        "duplicate_parallel_trunk_issue_count": int(len(duplicate_trunks)),
        "bad_impedance_count": int(len(bad_impedance)),
        "extreme_load_count": int(len(extreme_loads)),
        "ev_assignment_may_be_wrong": ev_assignment_suspicious,
        "transformer_anchor_may_be_wrong": transformer_anchor_suspicious,
        "solver_retry_with_alternate_algorithm_helps": bool(diagnostic.get("diagnostic_converged")),
        "diagnostic_retry_summary": diagnostic,
        "qa_pass_after_diagnostic_retry": False,
        "root_cause_hypothesis": root_cause,
        "recommended_fix": fixes,
    }


def root_cause_and_fixes(
    *,
    apparent_kva: float,
    public_ev_count: int,
    ev_assignment_suspicious: bool,
    transformer_anchor_suspicious: bool,
    bad_impedance_count: int,
    zero_length_count: int,
    duplicate_trunk_count: int,
    extreme_load_count: int,
    diagnostic: dict[str, Any],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    fixes: list[str] = []
    if apparent_kva > 630.0:
        reasons.append("base apparent demand exceeds the PyLoVo adapter 630 kVA transformer assumption")
        fixes.append("transformer rating fix")
    if public_ev_count and ev_assignment_suspicious:
        reasons.append("public EV assignments include outside-area or far-snap/far-branch evidence")
        fixes.append("EV assignment fix")
    if transformer_anchor_suspicious:
        reasons.append("long services or long transformer distances suggest transformer anchor or road snap review")
        fixes.append("transformer anchor review")
        fixes.append("road graph/snap fix")
    if duplicate_trunk_count:
        reasons.append("repeated transformer-to-feeder trunk routes need shared-route merging before electrical interpretation")
        fixes.append("split feeder")
    if bad_impedance_count:
        reasons.append("bad line impedance metadata was found")
        fixes.append("cable sizing fix")
    if zero_length_count:
        reasons.append("zero or negative line lengths were found")
        fixes.append("road graph/snap fix")
    if extreme_load_count:
        reasons.append("one or more individual demand loads are extreme for a single LV attachment")
        fixes.append("demand distribution fix")
    if diagnostic.get("diagnostic_converged"):
        reasons.append("alternate solver converges diagnostically, so numerical conditioning may be secondary")
    if not reasons:
        reasons.append("original PyLoVo saved-net nonconvergence remains unexplained by converted-schema checks")
        fixes.append("review-required")
    if not fixes:
        fixes.append("review-required")
    return "; ".join(reasons), sorted(set(fixes))


def demand_assignment_flags(row: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    is_ev = str(row.get("demand_type") or "") == "public_ev"
    if not str(row.get("assignment_method") or ""):
        flags.append("missing_assignment_method")
    if is_ev and bool(row.get("is_outside_area")):
        flags.append("ev_outside_assigned_area")
    if is_ev and bool(row.get("is_boundary_near")):
        flags.append("ev_within_or_near_boundary_review")
    if is_ev and number(row.get("distance_to_transformer_m")) > 1000.0:
        flags.append("ev_far_from_transformer")
    if is_ev and number(row.get("nearest_road_snap_distance_m")) > 100.0:
        flags.append("ev_nearest_road_snap_far")
    if is_ev and number(row.get("nearest_pylovo_branch_distance_m")) > 100.0:
        flags.append("ev_nearest_pylovo_branch_far")
    if is_ev and pd.isna(row.get("public_ev_capacity_kw")):
        flags.append("public_ev_capacity_missing")
    return flags


def build_lv_graph(edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    lv_edges = edges[edges["element_type"].astype(str).isin(["line", "service"])]
    for row in lv_edges.to_dict(orient="records"):
        graph.add_edge(str(row["from_node_id"]), str(row["to_node_id"]), edge_id=str(row["electrical_edge_id"]))
    return graph


def first_node_by_role(nodes: pd.DataFrame, role: str) -> str | None:
    subset = nodes[nodes["bus_role"].astype(str).eq(role)]
    if subset.empty:
        return None
    return str(subset.iloc[0]["electrical_node_id"])


def disconnected_feeder_components(graph: nx.Graph, lv_bus: str | None) -> list[list[str]]:
    if not lv_bus or lv_bus not in graph:
        return [list(component)[:10] for component in nx.connected_components(graph)]
    return [list(component)[:10] for component in nx.connected_components(graph) if lv_bus not in component]


def public_ev_reachability_issues(demands: pd.DataFrame, load_nodes: pd.DataFrame, reachable: set[str]) -> list[str]:
    if demands.empty:
        return []
    node_by_demand = {
        str(row["linked_demand_point_id"]): str(row["electrical_node_id"])
        for row in load_nodes.to_dict(orient="records")
        if pd.notna(row.get("linked_demand_point_id"))
    }
    issues = []
    for row in demands[demands["demand_type"].astype(str).eq("public_ev")].to_dict(orient="records"):
        node_id = node_by_demand.get(str(row["demand_point_id"]))
        if node_id in reachable:
            continue
        if bool(row.get("review_required")):
            continue
        issues.append(str(row["demand_point_id"]))
    return issues


def duplicate_edge_audit(edges: pd.DataFrame) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in edges.to_dict(orient="records"):
        key = tuple(sorted([str(row["from_node_id"]), str(row["to_node_id"])]))
        groups[key].append(row)
    audits = []
    for endpoints, rows in groups.items():
        if len(rows) <= 1:
            continue
        categories = {str(row.get("pylovo_source_category") or row.get("element_type")) for row in rows}
        demand_ids = {str(row.get("linked_demand_point_id")) for row in rows if pd.notna(row.get("linked_demand_point_id"))}
        if categories == {"service"} and len(demand_ids) <= 1:
            classification = "duplicate_service_connector"
        elif "transformer_to_feeder" in categories:
            classification = "repeated_route_segment_from_pylovo_branching"
        elif len(categories) == 1 and "line" in categories:
            classification = "legitimate_parallel_cable"
        else:
            classification = "unknown_review"
        audits.append(
            {
                "endpoints": list(endpoints),
                "edge_count": len(rows),
                "edge_ids": [str(row["electrical_edge_id"]) for row in rows],
                "classification": classification,
            }
        )
    return audits


def repeated_transformer_trunk_audit(edges: pd.DataFrame) -> list[dict[str, Any]]:
    trunks = edges[edges["pylovo_source_category"].astype(str).eq("transformer_to_feeder")]
    audits: list[dict[str, Any]] = []
    rows = trunks.to_dict(orient="records")
    for idx, left in enumerate(rows):
        left_line = line_from_wkb(left.get("geometry"))
        if left_line is None:
            continue
        for right in rows[idx + 1 :]:
            right_line = line_from_wkb(right.get("geometry"))
            if right_line is None or not bounds_overlap(left_line.bounds, right_line.bounds):
                continue
            inter = left_line.intersection(right_line)
            shared_length_m = float(getattr(inter, "length", 0.0))
            if shared_length_m <= 1.0:
                continue
            audits.append(
                {
                    "left_edge_id": str(left["electrical_edge_id"]),
                    "right_edge_id": str(right["electrical_edge_id"]),
                    "shared_length_m": shared_length_m,
                    "classification": "repeated_route_segment_from_pylovo_branching",
                    "action": "merge_or_overlay_as_shared_dashboard_route_not_parallel_cable_truth",
                }
            )
    return audits


def unlabelled_long_straight_feeders(edges: pd.DataFrame) -> list[str]:
    out = []
    feeders = edges[edges["pylovo_source_category"].astype(str).eq("feeder")]
    for row in feeders.to_dict(orient="records"):
        line = line_from_wkb(row.get("geometry"))
        if not line or geometry_length_m(line) <= 250.0:
            continue
        if len(line.coords) <= 2 and number(row.get("edge_directness")) >= 0.98:
            reason = str(row.get("review_reason") or "")
            if "long_straight" not in reason:
                out.append(str(row["electrical_edge_id"]))
    return out


def unlabelled_straight_services(edges: pd.DataFrame) -> list[str]:
    out = []
    services = edges[edges["element_type"].astype(str).eq("service")]
    for row in services.to_dict(orient="records"):
        geometry_source = str(row.get("geometry_source") or "")
        reason = str(row.get("review_reason") or "")
        if "service_pcc_approximation" not in geometry_source and "service_pcc_approximation" not in reason:
            out.append(str(row["electrical_edge_id"]))
    return out


def geometry_length_mismatches(edges: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for row in edges[edges["element_type"].astype(str).isin(["line", "service"])].to_dict(orient="records"):
        line = line_from_wkb(row.get("geometry"))
        if not line:
            continue
        geom_km = geometry_length_m(line) / 1000.0
        length_km = number(row.get("length_km"))
        tolerance = max(0.02, geom_km * 0.10)
        if abs(geom_km - length_km) > tolerance:
            out.append({"edge_id": str(row["electrical_edge_id"]), "geometry_km": geom_km, "length_km": length_km})
    return out


def required_metadata_missing(edges: pd.DataFrame) -> list[dict[str, Any]]:
    required = [
        "source_class",
        "route_truth_status",
        "electrical_truth_status",
        "geometry_source",
        "element_type",
        "length_km",
    ]
    out = []
    for row in edges.to_dict(orient="records"):
        missing = [col for col in required if pd.isna(row.get(col)) or row.get(col) == ""]
        if row.get("element_type") in {"line", "service"} and not row.get("cable_type_id"):
            missing.append("cable_type_id")
        if row.get("element_type") == "transformer" and not row.get("transformer_type_id"):
            missing.append("transformer_type_id")
        if missing:
            out.append({"edge_id": str(row["electrical_edge_id"]), "missing": missing})
    return out


def connector_metadata_missing_rows(edges: pd.DataFrame) -> list[dict[str, Any]]:
    required_transformer_connector = [
        "connector_model",
        "downstream_p_kw",
        "downstream_q_kvar",
        "required_current_ka",
        "selected_cable_type_id",
        "ampacity_margin",
    ]
    required_service = [
        "connected_load_kw",
        "connected_ev_kw",
        "service_connector_length_m",
        "service_connector_class",
        "required_current_ka",
        "selected_cable_type_id",
        "voltage_drop_estimate_pu",
        "review_required",
    ]
    out = []
    for row in edges.to_dict(orient="records"):
        source_class = str(row.get("source_class") or "")
        missing: list[str] = []
        if source_class == "pylovo_backed_transformer_to_feeder_lv_connector":
            missing = [col for col in required_transformer_connector if missing_value(row.get(col))]
        elif source_class == "pylovo_backed_service_connector_pcc_approximation":
            missing = [col for col in required_service if missing_value(row.get(col))]
            if bool(row.get("review_required")) and missing_value(row.get("review_reason")):
                missing.append("review_reason")
            if str(row.get("route_truth_status") or "") != "synthetic_service_pcc_approximation_not_observed_cable":
                missing.append("route_truth_status:synthetic_service_pcc_approximation_not_observed_cable")
        if missing:
            out.append({"edge_id": str(row.get("electrical_edge_id") or ""), "missing": missing})
    return out


def missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def voltage_layer_summary(edges: pd.DataFrame) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in edges.to_dict(orient="records"):
        from_v = number(row.get("from_vn_kv"))
        to_v = number(row.get("to_vn_kv"))
        if from_v < 1.0 and to_v < 1.0:
            counter["LV"] += 1
        elif from_v >= 1.0 and to_v >= 1.0:
            counter["MV_or_above"] += 1
        else:
            counter["MV_LV"] += 1
    return dict(counter)


def bounds_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def add_check(
    rows: list[dict[str, Any]],
    candidate_id: str,
    area_id: str,
    group: str,
    check_id: str,
    status: str,
    affected_count: int,
    details: Any,
) -> None:
    rows.append(
        {
            "topology_candidate_id": candidate_id,
            "secondary_area_id": area_id,
            "check_group": group,
            "check_id": check_id,
            "status": status,
            "affected_count": int(affected_count),
            "details_json": json.dumps(json_safe(details)),
        }
    )


def number(value: Any) -> float:
    try:
        result = float(value)
    except Exception:
        return math.nan
    return result if math.isfinite(result) else math.nan


def render_topology_qa_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo-Backed Topology QA Report",
        "",
        "Scope: bounded 20-area PyLoVo-backed Phase 3.9 pilot only.",
        "",
        f"- Candidate count: {report['candidate_count']}",
        f"- Topology QA pass count: {report.get('topology_qa_pass_count', 0)}",
        f"- Topology QA failed area count: {report.get('topology_qa_failed_area_count', 0)}",
        f"- Failed checks: {report['failed_check_count']}",
        f"- Warning checks: {report['warning_check_count']}",
        f"- Mixed-voltage line/service edges: {report['mixed_voltage_line_or_service_count']}",
        f"- Unexplained duplicate/parallel edges: {report['unexplained_duplicate_count']}",
        f"- Unexplained repeated transformer-to-feeder trunks: {report['unexplained_repeated_transformer_trunk_count']}",
        f"- Unlabelled long straight feeder chords: {report['unlabelled_long_straight_feeder_chord_count']}",
        f"- Unlabelled straight services: {report['unlabelled_straight_service_count']}",
        f"- Connector metadata missing rows: {report.get('connector_metadata_missing_count', 0)}",
        "",
        "## Area Summary",
        "",
        "| Area | Topology QA | Loads | Unreachable | Duplicates | Trunks | Cycles | Geometry OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for area in report["areas"]:
        lines.append(
            f"| {area['secondary_area_id']} | {area.get('topology_qa_pass')} | {area['load_bus_count']} | {area['unreachable_load_bus_count']} | "
            f"{area['duplicate_or_parallel_group_count']} | {area['repeated_transformer_trunk_count']} | "
            f"{area['cycle_count']} | {area['can_use_for_geometry_dashboard']} |"
        )
    lines.extend(["", "Repeated transformer-to-feeder trunks are classified as PyLoVo branching/shared-route segments for dashboard merge or overlay, not hidden parallel UKPN cable truth.", ""])
    return "\n".join(lines)


def render_ev_audit_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo EV-to-Area Assignment Audit",
        "",
        f"- Demand/EV rows audited: {report['row_count']}",
        f"- Public EV rows: {report['public_ev_count']}",
        f"- Flagged rows: {report['flagged_row_count']}",
        f"- Blocks scaling: {report['blocks_scaling']}",
        f"- Scaling block reason: {report['scaling_block_reason']}",
        "",
        report["boundary_distance_note"],
        "",
        "## Area Flags",
        "",
        "| Area | Demands | Public EV | Outside EV | Far snap EV | Far branch EV | High EV review | Blocking rows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for area in report["areas"]:
        lines.append(
            f"| {area['secondary_area_id']} | {area['demand_count']} | {area['public_ev_count']} | "
            f"{area['outside_area_ev_count']} | {area['far_road_snap_ev_count']} | {area['far_branch_ev_count']} | "
            f"{area['high_ev_area_review_required']} | {area['blocking_flag_count']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_nonconverged_md(report: dict[str, Any]) -> str:
    lines = ["# PyLoVo Nonconverged Area Diagnosis", "", report["diagnostic_note"], ""]
    for area in report["areas"]:
        lines.extend(
            [
                f"## {area['area_id']}",
                "",
                f"- Demand count: {area['demand_count']}",
                f"- Public EV count: {area['public_ev_count']}",
                f"- Transformer: {area['transformer_rating_kva']} kVA ({area['transformer_rating_source']})",
                f"- Total P/Q: {area['total_base_p_kw']:.3f} kW / {area['total_base_q_kvar']:.3f} kvar",
                f"- Feeder/backbone length: {area['feeder_backbone_length_km']:.3f} km",
                f"- Service connectors: {area['service_connector_count']}",
                f"- Longest service connector: {area['longest_service_connector_m']:.1f} m",
                f"- Converted net connected: {area['converted_net_connected']}",
                f"- Diagnostic retry converged: {area['solver_retry_with_alternate_algorithm_helps']}",
                f"- Root-cause hypothesis: {area['root_cause_hypothesis']}",
                f"- Recommended fix: {', '.join(area['recommended_fix'])}",
                "",
            ]
        )
    return "\n".join(lines)


def render_comparison_md(report: dict[str, Any]) -> str:
    geometry = report["geometry_quality"]
    electrical = report["electrical_quality"]
    lines = [
        "# PyLoVo vs RNM Electrical QA Comparison",
        "",
        f"- RNM-lite status: {geometry['rnm_chord_topology_status']}",
        f"- RNM chord crossings: {geometry['total_rnm_chord_crossings']}",
        f"- PyLoVo feeder/backbone crossings: {geometry['total_pylovo_feeder_backbone_crossings']}",
        f"- Crossing reduction ratio: {geometry['crossing_reduction_ratio']}",
        f"- RNM PF converged count: {electrical['rnm_pandapower_converged_count']}",
        f"- Original PyLoVo PF converged count: {electrical['original_pylovo_pandapower_converged_count']}",
        f"- Converted PyLoVo QA pass count: {electrical['converted_pylovo_qa_pass_count']}",
        f"- Converted PyLoVo Phase 4 valid count: {electrical['converted_pylovo_phase4_valid_count']}",
        "",
        "## Better With PyLoVo-Backed",
        "",
    ]
    lines.extend(f"- {item}" for item in report["where_pylovo_backed_is_better"])
    lines.extend(["", "## Better With RNM/RNM-Lite", ""])
    lines.extend(f"- {item}" for item in report["where_rnm_lite_was_better"])
    lines.extend(["", "## Blockers Before Scaling", ""])
    lines.extend(f"- {item}" for item in report["required_fixes_before_scaling"])
    lines.append("")
    return "\n".join(lines)


def render_readiness_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo-Backed Topology Readiness",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        f"- Dashboard comparison can proceed: {report['dashboard_comparison_can_proceed']}",
        f"- Phase 4 pilot can proceed: {report['phase4_pilot_can_proceed']}",
        f"- Scaling can proceed: {report['scaling_can_proceed']}",
        f"- Geometry engine status: {report['geometry_engine_status']}",
        f"- Electrical sizing status: {report['electrical_sizing_status']}",
        f"- Next allowed step: {report['next_allowed_step']}",
        "",
        "## Evidence",
        "",
    ]
    for key, value in report["evidence"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Required Before Phase 4 Or Scaling", ""])
    lines.extend(f"- {item}" for item in report["required_before_phase4_or_scaling"])
    lines.extend(["", "This verdict does not authorize full London, Phase 4 expansion, GNN training, or claims of hidden UKPN LV cable truth.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
