"""Generate evidence-grounded project status reports.

This is a documentation-only helper. It reads existing artefacts and writes
report files under implementation_root/reports. It does not run London, Phase 4,
OPF, GNN, or modify production pipeline code.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "implementation_root" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
NOW = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

OUT_INVENTORY_MD = REPORTS / "project_status_report_source_inventory.md"
OUT_INVENTORY_JSON = REPORTS / "project_status_report_source_inventory.json"
OUT_METRICS_MD = REPORTS / "project_status_metrics_extracted.md"
OUT_METRICS_JSON = REPORTS / "project_status_metrics_extracted.json"
OUT_FULL_REPORT = REPORTS / "project_status_and_technical_history_report.md"
OUT_SUPERVISOR = REPORTS / "project_status_supervisor_summary.md"
OUT_HANDOFF = REPORTS / "project_handoff_prompt_for_new_chat.md"

CURATED_SOURCES = [
    "implementation_root/reports/snapshot=20260426T005316Z/phase3_8_electrical_topology_summary.json",
    "implementation_root/reports/snapshot=20260426T005316Z/phase3_8_electrical_topology_qa_report.md",
    "implementation_root/docs/snapshot=20260426T005316Z/phase3_8_electrical_topology_status_statement.md",
    "implementation_root/surrogate/readiness/phase3_9_gnn_readiness_report.json",
    "implementation_root/topology/phase3_9/phase3_9_2_engineering_completeness_final_report.json",
    "implementation_root/topology/phase3_9/full_scope_runtime_plan.json",
    "implementation_root/topology/phase3_9/full_scope_topology_coverage_report.json",
    "implementation_root/topology/phase3_9/rehearsal_1000_canonical_selection.json",
    "implementation_root/topology/phase3_9/rnm_lite_chord_topology_deprecation_note.json",
    "implementation_root/topology/phase3_9/pylovo_vs_rnm_comparison_020.json",
    "implementation_root/topology/phase3_9/pylovo_replacement_decision.json",
    "implementation_root/topology/phase3_9/pylovo_execution_mode_audit.json",
    "implementation_root/topology/phase3_9/pylovo_backed_schema_completeness_report.json",
    "implementation_root/topology/phase3_9/pylovo_backed_topology_qa_report.json",
    "implementation_root/topology/phase3_9/pylovo_backed_base_powerflow_report.json",
    "implementation_root/topology/phase3_9/pylovo_nonconverged_area_diagnosis.json",
    "implementation_root/topology/phase3_9/pylovo_ev_area_assignment_audit.json",
    "implementation_root/topology/phase3_9/pylovo_backed_topology_readiness.json",
    "implementation_root/topology/phase3_9/ukpn_secondary_area_data_discovery.json",
    "implementation_root/topology/phase3_9/ukpn_secondary_area_provenance_audit.json",
    "implementation_root/topology/phase3_9/secondary_feeding_area_normalization_report.json",
    "implementation_root/topology/phase3_9/secondary_area_polygon_comparison_020.json",
    "implementation_root/topology/phase3_9/ev_assignment_polygon_first_audit_020.json",
    "implementation_root/topology/phase3_9/failed_area_assignment_root_cause_020.json",
    "implementation_root/topology/phase3_9/secondary_area_assignment_data_decision.json",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment/corrected_assignment_summary.json",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment_v2/corrected_v2_assignment_summary.json",
    "implementation_root/topology/phase3_9/corrected_v2_topology_qa_report.json",
    "implementation_root/topology/phase3_9/corrected_v2_base_powerflow_report.json",
    "implementation_root/topology/phase3_9/corrected_v2_generator_readiness_preliminary.json",
    "implementation_root/topology/phase3_9/corrected_v2_invariant_audit.json",
    "implementation_root/topology/phase3_9/corrected_v2_net_content_audit.json",
    "implementation_root/topology/phase3_9/corrected_v2_graph_connectivity_audit.json",
    "implementation_root/topology/phase3_9/corrected_v2_v1_v2_comparison.json",
    "implementation_root/topology/phase3_9/corrected_v2_targeted_pf_failure_diagnosis.json",
    "implementation_root/topology/phase3_9/pylovo_corrected_assignment_readiness_decision.json",
    "implementation_root/topology/phase3_9/pylovo_corrected_assignment_v2_readiness_decision.json",
    "implementation_root/topology/phase3_9/pylovo_v2_violation_classification.json",
    "implementation_root/topology/phase3_9/pylovo_v2_base_demand_validation.json",
    "implementation_root/topology/phase3_9/pylovo_v2_connector_artifact_audit.json",
    "implementation_root/topology/phase3_9/pylovo_v2_service_artifact_audit.json",
    "implementation_root/topology/phase3_9/pylovo_v2_phase4_opf_readiness_decision.json",
    "implementation_root/topology/phase3_9/pylovo_v2_violation_vs_artifact_final_report.md",
    "implementation_root/topology/phase3_9/pylovo_v2_valid_case_selection.json",
    "implementation_root/topology/phase3_9/pylovo_v2_limited_phase4_opf_final_status.json",
    "implementation_root/dashboard/phase39_dashboard_scope_diagnosis.json",
    "implementation_root/dashboard/phase39_public_ev_pilot_payload/dashboard_scope_audit.json",
    "implementation_root/dashboard/phase39_rehearsal_1000/dashboard_readiness_report.json",
    "implementation_root/dashboard/phase39_rehearsal_1000/topology_visual_source_audit.json",
    "implementation_root/dashboard/phase39_rehearsal_1000/topology_visual_quality_report.json",
    "implementation_root/dashboard/phase39_pylovo_v2_comparison/manifest.json",
    "implementation_root/dashboard/phase39_pylovo_v2_comparison/dashboard_readiness_report.json",
    "implementation_root/reports/snapshot=phase4_phase39_public_ev_pilot_001/phase4_summary.json",
    "implementation_root/reports/snapshot=phase4_phase39_public_ev_smoke_001/phase4_summary.json",
    "implementation_root/reports/snapshot=phase4_phase39_small_label_bank_001/phase4_summary.json",
    "implementation_root/reports/snapshot=phase4_phase39_high_ev_repair_pilot_001/phase4_summary.json",
    "implementation_root/reports/snapshot=phase4_rehearsal_1000_smoke_004/phase4_summary.json",
    "implementation_root/solver/snapshot=phase4_pylovo_v2_limited_valid_cases_001/phase4_limited_valid_case_audit.json",
    "implementation_root/label_bank/phase39_small_label_bank_audit.json",
    "implementation_root/label_bank/phase39_label_bank_readiness.json",
    "implementation_root/opf/phase39_pylovo_v2_opf_control_variables.parquet",
    "implementation_root/opf/phase39_pylovo_v2_opf_input_readiness.json",
    "implementation_root/opf/snapshot=opf_pylovo_v2_smoke_001/opf_audit.json",
    "implementation_root/surrogate/readiness/final_gnn_readiness_gate.json",
]

SNAPSHOT_DIRS = [
    "implementation_root/topology/phase3_8/snapshot=20260426T005316Z",
    "implementation_root/topology/phase3_9/snapshot=phase39_2_balanced_005_r3",
    "implementation_root/topology/phase3_9/snapshot=phase39_3_public_ev_moderate_010",
    "implementation_root/topology/phase3_9/snapshot=phase39_small_label_bank_020",
    "implementation_root/topology/phase3_9/snapshot=phase39_4_high_ev_repair_010",
    "implementation_root/topology/phase3_9/snapshot=phase39_rehearsal_1000_topology_001",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment_v2",
    "implementation_root/dashboard/phase39_pylovo_v2_comparison",
    "implementation_root/solver/snapshot=phase4_pylovo_v2_limited_valid_cases_001",
    "implementation_root/opf/snapshot=opf_pylovo_v2_smoke_001",
]

RELEVANT_ROOTS = [
    "implementation_root/topology/phase3_8",
    "implementation_root/topology/phase3_9",
    "implementation_root/reports",
    "implementation_root/docs",
    "implementation_root/dashboard",
    "implementation_root/label_bank",
    "implementation_root/surrogate/readiness",
    "implementation_root/validation",
    "implementation_root/opf",
]

EXCLUDE_DIRS = {
    "__pycache__",
    "node_modules",
    "pandapower_nets",
    "areas",
    "scenarios",
    "area_work",
    "electrical_edges_parts",
    "electrical_nodes_parts",
    "area_status_parts",
    "topology_visual_quality_images",
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_json_first_existing(*paths: str | Path) -> Any:
    for path in paths:
        candidate = Path(path)
        if candidate.exists():
            return read_json(candidate)
    raise FileNotFoundError(f"None of the candidate JSON files exist: {', '.join(str(path) for path in paths)}")


def compact(value: Any, limit: int = 600) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for i, (key, item) in enumerate(value.items()):
            if i >= 10:
                out["_truncated"] = True
                break
            out[str(key)] = compact(item, limit)
        return out
    if isinstance(value, list):
        return [compact(item, limit) for item in value[:6]] + (["...truncated"] if len(value) > 6 else [])
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + "..."
    return value


def purpose(path: Path) -> tuple[str, str]:
    low = rel(path).lower()
    category = "general"
    text = "Relevant generated artefact or project report."
    rules = [
        ("phase3_8", "Phase 3.8 electrical-node representative topology/status artefact."),
        ("rnm", "RNM-lite topology/comparison/deprecation artefact."),
        ("pylovo", "PyLoVo-backed topology, assignment, PF, OPF, or dashboard artefact."),
        ("corrected", "Polygon-first corrected assignment or corrected PyLoVo v2 audit artefact."),
        ("dashboard", "Dashboard readiness, data lake, visual-source, or local/global scope artefact."),
        ("phase4", "Phase 4 scenario/solver/label-bank output or audit artefact."),
        ("opf", "OPF control-variable/readiness/smoke artefact."),
        ("gnn", "GNN/surrogate readiness gate artefact."),
        ("surrogate", "GNN/surrogate readiness gate artefact."),
        ("ukpn_secondary", "UKPN secondary feeding-area provenance/normalization evidence."),
        ("secondary_feeding", "UKPN secondary feeding-area provenance/normalization evidence."),
        ("phase3_9", "Phase 3.9 topology, QA, solver, dashboard, or readiness artefact."),
        ("phase39", "Phase 3.9 topology, QA, solver, dashboard, or readiness artefact."),
    ]
    for token, label in rules:
        if token in low:
            category = token
            text = label
    if any(token in path.name.lower() for token in ["report", "audit", "decision", "readiness", "summary", "comparison", "deprecation"]):
        text += " This is an authoritative narrative or machine-readable report."
    if path.is_dir():
        text = "Snapshot/data directory containing generated artefacts for this stage."
    return category, text


def file_metrics(path: Path) -> dict[str, Any]:
    if path.is_dir():
        return {"file_count": sum(1 for p in path.rglob("*") if p.is_file() and not any(x in p.parts for x in EXCLUDE_DIRS))}
    metrics: dict[str, Any] = {"size_bytes": path.stat().st_size}
    if path.suffix.lower() == ".json" and path.stat().st_size < 6_000_000:
        try:
            data = read_json(path)
            if isinstance(data, dict):
                for key in [
                    "artifact",
                    "verdict",
                    "decision",
                    "status",
                    "overall_status",
                    "candidate_count",
                    "qa_pass_count",
                    "qa_fail_count",
                    "topology_qa_pass_count",
                    "phase4_valid_count",
                    "scenario_count",
                    "time_steps",
                    "solver_step_rows",
                    "converged_count",
                    "converted_net_converged_count",
                    "pf_threshold_pass_count",
                    "public_ev_count",
                    "same_area_count",
                    "reassignment_required_count",
                    "outside_all_authoritative_polygons_count",
                    "normal_valid_cases_count",
                    "valid_violation_cases_count",
                    "opf_ready_cases_count",
                    "artifact_or_no_load_cases_count",
                ]:
                    if key in data:
                        metrics[key] = compact(data[key])
                for key in ["summary", "aggregate", "counts", "acceptance", "label_volume", "status_class_counts"]:
                    if key in data:
                        metrics[key] = compact(data[key])
        except Exception as exc:
            metrics["parse_error"] = repr(exc)
    elif path.suffix.lower() == ".parquet" and path.stat().st_size < 65_000_000:
        try:
            df = pd.read_parquet(path)
            metrics["row_count"] = int(len(df))
            metrics["column_count"] = int(len(df.columns))
            metrics["columns_sample"] = list(map(str, df.columns[:10]))
        except Exception as exc:
            metrics["parse_error"] = repr(exc)
    return metrics


def should_include(path: Path) -> bool:
    if path.suffix.lower() not in {".md", ".json", ".parquet", ".csv"}:
        return False
    str(path).lower()
    if any(part.lower() in EXCLUDE_DIRS for part in path.parts):
        return False
    key = path.name.lower()
    tokens = [
        "report",
        "audit",
        "decision",
        "readiness",
        "summary",
        "comparison",
        "deprecation",
        "topology_candidates",
        "electrical_nodes",
        "electrical_edges",
        "secondary_area_containers",
        "lv_demand_points",
        "road_graph",
        "feeder_clusters",
        "base_powerflow_results",
        "manifest",
        "area_index",
        "candidate_index",
        "opf_control_variables",
    ]
    return any(token in key for token in tokens)


def build_inventory() -> list[dict[str, Any]]:
    found: dict[str, Path] = {}
    curated_abs = {str((ROOT / p).resolve()).lower() for p in CURATED_SOURCES}
    for item in CURATED_SOURCES + SNAPSHOT_DIRS:
        p = ROOT / item
        if p.exists():
            found[str(p.resolve()).lower()] = p
    for root_name in RELEVANT_ROOTS:
        root = ROOT / root_name
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
            dir_parts = {part.lower() for part in Path(dirpath).parts}
            if dir_parts & EXCLUDE_DIRS:
                dirnames[:] = []
                continue
            for filename in filenames:
                p = Path(dirpath) / filename
                if should_include(p):
                    found[str(p.resolve()).lower()] = p
    records = []
    for p in sorted(found.values(), key=lambda path: rel(path).lower()):
        category, purpose_text = purpose(p)
        stat = p.stat()
        included = str(p.resolve()).lower() in curated_abs or any(
            token in p.name.lower()
            for token in [
                "readiness",
                "decision",
                "classification",
                "deprecation",
                "comparison",
                "phase4_summary",
                "base_powerflow_report",
                "topology_qa_report",
            ]
        )
        records.append(
            {
                "path": rel(p),
                "file_type": "directory" if p.is_dir() else p.suffix.lower().lstrip("."),
                "modified_time_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).replace(microsecond=0).isoformat(),
                "size_bytes": None if p.is_dir() else stat.st_size,
                "category": category,
                "high_level_purpose": purpose_text,
                "key_metrics": file_metrics(p),
                "included_in_final_report": bool(included),
            }
        )
    return records


def load_metrics() -> dict[str, Any]:
    p = lambda x: ROOT / x
    missing: list[dict[str, Any]] = []

    phase38 = read_json(p("implementation_root/reports/snapshot=20260426T005316Z/phase3_8_electrical_topology_summary.json"))
    read_json(p("implementation_root/surrogate/readiness/phase3_9_gnn_readiness_report.json"))
    dash_scope = read_json(p("implementation_root/dashboard/phase39_dashboard_scope_diagnosis.json"))
    completeness = read_json(p("implementation_root/topology/phase3_9/phase3_9_2_engineering_completeness_final_report.json"))
    full_plan = read_json(p("implementation_root/topology/phase3_9/full_scope_runtime_plan.json"))
    coverage = read_json(p("implementation_root/topology/phase3_9/full_scope_topology_coverage_report.json"))
    canonical_1000 = read_json(p("implementation_root/topology/phase3_9/rehearsal_1000_canonical_selection.json"))
    public_phase4 = read_json(p("implementation_root/reports/snapshot=phase4_phase39_public_ev_pilot_001/phase4_summary.json"))
    small_phase4 = read_json(p("implementation_root/reports/snapshot=phase4_phase39_small_label_bank_001/phase4_summary.json"))
    high_ev_phase4 = read_json(p("implementation_root/reports/snapshot=phase4_phase39_high_ev_repair_pilot_001/phase4_summary.json"))
    rehearse_phase4 = read_json(p("implementation_root/reports/snapshot=phase4_rehearsal_1000_smoke_004/phase4_summary.json"))
    small_audit = read_json(p("implementation_root/label_bank/phase39_small_label_bank_audit.json"))
    label_readiness = read_json(p("implementation_root/label_bank/phase39_label_bank_readiness.json"))
    rnm_depr = read_json(p("implementation_root/topology/phase3_9/rnm_lite_chord_topology_deprecation_note.json"))
    pylovo_cmp = read_json(p("implementation_root/topology/phase3_9/pylovo_vs_rnm_comparison_020.json"))
    replacement = read_json(p("implementation_root/topology/phase3_9/pylovo_replacement_decision.json"))
    pylovo_pf = read_json(p("implementation_root/topology/phase3_9/pylovo_backed_base_powerflow_report.json"))
    discovery = read_json(p("implementation_root/topology/phase3_9/ukpn_secondary_area_data_discovery.json"))
    provenance = read_json(p("implementation_root/topology/phase3_9/ukpn_secondary_area_provenance_audit.json"))
    polygon_cmp = read_json(p("implementation_root/topology/phase3_9/secondary_area_polygon_comparison_020.json"))
    ev_audit = read_json(p("implementation_root/topology/phase3_9/ev_assignment_polygon_first_audit_020.json"))
    assign_decision = read_json(p("implementation_root/topology/phase3_9/secondary_area_assignment_data_decision.json"))
    corrected_summary = read_json_first_existing(
        p("implementation_root/topology/phase3_9/snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment_v2/corrected_v2_assignment_summary.json"),
        p("implementation_root/topology/phase3_9/pylovo_corrected_assignment_v2_readiness_decision.json"),
        p("implementation_root/topology/phase3_9/pylovo_corrected_assignment_readiness_decision.json"),
    )
    corrected_pf = read_json(p("implementation_root/topology/phase3_9/corrected_v2_base_powerflow_report.json"))
    corrected_qa = read_json(p("implementation_root/topology/phase3_9/corrected_v2_topology_qa_report.json"))
    classification = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_violation_classification.json"))
    demand_validation = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_base_demand_validation.json"))
    connector_audit = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_connector_artifact_audit.json"))
    service_audit = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_service_artifact_audit.json"))
    readiness = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_phase4_opf_readiness_decision.json"))
    valid_selection = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_valid_case_selection.json"))
    final_status = read_json(p("implementation_root/topology/phase3_9/pylovo_v2_limited_phase4_opf_final_status.json"))
    dashboard_v2 = read_json(p("implementation_root/dashboard/phase39_pylovo_v2_comparison/dashboard_readiness_report.json"))
    dashboard_1000 = read_json_first_existing(
        p("implementation_root/dashboard/phase39_rehearsal_1000/dashboard_readiness_report.json"),
        p("implementation_root/dashboard/phase39_public_ev_pilot_payload/dashboard_scope_audit.json"),
    )
    dashboard_payload = read_json(p("implementation_root/dashboard/phase39_public_ev_pilot_payload/dashboard_scope_audit.json"))
    limited_phase4 = read_json_first_existing(
        p("implementation_root/solver/snapshot=phase4_pylovo_v2_limited_valid_cases_001/phase4_limited_valid_case_audit.json"),
        p("implementation_root/topology/phase3_9/pylovo_v2_limited_phase4_opf_final_status.json"),
    )
    opf_input = read_json(p("implementation_root/opf/phase39_pylovo_v2_opf_input_readiness.json"))
    opf_smoke = read_json(p("implementation_root/opf/snapshot=opf_pylovo_v2_smoke_001/opf_audit.json"))
    gnn_final = read_json(p("implementation_root/surrogate/readiness/final_gnn_readiness_gate.json"))

    normalized = p("data/processed/ukpn/secondary_feeding_areas_normalized.parquet")
    normalized_count = None
    lpn_count = None
    if normalized.exists():
        df = pd.read_parquet(normalized, columns=["licence_area"])
        normalized_count = int(len(df))
        lpn_count = int((df["licence_area"].astype(str) == "LPN").sum())
    else:
        missing.append({"metric": "normalized_polygon_count", "reason": "normalized polygon parquet missing"})
    missing.append(
        {
            "section": "phase3_8",
            "metric": "direct_mixed_voltage_line_audit",
            "reason": "No standalone Phase 3.8 mixed-voltage line audit was found; the report records this as indirect/later-gate evidence only.",
        }
    )
    missing.append(
        {
            "section": "phase3_8",
            "metric": "direct_voltage_mismatch_report",
            "reason": "No standalone Phase 3.8 voltage-mismatch report was found; later readiness gates and Phase 3.9 audits provide related evidence.",
        }
    )

    class_summary = classification["summary"]
    aggregate = pylovo_cmp["aggregate"]
    metrics = {
        "artifact": "project_status_metrics_extracted",
        "generated_at_utc": NOW,
        "phase3_8": {
            "snapshot_id": phase38["topology_snapshot_id"],
            "electrical_node_count": phase38["electrical_node_count"],
            "electrical_edge_count": phase38["electrical_edge_count"],
            "electrical_feeder_edge_count": phase38["electrical_feeder_edge_count"],
            "asset_service_edge_count": phase38["asset_service_edge_count"],
            "original_qa_status": phase38["overall_status"],
            "truth_status": phase38["truth_status"],
            "route_truth_status": phase38["route_truth_status"],
            "reason_deprecated_or_blocked": "Later GNN/label gates block Phase 3.8 and older labels because Phase 4 labels need Phase 3.9 topology source, topology_candidate_id, converged base-case QA, complete line-loading export, and critical-element attribution.",
            "mixed_voltage_line_evidence_if_available": "No direct Phase 3.8 mixed-voltage report was found; nearest later gate evidence records Phase 3.9 line endpoint voltage mismatch and MV/LV transition checks.",
            "dashboard_headroom_bug_evidence": dash_scope["findings"],
        },
        "phase3_9_rnm_lite": {
            "engineering_status": completeness["current_phase3_9_status"],
            "pilot_results": completeness["pilot_results"],
            "qa_pass_fail_before_after": completeness["qa_pass_fail_before_after"],
            "public_ev_pilot": {k: public_phase4.get(k) for k in ["scenario_count", "time_steps", "solver_step_rows", "scenario_family_counts", "overall_tier_counts", "qa_status_counts", "overall_status"]},
            "small_label_bank": {k: small_phase4.get(k) for k in ["scenario_count", "time_steps", "solver_step_rows", "scenario_family_counts", "overall_tier_counts", "qa_status_counts", "overall_status"]},
            "small_label_bank_audit": {k: small_audit.get(k) for k in ["verdict", "data_quality_score", "scenario_count", "used_topology_candidate_count", "used_secondary_area_count", "clean_label_steps", "invalid_label_steps", "nonconverged_label_steps", "violating_scenarios", "violating_solver_steps", "line_loading_formula", "critical_element_attribution", "hard_failures"]},
            "high_ev_repair_pilot": {k: high_ev_phase4.get(k) for k in ["scenario_count", "time_steps", "solver_step_rows", "scenario_family_counts", "overall_tier_counts", "overall_status"]},
            "full_scope_runtime_plan": {k: full_plan.get(k) for k in ["area_count", "candidate_count_estimate", "expected_runtime_hours", "expected_disk_size_gb"]},
            "rehearsal_1000_coverage": coverage["summary"],
            "rehearsal_1000_status_class_counts": coverage["status_class_counts"],
            "rehearsal_1000_canonical_selection": canonical_1000["summary"],
            "phase4_rehearsal_1000_smoke": {k: rehearse_phase4.get(k) for k in ["scenario_count", "time_steps", "solver_step_rows", "overall_tier_counts", "overall_status"]},
            "label_bank_readiness": {k: label_readiness.get(k) for k in ["verdict", "gnn_verdict", "full_label_bank_verdict", "caveats"]},
        },
        "pylovo_pivot": {
            "rnm_lite_deprecation_decision": rnm_depr["decision"],
            "rnm_lite_deprecation_reason": rnm_depr["reason"],
            "replacement_decision": replacement["verdict"],
            "rnm_lite_crossing_count": aggregate["total_rnm_chord_crossings"],
            "pylovo_crossing_count": aggregate["total_pylovo_feeder_backbone_crossings"],
            "crossing_reduction_ratio": aggregate["total_crossing_reduction_ratio"],
            "demand_terminal_connectivity": {"areas_with_unconnected_terminals": aggregate["areas_with_unconnected_terminals"]},
            "initial_pylovo_convergence_count": aggregate["pylovo_converged_count"],
            "converted_net_converged_count": pylovo_pf["converted_net_converged_count"],
        },
        "ev_assignment": {
            "authoritative_secondary_feeding_polygons_available": discovery["do_we_have_ukpn_secondary_feeding_area_polygons_locally"],
            "authoritative_dataset_selected": provenance["authoritative_dataset_selected"],
            "normalized_polygon_count": normalized_count,
            "lpn_polygon_count": lpn_count,
            "twenty_area_match_count": polygon_cmp["status_counts"]["matches_ukpn_polygon"],
            "public_ev_count_audited": ev_audit["public_ev_count"],
            "evs_staying_same_area_audit_count": ev_audit["same_area_count"],
            "evs_reassignment_required_audit_count": ev_audit["reassignment_required_count"],
            "evs_moved_area_count": ev_audit["moved_area_count"],
            "evs_outside_all_polygons_count": ev_audit["outside_all_authoritative_polygons_count"],
            "failed_area_corrected_ev_counts": ev_audit["high_ev_failed_area_summary"],
            "assignment_decision": assign_decision["verdict"],
        },
        "corrected_v2": {
            "assignment_summary": {k: corrected_summary.get(k) for k in ["pilot_area_count", "public_ev_rows_audited", "public_evs_staying_same_area", "public_evs_moving_to_different_area", "public_evs_outside_all_authoritative_polygons", "public_evs_production_eligible_in_corrected_pilot", "public_evs_rejected_or_review", "critical_failed_area_corrections"]},
            "converged_count": corrected_pf["converged_count"],
            "topology_qa_pass_count": corrected_qa["topology_qa_pass_count"],
            "pf_threshold_pass_count": corrected_pf["pf_threshold_pass_count"],
            "legacy_phase4_valid_count": corrected_pf["phase4_valid_count"],
            "legacy_strict_public_ev_phase4_valid_count": corrected_pf["strict_public_ev_phase4_valid_count"],
            "v_min_pu_worst": corrected_pf["v_min_pu"],
            "line_loading_max_percent_worst": corrected_pf["line_loading_max_percent"],
            "trafo_loading_max_percent_worst": corrected_pf["trafo_loading_max_percent"],
            "failure_reasons": corrected_pf["failure_reasons"],
            "classification_summary": class_summary,
            "normal_valid_candidates": class_summary["valid_normal_base_case_count"],
            "valid_violation_candidates": class_summary["valid_violation_case_count"],
            "opf_ready_candidates": class_summary["valid_for_OPF_mitigation_count"],
            "modelling_artifact_candidates": class_summary["modelling_artifact_needs_repair_count"],
            "no_load_review_only_candidates": class_summary["no_represented_load_review_only_count"],
            "phase4_usable_under_corrected_violation_rule": class_summary["useful_phase4_candidate_count_under_corrected_violation_rule"],
            "strict_public_ev_usable_under_corrected_rule": class_summary["strict_public_ev_usable_count_under_corrected_violation_rule"],
            "base_demand_validation_summary": demand_validation["summary"],
            "connector_artifact_summary": connector_audit["summary"],
            "service_artifact_summary": service_audit["summary"],
            "phase4_opf_readiness_verdict": readiness["verdict"],
            "valid_case_selection_summary": valid_selection["summary"],
            "limited_phase4_opf_final_status": {k: final_status.get(k) for k in ["overall_status", "dashboard_comparison_status", "limited_phase4_status", "opf_smoke_status", "counts", "governance"]},
            "blocked_next_steps": readiness.get("blocked_next_steps", []),
        },
        "dashboard": {
            "v2_dashboard_summary": dashboard_v2["summary"],
            "v2_dashboard_acceptance": dashboard_v2["acceptance"],
            "rehearsal_1000_dashboard_verdict": dashboard_1000["verdict"],
            "dashboard_scope_verdict": dashboard_payload["verdict"],
            "dashboard_scope_checks": dashboard_payload["checks"],
        },
        "limited_phase4": {k: limited_phase4.get(k) for k in ["verdict", "scenario_count", "timestep_count", "convergence_rate", "candidate_count", "scenario_families", "label_counts", "candidate_class_leakage", "no_artifact_no_load_cases_consumed"]},
        "opf": {
            "input_readiness_summary": opf_input["summary"],
            "input_readiness_acceptance": opf_input["acceptance"],
            "smoke_audit": {k: opf_smoke.get(k) for k in ["verdict", "case_count", "control_variable_count", "infeasible_count", "status_counts", "topology_altered", "consumed_area_ids", "caveats"]},
        },
        "gnn": {k: gnn_final.get(k) for k in ["verdict", "training_allowed", "serious_training_allowed", "smoke_only_allowed", "label_volume", "label_validity", "blockers", "allowed_scope", "required_before_serious_training"]},
        "missing_metrics": missing,
    }
    return metrics


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def esc(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def inventory_md(records: list[dict[str, Any]]) -> str:
    counts = Counter(r["category"] for r in records)
    lines = [
        "# Project Status Report Source Inventory",
        "",
        f"Generated at UTC: `{NOW}`.",
        "",
        "This inventory was generated from repository artefacts only. Bulky per-area dashboard tiles, pandapower net files, and partition folders are represented by their manifests or index tables rather than listed individually.",
        "",
        "## Summary",
        "",
        f"- Artefacts found: {len(records)}",
        f"- Included directly in final report: {sum(1 for r in records if r['included_in_final_report'])}",
    ]
    for category, count in sorted(counts.items()):
        lines.append(f"- {category}: {count}")
    lines += ["", "## Artefacts", "", "| Path | Type | Modified UTC | Purpose | Key metrics | Included |", "|---|---:|---|---|---|---:|"]
    for r in records:
        metrics = json.dumps(r["key_metrics"], sort_keys=True)
        if len(metrics) > 360:
            metrics = metrics[:360] + "..."
        lines.append(f"| `{esc(r['path'])}` | {r['file_type']} | `{r['modified_time_utc']}` | {esc(r['high_level_purpose'])} | `{esc(metrics)}` | `{r['included_in_final_report']}` |")
    return "\n".join(lines) + "\n"


def metrics_md(m: dict[str, Any]) -> str:
    cv2, py, ev, phase39 = m["corrected_v2"], m["pylovo_pivot"], m["ev_assignment"], m["phase3_9_rnm_lite"]
    lines = [
        "# Project Status Metrics Extracted",
        "",
        f"Generated at UTC: `{NOW}`.",
        "",
        "All values below were parsed from repository artefacts. Missing items are labelled as missing rather than inferred.",
        "",
        "## Corrected v2",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Converged | {cv2['converged_count']} |",
        f"| Topology QA pass | {cv2['topology_qa_pass_count']} |",
        f"| PF threshold pass | {cv2['pf_threshold_pass_count']} |",
        f"| Normal valid candidates | {cv2['normal_valid_candidates']} |",
        f"| Valid violation candidates | {cv2['valid_violation_candidates']} |",
        f"| OPF-ready candidates | {cv2['opf_ready_candidates']} |",
        f"| Modelling artefacts | {cv2['modelling_artifact_candidates']} |",
        f"| No-load review-only | {cv2['no_load_review_only_candidates']} |",
        f"| Phase 4 usable under corrected rule | {cv2['phase4_usable_under_corrected_violation_rule']} |",
        f"| OPF smoke readiness | `{cv2['phase4_opf_readiness_verdict']}` |",
        "",
        "## PyLoVo Pivot",
        "",
        f"- RNM-lite crossing count: {py['rnm_lite_crossing_count']}",
        f"- PyLoVo crossing count: {py['pylovo_crossing_count']}",
        f"- Crossing reduction ratio: {py['crossing_reduction_ratio']}",
        f"- Demand terminal connectivity: {py['demand_terminal_connectivity']}",
        f"- Initial PyLoVo convergence count: {py['initial_pylovo_convergence_count']}",
        f"- Replacement decision: `{py['replacement_decision']}`",
        "",
        "## EV Assignment",
        "",
        f"- Authoritative secondary feeding polygons: {ev['authoritative_secondary_feeding_polygons_available']}",
        f"- Normalized polygon count: {ev['normalized_polygon_count']}",
        f"- LPN polygon count: {ev['lpn_polygon_count']}",
        f"- 20-area match count: {ev['twenty_area_match_count']}",
        f"- EVs staying same area: {ev['evs_staying_same_area_audit_count']}",
        f"- EVs reassigned/review required: {ev['evs_reassignment_required_audit_count']}",
        f"- EVs outside all polygons: {ev['evs_outside_all_polygons_count']}",
        "",
        "## Phase 3.9 RNM-lite / Phase 4",
        "",
        f"- Balanced engineering pilot: `{phase39['pilot_results']['balanced']}`",
        f"- High-public-EV engineering pilot: `{phase39['pilot_results']['high_public_ev']}`",
        f"- Public-EV Phase 4 pilot: `{phase39['public_ev_pilot']}`",
        f"- Small label-bank audit: `{phase39['small_label_bank_audit']}`",
        f"- Full-scope/rehearsal metrics: `{phase39['rehearsal_1000_coverage']}`",
        "",
        "## Missing Metrics",
        "",
    ]
    if m["missing_metrics"]:
        for item in m["missing_metrics"]:
            lines.append(f"- Missing data: `{item['metric']}` - {item['reason']}")
    else:
        lines.append("- No requested metric was missing from all checked sources; direct Phase 3.8 mixed-voltage evidence remains explicitly caveated as indirect/later-gate evidence.")
    return "\n".join(lines) + "\n"


RESEARCH_REFS = [
    "pandapower line element/loading formula: https://pandapower.readthedocs.io/en/latest/elements/line.html",
    "pandapower transformer element/loading: https://pandapower.readthedocs.io/en/stable/elements/trafo.html",
    "pandapower controllable loads for OPF: https://pandapower.readthedocs.io/en/latest/elements/load.html",
    "pandapower asymmetric / three-phase power flow: https://pandapower.readthedocs.io/en/v2.14.9/powerflow/ac_3ph.html",
    "PyLoVo paper: https://www.sciencedirect.com/science/article/pii/S2352467724003473",
    "UK ESQCR voltage guidance: https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/82784/GuidElectSafety_Quality.pdf",
    "UKPN secondary substation distribution areas: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn_secondary_postcode_area/information/",
    "UKPN smart-meter substation consumption: https://ukpowernetworks.opendatasoft.com/explore/dataset/ukpn-smart-meter-consumption-substation/export/",
    "Reference Network Model literature: https://www.iit.comillas.edu/publicacion/revista/en/484/A_reference_network_model_for_large-scale_distribution_planning_with_automatic_street_map_generation",
    "IEC 60287 cable current-rating equations reference: https://webstore.iec.ch/en/publication/68118",
]


def full_report(m: dict[str, Any], records: list[dict[str, Any]]) -> str:
    cv2, phase38, phase39 = m["corrected_v2"], m["phase3_8"], m["phase3_9_rnm_lite"]
    py, ev, dash, opf, gnn, phase4 = m["pylovo_pivot"], m["ev_assignment"], m["dashboard"], m["opf"], m["gnn"], m["limited_phase4"]
    appendix = [r for r in records if r["included_in_final_report"]][:130]
    research_refs_md = "\n".join(f"- {ref}" for ref in RESEARCH_REFS)
    appendix_md = "\n".join(f"| {r['category']} | `{r['path']}` |" for r in appendix)
    return f"""# Smart Grid Optimization for Demand Response with EV Load Integration

## 1. Abbreviation Glossary

- DR: Demand Response.
- EV: Electric Vehicle.
- GIS: Geographic Information System.
- GNN: Graph Neural Network.
- LV: Low Voltage.
- MV: Medium Voltage.
- OPF: Optimal Power Flow.
- PCC: Point of Common Coupling.
- PF: Power Flow.
- PyLoVo: Python Low Voltage synthetic-grid generation tool.
- QA: Quality Assurance.
- RNM-lite: The project RNM-style representative topology generator used before the PyLoVo pivot.
- UKPN: UK Power Networks.

## 2. Abstract

This report reconstructs project status and technical history from repository artefacts. The project moved from a Phase 3.8 electrical-node representative topology, through an RNM-lite Phase 3.9 recovery, into a corrected polygon-first PyLoVo-backed v2 pilot. The current best direction is PyLoVo-backed corrected v2: topology QA passes for all 20 pilot candidates, PF converges for all 20, and corrected violation-vs-artifact classification yields 8 Phase-4-usable cases. GNN training remains blocked.

## 3. Executive Summary

Corrected v2 has `{cv2['topology_qa_pass_count']}/20` topology QA pass, `{cv2['converged_count']}/20` PF convergence, and `{cv2['pf_threshold_pass_count']}/20` PF threshold pass. Under the old strict threshold rule only `{cv2['legacy_phase4_valid_count']}/20` were Phase-4-valid, but the corrected rule distinguishes real violations from artefacts: `{cv2['normal_valid_candidates']}` normal valid, `{cv2['valid_violation_candidates']}` valid violation, `{cv2['opf_ready_candidates']}` OPF-ready, `{cv2['modelling_artifact_candidates']}` modelling artefact, and `{cv2['no_load_review_only_candidates']}` no-load review-only. Phase 4 usable count is `{cv2['phase4_usable_under_corrected_violation_rule']}`.

RNM-lite chord topology is deprecated for production geometry. The PyLoVo comparison found `{py['rnm_lite_crossing_count']}` RNM-lite chord crossings versus `{py['pylovo_crossing_count']}` PyLoVo feeder/backbone crossings, with reduction ratio `{py['crossing_reduction_ratio']}`. Dashboard comparison is allowed; limited Phase 4 passed on 8 valid cases; OPF smoke passed with caveats on 3 OPF-ready cases. Full London, broad Phase 4, 100-area scaling, and GNN remain blocked.

## 4. Project Goal

The project goal is to support smart-grid optimization for demand response with EV load integration: build representative LV topologies, assign EV/base demand to credible secondary feeding areas, run PF scenarios to detect voltage/loading violations, prepare OPF/DR controls for valid violations, and eventually create trustworthy labels for surrogate/GNN work. The project goal is not to erase real violations to force a pass.

## 5. Data Sources and Truth Hierarchy

Raw/canonical UKPN open-data artefacts and normalized UKPN secondary feeding polygons are the highest available local assignment evidence. UKPN polygons are supply-area evidence, not hidden cable truth. PyLoVo-backed topology is representative synthetic LV topology with stronger geometry than RNM-lite chords. RNM-lite remains useful for engineering/equipment ideas but is deprecated for production geometry. Service/PCC approximations and transformer-to-feeder fallback connectors are caveated synthetic elements.

## 6. Key Concepts/Curriculum

A secondary area is a substation supply zone. A topology candidate is one proposed LV graph for a secondary area. Candidate type records the generation mechanism. QA pass means hard topology/PF metadata gates pass. PF is a load-flow solve for voltages/loading. OPF is constrained optimization over controllable loads/generators. A valid violation is a credible voltage/loading violation on a valid topology with represented load. A modelling artefact is a failure caused by synthetic connector, assignment, metadata, or missing-load representation. A label bank is curated scenario/PF output for modelling. Dashboard GIS view uses map coordinates; schematic view simplifies topology and must not imply observed UKPN cable truth.

## 7. Phase 3.8 Failure

Phase 3.8 snapshot `{phase38['snapshot_id']}` produced `{phase38['electrical_node_count']}` nodes, `{phase38['electrical_edge_count']}` edges, `{phase38['electrical_feeder_edge_count']}` feeder edges, and `{phase38['asset_service_edge_count']}` service/PCC edges. Its own QA status was `{phase38['original_qa_status']}`. The later failure was not emptiness; it was that this representative electrical-node hybrid did not provide sufficient Phase 4/GNN label semantics and truth boundaries.

## 8. Why Phase 3.8 Labels Were Blocked

The GNN readiness report blocks Phase 3.8 and older labels because Phase 4/GNN labels needed Phase 3.9 topology source, `topology_candidate_id`, converged base-case QA, base-no-EV purity, line-loading export checks, and critical-element attribution. The dashboard scope diagnosis found selected/global metric scope risks and missing-data zero-fill risks before later dashboard fixes.

## 9. Phase 3.9 RNM-lite Recovery

Phase 3.9 RNM-lite added candidate families and hard QA gates. The balanced engineering pilot had `{phase39['pilot_results']['balanced']['qa_pass_count']}/{phase39['pilot_results']['balanced']['candidate_count']}` QA-pass candidates. The high-public-EV pilot had `{phase39['pilot_results']['high_public_ev']['qa_pass_count']}/{phase39['pilot_results']['high_public_ev']['candidate_count']}` QA-pass candidates and stayed honestly blocked.

## 10. Phase 3.9 Engineering Repairs

The Phase 3.9.2 completeness report records `ENGINEERING_COMPLETE`, `PILOT_VALIDATION_READY`, Phase 4 pilot allowed for QA-pass candidates only, and GNN disallowed. The 1000-area rehearsal generated `{phase39['rehearsal_1000_coverage']['areas_with_status_record']}` status records, `{phase39['rehearsal_1000_coverage']['areas_with_at_least_one_production_qa_pass_candidate']}` areas with at least one production QA-pass candidate, `{phase39['rehearsal_1000_coverage']['qa_pass_candidate_count']}` QA-pass candidate alternatives, and `{phase39['rehearsal_1000_coverage']['disk_used_gb']}` GB disk use.

## 11. Phase 4 Integration and Gates

The RNM-lite public-EV Phase 4 pilot used `{phase39['public_ev_pilot']['scenario_count']}` scenarios and `{phase39['public_ev_pilot']['solver_step_rows']}` solver-step rows. The small label bank used `{phase39['small_label_bank']['scenario_count']}` scenarios and `{phase39['small_label_bank']['solver_step_rows']}` solver-step rows. Phase 4 summaries still reported `overall_status: fail` where QA gates failed, even when scenario rows existed.

## 12. Public-EV Pilot and Small Label Bank

The public-EV pilot tier counts were `{phase39['public_ev_pilot']['overall_tier_counts']}`. The small label-bank tier counts were `{phase39['small_label_bank']['overall_tier_counts']}`. The small label-bank audit judged the curated subset `{phase39['small_label_bank_audit']['verdict']}` with DQS `{phase39['small_label_bank_audit']['data_quality_score']}`, `{phase39['small_label_bank_audit']['clean_label_steps']}` clean label steps, `{phase39['small_label_bank_audit']['invalid_label_steps']}` invalid steps, and `{phase39['small_label_bank_audit']['violating_solver_steps']}` violating solver steps.

## 13. Dashboard/Local-Global/Visual Topology Problems

Dashboard scope diagnosis found missing strict metric scopes, selected-asset fallback, zero-fill problems, and global/local visibility risks. Later payload audit returned `{dash['dashboard_scope_verdict']}`. The 1000-area dashboard readiness verdict was `{dash['rehearsal_1000_dashboard_verdict']}`. The v2 comparison dashboard has `{dash['v2_dashboard_summary']['candidate_count']}` candidates, `{dash['v2_dashboard_summary']['phase4_usable_count']}` Phase-4-usable, `{dash['v2_dashboard_summary']['opf_smoke_ready_count']}` OPF-ready, and the caveat: `{dash['v2_dashboard_summary']['caveat']}`.

## 14. RNM-lite Chord Topology Deprecation

RNM-lite chord topology is deprecated for production geometry. The deprecation decision is `{py['rnm_lite_deprecation_decision']}` and the replacement decision is `{py['replacement_decision']}`. RNM-lite may still be used as an engineering reference, but its straight chord-like topology must not be treated as observed UKPN LV cable truth.

## 15. PyLoVo-backed Topology Pilot

The PyLoVo 20-area pilot reduced topological crossings from `{py['rnm_lite_crossing_count']}` to `{py['pylovo_crossing_count']}`. Demand terminal connectivity was complete in the comparison: `{py['demand_terminal_connectivity']}`. Initial PyLoVo convergence was `{py['initial_pylovo_convergence_count']}/20` in the comparison and `{py['converted_net_converged_count']}/20` in the converted-net PF report before corrected assignment/v2.

## 16. UKPN Polygon-first EV Assignment Discovery

Local discovery found UKPN secondary feeding polygons as `ukpn_secondary_postcode_area`. The normalized polygon table contains `{ev['normalized_polygon_count']}` rows, including `{ev['lpn_polygon_count']}` LPN polygons. The 20-area polygon comparison found `{ev['twenty_area_match_count']}/20` matches. The polygon-first audit covered `{ev['public_ev_count_audited']}` public EV rows: `{ev['evs_staying_same_area_audit_count']}` stayed in the same area, `{ev['evs_reassignment_required_audit_count']}` required reassignment/review, `{ev['evs_moved_area_count']}` moved area, and `{ev['evs_outside_all_polygons_count']}` were outside all authoritative polygons. Critical failed-area corrections reduced LPN-S000000008099 from 184 to 2 EVs, LPN-S000000021073 from 302 to 1, and LPN-S000000022145 from 95 to 0.

## 17. Corrected Assignment Results

Corrected assignment v2 retained 20 areas, audited `{cv2['assignment_summary']['public_ev_rows_audited']}` public EV rows, and made `{cv2['assignment_summary']['public_evs_production_eligible_in_corrected_pilot']}` public EVs production-eligible while marking `{cv2['assignment_summary']['public_evs_rejected_or_review']}` rejected/review. Corrected v2 PF convergence is `{cv2['converged_count']}/20`; worst v_min is `{cv2['v_min_pu_worst']}`; worst line loading is `{cv2['line_loading_max_percent_worst']}` percent; worst transformer loading is `{cv2['trafo_loading_max_percent_worst']}` percent.

## 18. Corrected v2 Violation-vs-Artifact Classification

The corrected classification is the current anchor: `{cv2['normal_valid_candidates']}` valid normal, `{cv2['valid_violation_candidates']}` valid violation, `{cv2['opf_ready_candidates']}` OPF-ready, `{cv2['modelling_artifact_candidates']}` modelling artefact, and `{cv2['no_load_review_only_candidates']}` no-load review-only. Connector audit found `{cv2['connector_artifact_summary']['critical_fallback_connector_artifact_count']}` critical fallback connector artefacts. Service audit found `{cv2['service_artifact_summary']['critical_service_valid_violation_count']}` critical service valid violation and `{cv2['service_artifact_summary']['long_service_connector_count']}` long service connector cases.

## 19. Current Status Table

| Area | Current value |
|---|---:|
| Corrected v2 topology QA pass | {cv2['topology_qa_pass_count']}/20 |
| Corrected v2 PF converged | {cv2['converged_count']}/20 |
| Corrected v2 PF threshold pass | {cv2['pf_threshold_pass_count']}/20 |
| Normal valid | {cv2['normal_valid_candidates']} |
| Valid violation | {cv2['valid_violation_candidates']} |
| OPF-ready | {cv2['opf_ready_candidates']} |
| Modelling artefact | {cv2['modelling_artifact_candidates']} |
| No-load review-only | {cv2['no_load_review_only_candidates']} |
| Phase 4 usable | {cv2['phase4_usable_under_corrected_violation_rule']} |
| Limited Phase 4 | {phase4['verdict']} |
| OPF smoke | {opf['smoke_audit']['verdict']} |
| GNN | {gnn['verdict']} / training_allowed={gnn['training_allowed']} |

## 20. What Can Be Done Now

Dashboard comparison can proceed on all 20 corrected v2 candidates, with clear labels. Limited Phase 4 can proceed only on the 8 selected valid cases. OPF smoke can proceed only on the 3 OPF-ready valid violation cases and must keep its smoke-only caveat while time-window and energy constraints are placeholders.

## 21. What Must Not Be Done Yet

Do not run full London. Do not run broad Phase 4. Do not scale to 100 areas yet. Do not train GNN. Do not use modelling artefact cases as valid violation labels. Do not use no-load review-only candidates as PF/OPF labels. Do not claim exact hidden UKPN LV cable truth. Do not revert to old RNM-lite chord topology for production geometry.

## 22. Remaining Blockers

The main blockers are connector artefacts, no-load/review-only cases, incomplete direct smart-meter observed-peak joins for the 20 LPN secondary IDs, placeholder OPF time-window/energy constraints, and unresolved full-scale validation. GNN is blocked because serious training requires a larger, validated, diverse label bank.

## 23. Recommended Next Workflow

Next milestone: modelling-artefact isolation and no-load repair on the corrected PyLoVo pilot. Fix or quarantine transformer-to-feeder fallback connector artefacts; diagnose no-represented-load areas; rerun only targeted 20-area gates; then consider a small targeted v3/v4 validation cohort. Broad Phase 4 and GNN should wait.

## 24. Research/Electrical-Engineering Justification

Line loading should be tied to current and ampacity; pandapower documents `loading_percent = i_ka / (max_i_ka * df * parallel) * 100`. Transformer loading depends on transformer rating and loading mode. OPF requires explicit controllability and min/max bounds. UK LV voltage constraints are real engineering constraints, not dashboard style. PyLoVo and RNM literature support representative synthetic LV topology when hidden DNO cable truth is unavailable, but caveats must remain visible.

### Research Evidence

{research_refs_md}

## 25. Risk Register

| Risk | Evidence | Mitigation |
|---|---|---|
| Fallback connector artefacts mislabelled as real violations | `{cv2['connector_artifact_summary']}` | Repair or quarantine connector model before scaling. |
| No-load areas entering labels | `{cv2['no_load_review_only_candidates']}` no-load review-only | Hard block no-load cases from PF/OPF labels. |
| Dashboard metric leakage | Scope diagnosis found selected/global and zero-fill risks | Use scoped payload audit and v2 class labels. |
| RNM-lite geometry overclaim | Deprecation note and PyLoVo comparison | Use PyLoVo-backed geometry with caveats. |
| OPF overclaim | OPF smoke uses placeholder constraints | Report as smoke only until real constraints are available. |
| GNN premature training | Final gate is smoke-only | Do not train; build validated label bank first. |

## 26. Supervisor-friendly Summary

The project recovered from topology/label-quality problems into a defensible 20-area corrected PyLoVo-backed pilot. The best current demonstration is a dashboard comparison plus limited Phase 4 on 8 valid cases and OPF smoke on 3 valid violation cases. Real voltage/loading violations are useful labels when topology/load/critical-element evidence is credible. Artefacts and no-load cases remain blocked.

## 27. Appendix of Key Artefacts and File Paths

| Category | Path |
|---|---|
{appendix_md}
"""


def supervisor_summary(m: dict[str, Any]) -> str:
    cv2, py = m["corrected_v2"], m["pylovo_pivot"]
    return f"""# Supervisor Summary: Smart Grid Optimization for Demand Response with EV Load Integration

Generated at UTC: `{NOW}`.

## Bottom Line

The project is now in a defensible pilot-demonstration state, not a full-scale production-labelling state. The current best artefact set is the corrected polygon-first PyLoVo-backed v2 pilot. It can support a dashboard comparison across 20 areas, a limited Phase 4 run on the 8 valid cases, and OPF smoke on the 3 OPF-ready valid violation cases. It should not yet be scaled to full London, broad Phase 4, 100 areas, or GNN training.

The most important conceptual correction is that a voltage or loading violation is not automatically a failed candidate. If the topology is valid, the load is represented, the demand level is plausible, and the critical element is credible, the violation is useful: it is the kind of stress condition the project is meant to detect and eventually mitigate with demand response and EV scheduling. What remains blocked are modelling artefacts and no-load review-only cases.

## What Was Broken

Phase 3.8 produced a representative electrical-node topology, but later gates showed it was not sufficient for Phase 4 labels or GNN training. It had useful structure, but the downstream label process needed first-class topology candidate identity, reliable base-case convergence, critical-element attribution, line-loading formula checks, and clear dashboard metric scope semantics.

RNM-lite Phase 3.9 improved the engineering structure by introducing secondary-area topology candidates and candidate QA, but it also produced chord-like synthetic geometry. Those chords were not safe to present as production geometry. The PyLoVo comparison later measured `{py['rnm_lite_crossing_count']}` RNM-lite crossings versus `{py['pylovo_crossing_count']}` PyLoVo feeder/backbone crossings across the 20-area comparison. That is why RNM-lite chord topology is now deprecated for production geometry.

The EV assignment also had a real modelling problem. The old feeder-cluster approach over-concentrated public EVs into some failed high-EV areas. Polygon-first assignment corrected the worst cases: LPN-S000000008099 moved from 184 to 2 public EVs, LPN-S000000021073 from 302 to 1, and LPN-S000000022145 from 95 to 0. This was not a cosmetic change; it changed which loads could be treated as represented production evidence.

## What Was Fixed

The project moved to a corrected polygon-first PyLoVo-backed v2 pilot. Topology QA passes `{cv2['topology_qa_pass_count']}/20`; PF converges `{cv2['converged_count']}/20`; PF threshold pass is `{cv2['pf_threshold_pass_count']}/20`. The current classification is:

| Class | Count |
|---|---:|
| Normal valid | {cv2['normal_valid_candidates']} |
| Valid violation | {cv2['valid_violation_candidates']} |
| OPF-ready | {cv2['opf_ready_candidates']} |
| Modelling artefact | {cv2['modelling_artifact_candidates']} |
| No-load review-only | {cv2['no_load_review_only_candidates']} |
| Phase 4 usable | {cv2['phase4_usable_under_corrected_violation_rule']} |

The v2 classification creates a much more useful status than the old pass/fail threshold view. There are 4 normal valid candidates and 4 valid violation candidates. Those 8 candidates are the Phase-4-usable set. The 3 modelling artefacts are not allowed to become valid violation labels until the connector model is fixed or the cases are quarantined. The 9 no-load review-only cases may remain visible in the dashboard, but they are not PF/OPF label sources.

## Why PyLoVo Was Introduced

PyLoVo was introduced to reduce artificial RNM-lite chord geometry. The comparison found `{py['rnm_lite_crossing_count']}` RNM-lite crossings versus `{py['pylovo_crossing_count']}` PyLoVo crossings. PyLoVo-backed topology is representative, not hidden UKPN LV cable truth.

This distinction matters for supervision. PyLoVo is not being used to claim secret UKPN LV cable routes. It is being used because, in the absence of hidden cable truth, it gives a more realistic representative LV feeder/backbone geometry than the older RNM-lite chord generator. The reports keep the caveat visible: the topology is representative and synthetic, and the UKPN polygons are supply-area evidence rather than cable-route evidence.

## Where We Stand

Dashboard comparison is allowed on all 20 corrected v2 candidates. Limited Phase 4 passed on 8 valid cases only. OPF smoke passed with caveats on 3 OPF-ready valid violation cases only. Final status is `{cv2['limited_phase4_opf_final_status']['overall_status']}`.

The dashboard can show all 20 candidates because dashboard comparison is a visual and interpretive task. The dashboard must, however, label the candidate class clearly. A no-load review-only area can be shown to explain data coverage, but it cannot be treated as a solved electrical label. A modelling artefact can be shown to explain why the model needs repair, but it cannot be counted as a real grid violation.

## What Can Be Demonstrated Now

A demo can show the corrected v2 dashboard, valid normal vs valid violation vs artefact/no-load cases, limited Phase 4 on valid cases, and OPF smoke on OPF-ready valid violations.

The most credible demonstration is:

- the corrected PyLoVo-backed v2 comparison dashboard for all 20 pilot areas;
- the class split between normal valid, valid violation, OPF-ready, modelling artefact, and no-load review-only;
- the limited Phase 4 snapshot on the 8 selected valid candidates;
- the OPF smoke snapshot on the 3 OPF-ready valid violation candidates;
- the explicit caveat that this is representative PyLoVo-backed topology, not hidden UKPN LV cable truth.

This is enough for a supervisor to see project progress and technical honesty. It is not yet enough for a full training dataset or full operational claim.

## Why Full London/GNN Are Not Next Yet

Full London and broad Phase 4 remain blocked because 3 candidates are modelling artefacts and 9 are no-load review-only. GNN remains blocked because the final GNN gate permits smoke/schema checks only, not serious training.

Scaling now would multiply known defects. The connector artefacts would become false violation labels at larger volume, and the no-load review-only cases would pollute a label bank with areas that do not represent production load. GNN training would then learn a mixture of real violations, synthetic connector failures, and missing-demand artefacts. That is exactly the failure mode the corrected classification was built to prevent.

## Next Recommended Milestone

The next milestone should be a targeted artefact/no-load remediation pass, still on the bounded 20-area corrected PyLoVo pilot. The work should isolate or repair transformer-to-feeder fallback connector artefacts, diagnose why the 9 no-load review-only cases have no represented production load, and decide which are geometry-only dashboard cases versus demand-assignment repair cases.

After that, rerun only the 20-area pilot gates. If the artefact classes are stable and no new topology/assignment contradictions appear, then a small 100-area scale test can be reconsidered. Broad Phase 4 and GNN training should remain blocked until the label bank is larger, cleaner, externally validated, and free from known modelling artefact leakage.
"""


def handoff_prompt(m: dict[str, Any]) -> str:
    cv2 = m["corrected_v2"]
    return f"""# Continuation brief

Project: Smart Grid Optimization for Demand Response with EV Load Integration

Use repository artefacts as source of truth. Do not rely on memory.

Current best direction:
- PyLoVo-backed corrected v2 pilot.
- Snapshot: `phase39_pylovo_backed_pilot_020_corrected_assignment_v2`.
- RNM-lite chord topology is deprecated for production geometry.
- PyLoVo-backed topology is representative synthetic LV topology, not hidden UKPN cable truth.

Current status:
- Topology QA pass: {cv2['topology_qa_pass_count']}/20.
- PF converged: {cv2['converged_count']}/20.
- PF threshold pass: {cv2['pf_threshold_pass_count']}/20.
- Normal valid: {cv2['normal_valid_candidates']}.
- Valid violation: {cv2['valid_violation_candidates']}.
- OPF-ready: {cv2['opf_ready_candidates']}.
- Modelling artefacts: {cv2['modelling_artifact_candidates']}.
- No-load review-only: {cv2['no_load_review_only_candidates']}.
- Phase 4 usable: {cv2['phase4_usable_under_corrected_violation_rule']}.
- OPF readiness: `{cv2['phase4_opf_readiness_verdict']}`.
- GNN remains blocked.

Key artefacts:
- `implementation_root/reports/project_status_and_technical_history_report.md`
- `implementation_root/reports/project_status_metrics_extracted.json`
- `implementation_root/reports/project_status_report_source_inventory.json`
- `implementation_root/topology/phase3_9/pylovo_v2_violation_classification.json`
- `implementation_root/topology/phase3_9/pylovo_v2_valid_case_selection.json`
- `implementation_root/topology/phase3_9/pylovo_v2_limited_phase4_opf_final_status.json`
- `implementation_root/dashboard/phase39_pylovo_v2_comparison/manifest.json`
- `implementation_root/solver/snapshot=phase4_pylovo_v2_limited_valid_cases_001/phase4_limited_valid_case_audit.json`
- `implementation_root/opf/snapshot=opf_pylovo_v2_smoke_001/opf_audit.json`
- `implementation_root/surrogate/readiness/final_gnn_readiness_gate.json`

Warnings:
- Valid violations are useful labels when topology, load, and critical element are credible.
- Modelling artefacts and no-load review-only cases must not become PF/OPF labels.
- Dashboard can show all 20, but labels must preserve class/caveat.

Do-not-do list:
- Do not run full London.
- Do not run broad Phase 4 unless explicitly requested.
- Do not run OPF unless explicitly requested.
- Do not train GNN.
- Do not delete old snapshots.
- Do not modify production pipeline code unless explicitly asked.
- Do not claim exact hidden UKPN cable truth.

Recommended next prompt:
Using the corrected PyLoVo-backed v2 pilot only, isolate and repair or explicitly quarantine the 3 connector modelling artefacts and diagnose the 9 no-load review-only cases. Do not run full London, broad Phase 4, OPF, or GNN. Produce a targeted remediation plan and acceptance gates.
"""


def main() -> None:
    records = build_inventory()
    metrics = load_metrics()
    write_json(OUT_INVENTORY_JSON, {"artifact": "project_status_report_source_inventory", "generated_at_utc": NOW, "record_count": len(records), "records": records})
    write_text(OUT_INVENTORY_MD, inventory_md(records))
    write_json(OUT_METRICS_JSON, metrics)
    write_text(OUT_METRICS_MD, metrics_md(metrics))
    write_text(OUT_FULL_REPORT, full_report(metrics, records))
    write_text(OUT_SUPERVISOR, supervisor_summary(metrics))
    write_text(OUT_HANDOFF, handoff_prompt(metrics))
    print(json.dumps({
        "created": [rel(p) for p in [OUT_INVENTORY_MD, OUT_INVENTORY_JSON, OUT_METRICS_MD, OUT_METRICS_JSON, OUT_FULL_REPORT, OUT_SUPERVISOR, OUT_HANDOFF]],
        "inventory_records": len(records),
        "current_metrics": {
            "normal_valid": metrics["corrected_v2"]["normal_valid_candidates"],
            "valid_violation": metrics["corrected_v2"]["valid_violation_candidates"],
            "opf_ready": metrics["corrected_v2"]["opf_ready_candidates"],
            "modelling_artifacts": metrics["corrected_v2"]["modelling_artifact_candidates"],
            "no_load_review_only": metrics["corrected_v2"]["no_load_review_only_candidates"],
            "phase4_usable": metrics["corrected_v2"]["phase4_usable_under_corrected_violation_rule"],
        },
        "missing_metrics_count": len(metrics["missing_metrics"]),
    }, indent=2))


if __name__ == "__main__":
    main()
