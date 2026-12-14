"""Audit corrected PyLoVo topology, load attachment, and QA invariants."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pandapower as pp


REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE39_ROOT = REPO_ROOT / "implementation_root" / "topology" / "phase3_9"
DEFAULT_V1_SNAPSHOT = "phase39_pylovo_backed_pilot_020_corrected_assignment"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default=DEFAULT_V1_SNAPSHOT)
    parser.add_argument("--report-prefix", default="pylovo_corrected")
    parser.add_argument("--assignment-summary-basename", default="corrected_assignment_summary")
    parser.add_argument("--output-prefix", default="pylovo_corrected")
    parser.add_argument("--compare-v1", action="store_true")
    args = parser.parse_args()

    context = load_context(args.snapshot, args.report_prefix, args.assignment_summary_basename)
    graph = build_graph_connectivity_audit(context)
    net = build_net_content_audit(context, graph)
    invariant = build_invariant_audit(context, graph, net)

    write_graph_audit(args.output_prefix, graph)
    write_net_audit(args.output_prefix, net)
    write_invariant_audit(args.output_prefix, invariant)

    if args.compare_v1:
        write_v1_v2_comparison(args.output_prefix, invariant, graph, net, context)
    if args.output_prefix == "corrected_v2":
        write_targeted_pf_diagnosis(context)

    print(json.dumps({"snapshot": args.snapshot, "output_prefix": args.output_prefix}, indent=2))


def load_context(snapshot: str, report_prefix: str, assignment_summary_basename: str) -> dict[str, Any]:
    snapshot_dir = PHASE39_ROOT / f"snapshot={snapshot}"
    if not snapshot_dir.exists():
        raise FileNotFoundError(snapshot_dir)
    nodes = pd.read_parquet(snapshot_dir / "electrical_nodes.parquet")
    edges = pd.read_parquet(snapshot_dir / "electrical_edges.parquet")
    candidates = pd.read_parquet(snapshot_dir / "topology_candidates.parquet")
    demands = pd.read_parquet(snapshot_dir / "pylovo_backed_demand_evidence.parquet")
    pf_path = PHASE39_ROOT / f"{report_prefix}_base_powerflow_results.parquet"
    pf = pd.read_parquet(pf_path) if pf_path.exists() else pd.DataFrame()
    topology_qa_path = PHASE39_ROOT / f"{report_prefix}_topology_qa_report.json"
    topology_qa = read_json(topology_qa_path)
    readiness_path = PHASE39_ROOT / (
        "pylovo_corrected_assignment_v2_readiness_decision.json"
        if report_prefix == "corrected_v2"
        else f"{report_prefix}_assignment_readiness_decision.json"
    )
    readiness = read_json(readiness_path)
    diagnosis = read_json(PHASE39_ROOT / f"{report_prefix}_remaining_failure_diagnosis.json")
    assignment_summary = read_json(snapshot_dir / f"{assignment_summary_basename}.json")
    return {
        "snapshot": snapshot,
        "report_prefix": report_prefix,
        "snapshot_dir": snapshot_dir,
        "nodes": nodes,
        "edges": edges,
        "candidates": candidates,
        "demands": demands,
        "pf": pf,
        "topology_qa": topology_qa,
        "readiness": readiness,
        "diagnosis": diagnosis,
        "assignment_summary": assignment_summary,
    }


def build_graph_connectivity_audit(context: dict[str, Any]) -> dict[str, Any]:
    nodes = context["nodes"]
    edges = context["edges"]
    demands = context["demands"]
    topology_failures = topology_failures_by_candidate(context["topology_qa"])
    rows: list[dict[str, Any]] = []
    for candidate in context["candidates"].to_dict(orient="records"):
        candidate_id = str(candidate["topology_candidate_id"])
        area_id = str(candidate["secondary_area_id"])
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(area_id)].copy()
        row = graph_connectivity_row(candidate_id, area_id, candidate_nodes, candidate_edges, candidate_demands)
        row["topology_qa_failed"] = bool(candidate_id in topology_failures)
        row["topology_qa_failed_checks"] = topology_failures.get(candidate_id, [])
        rows.append(row)
    df = pd.DataFrame(rows)
    return {
        "artifact": graph_basename(context["report_prefix"]),
        "snapshot": context["snapshot"],
        "candidate_count": int(len(rows)),
        "topology_qa_failed_candidate_count": int(df["topology_qa_failed"].sum()) if not df.empty else 0,
        "unreachable_load_bus_count": int(pd.to_numeric(df.get("unreachable_load_bus_count"), errors="coerce").fillna(0).sum()) if not df.empty else 0,
        "unreachable_public_ev_bus_count": int(pd.to_numeric(df.get("unreachable_public_ev_bus_count"), errors="coerce").fillna(0).sum()) if not df.empty else 0,
        "rows": rows,
    }


def graph_connectivity_row(
    candidate_id: str,
    area_id: str,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
) -> dict[str, Any]:
    graph = build_lv_graph(edges)
    lv_bus = first_node_by_role(nodes, "lv_transformer_bus")
    reachable = connected_component(graph, lv_bus) if lv_bus and lv_bus in graph else ({lv_bus} if lv_bus else set())
    components = connected_components(graph)
    disconnected_components = [component for component in components if lv_bus not in component]
    feeder_nodes = set(nodes.loc[nodes["bus_role"].astype(str).eq("lv_feeder_bus"), "electrical_node_id"].astype(str))
    load_nodes = nodes[nodes["bus_role"].astype(str).eq("load_bus")].copy()
    load_node_by_demand = {
        str(row["linked_demand_point_id"]): str(row["electrical_node_id"])
        for row in load_nodes.to_dict(orient="records")
        if present(row.get("linked_demand_point_id"))
    }
    demand_by_id = {str(row["demand_point_id"]): row for row in demands.to_dict(orient="records")}
    unreachable_loads = []
    unreachable_public_evs = []
    for demand_id, node_id in load_node_by_demand.items():
        demand = demand_by_id.get(demand_id, {})
        production_eligible = not bool(demand.get("review_required"))
        if node_id in reachable:
            continue
        classification = classify_unreachable_node(node_id, demand, edges, has_transformer_connector(edges))
        item = {
            "demand_point_id": demand_id,
            "load_bus_id": node_id,
            "demand_type": str(demand.get("demand_type") or ""),
            "review_required": bool(demand.get("review_required")),
            "production_eligible": production_eligible,
            "classification": classification,
        }
        unreachable_loads.append(item)
        if str(demand.get("demand_type") or "") == "public_ev" and production_eligible:
            unreachable_public_evs.append(item)

    component_issues = []
    for component in disconnected_components:
        component_nodes = sorted(component)
        component_demands = [
            row
            for row in unreachable_loads
            if row["load_bus_id"] in component
        ]
        component_issues.append(
            {
                "node_count": len(component_nodes),
                "sample_nodes": component_nodes[:20],
                "load_bus_count": len(component_demands),
                "classification": classify_component(component_nodes, component_demands, edges),
                "concrete_issue": component_issue(component_nodes, component_demands, edges),
            }
        )

    service_nodes = set()
    for edge in edges[edges["element_type"].astype(str).eq("service")].to_dict(orient="records"):
        service_nodes.add(str(edge["from_node_id"]))
        service_nodes.add(str(edge["to_node_id"]))

    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "transformer_lv_bus_exists": bool(lv_bus),
        "transformer_lv_bus_id": lv_bus or "",
        "transformer_lv_bus_reaches_graph": bool(lv_bus and lv_bus in graph),
        "feeder_node_count": int(len(feeder_nodes)),
        "unreachable_feeder_node_count": int(len([node for node in feeder_nodes if node not in reachable])),
        "service_or_pcc_node_count": int(len(service_nodes)),
        "unreachable_service_or_pcc_node_count": int(len([node for node in service_nodes if node not in reachable])),
        "load_bus_count": int(len(load_nodes)),
        "unreachable_load_bus_count": int(len([row for row in unreachable_loads if row["production_eligible"]])),
        "unreachable_public_ev_bus_count": int(len(unreachable_public_evs)),
        "all_load_bus_unreachable_count": int(len(unreachable_loads)),
        "disconnected_component_count": int(len(disconnected_components)),
        "has_transformer_to_feeder_connector": has_transformer_connector(edges),
        "component_issues": component_issues,
        "unreachable_loads": unreachable_loads[:100],
        "unreachable_public_evs": unreachable_public_evs[:100],
    }


def build_net_content_audit(context: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    graph_rows = {row["topology_candidate_id"]: row for row in graph["rows"]}
    rows = []
    for candidate in context["candidates"].to_dict(orient="records"):
        candidate_id = str(candidate["topology_candidate_id"])
        area_id = str(candidate["secondary_area_id"])
        demands = context["demands"][context["demands"]["secondary_area_id"].astype(str).eq(area_id)].copy()
        net = load_net(context["snapshot_dir"], candidate_id)
        rows.append(net_content_row(candidate_id, area_id, demands, net, graph_rows.get(candidate_id, {})))
    df = pd.DataFrame(rows)
    return {
        "artifact": net_basename(context["report_prefix"]),
        "snapshot": context["snapshot"],
        "candidate_count": int(len(rows)),
        "line_loading_null_count": int(df["line_loading_max_percent"].isna().sum()) if not df.empty else 0,
        "total_load_p_kw_in_demand_table": float(pd.to_numeric(df["total_load_p_kw_in_demand_table"], errors="coerce").fillna(0).sum()) if not df.empty else 0.0,
        "total_load_p_kw_in_pandapower_net": float(pd.to_numeric(df["total_load_p_kw_in_pandapower_net"], errors="coerce").fillna(0).sum()) if not df.empty else 0.0,
        "rows": rows,
    }


def net_content_row(
    candidate_id: str,
    area_id: str,
    demands: pd.DataFrame,
    net: Any | None,
    graph_row: dict[str, Any],
) -> dict[str, Any]:
    total_demand_kw = numeric_sum(demands, "p_base_kw")
    total_public_ev_kw = numeric_sum(demands[demands["demand_type"].astype(str).eq("public_ev")], "p_base_kw")
    production_demands = demands[~demands["review_required"].fillna(False).astype(bool)].copy() if "review_required" in demands else demands.copy()
    production_demand_ids = set(production_demands["demand_point_id"].dropna().astype(str))

    if net is None:
        return empty_net_content_row(candidate_id, area_id, total_demand_kw, total_public_ev_kw, graph_row)

    load = net.load.copy() if hasattr(net, "load") else pd.DataFrame()
    load_demand_ids = set(load.get("demand_point_id", pd.Series(dtype=str)).dropna().astype(str))
    public_ev_load = load[load.get("demand_type", pd.Series(dtype=str)).astype(str).eq("public_ev")] if not load.empty else pd.DataFrame()
    line_loading = max_result(net, "res_line", "loading_percent")
    trafo_loading = max_result(net, "res_trafo", "loading_percent")
    why_null = ""
    if line_loading is None:
        if len(getattr(net, "line", [])) == 0:
            why_null = "net_has_no_line_rows"
        elif load.empty:
            why_null = "net_has_no_represented_loads"
        elif int(graph_row.get("unreachable_load_bus_count", 0) or 0) > 0:
            why_null = "loads_exist_but_production_load_buses_are_unreachable"
        else:
            why_null = "pandapower_res_line_loading_all_nan_likely_disconnected_or_unenergized_lines"

    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "bus_count": int(len(net.bus)),
        "line_count": int(len(net.line)),
        "transformer_count": int(len(net.trafo)),
        "load_count": int(len(load)),
        "public_ev_load_count": int(len(public_ev_load)),
        "total_load_p_kw_in_demand_table": total_demand_kw,
        "total_load_p_kw_in_pandapower_net": float(pd.to_numeric(load.get("p_mw", pd.Series(dtype=float)), errors="coerce").fillna(0).sum() * 1000.0),
        "total_public_ev_kw_in_demand_table": total_public_ev_kw,
        "total_public_ev_kw_in_pandapower_net": float(pd.to_numeric(public_ev_load.get("p_mw", pd.Series(dtype=float)), errors="coerce").fillna(0).sum() * 1000.0),
        "total_production_eligible_load_p_kw_in_demand_table": numeric_sum(production_demands, "p_base_kw"),
        "total_production_eligible_public_ev_kw_in_demand_table": numeric_sum(production_demands[production_demands["demand_type"].astype(str).eq("public_ev")], "p_base_kw") if not production_demands.empty else 0.0,
        "res_line_row_count": int(len(getattr(net, "res_line", []))),
        "line_loading_max_percent": line_loading,
        "why_line_loading_max_percent_is_null": why_null,
        "transformer_loading_percent": trafo_loading,
        "isolated_bus_count": int(graph_row.get("unreachable_feeder_node_count", 0) or 0) + int(graph_row.get("all_load_bus_unreachable_count", 0) or 0),
        "unreachable_load_bus_count": int(graph_row.get("unreachable_load_bus_count", 0) or 0),
        "unreachable_public_ev_bus_count": int(graph_row.get("unreachable_public_ev_bus_count", 0) or 0),
        "disconnected_component_count": int(graph_row.get("disconnected_component_count", 0) or 0),
        "transformer_lv_bus_id": str(graph_row.get("transformer_lv_bus_id", "")),
        "number_of_loads_connected_to_reachable_component": int(len(load_demand_ids.intersection(production_demand_ids))),
        "number_of_loads_not_represented_in_pf": int(len(production_demand_ids - load_demand_ids)),
    }


def build_invariant_audit(context: dict[str, Any], graph: dict[str, Any], net: dict[str, Any]) -> dict[str, Any]:
    pf = context["pf"]
    graph_rows = {row["topology_candidate_id"]: row for row in graph["rows"]}
    net_rows = {row["topology_candidate_id"]: row for row in net["rows"]}
    topology_failures = topology_failures_by_candidate(context["topology_qa"])
    rows = []
    for candidate in context["candidates"].to_dict(orient="records"):
        candidate_id = str(candidate["topology_candidate_id"])
        pf_row = first_matching(pf, "topology_candidate_id", candidate_id)
        graph_row = graph_rows.get(candidate_id, {})
        net_row = net_rows.get(candidate_id, {})
        rows.append(invariant_row(candidate_id, str(candidate["secondary_area_id"]), pf_row, graph_row, net_row, topology_failures))

    strict_count = sum(
        1
        for row in rows
        if row["represented_public_ev_load_count"] > 0 and row["topology_qa_pass"] and row["pf_qa_pass"]
    )
    readiness_strict = context["readiness"].get("strict_qa_passing_public_ev_candidate_count")
    contradiction_rows = [row for row in rows if row["contradiction_count"] > 0]
    missing_pf_field = "pf_threshold_pass" not in pf.columns if not pf.empty else True
    missing_topology_field = "topology_qa_pass" not in pf.columns if not pf.empty else True
    schema_issues = []
    if missing_pf_field:
        schema_issues.append("pf_threshold_pass field is absent; v1 qa_pass is a PF-only field in base_powerflow_results.")
    if missing_topology_field:
        schema_issues.append("topology_qa_pass field is absent from base_powerflow_results.")
    if readiness_strict is not None and int(readiness_strict) != int(strict_count):
        schema_issues.append(
            f"readiness strict public-EV count is {readiness_strict}, recomputed strict count is {strict_count}."
        )
    return {
        "artifact": f"{context['report_prefix']}_invariant_audit",
        "snapshot": context["snapshot"],
        "candidate_count": int(len(rows)),
        "contradictory_candidate_count": int(len(contradiction_rows)),
        "contradiction_count": int(sum(row["contradiction_count"] for row in rows)),
        "strict_public_ev_candidate_count_recomputed": int(strict_count),
        "strict_public_ev_candidate_count_reported": readiness_strict,
        "schema_issues": schema_issues,
        "invariants": [
            "phase4_valid must be false if topology_qa_failed=true",
            "phase4_valid must be false if qa_pass=false",
            "phase4_valid must be false if base PF did not converge",
            "phase4_valid must be false if demand/load buses are unreachable",
            "phase4_valid must be false if public EV load buses are unreachable and not explicitly reviewed",
            "qa_pass must mean both topology QA and electrical PF QA passed",
            "PF QA pass alone must be stored as pf_qa_pass, not qa_pass",
            "topology QA pass must be stored separately as topology_qa_pass",
            "Strict public-EV count must require represented public EV load plus topology and PF pass",
        ],
        "candidates": rows,
    }


def invariant_row(
    candidate_id: str,
    area_id: str,
    pf_row: dict[str, Any],
    graph_row: dict[str, Any],
    net_row: dict[str, Any],
    topology_failures: dict[str, list[str]],
) -> dict[str, Any]:
    topology_failed = bool(candidate_id in topology_failures) or bool(pf_row.get("topology_qa_failed", False))
    topology_pass = bool(pf_row.get("topology_qa_pass", not topology_failed))
    converged = bool(pf_row.get("pf_converged", pf_row.get("converged", False)))
    phase4_valid = bool(pf_row.get("phase4_valid", pf_row.get("label_valid_for_phase4_pilot", False)))
    qa_pass = bool(pf_row.get("final_qa_pass", pf_row.get("qa_pass", False)))
    pf_qa_pass = bool(pf_row.get("pf_threshold_pass", pf_row.get("qa_pass", False)))
    unreachable_loads = int(graph_row.get("unreachable_load_bus_count", pf_row.get("unreachable_load_bus_count", 0)) or 0)
    unreachable_public_evs = int(graph_row.get("unreachable_public_ev_bus_count", pf_row.get("unreachable_public_ev_bus_count", 0)) or 0)
    represented_public_ev = int(net_row.get("public_ev_load_count", pf_row.get("represented_public_ev_load_count", 0)) or 0)
    contradictions = []
    if phase4_valid and topology_failed:
        contradictions.append(
            {
                "invariant": "phase4_valid_false_when_topology_qa_failed",
                "source_fields": [
                    "base_powerflow_results.label_valid_for_phase4_pilot/phase4_valid",
                    "topology_qa_report.checks.status=fail",
                ],
                "explanation": "Phase-4 validity was set from PF-only QA while topology connectivity QA failed.",
            }
        )
    if phase4_valid and not qa_pass:
        contradictions.append(
            {
                "invariant": "phase4_valid_false_when_qa_pass_false",
                "source_fields": ["base_powerflow_results.qa_pass", "base_powerflow_results.phase4_valid"],
                "explanation": "Phase-4 validity cannot be true when final QA is false.",
            }
        )
    if phase4_valid and not converged:
        contradictions.append(
            {
                "invariant": "phase4_valid_false_when_pf_not_converged",
                "source_fields": ["base_powerflow_results.converged/pf_converged", "base_powerflow_results.phase4_valid"],
                "explanation": "Phase-4 validity cannot survive a nonconverged base PF.",
            }
        )
    if phase4_valid and unreachable_loads:
        contradictions.append(
            {
                "invariant": "phase4_valid_false_when_load_buses_unreachable",
                "source_fields": ["electrical_nodes/electrical_edges graph", "base_powerflow_results.phase4_valid"],
                "explanation": "At least one production load bus is unreachable from the transformer LV bus.",
            }
        )
    if phase4_valid and unreachable_public_evs:
        contradictions.append(
            {
                "invariant": "phase4_valid_false_when_public_ev_buses_unreachable",
                "source_fields": ["pylovo_backed_demand_evidence.public_ev", "electrical graph", "base_powerflow_results.phase4_valid"],
                "explanation": "At least one production public-EV load bus is unreachable and not an explicit review exclusion.",
            }
        )
    if qa_pass and topology_failed:
        contradictions.append(
            {
                "invariant": "qa_pass_must_include_topology_qa",
                "source_fields": ["base_powerflow_results.qa_pass", "topology_qa_report.checks.status=fail"],
                "explanation": "qa_pass is acting as PF-only pass rather than final composite QA.",
            }
        )

    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "topology_qa_pass": topology_pass,
        "topology_qa_failed": topology_failed,
        "topology_qa_failed_checks": topology_failures.get(candidate_id, []),
        "pf_converged": converged,
        "pf_qa_pass": pf_qa_pass,
        "qa_pass": qa_pass,
        "phase4_valid": phase4_valid,
        "represented_public_ev_load_count": represented_public_ev,
        "unreachable_load_bus_count": unreachable_loads,
        "unreachable_public_ev_bus_count": unreachable_public_evs,
        "contradiction_count": len(contradictions),
        "contradictions": contradictions,
    }


def write_graph_audit(output_prefix: str, graph: dict[str, Any]) -> None:
    basename = graph_basename(output_prefix)
    write_json(PHASE39_ROOT / f"{basename}.json", graph)
    pd.DataFrame(graph["rows"]).to_parquet(PHASE39_ROOT / f"{basename}.parquet", index=False)
    (PHASE39_ROOT / f"{basename}.md").write_text(render_graph_md(graph), encoding="utf-8")


def write_net_audit(output_prefix: str, net: dict[str, Any]) -> None:
    basename = net_basename(output_prefix)
    write_json(PHASE39_ROOT / f"{basename}.json", net)
    pd.DataFrame(net["rows"]).to_parquet(PHASE39_ROOT / f"{basename}.parquet", index=False)
    (PHASE39_ROOT / f"{basename}.md").write_text(render_net_md(net), encoding="utf-8")


def write_invariant_audit(output_prefix: str, invariant: dict[str, Any]) -> None:
    basename = f"{output_prefix}_invariant_audit"
    write_json(PHASE39_ROOT / f"{basename}.json", invariant)
    (PHASE39_ROOT / f"{basename}.md").write_text(render_invariant_md(invariant), encoding="utf-8")


def write_v1_v2_comparison(output_prefix: str, invariant: dict[str, Any], graph: dict[str, Any], net: dict[str, Any], context: dict[str, Any]) -> None:
    v1_context = load_context(DEFAULT_V1_SNAPSHOT, "pylovo_corrected", "corrected_assignment_summary")
    v1_graph = build_graph_connectivity_audit(v1_context)
    v1_net = build_net_content_audit(v1_context, v1_graph)
    v1_invariant = build_invariant_audit(v1_context, v1_graph, v1_net)
    report = {
        "artifact": f"{output_prefix}_v1_v2_comparison",
        "v1": summarize_for_comparison(v1_context, v1_invariant, v1_graph, v1_net),
        "v2": summarize_for_comparison(context, invariant, graph, net),
    }
    basename = f"{output_prefix}_v1_v2_comparison"
    write_json(PHASE39_ROOT / f"{basename}.json", report)
    (PHASE39_ROOT / f"{basename}.md").write_text(render_comparison_md(report), encoding="utf-8")


def write_targeted_pf_diagnosis(context: dict[str, Any]) -> None:
    pf = context["pf"]
    edges = context["edges"]
    rows = []
    for row in pf.to_dict(orient="records"):
        if not bool(row.get("topology_qa_pass")):
            continue
        if not bool(row.get("pf_converged", row.get("converged"))):
            continue
        if int(row.get("represented_load_count") or 0) <= 0:
            continue
        if bool(row.get("pf_threshold_pass")):
            continue
        rows.append(targeted_pf_failure_row(row, edges))
    report = {
        "artifact": "corrected_v2_targeted_pf_failure_diagnosis",
        "snapshot": context["snapshot"],
        "remaining_true_pf_failure_count": len(rows),
        "failures": rows,
        "note": "Connectivity and QA semantics are fixed first; these rows are threshold/electrical diagnosis only, not repaired here.",
    }
    write_json(PHASE39_ROOT / "corrected_v2_targeted_pf_failure_diagnosis.json", report)
    (PHASE39_ROOT / "corrected_v2_targeted_pf_failure_diagnosis.md").write_text(render_targeted_pf_md(report), encoding="utf-8")


def targeted_pf_failure_row(row: dict[str, Any], edges: pd.DataFrame) -> dict[str, Any]:
    critical_id = str(row.get("critical_element_id") or "")
    critical_source = str(row.get("critical_element_source_class") or "")
    critical_edges = edges[edges["electrical_edge_id"].astype(str).eq(critical_id)]
    critical_edge = critical_edges.iloc[0].to_dict() if not critical_edges.empty else {}
    v_min = float(row.get("v_min_pu")) if row.get("v_min_pu") is not None else math.nan
    line_loading = float(row.get("line_loading_max_percent")) if row.get("line_loading_max_percent") is not None else math.nan
    trafo_loading = float(row.get("trafo_loading_max_percent")) if row.get("trafo_loading_max_percent") is not None else math.nan
    classes: list[str] = []
    if math.isfinite(v_min) and v_min < 0.94:
        classes.append("true_voltage_drop")
    if math.isfinite(line_loading) and line_loading > 100.0:
        classes.append("true_line_overload")
        if "transformer_to_feeder" in critical_id or "transformer_to_feeder" in critical_source:
            classes.append("transformer_to_feeder_connector_undersized")
        elif "service" in critical_id or "service" in critical_source:
            service_length_m = float(critical_edge.get("geometry_length_m") or 0.0)
            classes.append("service_connector_too_long" if service_length_m > 100.0 else "cable_sizing_issue")
        else:
            classes.append("cable_sizing_issue")
    if math.isfinite(trafo_loading) and trafo_loading > 100.0:
        classes.append("transformer_rating_issue")
    if not classes:
        classes.append("load_assignment_remaining_issue")

    if "true_line_overload" in classes and "true_voltage_drop" in classes and "transformer_to_feeder_connector_undersized" not in classes:
        recommendation = "Review cable sizing and feeder split; voltage drop appears coupled to overloaded LV branch."
    elif "transformer_to_feeder_connector_undersized" in classes:
        recommendation = "Review fallback transformer-to-feeder connector route and cable sizing before any threshold change."
    elif "true_voltage_drop" in classes:
        recommendation = "Review feeder length/load placement and voltage-drop mitigation; do not relax voltage threshold."
    elif "true_line_overload" in classes:
        recommendation = "Review cable sizing, service connector assumptions, or feeder split."
    else:
        recommendation = "Manual PF diagnosis required."

    return {
        "area_id": str(row.get("secondary_area_id") or "").split(":")[-1],
        "secondary_area_id": row.get("secondary_area_id"),
        "topology_candidate_id": row.get("topology_candidate_id"),
        "classifications": sorted(set(classes)),
        "v_min_pu": row.get("v_min_pu"),
        "line_loading_max_percent": row.get("line_loading_max_percent"),
        "trafo_loading_max_percent": row.get("trafo_loading_max_percent"),
        "critical_element_type": row.get("critical_element_type"),
        "critical_element_id": critical_id,
        "critical_element_source_class": critical_source,
        "critical_edge_length_m": critical_edge.get("geometry_length_m"),
        "represented_load_count": int(row.get("represented_load_count") or 0),
        "represented_public_ev_load_count": int(row.get("represented_public_ev_load_count") or 0),
        "recommendation": recommendation,
    }


def render_targeted_pf_md(report: dict[str, Any]) -> str:
    lines = [
        "# Corrected v2 Targeted PF Failure Diagnosis",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Remaining true PF failures: {report['remaining_true_pf_failure_count']}",
        f"- Note: {report['note']}",
        "",
        "| Area | Classes | v_min | line max % | trafo max % | Critical element | Recommendation |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in report["failures"]:
        lines.append(
            f"| `{row['area_id']}` | {', '.join(row['classifications'])} | {format_metric(row['v_min_pu'])} | "
            f"{format_metric(row['line_loading_max_percent'])} | {format_metric(row['trafo_loading_max_percent'])} | "
            f"`{row['critical_element_id']}` | {row['recommendation']} |"
        )
    return "\n".join(lines) + "\n"


def summarize_for_comparison(context: dict[str, Any], invariant: dict[str, Any], graph: dict[str, Any], net: dict[str, Any]) -> dict[str, Any]:
    pf = context["pf"]
    converged_col = "pf_converged" if "pf_converged" in pf.columns else "converged"
    phase4_col = "phase4_valid" if "phase4_valid" in pf.columns else "label_valid_for_phase4_pilot"
    unrepresented_path = context["snapshot_dir"] / "corrected_unrepresented_demand_points.parquet"
    excluded_or_unrepresented_count = int(len(pd.read_parquet(unrepresented_path))) if unrepresented_path.exists() else 0
    return {
        "snapshot": context["snapshot"],
        "converged_count": int(pf.get(converged_col, pd.Series(dtype=bool)).fillna(False).sum()) if not pf.empty else 0,
        "topology_qa_pass_count": int(pf.get("topology_qa_pass", pd.Series([not row["topology_qa_failed"] for row in invariant["candidates"]])).fillna(False).sum()) if not pf.empty else 0,
        "pf_threshold_pass_count": int(pf.get("pf_threshold_pass", pf.get("qa_pass", pd.Series(dtype=bool))).fillna(False).sum()) if not pf.empty else 0,
        "phase4_valid_count": int(pf.get(phase4_col, pd.Series(dtype=bool)).fillna(False).sum()) if not pf.empty else 0,
        "strict_public_ev_phase4_valid_count": int(pf.get("strict_public_ev_phase4_valid", pd.Series(dtype=bool)).fillna(False).sum()) if "strict_public_ev_phase4_valid" in pf.columns else invariant["strict_public_ev_candidate_count_recomputed"],
        "unreachable_load_bus_count": int(graph.get("unreachable_load_bus_count", 0)),
        "unreachable_public_ev_bus_count": int(graph.get("unreachable_public_ev_bus_count", 0)),
        "unrepresented_demand_count": excluded_or_unrepresented_count,
        "unrepresented_production_demand_count": int(pd.to_numeric(pf.get("number_of_loads_not_represented_in_pf", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()) if not pf.empty else 0,
        "public_ev_represented_count": int(sum(int(row.get("public_ev_load_count") or 0) for row in net["rows"])),
        "line_loading_null_count": int(net.get("line_loading_null_count", 0)),
        "candidates_with_contradictory_flags": int(invariant["contradictory_candidate_count"]),
    }


def render_invariant_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo Corrected Invariant Audit",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Candidates: {report['candidate_count']}",
        f"- Candidates with contradictory flags: {report['contradictory_candidate_count']}",
        f"- Recomputed strict public-EV candidates: {report['strict_public_ev_candidate_count_recomputed']}",
        f"- Reported strict public-EV candidates: {report['strict_public_ev_candidate_count_reported']}",
        "",
        "## Schema Issues",
        "",
    ]
    lines.extend(f"- {item}" for item in report["schema_issues"] or ["None"])
    lines.extend(["", "## Contradictory Candidates", ""])
    lines.append("| Candidate | Topology failed | QA pass | Phase4 valid | Unreachable loads | Unreachable public EV | Contradictions |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in report["candidates"]:
        if row["contradiction_count"] == 0:
            continue
        lines.append(
            f"| `{row['topology_candidate_id']}` | {row['topology_qa_failed']} | {row['qa_pass']} | {row['phase4_valid']} | "
            f"{row['unreachable_load_bus_count']} | {row['unreachable_public_ev_bus_count']} | {row['contradiction_count']} |"
        )
        for contradiction in row["contradictions"]:
            lines.append(f"| | | | | | | {contradiction['invariant']}: {contradiction['explanation']} |")
    return "\n".join(lines) + "\n"


def render_graph_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo Corrected Graph Connectivity Audit",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Candidates: {report['candidate_count']}",
        f"- Topology-QA failed candidates: {report['topology_qa_failed_candidate_count']}",
        f"- Production unreachable load buses: {report['unreachable_load_bus_count']}",
        f"- Production unreachable public-EV buses: {report['unreachable_public_ev_bus_count']}",
        "",
        "| Candidate | T2F connector | Components | Unreachable loads | Unreachable public EV | Issue classes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        classes = sorted({item["classification"] for item in row["component_issues"]})
        lines.append(
            f"| `{row['topology_candidate_id']}` | {row['has_transformer_to_feeder_connector']} | "
            f"{row['disconnected_component_count']} | {row['unreachable_load_bus_count']} | "
            f"{row['unreachable_public_ev_bus_count']} | {', '.join(classes)} |"
        )
    return "\n".join(lines) + "\n"


def render_net_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo Corrected Pandapower Net Content Audit",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Candidates: {report['candidate_count']}",
        f"- Line-loading null count: {report['line_loading_null_count']}",
        f"- Demand-table P: {report['total_load_p_kw_in_demand_table']:.3f} kW",
        f"- Pandapower-net P: {report['total_load_p_kw_in_pandapower_net']:.3f} kW",
        "",
        "| Candidate | buses | lines | loads | public EV loads | demand kW | net kW | line max % | null reason | unreachable loads |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| `{row['topology_candidate_id']}` | {row['bus_count']} | {row['line_count']} | {row['load_count']} | "
            f"{row['public_ev_load_count']} | {row['total_load_p_kw_in_demand_table']:.2f} | "
            f"{row['total_load_p_kw_in_pandapower_net']:.2f} | {format_metric(row['line_loading_max_percent'])} | "
            f"{row['why_line_loading_max_percent_is_null']} | {row['unreachable_load_bus_count']} |"
        )
    return "\n".join(lines) + "\n"


def render_comparison_md(report: dict[str, Any]) -> str:
    lines = ["# Corrected v1 vs v2 Comparison", ""]
    lines.append("| Metric | v1 | v2 |")
    lines.append("|---|---:|---:|")
    for key in [
        "converged_count",
        "topology_qa_pass_count",
        "pf_threshold_pass_count",
        "phase4_valid_count",
        "strict_public_ev_phase4_valid_count",
        "unreachable_load_bus_count",
        "unreachable_public_ev_bus_count",
        "unrepresented_demand_count",
        "unrepresented_production_demand_count",
        "public_ev_represented_count",
        "line_loading_null_count",
        "candidates_with_contradictory_flags",
    ]:
        lines.append(f"| {key} | {report['v1'].get(key)} | {report['v2'].get(key)} |")
    return "\n".join(lines) + "\n"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_safe(value), indent=2), encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(json_safe(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            return str(value)
    return value


def topology_failures_by_candidate(report: dict[str, Any]) -> dict[str, list[str]]:
    failures: dict[str, list[str]] = {}
    for row in report.get("checks", []):
        if row.get("status") != "fail":
            continue
        candidate_id = str(row.get("topology_candidate_id") or "")
        if candidate_id:
            failures.setdefault(candidate_id, []).append(str(row.get("check_id") or "topology_qa_fail"))
    return failures


def build_lv_graph(edges: pd.DataFrame) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for row in edges[edges["element_type"].astype(str).isin(["line", "service"])].to_dict(orient="records"):
        a = str(row["from_node_id"])
        b = str(row["to_node_id"])
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    return graph


def connected_component(graph: dict[str, set[str]], start: str | None) -> set[str]:
    if not start or start not in graph:
        return set()
    seen = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for neighbour in graph.get(current, set()):
            if neighbour in seen:
                continue
            seen.add(neighbour)
            stack.append(neighbour)
    return seen


def connected_components(graph: dict[str, set[str]]) -> list[set[str]]:
    remaining = set(graph)
    components = []
    while remaining:
        start = next(iter(remaining))
        component = connected_component(graph, start)
        components.append(component)
        remaining -= component
    return components


def first_node_by_role(nodes: pd.DataFrame, role: str) -> str | None:
    subset = nodes[nodes["bus_role"].astype(str).eq(role)]
    return str(subset.iloc[0]["electrical_node_id"]) if not subset.empty else None


def classify_unreachable_node(node_id: str, demand: dict[str, Any], edges: pd.DataFrame, has_t2f: bool) -> str:
    if bool(demand.get("review_required")):
        return "legitimate_review_exclusion"
    if not has_t2f:
        return "conversion_bug"
    connected_edges = edges[
        edges["from_node_id"].astype(str).eq(node_id) | edges["to_node_id"].astype(str).eq(node_id)
    ]
    if connected_edges.empty:
        return "missing_service_connector"
    return "PyLoVo_output_component"


def classify_component(component_nodes: list[str], component_demands: list[dict[str, Any]], edges: pd.DataFrame) -> str:
    if component_demands and all(bool(item.get("review_required")) for item in component_demands):
        return "legitimate_review_exclusion"
    if not has_transformer_connector(edges):
        return "conversion_bug"
    if component_demands:
        return "PyLoVo_output_component"
    return "conversion_bug"


def component_issue(component_nodes: list[str], component_demands: list[dict[str, Any]], edges: pd.DataFrame) -> str:
    if not has_transformer_connector(edges):
        return "missing transformer_to_feeder LV connector leaves feeder/service component disconnected from transformer LV bus"
    if component_demands and all(bool(item.get("review_required")) for item in component_demands):
        return "component contains only review-required excluded load buses"
    return "disconnected PyLoVo output component; inspect source edges and endpoint ID mapping"


def has_transformer_connector(edges: pd.DataFrame) -> bool:
    return bool(edges.get("pylovo_source_category", pd.Series(dtype=str)).astype(str).eq("transformer_to_feeder").any())


def present(value: Any) -> bool:
    if value is None:
        return False
    try:
        return not pd.isna(value)
    except Exception:
        return True


def load_net(snapshot_dir: Path, candidate_id: str) -> Any | None:
    path = snapshot_dir / "pandapower_nets" / f"{safe_filename(candidate_id)}.p"
    if not path.exists():
        return None
    return pp.from_pickle(str(path))


def safe_filename(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def numeric_sum(df: pd.DataFrame, column: str) -> float:
    if df.empty or column not in df:
        return 0.0
    return float(pd.to_numeric(df[column], errors="coerce").fillna(0).sum())


def max_result(net: Any, table_name: str, column: str) -> float | None:
    table = getattr(net, table_name, pd.DataFrame())
    if table.empty or column not in table:
        return None
    values = pd.to_numeric(table[column], errors="coerce").dropna()
    return float(values.max()) if not values.empty else None


def empty_net_content_row(
    candidate_id: str,
    area_id: str,
    total_demand_kw: float,
    total_public_ev_kw: float,
    graph_row: dict[str, Any],
) -> dict[str, Any]:
    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "bus_count": 0,
        "line_count": 0,
        "transformer_count": 0,
        "load_count": 0,
        "public_ev_load_count": 0,
        "total_load_p_kw_in_demand_table": total_demand_kw,
        "total_load_p_kw_in_pandapower_net": 0.0,
        "total_public_ev_kw_in_demand_table": total_public_ev_kw,
        "total_public_ev_kw_in_pandapower_net": 0.0,
        "total_production_eligible_load_p_kw_in_demand_table": 0.0,
        "total_production_eligible_public_ev_kw_in_demand_table": 0.0,
        "res_line_row_count": 0,
        "line_loading_max_percent": None,
        "why_line_loading_max_percent_is_null": "pandapower_net_pickle_missing",
        "transformer_loading_percent": None,
        "isolated_bus_count": int(graph_row.get("all_load_bus_unreachable_count", 0) or 0),
        "unreachable_load_bus_count": int(graph_row.get("unreachable_load_bus_count", 0) or 0),
        "unreachable_public_ev_bus_count": int(graph_row.get("unreachable_public_ev_bus_count", 0) or 0),
        "disconnected_component_count": int(graph_row.get("disconnected_component_count", 0) or 0),
        "transformer_lv_bus_id": str(graph_row.get("transformer_lv_bus_id", "")),
        "number_of_loads_connected_to_reachable_component": 0,
        "number_of_loads_not_represented_in_pf": 0,
    }


def first_matching(df: pd.DataFrame, column: str, value: str) -> dict[str, Any]:
    if df.empty or column not in df:
        return {}
    match = df[df[column].astype(str).eq(value)]
    return match.iloc[0].to_dict() if not match.empty else {}


def graph_basename(prefix: str) -> str:
    return "pylovo_corrected_graph_connectivity_audit" if prefix == "pylovo_corrected" else f"{prefix}_graph_connectivity_audit"


def net_basename(prefix: str) -> str:
    return "pylovo_corrected_pandapower_net_content_audit" if prefix == "pylovo_corrected" else f"{prefix}_net_content_audit"


def format_metric(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return "n/a"
        return f"{float(value):.4g}"
    except Exception:
        return str(value)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
