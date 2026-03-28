"""Run targeted PyLoVo corrected-v2 PF repair over the bounded 20-area pilot.

This script intentionally stays inside the corrected 20-area PyLoVo-backed
pilot. It does not run full London, broad Phase 4, or GNN training.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from shapely.geometry import LineString


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PHASE39_ROOT = REPO_ROOT / "implementation_root" / "topology" / "phase3_9"
V2_SNAPSHOT = "phase39_pylovo_backed_pilot_020_corrected_assignment_v2"
V3_SNAPSHOT = "phase39_pylovo_backed_pilot_020_corrected_assignment_v3"
V2_ROOT = PHASE39_ROOT / f"snapshot={V2_SNAPSHOT}"
V3_ROOT = PHASE39_ROOT / f"snapshot={V3_SNAPSHOT}"
V2_CANDIDATE_TYPE = "pylovo_backed_street_routed_corrected_assignment_v2"

V2_RESULTS = PHASE39_ROOT / "corrected_v2_base_powerflow_results.parquet"
V2_BASE_REPORT = PHASE39_ROOT / "corrected_v2_base_powerflow_report.json"
V2_TOPOLOGY_QA = PHASE39_ROOT / "corrected_v2_topology_qa_report.json"
V2_TARGETED_DIAGNOSIS = PHASE39_ROOT / "corrected_v2_targeted_pf_failure_diagnosis.json"

BASELINE_FREEZE_JSON = PHASE39_ROOT / "pylovo_v2_baseline_freeze.json"
BASELINE_FREEZE_MD = PHASE39_ROOT / "pylovo_v2_baseline_freeze.md"
CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v2_candidate_classification.json"
CLASSIFICATION_MD = PHASE39_ROOT / "pylovo_v2_candidate_classification.md"
CLASSIFICATION_PARQUET = PHASE39_ROOT / "pylovo_v2_candidate_classification.parquet"

V3_SELECTION = PHASE39_ROOT / "corrected_v3_candidate_selection.parquet"
V3_FAILURE_DIAGNOSIS_JSON = PHASE39_ROOT / "corrected_v3_remaining_failure_diagnosis.json"
V3_FAILURE_DIAGNOSIS_MD = PHASE39_ROOT / "corrected_v3_remaining_failure_diagnosis.md"
V3_NO_LOAD_JSON = PHASE39_ROOT / "pylovo_v3_no_represented_load_diagnosis.json"
V3_NO_LOAD_MD = PHASE39_ROOT / "pylovo_v3_no_represented_load_diagnosis.md"
V3_READINESS_JSON = PHASE39_ROOT / "pylovo_corrected_assignment_v3_readiness_decision.json"
V3_READINESS_MD = PHASE39_ROOT / "pylovo_corrected_assignment_v3_readiness_decision.md"

LV_NOMINAL_KV = 0.4
V_MIN_HARD_PU = 0.94
MAX_LINE_LOADING_PERCENT = 100.0
MAX_SERVICE_CONNECTOR_M = 100.0
NAYY_185 = {
    "r_ohm_per_km": 0.164,
    "x_ohm_per_km": 0.080,
    "max_i_ka": 0.313,
    "cable_type_id": "pylovo_adapter_NAYY_4_185",
}
BUSBAR = {
    "r_ohm_per_km": 0.001,
    "x_ohm_per_km": 0.0001,
    "max_i_ka": 5.0,
    "cable_type_id": "pylovo_adapter_busbar_equivalent",
}
SERVICE_ROUTE_TRUTH = "synthetic_service_pcc_approximation_not_observed_cable"


def main() -> None:
    ensure_inputs()
    v2_results = pd.read_parquet(V2_RESULTS)
    v2_base_report = read_json(V2_BASE_REPORT)
    targeted = read_json(V2_TARGETED_DIAGNOSIS)

    write_baseline_freeze(v2_results, v2_base_report, targeted)
    classification = write_candidate_classification(v2_results, targeted)

    nodes, edges, candidates, demands = load_v2_tables()
    nodes, edges, candidates = enrich_original_v2_tables(nodes, edges, candidates, demands)
    nodes, edges, candidates = add_first_pass_repairs(nodes, edges, candidates, v2_results, targeted)
    write_v3_tables(nodes, edges, candidates, demands)
    run_v3_topology_and_powerflow()

    first_results = pd.read_parquet(PHASE39_ROOT / "corrected_v3_base_powerflow_results.parquet")
    remaining = first_pass_remaining_failures(first_results, targeted)
    if remaining:
        nodes = pd.read_parquet(V3_ROOT / "electrical_nodes.parquet")
        edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
        candidates = pd.read_parquet(V3_ROOT / "topology_candidates.parquet")
        nodes, edges, candidates = add_second_pass_repairs(nodes, edges, candidates, v2_results, remaining)
        write_v3_tables(nodes, edges, candidates, demands)
        run_v3_topology_and_powerflow()

    v3_results = pd.read_parquet(PHASE39_ROOT / "corrected_v3_base_powerflow_results.parquet")
    selection = write_candidate_selection(v3_results, candidates)
    write_remaining_failure_diagnosis(v3_results, selection)
    write_no_represented_load_diagnosis(v3_results, demands)
    write_v3_readiness_decision(v2_results, v3_results, selection, classification)


def ensure_inputs() -> None:
    for path in [V2_ROOT, V2_RESULTS, V2_BASE_REPORT, V2_TOPOLOGY_QA, V2_TARGETED_DIAGNOSIS]:
        if not path.exists():
            raise FileNotFoundError(path)


def load_v2_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_parquet(V2_ROOT / "electrical_nodes.parquet")
    edges = pd.read_parquet(V2_ROOT / "electrical_edges.parquet")
    candidates = pd.read_parquet(V2_ROOT / "topology_candidates.parquet")
    demands = pd.read_parquet(V2_ROOT / "pylovo_backed_demand_evidence.parquet")
    return nodes, edges, candidates, demands


def write_baseline_freeze(v2_results: pd.DataFrame, base_report: dict[str, Any], targeted: dict[str, Any]) -> None:
    phase4_ids = v2_results.loc[v2_results["phase4_valid"].fillna(False), "topology_candidate_id"].astype(str).tolist()
    strict_ids = v2_results.loc[
        v2_results["strict_public_ev_phase4_valid"].fillna(False), "topology_candidate_id"
    ].astype(str).tolist()
    no_load_count = int((pd.to_numeric(v2_results["represented_load_count"], errors="coerce").fillna(0) <= 0).sum())
    true_pf_failure_count = true_pf_failure_mask(v2_results).sum()
    freeze = {
        "artifact": "pylovo_v2_baseline_freeze",
        "snapshot": V2_SNAPSHOT,
        "candidate_count": int(base_report.get("candidate_count", len(v2_results))),
        "converged_count": int(base_report.get("converged_count", v2_results["pf_converged"].fillna(False).sum())),
        "topology_qa_pass_count": int(base_report.get("topology_qa_pass_count", 0)),
        "pf_threshold_pass_count": int(base_report.get("pf_threshold_pass_count", 0)),
        "phase4_valid_count": int(base_report.get("phase4_valid_count", 0)),
        "strict_public_ev_phase4_valid_count": int(base_report.get("strict_public_ev_phase4_valid_count", 0)),
        "failure_reasons": base_report.get("failure_reasons", {}),
        "phase4_valid_candidate_ids": phase4_ids,
        "strict_public_ev_phase4_valid_candidate_ids": strict_ids,
        "excluded_review_demand_count": int(pd.to_numeric(v2_results["excluded_review_load_count"], errors="coerce").fillna(0).sum()),
        "no_represented_production_load_count": no_load_count,
        "true_pf_failure_count": int(true_pf_failure_count),
        "true_pf_failure_area_ids": [row["area_id"] for row in targeted.get("failures", [])],
        "source_reports": [
            str(V2_BASE_REPORT),
            str(V2_TOPOLOGY_QA),
            str(PHASE39_ROOT / "corrected_v2_generator_readiness_preliminary.json"),
            str(PHASE39_ROOT / "corrected_v2_invariant_audit.json"),
            str(PHASE39_ROOT / "corrected_v2_net_content_audit.json"),
            str(PHASE39_ROOT / "corrected_v2_graph_connectivity_audit.json"),
            str(PHASE39_ROOT / "corrected_v2_v1_v2_comparison.json"),
            str(V2_TARGETED_DIAGNOSIS),
        ],
        "acceptance_note": "Frozen baseline for all v3 repair comparisons; no thresholds relaxed and review/excluded loads remain counted.",
    }
    write_json(BASELINE_FREEZE_JSON, freeze)
    BASELINE_FREEZE_MD.write_text(render_baseline_freeze(freeze), encoding="utf-8")


def write_candidate_classification(v2_results: pd.DataFrame, targeted: dict[str, Any]) -> pd.DataFrame:
    targeted_by_area = {row["secondary_area_id"]: row for row in targeted.get("failures", [])}
    rows: list[dict[str, Any]] = []
    for row in v2_results.to_dict(orient="records"):
        secondary_area_id = str(row["secondary_area_id"])
        failure_reason = str(row.get("failure_reason") or "")
        source_class = str(row.get("critical_element_source_class") or "")
        represented_load_count = int(row.get("represented_load_count") or 0)
        phase4_valid = bool(row.get("phase4_valid"))
        strict = bool(row.get("strict_public_ev_phase4_valid"))
        secondary_classes: list[str] = []

        if strict:
            primary = "strict_public_ev_phase4_valid"
            secondary_classes.append("phase4_valid_clean")
        elif phase4_valid:
            primary = "phase4_valid_clean"
        elif represented_load_count <= 0:
            primary = "topology_valid_but_no_represented_production_load"
            secondary_classes.append("review_only_geometry_candidate")
        elif "transformer_to_feeder" in source_class:
            primary = "transformer_to_feeder_fallback_connector_failure"
            secondary_classes.extend(pf_secondary_classes(row))
        elif "service_connector" in source_class:
            primary = "service_connector_failure"
            secondary_classes.extend(pf_secondary_classes(row))
        elif "line_loading_above" in failure_reason:
            primary = "true_line_overload_failure"
            secondary_classes.extend(pf_secondary_classes(row))
        elif "v_min_below" in failure_reason:
            primary = "true_voltage_drop_failure"
        else:
            primary = "review_only_geometry_candidate"

        targeted_row = targeted_by_area.get(secondary_area_id, {})
        rows.append(
            {
                "secondary_area_id": secondary_area_id,
                "area_id": secondary_area_id.split(":")[-1],
                "topology_candidate_id": row["topology_candidate_id"],
                "primary_class": primary,
                "secondary_classes": secondary_classes,
                "secondary_classes_json": json.dumps(secondary_classes),
                "phase4_valid": phase4_valid,
                "strict_public_ev_phase4_valid": strict,
                "represented_load_count": represented_load_count,
                "represented_public_ev_load_count": int(row.get("represented_public_ev_load_count") or 0),
                "failure_reason": failure_reason,
                "critical_element_id": row.get("critical_element_id"),
                "critical_element_source_class": source_class,
                "targeted_pf_classifications": targeted_row.get("classifications", []),
            }
        )
    out = pd.DataFrame(rows)
    report = {
        "artifact": "pylovo_v2_candidate_classification",
        "snapshot": V2_SNAPSHOT,
        "candidate_count": int(len(out)),
        "class_counts": out["primary_class"].value_counts().to_dict(),
        "rows": out.to_dict(orient="records"),
        "acceptance_note": "Each area has exactly one primary class; no-load/review-only cases are not counted as electrical PF failures.",
    }
    write_json(CLASSIFICATION_JSON, report)
    CLASSIFICATION_MD.write_text(render_classification(report), encoding="utf-8")
    out.to_parquet(CLASSIFICATION_PARQUET, index=False)
    return out


def pf_secondary_classes(row: dict[str, Any]) -> list[str]:
    reason = str(row.get("failure_reason") or "")
    classes: list[str] = []
    if "v_min_below" in reason:
        classes.append("true_voltage_drop_failure")
    if "line_loading_above" in reason:
        classes.append("true_line_overload_failure")
    return classes


def enrich_original_v2_tables(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    candidates: pd.DataFrame,
    demands: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    edges = ensure_edge_columns(edges.copy())
    for candidate_id, candidate_edges in edges.groupby("topology_candidate_id"):
        area_id = str(candidate_edges.iloc[0]["secondary_area_id"])
        area_demands = demands[demands["secondary_area_id"].astype(str).eq(area_id)]
        demand_by_id = demand_summary_by_id(area_demands)
        total_p = sum(item["p_kw"] for item in demand_by_id.values() if not item["review_required"])
        total_q = sum(item["q_kvar"] for item in demand_by_id.values() if not item["review_required"])
        for idx, edge in candidate_edges.iterrows():
            source_class = str(edge.get("source_class") or "")
            if source_class == "pylovo_backed_service_connector_pcc_approximation":
                demand_id = str(edge.get("linked_demand_point_id") or "")
                demand = demand_by_id.get(demand_id, {"p_kw": 0.0, "q_kvar": 0.0, "ev_kw": 0.0})
                required = required_current_ka(demand["p_kw"], demand["q_kvar"])
                length_m = float(edge.get("geometry_length_m") or edge.get("length_km", 0.0) * 1000.0)
                edges.loc[idx, "connected_load_kw"] = demand["p_kw"]
                edges.loc[idx, "connected_ev_kw"] = demand["ev_kw"]
                edges.loc[idx, "service_connector_length_m"] = length_m
                edges.loc[idx, "service_connector_class"] = (
                    "long_service_pcc_review_required" if length_m > MAX_SERVICE_CONNECTOR_M else "sized_service_pcc_connector"
                )
                edges.loc[idx, "connector_model"] = "service_pcc_connector"
                edges.loc[idx, "required_current_ka"] = required
                edges.loc[idx, "selected_cable_type_id"] = edge.get("cable_type_id")
                edges.loc[idx, "ampacity_margin"] = ampacity_margin(edge.get("max_i_ka"), required)
                edges.loc[idx, "voltage_drop_estimate_pu"] = voltage_drop_estimate(
                    required,
                    demand["p_kw"],
                    demand["q_kvar"],
                    float(edge.get("length_km") or 0.0),
                    edge,
                )
                edges.loc[idx, "route_truth_status"] = SERVICE_ROUTE_TRUTH
            elif source_class == "pylovo_backed_transformer_to_feeder_lv_connector":
                required = required_current_ka(total_p, total_q)
                length_m = float(edge.get("geometry_length_m") or edge.get("length_km", 0.0) * 1000.0)
                edges.loc[idx, "connector_model"] = "busbar_equivalent" if length_m <= 5.0 else "lv_main_cable"
                edges.loc[idx, "downstream_p_kw"] = total_p
                edges.loc[idx, "downstream_q_kvar"] = total_q
                edges.loc[idx, "required_current_ka"] = required
                edges.loc[idx, "selected_cable_type_id"] = edge.get("cable_type_id")
                edges.loc[idx, "ampacity_margin"] = ampacity_margin(edge.get("max_i_ka"), required)
    candidates = candidates.copy()
    candidates["original_v2_candidate_preserved"] = True
    return nodes, edges, candidates


def add_first_pass_repairs(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    candidates: pd.DataFrame,
    v2_results: pd.DataFrame,
    targeted: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for failure in targeted.get("failures", []):
        area_id = failure["secondary_area_id"]
        source_class = str(failure.get("critical_element_source_class") or "")
        if "transformer_to_feeder" in source_class:
            repair_type = "pylovo_corrected_busbar_connector_repair"
        elif "service_connector" in source_class:
            repair_type = "pylovo_corrected_service_resnap_repair"
        else:
            repair_type = "pylovo_corrected_stronger_cable_repair"
        nodes, edges, candidates = append_repair_candidate(nodes, edges, candidates, v2_results, area_id, repair_type)
    return nodes, edges, candidates


def add_second_pass_repairs(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    candidates: pd.DataFrame,
    v2_results: pd.DataFrame,
    remaining_area_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for area_id in remaining_area_ids:
        nodes, edges, candidates = append_repair_candidate(
            nodes,
            edges,
            candidates,
            v2_results,
            area_id,
            "pylovo_corrected_combined_voltage_repair",
        )
    return nodes, edges, candidates


def append_repair_candidate(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    candidates: pd.DataFrame,
    v2_results: pd.DataFrame,
    secondary_area_id: str,
    repair_type: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    original_candidate_id = original_candidate_id_for_area(v2_results, secondary_area_id)
    new_candidate_id = f"phase3_9_topology:{secondary_area_id}:{repair_type}"
    if new_candidate_id in set(candidates["topology_candidate_id"].astype(str)):
        return nodes, edges, candidates

    area_nodes = clone_candidate_nodes(nodes, secondary_area_id, original_candidate_id, new_candidate_id)
    area_edges = clone_candidate_edges(edges, secondary_area_id, original_candidate_id, new_candidate_id)
    area_edges = apply_repair_to_edges(area_edges, area_nodes, v2_results, secondary_area_id, repair_type)
    area_candidate = clone_candidate_row(candidates, secondary_area_id, original_candidate_id, new_candidate_id, repair_type)

    return (
        pd.concat([nodes, area_nodes], ignore_index=True),
        pd.concat([edges, area_edges], ignore_index=True),
        pd.concat([candidates, pd.DataFrame([area_candidate])], ignore_index=True),
    )


def apply_repair_to_edges(
    area_edges: pd.DataFrame,
    area_nodes: pd.DataFrame,
    v2_results: pd.DataFrame,
    secondary_area_id: str,
    repair_type: str,
) -> pd.DataFrame:
    out = ensure_edge_columns(area_edges.copy())
    pf_row = v2_results[v2_results["secondary_area_id"].astype(str).eq(secondary_area_id)].iloc[0].to_dict()
    critical_id = remap_id(str(pf_row.get("critical_element_id") or ""), str(pf_row["topology_candidate_id"]), str(out.iloc[0]["topology_candidate_id"]))
    line_mask = out["element_type"].astype(str).isin(["line", "service"])

    if repair_type == "pylovo_corrected_stronger_cable_repair":
        out = strengthen_edges(out, line_mask, parallel=2, reason="stronger_cable_repair")
    elif repair_type == "pylovo_corrected_busbar_connector_repair":
        target = out["electrical_edge_id"].astype(str).eq(critical_id)
        if not target.any():
            target = out["source_class"].astype(str).eq("pylovo_backed_transformer_to_feeder_lv_connector")
        out = busbar_connector_repair(out, target, reason="busbar_connector_repair")
    elif repair_type == "pylovo_corrected_service_resnap_repair":
        target = out["electrical_edge_id"].astype(str).eq(critical_id)
        if not target.any():
            target = out["source_class"].astype(str).eq("pylovo_backed_service_connector_pcc_approximation")
        out = strengthen_edges(out, target, parallel=3, reason="service_resnap_repair_sized_connector")
        out.loc[target, "service_connector_class"] = "sized_service_resnap_repair"
        out.loc[target, "review_reason"] = append_reason(out.loc[target, "review_reason"], "service_resnap_repair_candidate_not_observed_cable_truth")
    elif repair_type == "pylovo_corrected_combined_voltage_repair":
        out = strengthen_edges(out, line_mask, parallel=4, reason="combined_voltage_repair_stronger_cables")
        transformer_mask = out["source_class"].astype(str).eq("pylovo_backed_transformer_to_feeder_lv_connector")
        out = busbar_connector_repair(out, transformer_mask, reason="combined_voltage_repair_busbar_connector")
        out = add_split_feeder_edge(out, area_nodes, pf_row)
    elif repair_type == "pylovo_corrected_split_feeder_repair":
        out = add_split_feeder_edge(out, area_nodes, pf_row)

    out["candidate_type"] = repair_type
    out["generation_stage"] = f"{V3_SNAPSHOT}_targeted_pf_repair"
    out["snapshot"] = V3_SNAPSHOT
    return out


def strengthen_edges(edges: pd.DataFrame, mask: pd.Series, *, parallel: int, reason: str) -> pd.DataFrame:
    out = edges.copy()
    cable = parallel_cable(parallel)
    for key, value in cable.items():
        out.loc[mask, key] = value
    out.loc[mask, "selected_cable_type_id"] = cable["cable_type_id"]
    out.loc[mask, "parallel_count"] = parallel
    out.loc[mask, "ampacity_margin"] = out.loc[mask].apply(
        lambda row: ampacity_margin(row.get("max_i_ka"), row.get("required_current_ka")),
        axis=1,
    )
    out.loc[mask, "review_reason"] = append_reason(out.loc[mask, "review_reason"], reason)
    return out


def busbar_connector_repair(edges: pd.DataFrame, mask: pd.Series, *, reason: str) -> pd.DataFrame:
    out = edges.copy()
    for key, value in BUSBAR.items():
        out.loc[mask, key] = value
    out.loc[mask, "selected_cable_type_id"] = BUSBAR["cable_type_id"]
    out.loc[mask, "connector_model"] = "busbar_equivalent"
    out.loc[mask, "length_km"] = 0.001
    out.loc[mask, "parallel_count"] = 1
    out.loc[mask, "ampacity_margin"] = out.loc[mask].apply(
        lambda row: ampacity_margin(row.get("max_i_ka"), row.get("required_current_ka")),
        axis=1,
    )
    out.loc[mask, "review_reason"] = append_reason(
        out.loc[mask, "review_reason"],
        f"{reason};busbar_equivalent_candidate_not_hidden_ukpn_cable_truth",
    )
    return out


def add_split_feeder_edge(edges: pd.DataFrame, nodes: pd.DataFrame, pf_row: dict[str, Any]) -> pd.DataFrame:
    node_by_id = {str(row["electrical_node_id"]): row for row in nodes.to_dict(orient="records")}
    candidate_id = str(edges.iloc[0]["topology_candidate_id"])
    lv_nodes = nodes[nodes["bus_role"].astype(str).eq("lv_transformer_bus")]
    if lv_nodes.empty:
        return edges
    lv_node = lv_nodes.iloc[0].to_dict()
    target_id = str(pf_row.get("critical_element_id") or "")
    target_id = remap_id(target_id, str(pf_row["topology_candidate_id"]), candidate_id)
    if target_id not in node_by_id:
        load_nodes = nodes[nodes["bus_role"].astype(str).eq("load_bus")]
        if load_nodes.empty:
            return edges
        target = farthest_node(lv_node, load_nodes.to_dict(orient="records"))
    else:
        target = node_by_id[target_id]

    geom = LineString([(float(lv_node["x"]), float(lv_node["y"])), (float(target["x"]), float(target["y"]))])
    length_km = max(float(geom.length) / 1000.0, 0.001)
    repair_edge_id = f"{candidate_id}:edge:split_feeder_repair:{len(edges):04d}"
    cable = parallel_cable(4)
    row = {
        "electrical_edge_id": repair_edge_id,
        "topology_candidate_id": candidate_id,
        "secondary_area_id": pf_row["secondary_area_id"],
        "from_node_id": lv_node["electrical_node_id"],
        "to_node_id": target["electrical_node_id"],
        "element_type": "line",
        "vn_kv": LV_NOMINAL_KV,
        "from_vn_kv": LV_NOMINAL_KV,
        "to_vn_kv": LV_NOMINAL_KV,
        "length_km": length_km,
        "geometry": geom.wkb,
        **cable,
        "selected_cable_type_id": cable["cable_type_id"],
        "parallel_count": 4,
        "connector_model": "split_feeder_lv_main_cable",
        "downstream_p_kw": pf_row.get("represented_load_p_kw", math.nan),
        "downstream_q_kvar": math.nan,
        "required_current_ka": required_current_ka(pf_row.get("represented_load_p_kw"), 0.0),
        "ampacity_margin": ampacity_margin(cable["max_i_ka"], required_current_ka(pf_row.get("represented_load_p_kw"), 0.0)),
        "connected_load_kw": math.nan,
        "connected_ev_kw": math.nan,
        "service_connector_length_m": math.nan,
        "service_connector_class": None,
        "voltage_drop_estimate_pu": 0.0,
        "transformer_type_id": None,
        "transformer_parallel_count": math.nan,
        "transformer_rating_source": None,
        "installation_type": "underground_pylovo_adapter_assumption",
        "source_class": "pylovo_corrected_split_feeder_repair_synthetic_lv_main",
        "route_truth_status": "synthetic_route_from_pylovo_backed_road_prior_not_observed_cable",
        "electrical_truth_status": "representative_synthetic_lv_topology_not_hidden_ukpn_truth",
        "geometry_source": "targeted_split_feeder_repair_candidate",
        "candidate_type": str(edges.iloc[0]["candidate_type"]),
        "review_required": True,
        "review_reason": "split_feeder_repair_candidate_not_observed_ukpn_cable_truth",
        "pylovo_source_id": "targeted_pf_repair",
        "pylovo_source_category": "split_feeder_repair",
        "pylovo_std_type": cable["cable_type_id"],
        "pylovo_reported_length_km": length_km,
        "geometry_length_m": float(geom.length),
        "edge_directness": 1.0,
        "linked_demand_point_id": None,
        "generation_stage": f"{V3_SNAPSHOT}_targeted_pf_repair",
        "full_scope_truth_status": "representative_synthetic_lv_topology_not_hidden_ukpn_truth",
        "snapshot": V3_SNAPSHOT,
    }
    return pd.concat([edges, pd.DataFrame([row])], ignore_index=True)


def first_pass_remaining_failures(results: pd.DataFrame, targeted: dict[str, Any]) -> list[str]:
    remaining: list[str] = []
    for failure in targeted.get("failures", []):
        area_id = failure["secondary_area_id"]
        area_rows = results[results["secondary_area_id"].astype(str).eq(area_id)].copy()
        repair_rows = area_rows[~area_rows["topology_candidate_id"].astype(str).str.endswith(V2_CANDIDATE_TYPE)]
        if repair_rows.empty:
            continue
        if bool(repair_rows["phase4_valid"].fillna(False).any()):
            continue
        represented = pd.to_numeric(repair_rows["represented_load_count"], errors="coerce").fillna(0).max()
        if represented > 0:
            remaining.append(area_id)
    return remaining


def write_candidate_selection(results: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    candidate_types = candidates.set_index("topology_candidate_id")["candidate_type"].astype(str).to_dict()
    rows = []
    for area_id, group in results.groupby("secondary_area_id"):
        group = group.copy()
        group["candidate_type"] = group["topology_candidate_id"].map(candidate_types).fillna("")
        group["selection_score"] = group.apply(selection_score, axis=1)
        selected = group.sort_values("selection_score").iloc[0]
        original = group[group["topology_candidate_id"].astype(str).str.endswith(V2_CANDIDATE_TYPE)]
        original_row = original.iloc[0] if not original.empty else group.iloc[0]
        rows.append(
            {
                "secondary_area_id": area_id,
                "area_id": str(area_id).split(":")[-1],
                "original_candidate_id": original_row["topology_candidate_id"],
                "original_phase4_valid": bool(original_row.get("phase4_valid")),
                "original_pf_threshold_pass": bool(original_row.get("pf_threshold_pass")),
                "original_failure_reason": original_row.get("failure_reason"),
                "selected_candidate_id": selected["topology_candidate_id"],
                "selected_candidate_type": selected["candidate_type"],
                "selected_phase4_valid": bool(selected.get("phase4_valid")),
                "selected_strict_public_ev_phase4_valid": bool(selected.get("strict_public_ev_phase4_valid")),
                "selected_topology_qa_pass": bool(selected.get("topology_qa_pass")),
                "selected_pf_converged": bool(selected.get("pf_converged")),
                "selected_pf_threshold_pass": bool(selected.get("pf_threshold_pass")),
                "selected_represented_load_count": int(selected.get("represented_load_count") or 0),
                "selected_represented_public_ev_load_count": int(selected.get("represented_public_ev_load_count") or 0),
                "selected_v_min_pu": selected.get("v_min_pu"),
                "selected_line_loading_max_percent": selected.get("line_loading_max_percent"),
                "selected_failure_reason": selected.get("failure_reason"),
                "candidate_count_for_area": int(len(group)),
                "all_candidate_ids_json": json.dumps(group["topology_candidate_id"].astype(str).tolist()),
            }
        )
    out = pd.DataFrame(rows)
    out.to_parquet(V3_SELECTION, index=False)
    return out


def selection_score(row: pd.Series) -> tuple[Any, ...]:
    represented = int(row.get("represented_load_count") or 0)
    public_ev_represented = int(row.get("represented_public_ev_load_count") or 0)
    public_ev_expected = int(row.get("production_eligible_public_ev_load_count") or 0)
    v_min = float(row.get("v_min_pu") or 0.0)
    line_loading = float(row.get("line_loading_max_percent") or 999.0)
    caveat = caveat_severity(str(row.get("candidate_type") or ""), str(row.get("failure_reason") or ""))
    return (
        not bool(row.get("topology_qa_pass")),
        not bool(row.get("pf_converged")),
        not bool(row.get("pf_threshold_pass")),
        represented <= 0,
        public_ev_expected > 0 and public_ev_represented <= 0,
        caveat,
        max(0.0, V_MIN_HARD_PU - v_min),
        line_loading,
    )


def caveat_severity(candidate_type: str, failure_reason: str) -> int:
    if failure_reason:
        return 10
    if "combined" in candidate_type:
        return 4
    if "split_feeder" in candidate_type:
        return 3
    if "busbar" in candidate_type or "service_resnap" in candidate_type:
        return 2
    if "stronger_cable" in candidate_type:
        return 1
    return 0


def write_remaining_failure_diagnosis(results: pd.DataFrame, selection: pd.DataFrame) -> None:
    failures = results[~results["phase4_valid"].fillna(False)].copy()
    rows = []
    for row in failures.to_dict(orient="records"):
        rows.append(
            {
                "secondary_area_id": row["secondary_area_id"],
                "area_id": str(row["secondary_area_id"]).split(":")[-1],
                "topology_candidate_id": row["topology_candidate_id"],
                "candidate_type": candidate_type_from_id(str(row["topology_candidate_id"])),
                "phase4_valid": bool(row.get("phase4_valid")),
                "pf_converged": bool(row.get("pf_converged")),
                "topology_qa_pass": bool(row.get("topology_qa_pass")),
                "pf_threshold_pass": bool(row.get("pf_threshold_pass")),
                "represented_load_count": int(row.get("represented_load_count") or 0),
                "represented_public_ev_load_count": int(row.get("represented_public_ev_load_count") or 0),
                "failure_reason": row.get("failure_reason"),
                "critical_element_id": row.get("critical_element_id"),
                "critical_element_source_class": row.get("critical_element_source_class"),
                "critical_element_connector_model": row.get("critical_element_connector_model"),
                "critical_element_explanation": row.get("critical_element_explanation"),
                "remaining_failure_class": classify_v3_failure(row),
            }
        )
    report = {
        "artifact": "corrected_v3_remaining_failure_diagnosis",
        "snapshot": V3_SNAPSHOT,
        "candidate_count": int(len(results)),
        "failed_candidate_count": int(len(rows)),
        "selected_failed_area_count": int((~selection["selected_phase4_valid"].fillna(False)).sum()),
        "failures": rows,
        "selected_rows": selection.to_dict(orient="records"),
    }
    write_json(V3_FAILURE_DIAGNOSIS_JSON, report)
    V3_FAILURE_DIAGNOSIS_MD.write_text(render_v3_failure_diagnosis(report), encoding="utf-8")


def write_no_represented_load_diagnosis(results: pd.DataFrame, demands: pd.DataFrame) -> None:
    original = results[results["topology_candidate_id"].astype(str).str.endswith(V2_CANDIDATE_TYPE)].copy()
    no_load = original[pd.to_numeric(original["represented_load_count"], errors="coerce").fillna(0).le(0)]
    rows = []
    unrepresented = pd.read_parquet(V3_ROOT / "corrected_v3_unrepresented_demand_points.parquet")
    for row in no_load.to_dict(orient="records"):
        area_id = str(row["secondary_area_id"])
        area_demands = demands[demands["secondary_area_id"].astype(str).eq(area_id)].copy()
        area_unrep = unrepresented[unrepresented["secondary_area_id"].astype(str).eq(area_id)]
        reason_counts = area_unrep["unrepresented_reason"].fillna("").astype(str).value_counts().to_dict()
        public_ev_count = int((area_demands["demand_type"].astype(str) == "public_ev").sum())
        classification = no_load_action(area_demands, public_ev_count)
        rows.append(
            {
                "secondary_area_id": area_id,
                "area_id": area_id.split(":")[-1],
                "original_demand_count": int(len(area_demands)),
                "production_eligible_demand_count": int(row.get("production_eligible_load_count") or 0),
                "represented_production_demand_count": int(row.get("represented_load_count") or 0),
                "excluded_review_demand_count": int(row.get("excluded_review_load_count") or 0),
                "public_ev_count": public_ev_count,
                "reason_all_demand_was_excluded": reason_counts,
                "recommended_area_status": classification,
                "phase4_valid": bool(row.get("phase4_valid")),
                "failure_reason": row.get("failure_reason"),
            }
        )
    report = {
        "artifact": "pylovo_v3_no_represented_load_diagnosis",
        "snapshot": V3_SNAPSHOT,
        "no_represented_load_candidate_count": int(len(rows)),
        "rows": rows,
        "acceptance_note": "No represented-load candidate is treated as Phase-4-valid.",
    }
    write_json(V3_NO_LOAD_JSON, report)
    V3_NO_LOAD_MD.write_text(render_no_load_diagnosis(report), encoding="utf-8")


def write_v3_readiness_decision(
    v2_results: pd.DataFrame,
    v3_results: pd.DataFrame,
    selection: pd.DataFrame,
    classification: pd.DataFrame,
) -> None:
    original_v3 = v3_results[v3_results["topology_candidate_id"].astype(str).str.endswith(V2_CANDIDATE_TYPE)]
    selected_phase4 = int(selection["selected_phase4_valid"].fillna(False).sum())
    selected_strict = int(selection["selected_strict_public_ev_phase4_valid"].fillna(False).sum())
    selected_topology = int(selection["selected_topology_qa_pass"].fillna(False).sum())
    selected_converged = int(selection["selected_pf_converged"].fillna(False).sum())
    repair_rows = v3_results[~v3_results["topology_candidate_id"].astype(str).str.endswith(V2_CANDIDATE_TYPE)]
    selected_failed = int((~selection["selected_phase4_valid"].fillna(False)).sum())
    connector_critical = repair_rows[
        repair_rows["critical_element_source_class"].astype(str).str.contains("transformer_to_feeder", na=False)
        & ~repair_rows["phase4_valid"].fillna(False)
    ]
    contradictions = int(
        (
            (~v3_results["topology_qa_pass"].fillna(False) & v3_results["phase4_valid"].fillna(False))
            | (
                pd.to_numeric(v3_results["represented_load_count"], errors="coerce").fillna(0).le(0)
                & v3_results["phase4_valid"].fillna(False)
            )
        ).sum()
    )
    if selected_topology < 20 or contradictions:
        verdict = "PYLOVO_CORRECTED_V3_BLOCKED_BY_CONNECTOR_MODEL"
    elif selected_phase4 == 0:
        verdict = "PYLOVO_CORRECTED_V3_BLOCKED_BY_PF_FAILURES"
    elif selected_failed >= 9 and selected_phase4 <= int(v2_results["phase4_valid"].fillna(False).sum()):
        verdict = "PYLOVO_CORRECTED_V3_BLOCKED_BY_NO_REPRESENTED_LOAD"
    elif selected_phase4 > 4 and selected_strict > 2:
        verdict = "PYLOVO_CORRECTED_V3_READY_FOR_LIMITED_PHASE4_PILOT"
    else:
        verdict = "PYLOVO_CORRECTED_V3_READY_FOR_DASHBOARD_COMPARISON"

    report = {
        "artifact": "pylovo_corrected_assignment_v3_readiness_decision",
        "snapshot": V3_SNAPSHOT,
        "verdict": verdict,
        "candidate_count_total": int(len(v3_results)),
        "original_v2_candidate_count": int(len(original_v3)),
        "repair_candidate_count": int(len(repair_rows)),
        "selected_area_count": int(len(selection)),
        "selected_topology_qa_pass_count": selected_topology,
        "selected_converged_count": selected_converged,
        "selected_phase4_valid_count": selected_phase4,
        "selected_strict_public_ev_phase4_valid_count": selected_strict,
        "v2_phase4_valid_count": int(v2_results["phase4_valid"].fillna(False).sum()),
        "v2_strict_public_ev_phase4_valid_count": int(v2_results["strict_public_ev_phase4_valid"].fillna(False).sum()),
        "topology_qa_original_20_pass_count": int(original_v3["topology_qa_pass"].fillna(False).sum()),
        "pf_converged_original_20_count": int(original_v3["pf_converged"].fillna(False).sum()),
        "selected_no_represented_load_count": int(pd.to_numeric(selection["selected_represented_load_count"], errors="coerce").fillna(0).le(0).sum()),
        "repair_failures_with_transformer_to_feeder_critical_count": int(len(connector_critical)),
        "contradictory_flag_count": contradictions,
        "gnn_status": "blocked",
        "dashboard_comparison_can_proceed": bool(selected_topology == 20),
        "limited_phase4_candidate_ids": selection.loc[
            selection["selected_phase4_valid"].fillna(False), "selected_candidate_id"
        ].astype(str).tolist(),
        "strict_public_ev_candidate_ids": selection.loc[
            selection["selected_strict_public_ev_phase4_valid"].fillna(False), "selected_candidate_id"
        ].astype(str).tolist(),
        "notes": [
            "Limited Phase 4 pilot may use only selected candidates with phase4_valid=true.",
            "No-load/review-only candidates remain excluded from Phase 4.",
            "No thresholds were relaxed; cable/connector repairs are explicit candidate variants with caveats.",
            "No claim is made that synthetic repair connectors are hidden UKPN cable truth.",
        ],
        "v2_classification_counts": classification["primary_class"].value_counts().to_dict(),
    }
    write_json(V3_READINESS_JSON, report)
    V3_READINESS_MD.write_text(render_v3_readiness(report), encoding="utf-8")


def run_v3_topology_and_powerflow() -> None:
    os.environ["PHASE39_PYLOVO_PILOT_ROOT"] = str(V3_ROOT)
    os.environ["PHASE39_PYLOVO_SOURCE_ROOT"] = str(V2_ROOT)
    os.environ["PHASE39_PYLOVO_SNAPSHOT_LABEL"] = V3_SNAPSHOT
    os.environ["PHASE39_PYLOVO_REPORT_PREFIX"] = "corrected_v3"
    os.environ["PHASE39_PYLOVO_BASE_RESULTS_NAME"] = "corrected_v3_base_powerflow_results.parquet"
    os.environ["PHASE39_PYLOVO_BASE_REPORT_MD_NAME"] = "corrected_v3_base_powerflow_report.md"
    os.environ["PHASE39_PYLOVO_BASE_REPORT_JSON_NAME"] = "corrected_v3_base_powerflow_report.json"
    os.environ["PHASE39_PYLOVO_UNREPRESENTED_DEMAND_NAME"] = "corrected_v3_unrepresented_demand_points.parquet"
    os.environ["PHASE39_PYLOVO_NET_DIR"] = str(V3_ROOT / "pandapower_nets")

    from src.phase3_9.pylovo_backed_generator import run_topology_qa
    from src.phase3_9.pylovo_to_pandapower import build_and_run_pylovo_backed_powerflows

    nodes = pd.read_parquet(V3_ROOT / "electrical_nodes.parquet")
    edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
    demands = pd.read_parquet(V3_ROOT / "pylovo_backed_demand_evidence.parquet")
    run_topology_qa(nodes, edges, demands)
    build_and_run_pylovo_backed_powerflows()


def write_v3_tables(nodes: pd.DataFrame, edges: pd.DataFrame, candidates: pd.DataFrame, demands: pd.DataFrame) -> None:
    V3_ROOT.mkdir(parents=True, exist_ok=True)
    if (V2_ROOT / "area_work").exists():
        shutil.copytree(V2_ROOT / "area_work", V3_ROOT / "area_work", dirs_exist_ok=True)
    for name in [
        "corrected_lv_demand_points.parquet",
        "corrected_public_ev_assignment.parquet",
        "lv_demand_points.parquet",
        "rejected_or_review_ev_points.parquet",
        "corrected_v2_assignment_summary.json",
        "corrected_v2_assignment_summary.md",
    ]:
        source = V2_ROOT / name
        if source.exists():
            shutil.copy2(source, V3_ROOT / name.replace("corrected_v2", "corrected_v3"))
    nodes.to_parquet(V3_ROOT / "electrical_nodes.parquet", index=False)
    edges.to_parquet(V3_ROOT / "electrical_edges.parquet", index=False)
    candidates.to_parquet(V3_ROOT / "topology_candidates.parquet", index=False)
    demands.to_parquet(V3_ROOT / "pylovo_backed_demand_evidence.parquet", index=False)


def ensure_edge_columns(edges: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "selected_cable_type_id": "",
        "parallel_count": 1,
        "connector_model": "",
        "downstream_p_kw": math.nan,
        "downstream_q_kvar": math.nan,
        "required_current_ka": math.nan,
        "ampacity_margin": math.nan,
        "connected_load_kw": math.nan,
        "connected_ev_kw": math.nan,
        "service_connector_length_m": math.nan,
        "service_connector_class": "",
        "voltage_drop_estimate_pu": math.nan,
    }
    for column, default in columns.items():
        if column not in edges.columns:
            edges[column] = default
    return edges


def clone_candidate_nodes(
    nodes: pd.DataFrame,
    secondary_area_id: str,
    old_candidate_id: str,
    new_candidate_id: str,
) -> pd.DataFrame:
    out = nodes[
        nodes["secondary_area_id"].astype(str).eq(secondary_area_id)
        & nodes["topology_candidate_id"].astype(str).eq(old_candidate_id)
    ].copy()
    out["topology_candidate_id"] = new_candidate_id
    out["electrical_node_id"] = out["electrical_node_id"].astype(str).str.replace(old_candidate_id, new_candidate_id, regex=False)
    out["snapshot"] = V3_SNAPSHOT
    out["generation_stage"] = f"{V3_SNAPSHOT}_targeted_pf_repair"
    return out


def clone_candidate_edges(
    edges: pd.DataFrame,
    secondary_area_id: str,
    old_candidate_id: str,
    new_candidate_id: str,
) -> pd.DataFrame:
    out = edges[
        edges["secondary_area_id"].astype(str).eq(secondary_area_id)
        & edges["topology_candidate_id"].astype(str).eq(old_candidate_id)
    ].copy()
    for column in ["topology_candidate_id", "electrical_edge_id", "from_node_id", "to_node_id"]:
        out[column] = out[column].astype(str).str.replace(old_candidate_id, new_candidate_id, regex=False)
    return out


def clone_candidate_row(
    candidates: pd.DataFrame,
    secondary_area_id: str,
    old_candidate_id: str,
    new_candidate_id: str,
    repair_type: str,
) -> dict[str, Any]:
    rows = candidates[
        candidates["secondary_area_id"].astype(str).eq(secondary_area_id)
        & candidates["topology_candidate_id"].astype(str).eq(old_candidate_id)
    ]
    if rows.empty:
        raise ValueError(f"missing candidate row for {secondary_area_id}")
    row = rows.iloc[0].to_dict()
    row["topology_candidate_id"] = new_candidate_id
    row["candidate_type"] = repair_type
    row["candidate_rank"] = 20 + len(candidates)
    row["constructor_name"] = "phase3_9_pylovo_v3_targeted_pf_repair"
    row["original_v2_candidate_id"] = old_candidate_id
    row["original_v2_candidate_preserved"] = False
    row["review_required"] = True
    row["review_reason"] = append_reason(
        pd.Series([row.get("review_reason", "")]),
        "targeted_pf_repair_candidate;synthetic_repair_not_observed_ukpn_cable_truth",
    ).iloc[0]
    row["generation_stage"] = f"{V3_SNAPSHOT}_targeted_pf_repair"
    row["snapshot"] = V3_SNAPSHOT
    return row


def demand_summary_by_id(area_demands: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in area_demands.to_dict(orient="records"):
        demand_id = str(row.get("demand_point_id") or "")
        p_kw = finite_float(row.get("p_base_kw"), 0.0)
        q_kvar = finite_float(row.get("q_base_kvar"), 0.0)
        is_ev = str(row.get("demand_type") or "") == "public_ev"
        out[demand_id] = {
            "p_kw": p_kw,
            "q_kvar": q_kvar,
            "ev_kw": p_kw if is_ev else 0.0,
            "review_required": bool(row.get("review_required")),
        }
    return out


def original_candidate_id_for_area(v2_results: pd.DataFrame, secondary_area_id: str) -> str:
    rows = v2_results[v2_results["secondary_area_id"].astype(str).eq(secondary_area_id)]
    if rows.empty:
        raise ValueError(f"missing original v2 result for {secondary_area_id}")
    return str(rows.iloc[0]["topology_candidate_id"])


def remap_id(value: str, old_candidate_id: str, new_candidate_id: str) -> str:
    return value.replace(old_candidate_id, new_candidate_id)


def parallel_cable(parallel: int) -> dict[str, Any]:
    return {
        "r_ohm_per_km": NAYY_185["r_ohm_per_km"] / parallel,
        "x_ohm_per_km": NAYY_185["x_ohm_per_km"] / parallel,
        "max_i_ka": NAYY_185["max_i_ka"] * parallel,
        "cable_type_id": f"{NAYY_185['cable_type_id']}_parallel_{parallel}x",
    }


def required_current_ka(p_kw: Any, q_kvar: Any) -> float:
    p_value = finite_float(p_kw, 0.0)
    q_value = finite_float(q_kvar, 0.0)
    s_kva = math.hypot(p_value, q_value)
    return s_kva / (math.sqrt(3.0) * LV_NOMINAL_KV * 1000.0) if s_kva > 0 else 0.0


def ampacity_margin(max_i_ka: Any, required_ka: Any) -> float:
    required = finite_float(required_ka, 0.0)
    max_i = finite_float(max_i_ka, 0.0)
    if required <= 0:
        return 0.0
    return (max_i - required) / required


def voltage_drop_estimate(required_ka: float, p_kw: float, q_kvar: float, length_km: float, edge: pd.Series | dict[str, Any]) -> float:
    if required_ka <= 0 or length_km <= 0:
        return 0.0
    apparent = math.hypot(p_kw, q_kvar)
    if apparent <= 0:
        return 0.0
    cos_phi = p_kw / apparent
    sin_phi = q_kvar / apparent
    r = finite_float(edge.get("r_ohm_per_km"), NAYY_185["r_ohm_per_km"])
    x = finite_float(edge.get("x_ohm_per_km"), NAYY_185["x_ohm_per_km"])
    return math.sqrt(3.0) * required_ka * (r * cos_phi + x * sin_phi) * length_km / LV_NOMINAL_KV


def farthest_node(origin: dict[str, Any], nodes: list[dict[str, Any]]) -> dict[str, Any]:
    ox = float(origin["x"])
    oy = float(origin["y"])
    return max(nodes, key=lambda row: math.hypot(float(row["x"]) - ox, float(row["y"]) - oy))


def true_pf_failure_mask(results: pd.DataFrame) -> pd.Series:
    return (
        results["pf_converged"].fillna(False).astype(bool)
        & results["topology_qa_pass"].fillna(False).astype(bool)
        & pd.to_numeric(results["represented_load_count"], errors="coerce").fillna(0).gt(0)
        & ~results["pf_threshold_pass"].fillna(False).astype(bool)
    )


def classify_v3_failure(row: dict[str, Any]) -> str:
    represented = int(row.get("represented_load_count") or 0)
    reason = str(row.get("failure_reason") or "")
    source = str(row.get("critical_element_source_class") or "")
    if represented <= 0:
        return "no_represented_production_load"
    if "transformer_to_feeder" in source:
        return "transformer_to_feeder_fallback_connector_failure"
    if "service_connector" in source:
        return "service_connector_failure"
    if "line_loading_above" in reason:
        return "true_line_overload_failure"
    if "v_min_below" in reason:
        return "true_voltage_drop_failure"
    return "review_only_geometry_candidate"


def no_load_action(area_demands: pd.DataFrame, public_ev_count: int) -> str:
    if area_demands.empty:
        return "geometry_only_dashboard_candidate"
    review_count = int(area_demands["review_required"].fillna(False).astype(bool).sum())
    if review_count == len(area_demands):
        return "review_only_candidate"
    if public_ev_count:
        return "data_assignment_repair_required"
    return "demand_model_repair_required"


def candidate_type_from_id(candidate_id: str) -> str:
    return candidate_id.split(":")[-1]


def append_reason(values: pd.Series, reason: str) -> pd.Series:
    return values.fillna("").astype(str).map(lambda value: ";".join(part for part in [value, reason] if part))


def finite_float(value: Any, default: float | None = None) -> float:
    try:
        result = float(value)
    except Exception:
        return 0.0 if default is None else default
    if not math.isfinite(result):
        return 0.0 if default is None else default
    return result


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_safe(value), indent=2), encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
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


def render_baseline_freeze(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v2 Baseline Freeze",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Candidates: {report['candidate_count']}",
        f"- Converged: {report['converged_count']}/{report['candidate_count']}",
        f"- Topology QA pass: {report['topology_qa_pass_count']}/{report['candidate_count']}",
        f"- PF threshold pass: {report['pf_threshold_pass_count']}/{report['candidate_count']}",
        f"- Phase 4 valid: {report['phase4_valid_count']}/{report['candidate_count']}",
        f"- Strict public-EV Phase 4 valid: {report['strict_public_ev_phase4_valid_count']}/{report['candidate_count']}",
        f"- Excluded/review demand rows: {report['excluded_review_demand_count']}",
        f"- No represented production load candidates: {report['no_represented_production_load_count']}",
        f"- True PF failure count: {report['true_pf_failure_count']}",
        "",
        "## Failure Reasons",
        "",
    ]
    lines.extend(f"- `{reason or 'none'}`: {count}" for reason, count in report["failure_reasons"].items())
    lines.extend(["", "## Phase 4 Valid Candidate IDs", ""])
    lines.extend(f"- `{item}`" for item in report["phase4_valid_candidate_ids"])
    lines.extend(["", "## Strict Public-EV Phase 4 Valid Candidate IDs", ""])
    lines.extend(f"- `{item}`" for item in report["strict_public_ev_phase4_valid_candidate_ids"])
    lines.extend(["", report["acceptance_note"], ""])
    return "\n".join(lines)


def render_classification(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v2 Candidate Classification",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Candidate count: {report['candidate_count']}",
        "",
        "## Class Counts",
        "",
    ]
    lines.extend(f"- `{key}`: {value}" for key, value in report["class_counts"].items())
    lines.extend(["", "## Area Classes", "", "| Area | Primary class | Secondary classes | Failure |", "|---|---|---|---|"])
    for row in report["rows"]:
        lines.append(
            f"| `{row['area_id']}` | `{row['primary_class']}` | `{', '.join(row['secondary_classes'])}` | `{row['failure_reason']}` |"
        )
    lines.extend(["", report["acceptance_note"], ""])
    return "\n".join(lines)


def render_v3_failure_diagnosis(report: dict[str, Any]) -> str:
    lines = [
        "# Corrected v3 Remaining Failure Diagnosis",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- Candidate count: {report['candidate_count']}",
        f"- Failed candidate count: {report['failed_candidate_count']}",
        f"- Selected failed area count: {report['selected_failed_area_count']}",
        "",
        "## Failed Candidates",
        "",
        "| Area | Candidate type | Failure class | Critical source | Failure |",
        "|---|---|---|---|---|",
    ]
    for row in report["failures"]:
        lines.append(
            f"| `{row['area_id']}` | `{row['candidate_type']}` | `{row['remaining_failure_class']}` | "
            f"`{row['critical_element_source_class']}` | `{row['failure_reason']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_no_load_diagnosis(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 No-Represented-Load Diagnosis",
        "",
        f"- Snapshot: `{report['snapshot']}`",
        f"- No represented-load candidates: {report['no_represented_load_candidate_count']}",
        "",
        "| Area | Original demand | Production eligible | Represented | Excluded/review | Public EV | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| `{row['area_id']}` | {row['original_demand_count']} | {row['production_eligible_demand_count']} | "
            f"{row['represented_production_demand_count']} | {row['excluded_review_demand_count']} | "
            f"{row['public_ev_count']} | `{row['recommended_area_status']}` |"
        )
    lines.extend(["", report["acceptance_note"], ""])
    return "\n".join(lines)


def render_v3_readiness(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo Corrected Assignment v3 Readiness Decision",
        "",
        f"- Verdict: `{report['verdict']}`",
        f"- Total candidates: {report['candidate_count_total']}",
        f"- Original v2 candidates preserved: {report['original_v2_candidate_count']}",
        f"- Repair candidates: {report['repair_candidate_count']}",
        f"- Selected topology QA pass: {report['selected_topology_qa_pass_count']}/{report['selected_area_count']}",
        f"- Selected converged: {report['selected_converged_count']}/{report['selected_area_count']}",
        f"- Selected Phase 4 valid: {report['selected_phase4_valid_count']}/{report['selected_area_count']}",
        f"- Selected strict public-EV Phase 4 valid: {report['selected_strict_public_ev_phase4_valid_count']}/{report['selected_area_count']}",
        f"- v2 Phase 4 valid: {report['v2_phase4_valid_count']}/20",
        f"- v2 strict public-EV Phase 4 valid: {report['v2_strict_public_ev_phase4_valid_count']}/20",
        f"- Transformer-to-feeder critical repair failures: {report['repair_failures_with_transformer_to_feeder_critical_count']}",
        f"- Contradictory flags: {report['contradictory_flag_count']}",
        "- GNN remains blocked.",
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {item}" for item in report["notes"])
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
