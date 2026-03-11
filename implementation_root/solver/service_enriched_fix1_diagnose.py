"""Task A (fix1): Diagnose every INFEASIBLE label from the original service-enriched run.

For each INFEASIBLE label, classifies the exact cause from the taxonomy:
- qa_blocked_area
- missing_electrical_params_length_km
- missing_electrical_params_r_ohm_per_km
- missing_electrical_params_x_ohm_per_km
- missing_electrical_params_max_i_ka
- orphan_node
- disconnected_service_terminal
- disconnected_ev_terminal
- unsupported_node_type
- unsupported_edge_type
- missing_from_to_bus
- no_slack_or_transformer
- pf_nonconvergence
- p95_service_length_gt_250m
- insufficient_density_improvement
- other
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IMPL = REPO / "implementation_root"
P39 = IMPL / "topology" / "phase3_9"
SOLVER = IMPL / "solver"
SNAP_ENRICHED = P39 / "snapshot=phase39_pylovo_v3_service_enriched_020"
LABEL_SNAP = SOLVER / "snapshot=pylovo_v3_service_enriched_pf_labels_020"
QA_JSON = P39 / "pylovo_v3_service_enriched_topology_qa.json"


def classify_infeasible(row: dict, qa_by_area: dict, edges_df: pd.DataFrame) -> dict:
    """Classify the root cause of one INFEASIBLE label."""
    area = str(row.get("area_functional_location", ""))
    reason_raw = str(row.get("reason_if_not_valid", ""))
    cand_id = str(row.get("topology_candidate_id", ""))

    causes = []

    # 1. QA-blocked
    qa_rec = qa_by_area.get(area, {})
    if "QA gates failed" in reason_raw:
        causes.append("qa_blocked_area")
        # Determine sub-reasons from QA gates
        gates = qa_rec.get("gates", {})
        if not gates.get("service_connector_p95_le_250m", True):
            causes.append("p95_service_length_gt_250m")
        if not gates.get("density_improved", True) or not gates.get("terminalized_ratio_improved", True):
            causes.append("insufficient_density_improvement")
        if not gates.get("graph_connected", True):
            causes.append("orphan_node")
        if not gates.get("all_service_terminals_reachable", True):
            causes.append("disconnected_service_terminal")
        if not gates.get("transformer_present", True):
            causes.append("no_slack_or_transformer")
        if not gates.get("no_mixed_voltage", True):
            causes.append("mixed_voltage_line")

    # 2. PF build errors
    if "PF build error" in reason_raw:
        if "nonpositive_line_length" in reason_raw:
            causes.append("missing_electrical_params_length_km")
            # Check what else is missing
            cand_edges = edges_df[
                edges_df["topology_candidate_id"].astype(str).eq(cand_id)
                & edges_df.get("service_enriched", pd.Series(False)).fillna(False).astype(bool)
            ]
            if not cand_edges.empty:
                if cand_edges["r_ohm_per_km"].isna().all():
                    causes.append("missing_electrical_params_r_ohm_per_km")
                if cand_edges["x_ohm_per_km"].isna().all():
                    causes.append("missing_electrical_params_x_ohm_per_km")
                if cand_edges["max_i_ka"].isna().all():
                    causes.append("missing_electrical_params_max_i_ka")
        elif "nonpositive_line_max_i_ka" in reason_raw:
            causes.append("missing_electrical_params_max_i_ka")
        elif "missing_bus_for_line" in reason_raw:
            causes.append("missing_from_to_bus")
        elif "missing_mv_anchor" in reason_raw or "missing_bus_for_transformer" in reason_raw:
            causes.append("no_slack_or_transformer")
        elif "unknown_edge_element_type" in reason_raw:
            causes.append("unsupported_edge_type")
        elif "mixed_voltage" in reason_raw:
            causes.append("mixed_voltage_line")
        else:
            causes.append("pf_build_error_other")

    # 3. PF nonconvergence
    if "PF did not converge" in reason_raw:
        causes.append("pf_nonconvergence")

    # 4. Pandapower unavailable
    if "pandapower unavailable" in reason_raw:
        causes.append("pandapower_unavailable")

    if not causes:
        causes.append("other")

    return {
        "scenario_id": row.get("scenario_id", ""),
        "area_functional_location": area,
        "topology_candidate_id": cand_id,
        "scenario_family": row.get("scenario_family", ""),
        "primary_class": row.get("primary_class", ""),
        "reason_if_not_valid": reason_raw,
        "diagnosed_causes": causes,
        "diagnosed_primary_cause": causes[0],
        "qa_pass": qa_rec.get("qa_pass"),
        "qa_issues": qa_rec.get("issues", []),
        "p95_service_length_m": qa_rec.get("p95_service_connector_length_m"),
    }


def run():
    """Diagnose all INFEASIBLE labels."""
    labels = pd.read_parquet(LABEL_SNAP / "labels.parquet")
    infeasible = labels[labels["primary_class"] == "INFEASIBLE"]

    qa = json.loads(QA_JSON.read_text("utf-8")) if QA_JSON.exists() else {}
    qa_by_area = {r["area"]: r for r in qa.get("qa_records", [])}

    edges_df = pd.read_parquet(SNAP_ENRICHED / "electrical_edges.parquet")

    records = []
    for _, row in infeasible.iterrows():
        records.append(classify_infeasible(row.to_dict(), qa_by_area, edges_df))

    # Summary
    cause_counts = {}
    for r in records:
        for c in r["diagnosed_causes"]:
            cause_counts[c] = cause_counts.get(c, 0) + 1

    areas_by_cause = {}
    for r in records:
        for c in r["diagnosed_causes"]:
            areas_by_cause.setdefault(c, set()).add(r["area_functional_location"])
    areas_by_cause = {k: sorted(v) for k, v in areas_by_cause.items()}

    result = {
        "artifact": "pylovo_v3_service_enriched_infeasible_diagnosis_fix1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_infeasible_labels": len(records),
        "cause_counts": cause_counts,
        "areas_by_cause": areas_by_cause,
        "records": records,
    }

    out_json = P39 / "pylovo_v3_service_enriched_infeasible_diagnosis_fix1.json"
    out_json.write_text(json.dumps(result, indent=2, default=str), "utf-8")

    out_csv = P39 / "pylovo_v3_service_enriched_infeasible_diagnosis_fix1.csv"
    flat_records = []
    for r in records:
        flat = dict(r)
        flat["diagnosed_causes"] = ";".join(flat["diagnosed_causes"])
        flat["qa_issues"] = ";".join(flat.get("qa_issues") or [])
        flat_records.append(flat)
    pd.DataFrame(flat_records).to_csv(out_csv, index=False)

    print(f"Diagnosis complete: {len(records)} INFEASIBLE labels classified")
    print(f"Cause counts: {cause_counts}")
    print(f"Written: {out_json}")
    print(f"Written: {out_csv}")
    return result


if __name__ == "__main__":
    run()
