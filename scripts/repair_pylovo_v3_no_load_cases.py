"""Diagnose and repair or exclude PyLoVo v3 no-load review cases.

The repair is deliberately conservative: it only creates a base-load proxy
when area-level customer, UPRN, or building evidence exists. The repaired load
is synthetic demand evidence for PF/GNN readiness checks, not observed UKPN
cable or customer demand truth.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import create_pylovo_v3_topology_ready_snapshot as topo_v3


IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
DASHBOARD_ROOT = IMPLEMENTATION_ROOT / "dashboard" / "phase39_pylovo_v2_comparison"
V3_SNAPSHOT_ID = "phase39_pylovo_v3_topology_ready_020"
V3_ROOT = PHASE39_ROOT / f"snapshot={V3_SNAPSHOT_ID}"

V3_CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v3_violation_classification.json"
V3_CLASSIFICATION_MD = PHASE39_ROOT / "pylovo_v3_violation_classification.md"
V2_DEMAND_VALIDATION_JSON = PHASE39_ROOT / "pylovo_v2_base_demand_validation.json"
V2_DEMAND_VALIDATION_PARQUET = PHASE39_ROOT / "pylovo_v2_base_demand_validation.parquet"
AREA_INDEX_PARQUET = DASHBOARD_ROOT / "area_index.parquet"
CANDIDATE_INDEX_PARQUET = DASHBOARD_ROOT / "candidate_index.parquet"
AREA_POLYGON_PARQUET = DASHBOARD_ROOT / "topology_layers" / "ukpn_secondary_feeding_area_polygons.parquet"
PUBLIC_EV_POINTS_PARQUET = DASHBOARD_ROOT / "topology_layers" / "public_ev_points.parquet"

DIAGNOSIS_CSV = PHASE39_ROOT / "pylovo_v3_no_load_diagnosis.csv"
DIAGNOSIS_JSON = PHASE39_ROOT / "pylovo_v3_no_load_diagnosis.json"
DEMAND_REPAIR_REPORT_MD = PHASE39_ROOT / "pylovo_v3_demand_repair_report.md"
DEMAND_REPAIR_REPORT_JSON = PHASE39_ROOT / "pylovo_v3_demand_repair_report.json"
VALID_SELECTION_JSON = PHASE39_ROOT / "pylovo_v3_valid_case_selection.json"
VALID_SELECTION_PARQUET = PHASE39_ROOT / "pylovo_v3_valid_case_selection.parquet"

DEMAND_EVIDENCE = V3_ROOT / "pylovo_backed_demand_evidence.parquet"
ELECTRICAL_NODES = V3_ROOT / "electrical_nodes.parquet"
ELECTRICAL_EDGES = V3_ROOT / "electrical_edges.parquet"
TOPOLOGY_CANDIDATES = V3_ROOT / "topology_candidates.parquet"
CONNECTOR_DECISIONS_JSON = PHASE39_ROOT / "pylovo_v3_connector_decisions.json"

ADMD_KW_PER_CUSTOMER = 1.0
POWER_FACTOR = 0.95
PF_ASSUMPTION = 0.95
REPAIR_TRUTH_STATUS = "synthetic_repaired_conservative_base_load_proxy"
REPAIR_SOURCE_CLASS = "phase3_9_conservative_no_load_demand_repair"
REPAIR_CAVEAT = (
    "Conservative synthetic base-load proxy from customer/UPRN/building evidence; "
    "representative synthetic LV topology, not hidden UKPN cable truth."
)


def main() -> None:
    require_inputs()
    sources = source_file_map()

    classification = read_json(V3_CLASSIFICATION_JSON)
    v2_demand = read_demand_validation()
    area_index = read_optional_parquet(AREA_INDEX_PARQUET)
    candidate_index = read_optional_parquet(CANDIDATE_INDEX_PARQUET)
    area_polygons = read_optional_parquet(AREA_POLYGON_PARQUET)
    public_ev_points = read_optional_parquet(PUBLIC_EV_POINTS_PARQUET)

    demands = pd.read_parquet(DEMAND_EVIDENCE)
    nodes = pd.read_parquet(ELECTRICAL_NODES)
    edges = pd.read_parquet(ELECTRICAL_EDGES)
    candidates = pd.read_parquet(TOPOLOGY_CANDIDATES)

    no_load_records = original_no_load_records(classification)
    if len(no_load_records) != 9:
        raise RuntimeError(f"Expected 9 no-load review-only records, found {len(no_load_records)}")

    demands = ensure_demand_repair_columns(demands)
    candidates = ensure_candidate_repair_columns(candidates)

    diagnosis_records: list[dict[str, Any]] = []
    allocation_rows: list[dict[str, Any]] = []

    for record in sorted(no_load_records, key=lambda row: str(row.get("area_functional_location") or row.get("secondary_area_id"))):
        evidence = collect_evidence(
            record=record,
            v2_demand=v2_demand,
            area_index=area_index,
            candidate_index=candidate_index,
            area_polygons=area_polygons,
            public_ev_points=public_ev_points,
            demands=demands,
            nodes=nodes,
        )
        decision = decide_repair_or_exclude(evidence)
        if decision["repair_decision"] == "repair_conservative_base_load":
            demands, candidates, area_allocations = apply_conservative_base_load_repair(
                demands=demands,
                candidates=candidates,
                nodes=nodes,
                record=record,
                evidence=evidence,
                decision=decision,
            )
            allocation_rows.extend(area_allocations)
        else:
            candidates = mark_candidate_topology_only(candidates, record, decision)
        diagnosis_records.append({**evidence, **decision})

    edges = refresh_connector_and_service_metadata(edges, demands)

    demands.to_parquet(DEMAND_EVIDENCE, index=False)
    edges.to_parquet(ELECTRICAL_EDGES, index=False)
    candidates.to_parquet(TOPOLOGY_CANDIDATES, index=False)

    topology_qa = topo_v3.run_v3_topology_qa()
    pf_results = topo_v3.run_v3_powerflows()

    classification = build_updated_classification(
        previous=classification,
        diagnosis_records=diagnosis_records,
        topology_qa=topology_qa,
        pf_results=pf_results,
        sources=sources,
    )
    candidates = apply_classification_to_candidates(candidates, classification)
    candidates.to_parquet(TOPOLOGY_CANDIDATES, index=False)

    connector_decisions = read_connector_decisions()
    topology_qa = topo_v3.augment_topology_qa_report(topology_qa, candidates, connector_decisions)
    classification = build_updated_classification(
        previous=classification,
        diagnosis_records=diagnosis_records,
        topology_qa=topology_qa,
        pf_results=pf_results,
        sources=sources,
    )
    candidates = apply_classification_to_candidates(candidates, classification)
    candidates.to_parquet(TOPOLOGY_CANDIDATES, index=False)

    diagnosis_records = attach_pf_outcomes_to_diagnosis(diagnosis_records, classification, topology_qa, pf_results)
    valid_selection = build_valid_case_selection(classification, diagnosis_records)
    write_valid_selection(valid_selection)
    classification["acceptance_gates"]["v3_valid_case_selection_exists"] = VALID_SELECTION_JSON.exists() and VALID_SELECTION_PARQUET.exists()
    classification["verdict"] = verdict_from_acceptance(classification["acceptance_gates"], diagnosis_records)

    write_diagnosis_reports(diagnosis_records, allocation_rows, sources, classification)
    write_classification_reports(classification)
    topo_v3.write_v3_base_powerflow_report(pf_results, topology_qa, connector_decisions)

    print(
        json.dumps(
            {
                "verdict": classification["verdict"],
                "no_load_decisions": Counter(row["repair_decision"] for row in diagnosis_records),
                "root_causes": Counter(row["root_cause_class"] for row in diagnosis_records),
                "classification_counts": classification["summary"]["candidate_class_counts"],
                "valid_case_selection": str(VALID_SELECTION_JSON.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
    )


def require_inputs() -> None:
    required = [V3_CLASSIFICATION_JSON, DEMAND_EVIDENCE, ELECTRICAL_NODES, ELECTRICAL_EDGES, TOPOLOGY_CANDIDATES]
    missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.exists()]
    if not (V2_DEMAND_VALIDATION_PARQUET.exists() or V2_DEMAND_VALIDATION_JSON.exists()):
        missing.append(str(V2_DEMAND_VALIDATION_PARQUET.relative_to(REPO_ROOT)))
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))


def source_file_map() -> dict[str, str | None]:
    paths = {
        "v3_classification": V3_CLASSIFICATION_JSON,
        "v2_base_demand_validation_json": V2_DEMAND_VALIDATION_JSON,
        "v2_base_demand_validation_parquet": V2_DEMAND_VALIDATION_PARQUET,
        "area_index": AREA_INDEX_PARQUET,
        "candidate_index": CANDIDATE_INDEX_PARQUET,
        "ukpn_secondary_site_metadata": AREA_POLYGON_PARQUET,
        "public_ev_polygon_first_assignments": PUBLIC_EV_POINTS_PARQUET,
        "v3_snapshot_demand_evidence": DEMAND_EVIDENCE,
        "v3_snapshot_nodes": ELECTRICAL_NODES,
        "v3_snapshot_edges": ELECTRICAL_EDGES,
        "v3_snapshot_candidates": TOPOLOGY_CANDIDATES,
    }
    return {key: str(path.relative_to(REPO_ROOT)) if path.exists() else None for key, path in paths.items()}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_optional_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def read_demand_validation() -> pd.DataFrame:
    if V2_DEMAND_VALIDATION_PARQUET.exists():
        return pd.read_parquet(V2_DEMAND_VALIDATION_PARQUET)
    payload = read_json(V2_DEMAND_VALIDATION_JSON)
    records = payload.get("records", payload if isinstance(payload, list) else [])
    return pd.DataFrame(records)


def original_no_load_records(classification: dict[str, Any]) -> list[dict[str, Any]]:
    records = classification.get("records", [])
    out = [
        row
        for row in records
        if str(row.get("candidate_class") or "") == "no_load_review_only"
        or bool(row.get("no_load_review_only"))
        or str(row.get("no_load_repair_source_class") or "") == "original_no_load_review_only"
    ]
    if len(out) == 9:
        return out
    previous = DIAGNOSIS_JSON
    if previous.exists():
        diagnosed = {str(row.get("topology_candidate_id")) for row in read_json(previous).get("records", [])}
        out = [row for row in records if str(row.get("topology_candidate_id")) in diagnosed]
    return out


def ensure_demand_repair_columns(demands: pd.DataFrame) -> pd.DataFrame:
    out = demands.copy()
    defaults: dict[str, Any] = {
        "original_demand_type": "",
        "original_p_base_kw": math.nan,
        "original_q_base_kvar": math.nan,
        "original_review_required": pd.NA,
        "original_review_reason": "",
        "no_load_repair_flag": False,
        "no_load_repair_decision": "",
        "no_load_repair_caveat": "",
        "no_load_repair_evidence": "",
    }
    for col, value in defaults.items():
        if col not in out.columns:
            out[col] = value
    return out


def ensure_candidate_repair_columns(candidates: pd.DataFrame) -> pd.DataFrame:
    out = candidates.copy()
    defaults: dict[str, Any] = {
        "repaired_no_load_flag": False,
        "no_load_repair_decision": "",
        "no_load_root_cause_class": "",
        "no_load_repair_caveat": "",
    }
    for col, value in defaults.items():
        if col not in out.columns:
            out[col] = value
    return out


def collect_evidence(
    *,
    record: dict[str, Any],
    v2_demand: pd.DataFrame,
    area_index: pd.DataFrame,
    candidate_index: pd.DataFrame,
    area_polygons: pd.DataFrame,
    public_ev_points: pd.DataFrame,
    demands: pd.DataFrame,
    nodes: pd.DataFrame,
) -> dict[str, Any]:
    candidate_id = str(record["topology_candidate_id"])
    secondary_area_id = str(record["secondary_area_id"])
    area_tail = str(record.get("area_functional_location") or secondary_area_id.split(":")[-1])

    v2_row = first_row(v2_demand, "secondary_area_id", secondary_area_id)
    area_row = first_row(area_polygons, "secondary_area_id", secondary_area_id)
    area_index_row = first_row(area_index, "secondary_area_id", secondary_area_id)
    original_candidate_id = str(record.get("original_v2_topology_candidate_id") or candidate_id)
    candidate_index_row = first_row(candidate_index, "topology_candidate_id", candidate_id)
    if not candidate_index_row:
        candidate_index_row = first_row(candidate_index, "topology_candidate_id", original_candidate_id)
    if not candidate_index_row:
        candidate_index_row = first_row(candidate_index, "secondary_area_id", secondary_area_id)
    demand_rows = demands[demands["secondary_area_id"].astype(str).eq(secondary_area_id)].copy()
    load_nodes = nodes[
        nodes["secondary_area_id"].astype(str).eq(secondary_area_id)
        & nodes["bus_role"].astype(str).eq("load_bus")
    ].copy()

    public_ev_inside = count_public_ev_inside(public_ev_points, secondary_area_id)
    customer_count, customer_source = first_numeric_with_source(
        (v2_row.get("customer_count"), "pylovo_v2_base_demand_validation.customer_count"),
        (area_row.get("customer_count"), "ukpn_secondary_feeding_area_polygons.customer_count"),
    )
    uprn_count, uprn_source = first_numeric_with_source(
        (area_row.get("uprn_count"), "ukpn_secondary_feeding_area_polygons.uprn_count"),
    )
    building_count, building_source = first_numeric_with_source(
        (area_row.get("building_count"), "ukpn_secondary_feeding_area_polygons.building_count"),
    )
    transformer_rating_kva, transformer_rating_source = first_numeric_with_source(
        (v2_row.get("ukpn_transformer_rating_kva"), "pylovo_v2_base_demand_validation.ukpn_transformer_rating_kva"),
        (area_row.get("onan_kva_total"), "ukpn_secondary_feeding_area_polygons.onan_kva_total"),
        (v2_row.get("transformer_rating_kva"), "pylovo_v2_base_demand_validation.transformer_rating_kva"),
        (v2_row.get("candidate_onan_kva_total"), "pylovo_v2_base_demand_validation.candidate_onan_kva_total"),
    )

    represented = numeric(v2_row.get("represented_load_count"), 0)
    excluded = numeric(v2_row.get("excluded_review_load_count"), record.get("excluded_review_load_count") or 0)
    original_demand_count = numeric(v2_row.get("original_demand_count"), len(demand_rows))
    demand_review_count = int(demand_rows["review_required"].fillna(False).astype(bool).sum()) if "review_required" in demand_rows else 0
    public_ev_count = int(
        numeric(v2_row.get("public_ev_count"), 0)
        or numeric(area_row.get("public_ev_count"), 0)
        or public_ev_inside
    )
    missing_join_keys = []
    if not v2_row:
        missing_join_keys.append(f"pylovo_v2_base_demand_validation.secondary_area_id={secondary_area_id}")
    if area_polygons.empty or not area_row:
        missing_join_keys.append(f"ukpn_secondary_feeding_area_polygons.secondary_area_id={secondary_area_id}")
    if demand_rows.empty:
        missing_join_keys.append(f"pylovo_backed_demand_evidence.secondary_area_id={secondary_area_id}")
    if load_nodes.empty:
        missing_join_keys.append(f"electrical_nodes.load_bus.secondary_area_id={secondary_area_id}")

    inside_demand_count = int((~demand_rows.get("is_outside_area", pd.Series(False, index=demand_rows.index)).fillna(False).astype(bool)).sum())
    review_reasons = sorted({part for value in demand_rows.get("review_reason", pd.Series(dtype=object)).fillna("") for part in str(value).split(";") if part})
    secondary_root_causes: list[str] = []
    if public_ev_count == 0 and public_ev_inside == 0:
        secondary_root_causes.append("no_public_ev_inside_polygon")
    if missing_join_keys:
        root_cause = "id_crosswalk_mismatch"
    elif represented <= 0 and excluded > 0:
        root_cause = "demand_filtered_out"
    elif not positive(customer_count) and not positive(uprn_count) and not positive(building_count):
        root_cause = "zero_uprn_building_evidence"
    elif original_demand_count <= 0:
        root_cause = "genuine_no_represented_public_load"
    else:
        root_cause = "unknown"

    if "boundary_overlap_review" in review_reasons:
        secondary_root_causes.append("crs_or_polygon_mismatch")
    if represented <= 0 and original_demand_count > 0:
        secondary_root_causes.append("missing_base_demand_join" if not demand_review_count else "demand_filtered_out")

    smart_meter_status = str(v2_row.get("observed_data_join_status") or "")
    smart_meter_join_present = bool(smart_meter_status and "no_direct_smart_meter_match" not in smart_meter_status)

    return clean(
        {
            "topology_candidate_id": candidate_id,
            "secondary_area_id": secondary_area_id,
            "area_functional_location": area_tail,
            "root_cause_class": root_cause,
            "secondary_root_causes": sorted(set(secondary_root_causes)),
            "missing_join_keys": missing_join_keys,
            "customer_count": customer_count,
            "customer_count_source": customer_source,
            "uprn_count": uprn_count,
            "uprn_count_source": uprn_source,
            "building_count": building_count,
            "building_count_source": building_source,
            "public_ev_inside_polygon_count": public_ev_inside,
            "public_ev_count": public_ev_count,
            "smart_meter_or_substation_consumption_join_present": smart_meter_join_present,
            "observed_data_join_status": smart_meter_status,
            "transformer_rating_kva": transformer_rating_kva,
            "transformer_rating_source": transformer_rating_source,
            "original_demand_count": original_demand_count,
            "represented_load_count_before": represented,
            "excluded_review_load_count_before": excluded,
            "demand_evidence_row_count": int(len(demand_rows)),
            "demand_review_required_count": demand_review_count,
            "inside_polygon_demand_count": inside_demand_count,
            "load_bus_count": int(len(load_nodes)),
            "linked_load_bus_demand_count": int(load_nodes["linked_demand_point_id"].notna().sum()) if "linked_demand_point_id" in load_nodes else 0,
            "review_reason_tokens": review_reasons,
            "area_index_join_present": bool(area_index_row),
            "candidate_index_join_present": bool(candidate_index_row),
        }
    )


def first_row(df: pd.DataFrame, column: str, value: str) -> dict[str, Any]:
    if df.empty or column not in df.columns:
        return {}
    rows = df[df[column].astype(str).eq(value)]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def count_public_ev_inside(public_ev_points: pd.DataFrame, secondary_area_id: str) -> int:
    if public_ev_points.empty or "secondary_area_id" not in public_ev_points.columns:
        return 0
    rows = public_ev_points[public_ev_points["secondary_area_id"].astype(str).eq(secondary_area_id)]
    if rows.empty:
        return 0
    inside = ~rows.get("is_outside_area", pd.Series(False, index=rows.index)).fillna(False).astype(bool)
    return int(inside.sum())


def first_numeric_with_source(*items: tuple[Any, str]) -> tuple[float | None, str]:
    for value, source in items:
        number = numeric_or_none(value)
        if number is not None:
            return number, source
    return None, ""


def numeric_or_none(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        number = float(value)
    except Exception:
        return None
    if not math.isfinite(number):
        return None
    return number


def numeric(value: Any, default: Any = 0.0) -> float:
    number = numeric_or_none(value)
    if number is None:
        return float(default or 0.0)
    return number


def positive(value: Any) -> bool:
    number = numeric_or_none(value)
    return bool(number is not None and number > 0)


def decide_repair_or_exclude(evidence: dict[str, Any]) -> dict[str, Any]:
    if evidence["missing_join_keys"]:
        return {
            "repair_decision": "topology_only_no_load",
            "decision_reason": "ID/crosswalk mismatch; exact missing join keys recorded, no demand guessed.",
            "estimated_customer_count": None,
            "estimated_customer_count_source": "",
            "admd_kw_per_customer": ADMD_KW_PER_CUSTOMER,
            "power_factor": POWER_FACTOR,
            "p_base_peak_kw": None,
            "p_base_uncapped_kw": None,
            "p_base_cap_kw": None,
            "q_base_peak_kvar": None,
            "label_valid_for_gnn_after_repair": False,
        }

    n, n_source = estimated_customer_count(evidence)
    if n is None or n <= 0:
        return {
            "repair_decision": "topology_only_no_load",
            "decision_reason": "No customer_count, UPRN, or building evidence exists; demand was not invented.",
            "estimated_customer_count": None,
            "estimated_customer_count_source": "",
            "admd_kw_per_customer": ADMD_KW_PER_CUSTOMER,
            "power_factor": POWER_FACTOR,
            "p_base_peak_kw": None,
            "p_base_uncapped_kw": None,
            "p_base_cap_kw": None,
            "q_base_peak_kvar": None,
            "label_valid_for_gnn_after_repair": False,
        }
    if int(evidence.get("load_bus_count") or 0) <= 0:
        return {
            "repair_decision": "topology_only_no_load",
            "decision_reason": "Credible demand evidence exists, but no reachable demand/load bus anchors are present in the v3 snapshot.",
            "estimated_customer_count": n,
            "estimated_customer_count_source": n_source,
            "admd_kw_per_customer": ADMD_KW_PER_CUSTOMER,
            "power_factor": POWER_FACTOR,
            "p_base_peak_kw": None,
            "p_base_uncapped_kw": n * ADMD_KW_PER_CUSTOMER,
            "p_base_cap_kw": None,
            "q_base_peak_kvar": None,
            "label_valid_for_gnn_after_repair": False,
        }

    uncapped = n * ADMD_KW_PER_CUSTOMER
    cap = None
    rating = numeric_or_none(evidence.get("transformer_rating_kva"))
    if rating is not None and rating > 0:
        cap = 0.6 * rating * PF_ASSUMPTION
    p_base = min(uncapped, cap) if cap is not None else uncapped
    q_base = p_base * math.tan(math.acos(POWER_FACTOR))
    return clean(
        {
            "repair_decision": "repair_conservative_base_load",
            "decision_reason": (
                "Customer/UPRN/building evidence exists; repaired with 1.0 kW/customer ADMD and "
                "transformer cap where available."
            ),
            "estimated_customer_count": n,
            "estimated_customer_count_source": n_source,
            "admd_kw_per_customer": ADMD_KW_PER_CUSTOMER,
            "power_factor": POWER_FACTOR,
            "p_base_peak_kw": p_base,
            "p_base_uncapped_kw": uncapped,
            "p_base_cap_kw": cap,
            "q_base_peak_kvar": q_base,
            "label_valid_for_gnn_after_repair": False,
        }
    )


def estimated_customer_count(evidence: dict[str, Any]) -> tuple[float | None, str]:
    if positive(evidence.get("customer_count")):
        return float(evidence["customer_count"]), str(evidence.get("customer_count_source") or "customer_count")
    if positive(evidence.get("uprn_count")):
        return float(evidence["uprn_count"]), str(evidence.get("uprn_count_source") or "uprn_count")
    if positive(evidence.get("building_count")):
        return float(evidence["building_count"]), str(evidence.get("building_count_source") or "building_count")
    return None, ""


def apply_conservative_base_load_repair(
    *,
    demands: pd.DataFrame,
    candidates: pd.DataFrame,
    nodes: pd.DataFrame,
    record: dict[str, Any],
    evidence: dict[str, Any],
    decision: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    out_demands = demands.copy()
    out_candidates = candidates.copy()
    secondary_area_id = str(record["secondary_area_id"])
    candidate_id = str(record["topology_candidate_id"])
    load_nodes = nodes[
        nodes["secondary_area_id"].astype(str).eq(secondary_area_id)
        & nodes["bus_role"].astype(str).eq("load_bus")
    ].copy()
    demand_ids = [
        str(value)
        for value in load_nodes["linked_demand_point_id"].dropna().tolist()
        if str(value)
    ]
    demand_ids = list(dict.fromkeys(demand_ids))
    if not demand_ids:
        return out_demands, mark_candidate_topology_only(candidates, record, {**decision, "repair_decision": "topology_only_no_load"}), []

    weights = {demand_id: 1.0 for demand_id in demand_ids}
    weight_total = sum(weights.values())
    p_total = float(decision["p_base_peak_kw"])
    q_total = float(decision["q_base_peak_kvar"])
    allocation_rows: list[dict[str, Any]] = []

    for demand_id, weight in weights.items():
        mask = out_demands["demand_point_id"].astype(str).eq(demand_id)
        if not mask.any():
            continue
        idx = out_demands.index[mask][0]
        original_type = str(out_demands.at[idx, "demand_type"] or "")
        p_kw = p_total * weight / weight_total
        q_kvar = q_total * weight / weight_total
        if not str(out_demands.at[idx, "original_demand_type"] or ""):
            out_demands.at[idx, "original_demand_type"] = original_type
        if pd.isna(out_demands.at[idx, "original_p_base_kw"]):
            out_demands.at[idx, "original_p_base_kw"] = out_demands.at[idx, "p_base_kw"]
        if pd.isna(out_demands.at[idx, "original_q_base_kvar"]):
            out_demands.at[idx, "original_q_base_kvar"] = out_demands.at[idx, "q_base_kvar"]
        if pd.isna(out_demands.at[idx, "original_review_required"]):
            out_demands.at[idx, "original_review_required"] = bool(out_demands.at[idx, "review_required"])
        if not str(out_demands.at[idx, "original_review_reason"] or ""):
            out_demands.at[idx, "original_review_reason"] = str(out_demands.at[idx, "review_reason"] or "")
        out_demands.at[idx, "demand_type"] = "repaired_base_load_proxy"
        out_demands.at[idx, "p_base_kw"] = p_kw
        out_demands.at[idx, "q_base_kvar"] = q_kvar
        out_demands.at[idx, "review_required"] = False
        out_demands.at[idx, "review_reason"] = "repaired_no_load_to_candidate;conservative_admd_base_load_proxy"
        out_demands.at[idx, "source_class"] = REPAIR_SOURCE_CLASS
        out_demands.at[idx, "truth_status"] = REPAIR_TRUTH_STATUS
        out_demands.at[idx, "no_load_repair_flag"] = True
        out_demands.at[idx, "no_load_repair_decision"] = "repair_conservative_base_load"
        out_demands.at[idx, "no_load_repair_caveat"] = REPAIR_CAVEAT
        out_demands.at[idx, "no_load_repair_evidence"] = evidence_summary(evidence, decision)
        allocation_rows.append(
            clean(
                {
                    "topology_candidate_id": candidate_id,
                    "secondary_area_id": secondary_area_id,
                    "demand_point_id": demand_id,
                    "original_demand_type": original_type,
                    "repaired_demand_type": "repaired_base_load_proxy",
                    "allocation_weight": weight,
                    "allocation_weight_basis": "equal_load_bus_weight_from_available_area_level_uprn_building_customer_evidence",
                    "p_kw": p_kw,
                    "q_kvar": q_kvar,
                }
            )
        )

    candidate_mask = out_candidates["topology_candidate_id"].astype(str).eq(candidate_id)
    out_candidates.loc[candidate_mask, "candidate_class"] = "repaired_no_load_to_candidate"
    out_candidates.loc[candidate_mask, "repaired_no_load_flag"] = True
    out_candidates.loc[candidate_mask, "no_load_repair_decision"] = "repair_conservative_base_load"
    out_candidates.loc[candidate_mask, "no_load_root_cause_class"] = evidence["root_cause_class"]
    out_candidates.loc[candidate_mask, "no_load_repair_caveat"] = REPAIR_CAVEAT
    out_candidates.loc[candidate_mask, "review_required"] = True
    out_candidates.loc[candidate_mask, "review_reason"] = out_candidates.loc[candidate_mask, "review_reason"].map(
        lambda value: append_reason(value, "repaired_no_load_to_candidate;conservative_admd_base_load_proxy")
    )
    return out_demands, out_candidates, allocation_rows


def mark_candidate_topology_only(
    candidates: pd.DataFrame,
    record: dict[str, Any],
    decision: dict[str, Any],
) -> pd.DataFrame:
    out = candidates.copy()
    candidate_id = str(record["topology_candidate_id"])
    mask = out["topology_candidate_id"].astype(str).eq(candidate_id)
    out.loc[mask, "candidate_class"] = "topology_only_no_load"
    out.loc[mask, "label_valid_for_pf"] = False
    out.loc[mask, "label_valid_for_gnn"] = False
    out.loc[mask, "label_valid_for_training"] = False
    out.loc[mask, "label_valid_for_phase4_pilot"] = False
    out.loc[mask, "repaired_no_load_flag"] = False
    out.loc[mask, "no_load_repair_decision"] = decision.get("repair_decision", "topology_only_no_load")
    out.loc[mask, "no_load_root_cause_class"] = ""
    out.loc[mask, "no_load_repair_caveat"] = decision.get("decision_reason", "")
    out.loc[mask, "review_required"] = True
    out.loc[mask, "review_reason"] = out.loc[mask, "review_reason"].map(lambda value: append_reason(value, "topology_only_no_load"))
    return out


def refresh_connector_and_service_metadata(edges: pd.DataFrame, demands: pd.DataFrame) -> pd.DataFrame:
    out = edges.copy()
    demand_by_id = {str(row["demand_point_id"]): row for row in demands.to_dict(orient="records")}
    represented_by_area = {}
    if not demands.empty:
        represented = demands[~demands["review_required"].fillna(False).astype(bool)].copy()
        represented_by_area = {
            str(area): group.copy()
            for area, group in represented.groupby("secondary_area_id", dropna=False)
        }
    for idx, edge in out.iterrows():
        source_class = str(edge.get("source_class") or "")
        if source_class == "pylovo_backed_service_connector_pcc_approximation":
            demand_id = str(edge.get("linked_demand_point_id") or "")
            demand = demand_by_id.get(demand_id, {})
            p_kw = numeric(demand.get("p_base_kw"), 0.0)
            q_kvar = numeric(demand.get("q_base_kvar"), 0.0)
            ev_kw = p_kw if str(demand.get("demand_type") or "") == "public_ev" else 0.0
            required = required_current_ka(p_kw, q_kvar)
            length_m = edge_length_m(edge)
            margin = ampacity_margin(edge.get("max_i_ka"), required)
            out.loc[idx, "connected_load_kw"] = p_kw
            out.loc[idx, "connected_q_kvar"] = q_kvar
            out.loc[idx, "connected_ev_kw"] = ev_kw
            out.loc[idx, "service_connector_length_m"] = length_m
            out.loc[idx, "service_connector_class"] = service_connector_class(length_m, p_kw, margin)
            out.loc[idx, "required_current_ka"] = required
            out.loc[idx, "ampacity_margin"] = margin
            out.loc[idx, "voltage_drop_estimate_pu"] = voltage_drop_estimate(required, p_kw, q_kvar, numeric(edge.get("length_km"), 0.0), edge)
            out.loc[idx, "selected_cable_type_id"] = edge.get("selected_cable_type_id") or edge.get("cable_type_id")
            out.loc[idx, "route_truth_status"] = "synthetic_service_pcc_approximation_not_observed_cable"
        elif source_class == "pylovo_backed_transformer_to_feeder_lv_connector":
            area_id = str(edge.get("secondary_area_id") or "")
            group = represented_by_area.get(area_id, pd.DataFrame())
            p_kw = float(pd.to_numeric(group.get("p_base_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()) if not group.empty else 0.0
            q_kvar = float(pd.to_numeric(group.get("q_base_kvar", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()) if not group.empty else 0.0
            required = required_current_ka(p_kw, q_kvar)
            out.loc[idx, "downstream_p_kw"] = p_kw
            out.loc[idx, "downstream_q_kvar"] = q_kvar
            out.loc[idx, "required_current_ka"] = required
            out.loc[idx, "ampacity_margin"] = ampacity_margin(edge.get("max_i_ka"), required)
            out.loc[idx, "selected_cable_type_id"] = edge.get("selected_cable_type_id") or edge.get("cable_type_id")
    return out


def build_updated_classification(
    *,
    previous: dict[str, Any],
    diagnosis_records: list[dict[str, Any]],
    topology_qa: dict[str, Any],
    pf_results: pd.DataFrame,
    sources: dict[str, str | None],
) -> dict[str, Any]:
    diagnosis_by_candidate = {str(row["topology_candidate_id"]): row for row in diagnosis_records}
    pf_by_candidate = {str(row["topology_candidate_id"]): row for row in pf_results.to_dict(orient="records")}
    qa_by_candidate = {str(row["topology_candidate_id"]): bool(row.get("topology_qa_pass")) for row in topology_qa.get("areas", [])}
    rows: list[dict[str, Any]] = []

    for old in previous.get("records", []):
        candidate_id = str(old["topology_candidate_id"])
        result = pf_by_candidate.get(candidate_id, {})
        diagnosis = diagnosis_by_candidate.get(candidate_id)
        row = dict(old)
        if result:
            row.update(pf_fields(result, qa_by_candidate.get(candidate_id, bool(result.get("topology_qa_pass")))))
        if diagnosis:
            row["original_no_load_review_only"] = True
            row["no_load_repair_source_class"] = "original_no_load_review_only"
            row["no_load_root_cause_class"] = diagnosis["root_cause_class"]
            row["no_load_secondary_root_causes"] = diagnosis["secondary_root_causes"]
            row["no_load_repair_decision"] = diagnosis["repair_decision"]
            row["no_load_decision_reason"] = diagnosis["decision_reason"]
            row["estimated_customer_count"] = diagnosis.get("estimated_customer_count")
            row["estimated_customer_count_source"] = diagnosis.get("estimated_customer_count_source")
            row["repaired_no_load_base_kw"] = diagnosis.get("p_base_peak_kw")
            row["repaired_no_load_base_kvar"] = diagnosis.get("q_base_peak_kvar")
            if diagnosis["repair_decision"] == "repair_conservative_base_load":
                row = classify_repaired_no_load_row(row, result, qa_by_candidate.get(candidate_id, False))
            else:
                row["candidate_class"] = "topology_only_no_load"
                row["label_valid_for_pf"] = False
                row["label_valid_for_gnn"] = False
                row["label_valid_for_training"] = False
                row["label_valid_for_phase4_pilot"] = False
                row["classification_rationale"] = diagnosis["decision_reason"]
        row = add_class_flags(row)
        rows.append(clean(row))

    counts = Counter(row["candidate_class"] for row in rows)
    acceptance = {
        "all_9_no_load_cases_root_cause_classified": len(diagnosis_records) == 9
        and all(str(row.get("root_cause_class") or "") for row in diagnosis_records),
        "all_no_load_cases_have_repair_or_exclude_decision": len(diagnosis_records) == 9
        and all(str(row.get("repair_decision") or "") in {"repair_conservative_base_load", "topology_only_no_load"} for row in diagnosis_records),
        "no_unrepaired_no_load_case_enters_pf_or_gnn_labels": not any(
            row["candidate_class"] == "topology_only_no_load" and (row.get("label_valid_for_pf") or row.get("label_valid_for_gnn"))
            for row in rows
        ),
        "no_repaired_no_load_label_without_fresh_qa_pf": not any(
            row["candidate_class"] == "repaired_no_load_to_candidate"
            and row.get("label_valid_for_gnn")
            and (not row.get("topology_qa_pass") or not row.get("pf_converged"))
            for row in rows
        ),
        "no_mixed_voltage_line_remains": int(topology_qa.get("mixed_voltage_line_or_service_count", 0)) == 0,
        "v3_valid_case_selection_exists": VALID_SELECTION_JSON.exists() and VALID_SELECTION_PARQUET.exists(),
    }
    return {
        "artifact": "pylovo_v3_violation_classification",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "verdict": verdict_from_acceptance(acceptance, diagnosis_records),
        "classification_rules": [
            "valid_normal: fresh v3 topology QA pass, PF converged, represented production load, no base threshold violation.",
            "valid_violation: fresh v3 topology QA pass, PF converged, represented production load, credible non-connector violation remains.",
            "valid_repaired_connector: repaired connector candidates remain excluded from GNN labels by conservative policy.",
            "repaired_no_load_to_candidate: original no-load case repaired with conservative customer/UPRN/building demand evidence and fresh QA/PF.",
            "topology_only_no_load: no credible demand repair was possible; retained for topology/dashboard inspection only.",
            "infeasible_or_nonconverged: repaired load or topology produced failed QA/PF and is excluded from labels.",
            "invalid_unusable: topology QA or PF is infeasible for non-no-load reasons.",
        ],
        "summary": {
            "candidate_count": len(rows),
            "candidate_class_counts": dict(counts),
            "label_valid_for_pf_count": sum(1 for row in rows if row.get("label_valid_for_pf")),
            "label_valid_for_gnn_count": sum(1 for row in rows if row.get("label_valid_for_gnn")),
            "original_no_load_review_only_count": len(diagnosis_records),
            "repaired_no_load_count": counts.get("repaired_no_load_to_candidate", 0),
            "topology_only_no_load_count": counts.get("topology_only_no_load", 0),
            "infeasible_or_nonconverged_count": counts.get("infeasible_or_nonconverged", 0),
            "valid_repaired_connector_count": counts.get("valid_repaired_connector", 0),
        },
        "acceptance_gates": acceptance,
        "project_truth": previous.get(
            "project_truth",
            [
                "RNM-lite chord topology is deprecated for production geometry.",
                "PyLoVo-backed topology is representative synthetic LV topology, not hidden UKPN cable truth.",
                "Modelling artefacts and unrepaired no-load cases must not become GNN labels.",
            ],
        ),
        "source_files": sources,
        "records": rows,
    }


def pf_fields(result: dict[str, Any], topology_qa_pass: bool) -> dict[str, Any]:
    return {
        "topology_qa_pass": bool(topology_qa_pass),
        "pf_converged": bool(result.get("pf_converged")),
        "pf_threshold_pass": bool(result.get("pf_threshold_pass")),
        "failure_reason": str(result.get("failure_reason") or ""),
        "v_min_pu": result.get("v_min_pu"),
        "v_max_pu": result.get("v_max_pu"),
        "max_line_loading_percent": result.get("line_loading_max_percent"),
        "max_trafo_loading_percent": result.get("trafo_loading_max_percent"),
        "critical_element_type": result.get("critical_element_type"),
        "critical_element_id": result.get("critical_element_id"),
        "critical_element_source_class": result.get("critical_element_source_class"),
        "critical_element_connector_model": result.get("critical_element_connector_model"),
        "critical_element_selected_cable_type_id": result.get("critical_element_selected_cable_type_id"),
        "critical_element_required_current_ka": result.get("critical_element_required_current_ka"),
        "critical_element_ampacity_margin": result.get("critical_element_ampacity_margin"),
        "critical_element_explanation": result.get("critical_element_explanation"),
        "represented_production_load_count": int(result.get("represented_load_count") or 0),
        "represented_production_load_kw": float(result.get("represented_load_p_kw") or 0.0),
        "represented_public_ev_load_count": int(result.get("represented_public_ev_load_count") or 0),
        "represented_public_ev_p_kw": float(result.get("represented_public_ev_p_kw") or 0.0),
        "production_eligible_load_count": int(result.get("production_eligible_load_count") or 0),
        "excluded_review_load_count": int(result.get("excluded_review_load_count") or 0),
    }


def classify_repaired_no_load_row(row: dict[str, Any], result: dict[str, Any], topology_qa_pass: bool) -> dict[str, Any]:
    represented = int(result.get("represented_load_count") or 0)
    pf_converged = bool(result.get("pf_converged"))
    critical_ok, critical_reason = critical_element_credible(result)
    row["critical_element_credible_after_no_load_repair"] = critical_ok
    row["critical_element_credibility_reason"] = critical_reason
    if not topology_qa_pass or not pf_converged or represented <= 0:
        row["candidate_class"] = "infeasible_or_nonconverged"
        row["label_valid_for_pf"] = False
        row["label_valid_for_gnn"] = False
        row["label_valid_for_training"] = False
        row["label_valid_for_phase4_pilot"] = False
        row["classification_rationale"] = "repaired no-load demand failed fresh topology QA or PF convergence"
    else:
        row["candidate_class"] = "repaired_no_load_to_candidate"
        row["label_valid_for_pf"] = True
        row["label_valid_for_gnn"] = bool(critical_ok)
        row["label_valid_for_training"] = bool(critical_ok)
        row["label_valid_for_phase4_pilot"] = False
        row["classification_rationale"] = (
            "original no-load case repaired with conservative customer/UPRN/building base-load evidence; "
            + critical_reason
        )
    row["truth_status"] = REPAIR_TRUTH_STATUS
    row["caveat"] = REPAIR_CAVEAT
    row["repaired_no_load_flag"] = row["candidate_class"] == "repaired_no_load_to_candidate"
    return row


def critical_element_credible(result: dict[str, Any]) -> tuple[bool, str]:
    if not result:
        return False, "PF result missing"
    if not bool(result.get("pf_converged")):
        return False, "PF did not converge"
    if int(result.get("represented_load_count") or 0) <= 0:
        return False, "No represented production load"
    failure = str(result.get("failure_reason") or "")
    source = str(result.get("critical_element_source_class") or "")
    element_id = str(result.get("critical_element_id") or "")
    if not failure and not element_id:
        return True, "PF converged without a critical threshold element"
    if "transformer_to_feeder" in source or "transformer_to_feeder:fallback" in element_id:
        return False, "Critical element is a transformer-to-feeder connector artefact"
    if "synthetic_repaired_connector" in source or "synthetic_repaired_connector" in element_id:
        return False, "Critical element is the synthetic repaired connector"
    if str(result.get("critical_element_type") or "") == "network":
        return False, "Critical element is network-level rather than a credible physical element"
    return True, "Critical PF element is not a known connector artefact"


def add_class_flags(row: dict[str, Any]) -> dict[str, Any]:
    klass = str(row.get("candidate_class") or "")
    for name in [
        "valid_normal",
        "valid_violation",
        "valid_repaired_connector",
        "quarantined_connector_artifact",
        "no_load_review_only",
        "topology_only_no_load",
        "invalid_unusable",
        "repaired_no_load_to_candidate",
        "infeasible_or_nonconverged",
    ]:
        row[name] = klass == name
    if klass in {"topology_only_no_load", "invalid_unusable", "infeasible_or_nonconverged", "quarantined_connector_artifact"}:
        row["label_valid_for_pf"] = False
        row["label_valid_for_gnn"] = False
        row["label_valid_for_training"] = False
    if klass == "valid_repaired_connector":
        row["label_valid_for_gnn"] = False
        row["label_valid_for_training"] = False
    return row


def apply_classification_to_candidates(candidates: pd.DataFrame, classification: dict[str, Any]) -> pd.DataFrame:
    out = candidates.copy()
    by_id = {str(row["topology_candidate_id"]): row for row in classification["records"]}
    for idx, candidate in out.iterrows():
        row = by_id.get(str(candidate["topology_candidate_id"]))
        if not row:
            continue
        for col in [
            "candidate_class",
            "label_valid_for_pf",
            "label_valid_for_gnn",
            "label_valid_for_training",
            "label_valid_for_phase4_pilot",
            "truth_status",
            "caveat",
            "repaired_no_load_flag",
            "no_load_repair_decision",
            "no_load_root_cause_class",
            "no_load_repair_caveat",
        ]:
            if col in out.columns and col in row:
                out.loc[idx, col] = row[col]
    return out


def attach_pf_outcomes_to_diagnosis(
    diagnosis_records: list[dict[str, Any]],
    classification: dict[str, Any],
    topology_qa: dict[str, Any],
    pf_results: pd.DataFrame,
) -> list[dict[str, Any]]:
    by_class = {str(row["topology_candidate_id"]): row for row in classification["records"]}
    by_pf = {str(row["topology_candidate_id"]): row for row in pf_results.to_dict(orient="records")}
    qa_by_id = {str(row["topology_candidate_id"]): row for row in topology_qa.get("areas", [])}
    out = []
    for row in diagnosis_records:
        candidate_id = str(row["topology_candidate_id"])
        classified = by_class.get(candidate_id, {})
        pf = by_pf.get(candidate_id, {})
        qa = qa_by_id.get(candidate_id, {})
        merged = dict(row)
        merged.update(
            clean(
                {
                    "post_repair_candidate_class": classified.get("candidate_class"),
                    "post_repair_topology_qa_pass": classified.get("topology_qa_pass"),
                    "post_repair_pf_converged": classified.get("pf_converged"),
                    "post_repair_pf_threshold_pass": classified.get("pf_threshold_pass"),
                    "post_repair_v_min_pu": classified.get("v_min_pu"),
                    "post_repair_v_max_pu": classified.get("v_max_pu"),
                    "post_repair_max_line_loading_percent": classified.get("max_line_loading_percent"),
                    "post_repair_max_trafo_loading_percent": classified.get("max_trafo_loading_percent"),
                    "post_repair_represented_load_count": classified.get("represented_production_load_count"),
                    "post_repair_represented_load_kw": classified.get("represented_production_load_kw"),
                    "post_repair_excluded_review_load_count": classified.get("excluded_review_load_count"),
                    "post_repair_critical_element_type": classified.get("critical_element_type"),
                    "post_repair_critical_element_id": classified.get("critical_element_id"),
                    "post_repair_critical_element_source_class": classified.get("critical_element_source_class"),
                    "post_repair_critical_element_credible": classified.get("critical_element_credible_after_no_load_repair"),
                    "label_valid_for_pf_after_repair": classified.get("label_valid_for_pf"),
                    "label_valid_for_gnn_after_repair": classified.get("label_valid_for_gnn"),
                    "qa_failed_check_ids": qa.get("failed_check_ids", []),
                    "pf_failure_reason": pf.get("failure_reason", ""),
                }
            )
        )
        out.append(clean(merged))
    return out


def build_valid_case_selection(classification: dict[str, Any], diagnosis_records: list[dict[str, Any]]) -> dict[str, Any]:
    diagnosis_by_candidate = {str(row["topology_candidate_id"]): row for row in diagnosis_records}
    records = []
    for row in classification["records"]:
        selection_groups = selection_groups_for_row(row)
        diag = diagnosis_by_candidate.get(str(row["topology_candidate_id"]), {})
        records.append(
            clean(
                {
                    "topology_candidate_id": row["topology_candidate_id"],
                    "secondary_area_id": row["secondary_area_id"],
                    "area_functional_location": row.get("area_functional_location"),
                    "candidate_class": row.get("candidate_class"),
                    "selection_group": selection_groups[0] if selection_groups else "dashboard_visible",
                    "selection_groups": selection_groups,
                    "label_valid_for_pf": row.get("label_valid_for_pf"),
                    "label_valid_for_gnn": row.get("label_valid_for_gnn"),
                    "label_valid_for_training": row.get("label_valid_for_training"),
                    "topology_qa_pass": row.get("topology_qa_pass"),
                    "pf_converged": row.get("pf_converged"),
                    "pf_threshold_pass": row.get("pf_threshold_pass"),
                    "represented_production_load_count": row.get("represented_production_load_count"),
                    "represented_production_load_kw": row.get("represented_production_load_kw"),
                    "represented_public_ev_load_count": row.get("represented_public_ev_load_count"),
                    "excluded_review_load_count": row.get("excluded_review_load_count"),
                    "v_min_pu": row.get("v_min_pu"),
                    "max_line_loading_percent": row.get("max_line_loading_percent"),
                    "max_trafo_loading_percent": row.get("max_trafo_loading_percent"),
                    "critical_element_type": row.get("critical_element_type"),
                    "critical_element_id": row.get("critical_element_id"),
                    "critical_element_source_class": row.get("critical_element_source_class"),
                    "critical_element_credible_after_no_load_repair": row.get("critical_element_credible_after_no_load_repair"),
                    "no_load_root_cause_class": diag.get("root_cause_class", row.get("no_load_root_cause_class", "")),
                    "no_load_repair_decision": diag.get("repair_decision", row.get("no_load_repair_decision", "")),
                    "selection_caveat": row.get("caveat"),
                }
            )
        )

    acceptance = {
        "all_20_cases_visible": len(records) == 20,
        "all_9_no_load_cases_decided": len(diagnosis_records) == 9 and all(row.get("repair_decision") for row in diagnosis_records),
        "no_topology_only_no_load_in_gnn_selection": not any(
            row["candidate_class"] == "topology_only_no_load" and row["label_valid_for_gnn"] for row in records
        ),
        "no_unrepaired_no_load_in_pf_selection": not any(
            row["candidate_class"] in {"no_load_review_only", "topology_only_no_load"} and row["label_valid_for_pf"] for row in records
        ),
        "no_repaired_connector_in_gnn_selection": not any(
            row["candidate_class"] == "valid_repaired_connector" and row["label_valid_for_gnn"] for row in records
        ),
    }
    return {
        "artifact": "pylovo_v3_valid_case_selection",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": {
            "candidate_count": len(records),
            "label_valid_for_pf_count": sum(1 for row in records if row["label_valid_for_pf"]),
            "label_valid_for_gnn_count": sum(1 for row in records if row["label_valid_for_gnn"]),
            "repaired_no_load_to_candidate_count": sum(1 for row in records if row["candidate_class"] == "repaired_no_load_to_candidate"),
            "topology_only_no_load_count": sum(1 for row in records if row["candidate_class"] == "topology_only_no_load"),
            "infeasible_or_nonconverged_count": sum(1 for row in records if row["candidate_class"] == "infeasible_or_nonconverged"),
        },
        "selection_groups": dict(Counter(row["selection_group"] for row in records)),
        "acceptance": acceptance,
        "records": records,
    }


def selection_groups_for_row(row: dict[str, Any]) -> list[str]:
    klass = str(row.get("candidate_class") or "")
    groups = ["dashboard_visible"]
    if row.get("label_valid_for_gnn"):
        groups.insert(0, "gnn_label_candidate")
    elif row.get("label_valid_for_pf"):
        groups.insert(0, "pf_label_candidate")
    if klass == "valid_repaired_connector":
        groups.insert(0, "valid_repaired_connector_review_only")
    if klass == "topology_only_no_load":
        groups.insert(0, "topology_only_no_load")
    if klass == "infeasible_or_nonconverged":
        groups.insert(0, "infeasible_or_nonconverged")
    return list(dict.fromkeys(groups))


def write_valid_selection(selection: dict[str, Any]) -> None:
    topo_v3.write_json(VALID_SELECTION_JSON, selection)
    pd.DataFrame(selection["records"]).to_parquet(VALID_SELECTION_PARQUET, index=False)


def write_diagnosis_reports(
    diagnosis_records: list[dict[str, Any]],
    allocation_rows: list[dict[str, Any]],
    sources: dict[str, str | None],
    classification: dict[str, Any],
) -> None:
    diagnosis_payload = {
        "artifact": "pylovo_v3_no_load_diagnosis",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": {
            "no_load_case_count": len(diagnosis_records),
            "root_cause_counts": dict(Counter(row["root_cause_class"] for row in diagnosis_records)),
            "decision_counts": dict(Counter(row["repair_decision"] for row in diagnosis_records)),
            "label_valid_for_gnn_after_repair_count": sum(1 for row in diagnosis_records if row.get("label_valid_for_gnn_after_repair")),
        },
        "source_files": sources,
        "records": diagnosis_records,
    }
    topo_v3.write_json(DIAGNOSIS_JSON, diagnosis_payload)
    write_csv(DIAGNOSIS_CSV, diagnosis_records)

    report = {
        "artifact": "pylovo_v3_demand_repair_report",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "verdict": classification["verdict"],
        "repair_policy": {
            "admd_kw_per_customer": ADMD_KW_PER_CUSTOMER,
            "power_factor": POWER_FACTOR,
            "transformer_cap_rule": "P_base_peak_kw <= 0.6 * S_trafo_kva * 0.95 when transformer rating evidence exists",
            "load_allocation": "Equal load-bus weights because per-load UPRN/building counts are not present in the v3 evidence tables.",
            "truth_caveat": REPAIR_CAVEAT,
        },
        "summary": diagnosis_payload["summary"],
        "acceptance_gates": classification["acceptance_gates"],
        "source_files": sources,
        "diagnosis_records": diagnosis_records,
        "allocation_records": allocation_rows,
    }
    topo_v3.write_json(DEMAND_REPAIR_REPORT_JSON, report)
    DEMAND_REPAIR_REPORT_MD.write_text(render_demand_repair_md(report), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})


def write_classification_reports(classification: dict[str, Any]) -> None:
    topo_v3.write_json(V3_CLASSIFICATION_JSON, classification)
    V3_CLASSIFICATION_MD.write_text(render_classification_md(classification), encoding="utf-8")


def render_demand_repair_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 No-Load Demand Repair Report",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Acceptance Gates",
            "",
        ]
    )
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## No-Load Decisions",
            "",
            "| Area | Root cause | Decision | N | P kW | QA | PF | GNN label | Critical |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["diagnosis_records"]:
        lines.append(
            "| {area} | {root} | {decision} | {n} | {p} | {qa} | {pf} | {gnn} | {critical} |".format(
                area=row.get("area_functional_location"),
                root=row.get("root_cause_class"),
                decision=row.get("repair_decision"),
                n=format_num(row.get("estimated_customer_count")),
                p=format_num(row.get("p_base_peak_kw")),
                qa=row.get("post_repair_topology_qa_pass"),
                pf=row.get("post_repair_pf_converged"),
                gnn=row.get("label_valid_for_gnn_after_repair"),
                critical=row.get("post_repair_critical_element_source_class") or "",
            )
        )
    lines.extend(
        [
            "",
            "## Repair Policy",
            "",
            f"- ADMD: `{report['repair_policy']['admd_kw_per_customer']}` kW/customer",
            f"- Power factor: `{report['repair_policy']['power_factor']}` lagging",
            f"- Transformer cap: {report['repair_policy']['transformer_cap_rule']}",
            f"- Allocation: {report['repair_policy']['load_allocation']}",
            f"- Caveat: {report['repair_policy']['truth_caveat']}",
            "",
        ]
    )
    return "\n".join(lines)


def render_classification_md(classification: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 Violation Classification",
        "",
        f"Verdict: `{classification['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in classification["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in classification["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Records",
            "",
            "| Area | Class | PF | GNN | QA | PF converged | Loads | Critical |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in classification["records"]:
        lines.append(
            "| {area} | {klass} | {pf} | {gnn} | {qa} | {conv} | {loads} | {critical} |".format(
                area=row.get("area_functional_location"),
                klass=row.get("candidate_class"),
                pf=row.get("label_valid_for_pf"),
                gnn=row.get("label_valid_for_gnn"),
                qa=row.get("topology_qa_pass"),
                conv=row.get("pf_converged"),
                loads=row.get("represented_production_load_count"),
                critical=row.get("critical_element_source_class") or "",
            )
        )
    return "\n".join(lines)


def read_connector_decisions() -> list[dict[str, Any]]:
    if not CONNECTOR_DECISIONS_JSON.exists():
        return []
    payload = read_json(CONNECTOR_DECISIONS_JSON)
    return payload.get("records", [])


def verdict_from_acceptance(acceptance: dict[str, Any], diagnosis_records: list[dict[str, Any]]) -> str:
    core = [
        acceptance.get("all_9_no_load_cases_root_cause_classified", True),
        acceptance.get("all_no_load_cases_have_repair_or_exclude_decision", True),
        acceptance.get("no_unrepaired_no_load_case_enters_pf_or_gnn_labels", True),
    ]
    if not all(core):
        return "V3_NO_LOAD_REPAIR_BLOCKED"
    if any(row.get("post_repair_candidate_class") == "infeasible_or_nonconverged" for row in diagnosis_records):
        return "V3_NO_LOAD_REPAIR_PARTIAL"
    if all(value for key, value in acceptance.items() if key != "v3_valid_case_selection_exists"):
        return "V3_NO_LOAD_REPAIR_PASS"
    return "V3_NO_LOAD_REPAIR_PARTIAL"


def evidence_summary(evidence: dict[str, Any], decision: dict[str, Any]) -> str:
    return json.dumps(
        clean(
            {
                "root_cause_class": evidence.get("root_cause_class"),
                "estimated_customer_count": decision.get("estimated_customer_count"),
                "estimated_customer_count_source": decision.get("estimated_customer_count_source"),
                "customer_count": evidence.get("customer_count"),
                "uprn_count": evidence.get("uprn_count"),
                "building_count": evidence.get("building_count"),
                "transformer_rating_kva": evidence.get("transformer_rating_kva"),
                "transformer_rating_source": evidence.get("transformer_rating_source"),
            }
        ),
        sort_keys=True,
    )


def required_current_ka(p_kw: Any, q_kvar: Any) -> float:
    p = numeric(p_kw, 0.0)
    q = numeric(q_kvar, 0.0)
    kva = math.hypot(p, q)
    return kva / (math.sqrt(3.0) * 0.4 * 1000.0) if kva > 0 else 0.0


def ampacity_margin(max_i_ka: Any, required_i_ka: Any) -> float | None:
    max_i = numeric_or_none(max_i_ka)
    required = numeric_or_none(required_i_ka)
    if max_i is None or required is None:
        return None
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
    r = numeric(edge.get("r_ohm_per_km"), 0.0)
    x = numeric(edge.get("x_ohm_per_km"), 0.0)
    return math.sqrt(3.0) * required_ka * length_km * ((r * cos_phi) + (x * sin_phi)) / 0.4


def service_connector_class(length_m: float, p_kw: float, margin: float | None) -> str:
    if length_m > 100.0:
        return "long_service_pcc_review_required"
    if margin is not None and margin < -0.05:
        return "service_connector_sizing_review_required"
    if p_kw <= 0:
        return "service_connector_load_mapping_review_required"
    return "standard_synthetic_service_pcc"


def edge_length_m(edge: pd.Series | dict[str, Any]) -> float:
    length_m = numeric_or_none(edge.get("geometry_length_m"))
    if length_m is not None and length_m > 0:
        return length_m
    return numeric(edge.get("length_km"), 0.0) * 1000.0


def append_reason(value: Any, reason: str) -> str:
    parts = [part for part in str(value or "").split(";") if part]
    parts.extend(part for part in reason.split(";") if part)
    return ";".join(dict.fromkeys(parts))


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(clean(value), sort_keys=True)
    return value


def format_num(value: Any) -> str:
    number = numeric_or_none(value)
    return "" if number is None else f"{number:.3f}"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if hasattr(value, "item"):
        try:
            return clean(value.item())
        except Exception:
            return value
    return value


if __name__ == "__main__":
    main()
