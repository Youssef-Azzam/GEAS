"""Create the PyLoVo v3 topology-ready 20-area snapshot.

The v3 layer repairs only the critical transformer-to-feeder fallback
connector artefacts identified in the v2 audit. It preserves the MV/LV
transformer element semantics and writes fresh QA, PF, connector decision,
and classification reports for the resulting 20 candidates.
"""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from shapely.geometry import LineString


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
REPORTS_ROOT = IMPLEMENTATION_ROOT / "reports"

V2_SNAPSHOT_ID = "phase39_pylovo_backed_pilot_020_corrected_assignment_v2"
V3_SNAPSHOT_ID = "phase39_pylovo_v3_topology_ready_020"
V2_CANDIDATE_TYPE = "pylovo_backed_street_routed_corrected_assignment_v2"
V3_CANDIDATE_TYPE = "pylovo_v3_topology_ready"
V2_ROOT = PHASE39_ROOT / f"snapshot={V2_SNAPSHOT_ID}"
V3_ROOT = PHASE39_ROOT / f"snapshot={V3_SNAPSHOT_ID}"

LV_NOMINAL_KV = 0.4
V_MIN_HARD_PU = 0.94
V_MAX_HARD_PU = 1.10
MAX_LINE_LOADING_PERCENT = 100.0
MAX_TRAFO_LOADING_PERCENT = 100.0

ROUTE_TRUTH_STATUS = "synthetic_route_from_pylovo_backed_road_prior_not_observed_cable"
SERVICE_ROUTE_TRUTH_STATUS = "synthetic_service_pcc_approximation_not_observed_cable"
ELECTRICAL_TRUTH_STATUS = "representative_synthetic_lv_topology_not_hidden_ukpn_truth"
REPAIRED_CONNECTOR_TRUTH_STATUS = "synthetic_repaired_connector"
REPAIRED_CONNECTOR_CAVEAT = "representative synthetic busbar/LV-main connector"
REPAIRED_CONNECTOR_CABLE = {
    "cable_type_id": "pylovo_adapter_lv_busbar_main_equivalent",
    "r_ohm_per_km": 0.001,
    "x_ohm_per_km": 0.0001,
    "max_i_ka": 5.0,
}

INPUTS = {
    "integrity_audit": REPORTS_ROOT / "repo_cleanup_integrity_audit_001.json",
    "classification": PHASE39_ROOT / "pylovo_v2_violation_classification.json",
    "valid_selection": PHASE39_ROOT / "pylovo_v2_valid_case_selection.json",
    "connector_audit": PHASE39_ROOT / "pylovo_v2_connector_artifact_audit.json",
    "service_audit": PHASE39_ROOT / "pylovo_v2_service_artifact_audit.json",
    "topology_qa": PHASE39_ROOT / "corrected_v2_topology_qa_report.json",
    "base_pf": PHASE39_ROOT / "corrected_v2_base_powerflow_report.json",
}

DECISIONS_CSV = PHASE39_ROOT / "pylovo_v3_connector_decisions.csv"
DECISIONS_JSON = PHASE39_ROOT / "pylovo_v3_connector_decisions.json"
V3_QA_JSON = PHASE39_ROOT / "pylovo_v3_topology_qa_report.json"
V3_QA_MD = PHASE39_ROOT / "pylovo_v3_topology_qa_report.md"
V3_QA_PARQUET = PHASE39_ROOT / "pylovo_v3_topology_qa_report.parquet"
V3_PF_JSON = PHASE39_ROOT / "pylovo_v3_base_powerflow_report.json"
V3_PF_MD = PHASE39_ROOT / "pylovo_v3_base_powerflow_report.md"
V3_PF_RESULTS = PHASE39_ROOT / "pylovo_v3_base_powerflow_results.parquet"
V3_CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v3_violation_classification.json"
V3_CLASSIFICATION_MD = PHASE39_ROOT / "pylovo_v3_violation_classification.md"
V3_UNREPRESENTED = V3_ROOT / "pylovo_v3_unrepresented_demand_points.parquet"


def main() -> None:
    input_paths = resolve_inputs()
    v2_classification = read_json(input_paths["classification"])
    v2_valid_selection = read_json(input_paths["valid_selection"])
    connector_audit = read_json(input_paths["connector_audit"])
    read_json(input_paths["service_audit"])
    v2_topology_qa = read_json(input_paths["topology_qa"])
    v2_base_pf = read_json(input_paths["base_pf"])
    integrity_audit = read_json(input_paths["integrity_audit"]) if input_paths.get("integrity_audit") else None

    nodes, edges, candidates, demands = load_v2_snapshot_tables()
    nodes, edges, candidates = rename_snapshot_tables(nodes, edges, candidates)
    edges = enrich_connector_metadata(edges, demands)

    decisions = build_connector_decisions(connector_audit, nodes, edges)
    edges, candidates = apply_connector_decisions(edges, candidates, decisions)

    write_v3_snapshot_tables(nodes, edges, candidates, demands)
    write_connector_decision_reports(decisions, input_paths)

    topology_qa = run_v3_topology_qa()
    pf_results = run_v3_powerflows()

    classification = build_v3_classification(
        v2_classification=v2_classification,
        v2_valid_selection=v2_valid_selection,
        v2_topology_qa=v2_topology_qa,
        v2_base_pf=v2_base_pf,
        integrity_audit=integrity_audit,
        decisions=decisions,
        topology_qa=topology_qa,
        pf_results=pf_results,
        candidates=candidates,
    )
    candidates = apply_classification_to_candidates(candidates, classification)
    candidates.to_parquet(V3_ROOT / "topology_candidates.parquet", index=False)

    topology_qa = augment_topology_qa_report(topology_qa, candidates, decisions)
    write_v3_base_powerflow_report(pf_results, topology_qa, decisions)
    write_v3_classification_reports(classification)

    print(
        json.dumps(
            {
                "verdict": classification["verdict"],
                "v3_snapshot": str(V3_ROOT.relative_to(REPO_ROOT)),
                "connector_decisions": Counter(item["decision"] for item in decisions),
                "classification_counts": classification["summary"]["candidate_class_counts"],
            },
            indent=2,
        )
    )


def resolve_inputs() -> dict[str, Path | None]:
    resolved: dict[str, Path | None] = {}
    for name, path in INPUTS.items():
        if path.exists():
            resolved[name] = path
            continue
        if name == "integrity_audit":
            resolved[name] = None
            continue
        matches = sorted(PHASE39_ROOT.glob(path.name)) + sorted(REPORTS_ROOT.glob(path.name))
        if not matches:
            raise FileNotFoundError(f"Missing required input {path}")
        resolved[name] = matches[0]
    if not V2_ROOT.exists():
        matches = sorted(PHASE39_ROOT.glob(f"snapshot={V2_SNAPSHOT_ID}"))
        if not matches:
            raise FileNotFoundError(V2_ROOT)
    return resolved


def load_v2_snapshot_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_parquet(V2_ROOT / "electrical_nodes.parquet"),
        pd.read_parquet(V2_ROOT / "electrical_edges.parquet"),
        pd.read_parquet(V2_ROOT / "topology_candidates.parquet"),
        pd.read_parquet(V2_ROOT / "pylovo_backed_demand_evidence.parquet"),
    )


def rename_snapshot_tables(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nodes = replace_ids(nodes.copy())
    edges = replace_ids(edges.copy())
    candidates = replace_ids(candidates.copy())

    for frame in [nodes, edges, candidates]:
        if "snapshot" in frame.columns:
            frame["snapshot"] = V3_SNAPSHOT_ID
        if "generation_stage" in frame.columns:
            frame["generation_stage"] = f"{V3_SNAPSHOT_ID}_repair_quarantine_layer"

    edges["candidate_type"] = V3_CANDIDATE_TYPE
    candidates["candidate_type"] = V3_CANDIDATE_TYPE
    candidates["constructor_name"] = "phase3_9_pylovo_v3_topology_repair_quarantine"
    candidates["topology_ready_v3_candidate"] = True
    candidates["repaired_connector_flag"] = False
    candidates["label_valid_for_pf"] = False
    candidates["label_valid_for_gnn"] = False
    candidates["label_valid_for_training"] = False
    candidates["candidate_class"] = ""
    candidates["caveat"] = "representative PyLoVo-backed topology, not hidden UKPN LV cable truth"
    candidates["original_v2_topology_candidate_id"] = candidates["topology_candidate_id"].map(to_v2_id)
    return nodes, edges, candidates


def replace_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    object_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        out[col] = out[col].map(replace_id_value)
    return out


def replace_id_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return value.replace(V2_CANDIDATE_TYPE, V3_CANDIDATE_TYPE).replace(V2_SNAPSHOT_ID, V3_SNAPSHOT_ID)


def to_v2_id(value: Any) -> str:
    return str(value).replace(V3_CANDIDATE_TYPE, V2_CANDIDATE_TYPE).replace(V3_SNAPSHOT_ID, V2_SNAPSHOT_ID)


def to_v3_id(value: Any) -> str:
    return str(value).replace(V2_CANDIDATE_TYPE, V3_CANDIDATE_TYPE).replace(V2_SNAPSHOT_ID, V3_SNAPSHOT_ID)


def enrich_connector_metadata(edges: pd.DataFrame, demands: pd.DataFrame) -> pd.DataFrame:
    out = ensure_edge_columns(edges.copy())
    demand_by_area = {
        str(area_id): group.copy()
        for area_id, group in demands.groupby("secondary_area_id", dropna=False)
    }
    demand_by_id = {str(row["demand_point_id"]): row for row in demands.to_dict(orient="records")}

    for idx, edge in out.iterrows():
        source_class = str(edge.get("source_class") or "")
        if source_class == "pylovo_backed_transformer_to_feeder_lv_connector":
            area_demands = demand_by_area.get(str(edge["secondary_area_id"]), pd.DataFrame())
            represented = area_demands[~area_demands.get("review_required", pd.Series(False, index=area_demands.index)).fillna(False).astype(bool)]
            p_kw = float(pd.to_numeric(represented.get("p_base_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum())
            q_kvar = float(pd.to_numeric(represented.get("q_base_kvar", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum())
            required = required_current_ka(p_kw, q_kvar)
            length_m = edge_length_m(edge)
            out.loc[idx, "connector_model"] = "busbar_equivalent" if length_m <= 5.0 else "lv_main_cable"
            out.loc[idx, "downstream_p_kw"] = p_kw
            out.loc[idx, "downstream_q_kvar"] = q_kvar
            out.loc[idx, "required_current_ka"] = required
            out.loc[idx, "selected_cable_type_id"] = edge.get("cable_type_id")
            out.loc[idx, "ampacity_margin"] = ampacity_margin(edge.get("max_i_ka"), required)
            out.loc[idx, "parallel_count"] = edge.get("parallel_count", 1) if pd.notna(edge.get("parallel_count", 1)) else 1
        elif source_class == "pylovo_backed_service_connector_pcc_approximation":
            demand_id = str(edge.get("linked_demand_point_id") or "")
            demand = demand_by_id.get(demand_id, {})
            p_kw = finite_float(demand.get("p_base_kw"), 0.0)
            q_kvar = finite_float(demand.get("q_base_kvar"), 0.0)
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
            out.loc[idx, "selected_cable_type_id"] = edge.get("cable_type_id")
            out.loc[idx, "ampacity_margin"] = margin
            out.loc[idx, "voltage_drop_estimate_pu"] = voltage_drop_estimate(required, p_kw, q_kvar, finite_float(edge.get("length_km"), 0.0), edge)
            out.loc[idx, "route_truth_status"] = SERVICE_ROUTE_TRUTH_STATUS
            if missing_text(out.loc[idx, "review_reason"]):
                out.loc[idx, "review_reason"] = "straight_service_pcc_approximation"
            if missing_text(out.loc[idx, "selected_cable_type_id"]):
                out.loc[idx, "selected_cable_type_id"] = edge.get("cable_type_id")
    return out


def ensure_edge_columns(edges: pd.DataFrame) -> pd.DataFrame:
    defaults = {
        "selected_cable_type_id": "",
        "parallel_count": 1,
        "connector_model": "",
        "downstream_p_kw": math.nan,
        "downstream_q_kvar": math.nan,
        "required_current_ka": math.nan,
        "ampacity_margin": math.nan,
        "connected_load_kw": math.nan,
        "connected_q_kvar": math.nan,
        "connected_ev_kw": math.nan,
        "service_connector_length_m": math.nan,
        "service_connector_class": "",
        "voltage_drop_estimate_pu": math.nan,
        "truth_status": "",
        "repaired_connector_flag": False,
        "caveat": "",
        "repair_decision": "",
        "repair_reason": "",
    }
    for col, value in defaults.items():
        if col not in edges.columns:
            edges[col] = value
    return edges


def build_connector_decisions(
    connector_audit: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
) -> list[dict[str, Any]]:
    critical = [
        row
        for row in connector_audit.get("records", [])
        if bool(row.get("is_critical_element"))
        and "fallback_connector_artifact" in str(row.get("artifact_classification") or "")
    ]
    critical = sorted(critical, key=lambda row: str(row.get("area_functional_location") or row.get("secondary_area_id") or ""))
    if len(critical) != 3:
        raise ValueError(f"Expected exactly 3 critical fallback connector artifacts, found {len(critical)}")

    node_by_id = {str(row["electrical_node_id"]): row for row in nodes.to_dict(orient="records")}
    edge_by_id = {str(row["electrical_edge_id"]): row for row in edges.to_dict(orient="records")}
    decisions: list[dict[str, Any]] = []

    for record in critical:
        original_edge_id = str(record["electrical_edge_id"])
        edge_id = to_v3_id(original_edge_id)
        edge = edge_by_id.get(edge_id)
        original_candidate_id = str(record["topology_candidate_id"])
        candidate_id = to_v3_id(original_candidate_id)
        base = {
            "topology_candidate_id": original_candidate_id,
            "v3_topology_candidate_id": candidate_id,
            "secondary_area_id": str(record["secondary_area_id"]),
            "area_functional_location": str(record.get("area_functional_location") or "").strip(),
            "connector_asset_id": original_edge_id,
            "v3_connector_asset_id": edge_id,
            "connector_type": str(record.get("source_class") or ""),
            "connector_model_v2": str(record.get("connector_model") or ""),
            "length_m": finite_float(record.get("length_m"), math.nan),
            "length_km": finite_float(record.get("length_km"), math.nan),
            "cable_type_id": str(record.get("selected_cable_type_id") or record.get("cable_type_id") or ""),
            "max_i_ka": finite_float(record.get("max_i_ka"), math.nan),
            "required_current_ka": finite_float(record.get("required_current_ka"), math.nan),
            "loading_percent": finite_float(record.get("loading_percent"), math.nan),
            "artifact_classification": str(record.get("artifact_classification") or ""),
            "recommended_action_v2": str(record.get("recommended_action") or ""),
            "transformer_to_feeder_fallback": "transformer_to_feeder:fallback" in original_edge_id
            or "fallback_missing" in str(record.get("review_reason") or ""),
            "review_reason_v2": str(record.get("review_reason") or ""),
        }
        if edge is not None:
            from_node = node_by_id.get(str(edge.get("from_node_id")))
            to_node = node_by_id.get(str(edge.get("to_node_id")))
            base.update(
                {
                    "from_bus": str(edge.get("from_node_id") or ""),
                    "to_bus": str(edge.get("to_node_id") or ""),
                    "from_bus_role": str(from_node.get("bus_role") if from_node is not None else ""),
                    "to_bus_role": str(to_node.get("bus_role") if to_node is not None else ""),
                    "from_vn_kv": finite_float(edge.get("from_vn_kv"), math.nan),
                    "to_vn_kv": finite_float(edge.get("to_vn_kv"), math.nan),
                }
            )
        else:
            base.update({"from_bus": "", "to_bus": "", "from_bus_role": "", "to_bus_role": "", "from_vn_kv": math.nan, "to_vn_kv": math.nan})

        repair_ok, repair_reason = can_repair_as_lv_busbar_main(edge, nodes, edges)
        if repair_ok:
            base.update(
                {
                    "decision": "repair_as_lv_busbar_main",
                    "decision_reason": repair_reason,
                    "truth_status": REPAIRED_CONNECTOR_TRUTH_STATUS,
                    "repaired_connector_flag": True,
                    "caveat": REPAIRED_CONNECTOR_CAVEAT,
                    "repaired_length_m": 5.0,
                    "repaired_cable_type_id": REPAIRED_CONNECTOR_CABLE["cable_type_id"],
                    "repaired_max_i_ka": REPAIRED_CONNECTOR_CABLE["max_i_ka"],
                }
            )
        else:
            base.update(
                {
                    "decision": "quarantine_unusable",
                    "decision_reason": repair_reason,
                    "truth_status": "quarantined_connector_artifact",
                    "repaired_connector_flag": False,
                    "caveat": "connector artefact cannot be repaired credibly from available evidence",
                    "repaired_length_m": None,
                    "repaired_cable_type_id": None,
                    "repaired_max_i_ka": None,
                }
            )
        decisions.append(clean(base))
    return decisions


def can_repair_as_lv_busbar_main(
    edge: dict[str, Any] | None,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
) -> tuple[bool, str]:
    if edge is None:
        return False, "connector edge missing from v2 snapshot"
    if str(edge.get("source_class") or "") != "pylovo_backed_transformer_to_feeder_lv_connector":
        return False, "critical connector is not a transformer-to-feeder connector"
    if str(edge.get("element_type") or "") != "line":
        return False, "connector is not modelled as a line that can be replaced by a short LV main"
    if abs(finite_float(edge.get("from_vn_kv"), math.nan) - LV_NOMINAL_KV) > 1e-6:
        return False, "from bus is not LV"
    if abs(finite_float(edge.get("to_vn_kv"), math.nan) - LV_NOMINAL_KV) > 1e-6:
        return False, "to bus is not LV"
    from_node_id = str(edge.get("from_node_id") or "")
    from_node = nodes[nodes["electrical_node_id"].astype(str).eq(from_node_id)]
    if from_node.empty or str(from_node.iloc[0].get("bus_role") or "") != "lv_transformer_bus":
        return False, "connector does not originate at an identified transformer LV busbar"
    candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(str(edge.get("topology_candidate_id")))]
    transformers = candidate_edges[candidate_edges["element_type"].astype(str).eq("transformer")]
    valid_transformer = transformers[
        transformers["to_node_id"].astype(str).eq(from_node_id)
        & (pd.to_numeric(transformers["from_vn_kv"], errors="coerce") >= 1.0)
        & (pd.to_numeric(transformers["to_vn_kv"], errors="coerce") < 1.0)
        & transformers["transformer_type_id"].notna()
    ]
    if valid_transformer.empty:
        return False, "no valid MV/LV transformer element feeds the connector LV bus"
    return True, "identified LV transformer busbar and valid MV/LV transformer element; fallback connector can be represented as short synthetic LV busbar/main"


def apply_connector_decisions(
    edges: pd.DataFrame,
    candidates: pd.DataFrame,
    decisions: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_edges = edges.copy()
    out_candidates = candidates.copy()
    for decision in decisions:
        candidate_id = str(decision["v3_topology_candidate_id"])
        edge_id = str(decision["v3_connector_asset_id"])
        candidate_mask = out_candidates["topology_candidate_id"].astype(str).eq(candidate_id)
        edge_mask = out_edges["electrical_edge_id"].astype(str).eq(edge_id)

        if decision["decision"] == "repair_as_lv_busbar_main":
            out_edges = repair_connector_edge(out_edges, edge_mask)
            out_candidates.loc[candidate_mask, "repaired_connector_flag"] = True
            out_candidates.loc[candidate_mask, "truth_status"] = REPAIRED_CONNECTOR_TRUTH_STATUS
            out_candidates.loc[candidate_mask, "caveat"] = REPAIRED_CONNECTOR_CAVEAT
            out_candidates.loc[candidate_mask, "review_required"] = True
            out_candidates.loc[candidate_mask, "review_reason"] = out_candidates.loc[candidate_mask, "review_reason"].map(
                lambda value: append_reason(value, "synthetic_repaired_connector;representative_synthetic_busbar_lv_main_connector")
            )
        else:
            out_candidates.loc[candidate_mask, "candidate_class"] = "quarantined_connector_artifact"
            out_candidates.loc[candidate_mask, "label_valid_for_pf"] = False
            out_candidates.loc[candidate_mask, "label_valid_for_gnn"] = False
            out_candidates.loc[candidate_mask, "label_valid_for_training"] = False
            out_candidates.loc[candidate_mask, "truth_status"] = "quarantined_connector_artifact"
            out_candidates.loc[candidate_mask, "caveat"] = "connector artefact cannot be repaired credibly from available evidence"
            out_candidates.loc[candidate_mask, "review_required"] = True
            out_candidates.loc[candidate_mask, "review_reason"] = out_candidates.loc[candidate_mask, "review_reason"].map(
                lambda value: append_reason(value, "quarantined_connector_artifact")
            )
    return out_edges, out_candidates


def repair_connector_edge(edges: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    out = edges.copy()
    for idx, edge in out.loc[mask].iterrows():
        start, end = short_connector_geometry(edge)
        geom = LineString([start, end])
        required = finite_float(edge.get("required_current_ka"), 0.0)
        max_i_ka = max(REPAIRED_CONNECTOR_CABLE["max_i_ka"], required * 1.5)
        out.loc[idx, "length_km"] = 0.005
        out.loc[idx, "geometry"] = geom.wkb
        out.loc[idx, "geometry_length_m"] = 5.0
        out.loc[idx, "edge_directness"] = 1.0
        out.loc[idx, "r_ohm_per_km"] = REPAIRED_CONNECTOR_CABLE["r_ohm_per_km"]
        out.loc[idx, "x_ohm_per_km"] = REPAIRED_CONNECTOR_CABLE["x_ohm_per_km"]
        out.loc[idx, "max_i_ka"] = max_i_ka
        out.loc[idx, "cable_type_id"] = REPAIRED_CONNECTOR_CABLE["cable_type_id"]
        out.loc[idx, "selected_cable_type_id"] = REPAIRED_CONNECTOR_CABLE["cable_type_id"]
        out.loc[idx, "pylovo_std_type"] = REPAIRED_CONNECTOR_CABLE["cable_type_id"]
        out.loc[idx, "pylovo_reported_length_km"] = 0.005
        out.loc[idx, "connector_model"] = "synthetic_lv_busbar_main"
        out.loc[idx, "ampacity_margin"] = ampacity_margin(max_i_ka, required)
        out.loc[idx, "installation_type"] = "substation_lv_busbar_main"
        out.loc[idx, "route_truth_status"] = "synthetic_repaired_busbar_lv_main_not_observed_cable"
        out.loc[idx, "truth_status"] = REPAIRED_CONNECTOR_TRUTH_STATUS
        out.loc[idx, "full_scope_truth_status"] = REPAIRED_CONNECTOR_TRUTH_STATUS
        out.loc[idx, "electrical_truth_status"] = ELECTRICAL_TRUTH_STATUS
        out.loc[idx, "geometry_source"] = "synthetic_repaired_transformer_lv_busbar_main_connector"
        out.loc[idx, "review_required"] = True
        out.loc[idx, "review_reason"] = append_reason(
            edge.get("review_reason"),
            "synthetic_repaired_connector;representative_synthetic_busbar_lv_main_connector",
        )
        out.loc[idx, "repaired_connector_flag"] = True
        out.loc[idx, "repair_decision"] = "repair_as_lv_busbar_main"
        out.loc[idx, "repair_reason"] = "fallback transformer-to-feeder connector represented as short synthetic LV busbar/main"
        out.loc[idx, "caveat"] = REPAIRED_CONNECTOR_CAVEAT
    return out


def short_connector_geometry(edge: pd.Series) -> tuple[tuple[float, float], tuple[float, float]]:
    try:
        line = LineString([(0.0, 0.0), (5.0, 0.0)])
        raw = edge.get("geometry")
        if raw:
            from shapely import wkb

            original = wkb.loads(raw)
            if isinstance(original, LineString) and len(original.coords) >= 2:
                start = original.coords[0]
                target = original.coords[-1]
                dx = float(target[0]) - float(start[0])
                dy = float(target[1]) - float(start[1])
                distance = math.hypot(dx, dy)
                if distance > 0:
                    scale = 5.0 / distance
                    return (float(start[0]), float(start[1])), (float(start[0]) + dx * scale, float(start[1]) + dy * scale)
                return (float(start[0]), float(start[1])), (float(start[0]) + 5.0, float(start[1]))
        return tuple(line.coords[0]), tuple(line.coords[-1])
    except Exception:
        return (0.0, 0.0), (5.0, 0.0)


def write_v3_snapshot_tables(nodes: pd.DataFrame, edges: pd.DataFrame, candidates: pd.DataFrame, demands: pd.DataFrame) -> None:
    V3_ROOT.mkdir(parents=True, exist_ok=True)
    if (V2_ROOT / "area_work").exists():
        shutil.copytree(V2_ROOT / "area_work", V3_ROOT / "area_work", dirs_exist_ok=True)
    copy_if_exists("corrected_lv_demand_points.parquet", "corrected_lv_demand_points.parquet")
    copy_if_exists("corrected_public_ev_assignment.parquet", "corrected_public_ev_assignment.parquet")
    copy_if_exists("corrected_unrepresented_demand_points.parquet", "v2_corrected_unrepresented_demand_points.parquet")
    copy_if_exists("lv_demand_points.parquet", "lv_demand_points.parquet")
    copy_if_exists("rejected_or_review_ev_points.parquet", "rejected_or_review_ev_points.parquet")
    copy_if_exists("corrected_v2_assignment_summary.json", "v2_assignment_summary.json")
    copy_if_exists("corrected_v2_assignment_summary.md", "v2_assignment_summary.md")
    nodes.to_parquet(V3_ROOT / "electrical_nodes.parquet", index=False)
    edges.to_parquet(V3_ROOT / "electrical_edges.parquet", index=False)
    candidates.to_parquet(V3_ROOT / "topology_candidates.parquet", index=False)
    demands.to_parquet(V3_ROOT / "pylovo_backed_demand_evidence.parquet", index=False)


def copy_if_exists(source_name: str, target_name: str) -> None:
    source = V2_ROOT / source_name
    if source.exists():
        shutil.copy2(source, V3_ROOT / target_name)


def write_connector_decision_reports(decisions: list[dict[str, Any]], input_paths: dict[str, Path | None]) -> None:
    json_payload = {
        "artifact": "pylovo_v3_connector_decisions",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "decision_rule": {
            "repair_as_lv_busbar_main": "Used only when the fallback transformer-to-feeder edge starts at an identified LV transformer busbar, stays within LV, and is fed by a valid MV/LV transformer element.",
            "quarantine_unusable": "Used when the connector cannot be repaired credibly from available evidence.",
        },
        "summary": {
            "connector_artifact_candidate_count": len(decisions),
            "repair_as_lv_busbar_main_count": sum(1 for item in decisions if item["decision"] == "repair_as_lv_busbar_main"),
            "quarantine_unusable_count": sum(1 for item in decisions if item["decision"] == "quarantine_unusable"),
        },
        "source_files": source_file_map(input_paths),
        "records": decisions,
    }
    write_json(DECISIONS_JSON, json_payload)
    with DECISIONS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0].keys()))
        writer.writeheader()
        writer.writerows(decisions)


def run_v3_topology_qa() -> dict[str, Any]:
    configure_v3_environment()
    generator = importlib.import_module("src.phase3_9.pylovo_backed_generator")
    nodes = pd.read_parquet(V3_ROOT / "electrical_nodes.parquet")
    edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
    demands = pd.read_parquet(V3_ROOT / "pylovo_backed_demand_evidence.parquet")
    report = generator.run_topology_qa(nodes, edges, demands)
    report["artifact"] = "pylovo_v3_topology_qa_report"
    report["snapshot_id"] = V3_SNAPSHOT_ID
    report["scope"] = "bounded_20_area_pylovo_v3_topology_ready_snapshot"
    write_json(V3_QA_JSON, report)
    V3_QA_MD.write_text(render_topology_qa_md(report), encoding="utf-8")
    return report


def run_v3_powerflows() -> pd.DataFrame:
    configure_v3_environment()
    pandapower_builder = importlib.import_module("src.phase3_9.pylovo_to_pandapower")
    results = pandapower_builder.build_and_run_pylovo_backed_powerflows()
    return results


def configure_v3_environment() -> None:
    os.environ["PHASE39_PYLOVO_PILOT_ROOT"] = str(V3_ROOT)
    os.environ["PHASE39_PYLOVO_SOURCE_ROOT"] = str(V2_ROOT)
    os.environ["PHASE39_PYLOVO_SNAPSHOT_LABEL"] = V3_SNAPSHOT_ID
    os.environ["PHASE39_PYLOVO_CANDIDATE_TYPE"] = V3_CANDIDATE_TYPE
    os.environ["PHASE39_PYLOVO_REPORT_PREFIX"] = "pylovo_v3"
    os.environ["PHASE39_PYLOVO_BASE_RESULTS_NAME"] = V3_PF_RESULTS.name
    os.environ["PHASE39_PYLOVO_BASE_REPORT_MD_NAME"] = V3_PF_MD.name
    os.environ["PHASE39_PYLOVO_BASE_REPORT_JSON_NAME"] = V3_PF_JSON.name
    os.environ["PHASE39_PYLOVO_UNREPRESENTED_DEMAND_NAME"] = V3_UNREPRESENTED.name
    os.environ["PHASE39_PYLOVO_NET_DIR"] = str(V3_ROOT / "pandapower_nets")


def build_v3_classification(
    *,
    v2_classification: dict[str, Any],
    v2_valid_selection: dict[str, Any],
    v2_topology_qa: dict[str, Any],
    v2_base_pf: dict[str, Any],
    integrity_audit: dict[str, Any] | None,
    decisions: list[dict[str, Any]],
    topology_qa: dict[str, Any],
    pf_results: pd.DataFrame,
    candidates: pd.DataFrame,
) -> dict[str, Any]:
    decisions_by_candidate = {str(item["v3_topology_candidate_id"]): item for item in decisions}
    v2_by_candidate = {to_v3_id(row["topology_candidate_id"]): row for row in v2_classification.get("records", [])}
    candidate_meta = {str(row["topology_candidate_id"]): row for row in candidates.to_dict(orient="records")}
    qa_pass = qa_pass_map(topology_qa)
    rows: list[dict[str, Any]] = []

    for result in pf_results.to_dict(orient="records"):
        candidate_id = str(result["topology_candidate_id"])
        decision = decisions_by_candidate.get(candidate_id)
        v2_row = v2_by_candidate.get(candidate_id, {})
        candidate = candidate_meta.get(candidate_id, {})
        candidate_class, rationale = classify_v3_candidate(result, decision, qa_pass.get(candidate_id, False))
        label_valid_for_pf = candidate_class in {"valid_normal", "valid_violation", "valid_repaired_connector"} and bool(result.get("pf_converged")) and bool(qa_pass.get(candidate_id, False))
        label_valid_for_gnn = candidate_class in {"valid_normal", "valid_violation"} and label_valid_for_pf
        row = {
            "topology_candidate_id": candidate_id,
            "original_v2_topology_candidate_id": to_v2_id(candidate_id),
            "secondary_area_id": str(result["secondary_area_id"]),
            "area_functional_location": str(result["secondary_area_id"]).split(":")[-1],
            "candidate_class": candidate_class,
            "label_valid_for_pf": bool(label_valid_for_pf),
            "label_valid_for_gnn": bool(label_valid_for_gnn),
            "label_valid_for_training": bool(label_valid_for_gnn),
            "label_valid_for_phase4_pilot": bool(result.get("phase4_valid")) and candidate_class != "valid_repaired_connector",
            "repaired_connector_flag": bool(decision and decision["decision"] == "repair_as_lv_busbar_main"),
            "truth_status": REPAIRED_CONNECTOR_TRUTH_STATUS if decision and decision["decision"] == "repair_as_lv_busbar_main" else ELECTRICAL_TRUTH_STATUS,
            "caveat": REPAIRED_CONNECTOR_CAVEAT if decision and decision["decision"] == "repair_as_lv_busbar_main" else "Representative PyLoVo-backed topology, not hidden UKPN LV cable truth.",
            "classification_rationale": rationale,
            "source_v2_primary_class": v2_row.get("primary_class", ""),
            "source_v2_dashboard_class": v2_row.get("dashboard_class", ""),
            "topology_qa_pass": bool(qa_pass.get(candidate_id, False)),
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
            "represented_production_load_count": int(result.get("represented_load_count") or 0),
            "represented_production_load_kw": float(result.get("represented_load_p_kw") or 0.0),
            "represented_public_ev_load_count": int(result.get("represented_public_ev_load_count") or 0),
            "represented_public_ev_p_kw": float(result.get("represented_public_ev_p_kw") or 0.0),
            "production_eligible_load_count": int(result.get("production_eligible_load_count") or 0),
            "excluded_review_load_count": int(result.get("excluded_review_load_count") or 0),
            "candidate_review_required": bool(candidate.get("review_required")),
            "decision": decision.get("decision") if decision else "",
            "decision_reason": decision.get("decision_reason") if decision else "",
            "connector_asset_id": decision.get("v3_connector_asset_id") if decision else "",
            "valid_normal": candidate_class == "valid_normal",
            "valid_violation": candidate_class == "valid_violation",
            "valid_repaired_connector": candidate_class == "valid_repaired_connector",
            "quarantined_connector_artifact": candidate_class == "quarantined_connector_artifact",
            "no_load_review_only": candidate_class == "no_load_review_only",
            "topology_only_no_load": candidate_class == "topology_only_no_load",
            "invalid_unusable": candidate_class == "invalid_unusable",
        }
        rows.append(clean(row))

    counts = Counter(row["candidate_class"] for row in rows)
    acceptance = {
        "v3_snapshot_exists": V3_ROOT.exists(),
        "all_3_connector_artifacts_decided": len(decisions) == 3 and all(item["decision"] in {"repair_as_lv_busbar_main", "quarantine_unusable"} for item in decisions),
        "no_repaired_connector_label_without_fresh_qa_pf": not any(
            row["valid_repaired_connector"] and (not row["topology_qa_pass"] or not row["pf_converged"])
            for row in rows
        ),
        "no_mixed_voltage_line_remains": int(topology_qa.get("mixed_voltage_line_or_service_count", -1)) == 0,
        "v3_classification_exists": True,
        "no_modelling_artifact_or_no_load_gnn_labels": not any(
            row["label_valid_for_gnn"]
            and row["candidate_class"] in {"quarantined_connector_artifact", "no_load_review_only", "topology_only_no_load", "invalid_unusable"}
            for row in rows
        ),
    }
    if all(acceptance.values()) and counts.get("quarantined_connector_artifact", 0) == 0 and counts.get("invalid_unusable", 0) == 0:
        verdict = "V3_TOPOLOGY_REPAIR_PASS"
    elif acceptance["v3_snapshot_exists"] and acceptance["all_3_connector_artifacts_decided"] and acceptance["v3_classification_exists"]:
        verdict = "V3_TOPOLOGY_REPAIR_PARTIAL"
    else:
        verdict = "V3_TOPOLOGY_REPAIR_BLOCKED"

    return {
        "artifact": "pylovo_v3_violation_classification",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "verdict": verdict,
        "classification_rules": [
            "valid_normal: fresh v3 topology QA pass, PF converged, represented production load, no base threshold violation.",
            "valid_violation: fresh v3 topology QA pass, PF converged, represented production load, credible non-connector violation remains.",
            "valid_repaired_connector: one of the repaired connector candidates after fresh v3 QA/PF; excluded from GNN labels by conservative policy.",
            "quarantined_connector_artifact: connector artefact cannot be repaired credibly and is not valid for PF/GNN labels.",
            "no_load_review_only: no represented production load; dashboard/review only, not a GNN label.",
            "topology_only_no_load: topology QA usable but PF labels unavailable because no production load is represented.",
            "invalid_unusable: topology QA or PF is infeasible/nonconverged.",
        ],
        "summary": {
            "candidate_count": len(rows),
            "candidate_class_counts": dict(counts),
            "label_valid_for_pf_count": sum(1 for row in rows if row["label_valid_for_pf"]),
            "label_valid_for_gnn_count": sum(1 for row in rows if row["label_valid_for_gnn"]),
            "repaired_connector_count": sum(1 for row in rows if row["repaired_connector_flag"]),
            "quarantined_connector_count": counts.get("quarantined_connector_artifact", 0),
            "no_load_review_only_count": counts.get("no_load_review_only", 0),
        },
        "acceptance_gates": acceptance,
        "project_truth": [
            "RNM-lite chord topology is deprecated for production geometry.",
            "PyLoVo-backed topology is representative synthetic LV topology, not hidden UKPN cable truth.",
            "v2 connector modelling artefacts and no-load review-only cases are not promoted to GNN labels.",
        ],
        "source_files": {
            "v2_classification": str(INPUTS["classification"].relative_to(REPO_ROOT)),
            "v2_valid_selection": str(INPUTS["valid_selection"].relative_to(REPO_ROOT)),
            "v2_topology_qa_candidate_count": v2_topology_qa.get("candidate_count"),
            "v2_base_pf_candidate_count": v2_base_pf.get("candidate_count"),
            "repo_cleanup_integrity_audit_present": integrity_audit is not None,
            "v2_selection_summary": v2_valid_selection.get("summary", {}),
        },
        "records": rows,
    }


def classify_v3_candidate(result: dict[str, Any], decision: dict[str, Any] | None, topology_qa_pass: bool) -> tuple[str, str]:
    represented = int(result.get("represented_load_count") or 0)
    pf_converged = bool(result.get("pf_converged"))
    pf_threshold_pass = bool(result.get("pf_threshold_pass"))
    critical_source = str(result.get("critical_element_source_class") or "")
    failure_reason = str(result.get("failure_reason") or "")
    if decision and decision["decision"] == "quarantine_unusable":
        return "quarantined_connector_artifact", "connector artefact cannot be repaired credibly from available evidence"
    if not topology_qa_pass or not pf_converged:
        return "invalid_unusable", "infeasible_or_nonconverged after fresh v3 QA/PF"
    if represented <= 0:
        return "no_load_review_only", "no represented production load; do not use for PF/GNN labels"
    if decision and decision["decision"] == "repair_as_lv_busbar_main":
        return "valid_repaired_connector", "fresh v3 QA/PF completed after synthetic busbar/LV-main connector repair"
    if pf_threshold_pass:
        return "valid_normal", "fresh v3 topology QA and PF pass base thresholds"
    if "transformer_to_feeder" in critical_source and "fallback" in str(result.get("critical_element_id") or ""):
        return "invalid_unusable", "fresh PF still reports a fallback transformer connector as critical"
    if failure_reason:
        return "valid_violation", "fresh v3 QA/PF produced a credible non-connector base violation"
    return "invalid_unusable", "candidate has contradictory PF flags"


def apply_classification_to_candidates(candidates: pd.DataFrame, classification: dict[str, Any]) -> pd.DataFrame:
    out = candidates.copy()
    by_id = {row["topology_candidate_id"]: row for row in classification["records"]}
    for idx, row in out.iterrows():
        item = by_id.get(str(row["topology_candidate_id"]))
        if not item:
            continue
        for col in [
            "candidate_class",
            "label_valid_for_pf",
            "label_valid_for_gnn",
            "label_valid_for_training",
            "label_valid_for_phase4_pilot",
            "truth_status",
            "caveat",
            "repaired_connector_flag",
        ]:
            out.loc[idx, col] = item[col]
    return out


def augment_topology_qa_report(
    report: dict[str, Any],
    candidates: pd.DataFrame,
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    qa_df = pd.read_parquet(V3_QA_PARQUET) if V3_QA_PARQUET.exists() else pd.DataFrame(report.get("checks", []))
    extra_rows: list[dict[str, Any]] = []
    decision_by_candidate = {str(item["v3_topology_candidate_id"]): item for item in decisions}
    edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
    for candidate in candidates.to_dict(orient="records"):
        candidate_id = str(candidate["topology_candidate_id"])
        area_id = str(candidate["secondary_area_id"])
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)]
        transformer_semantics_issues = transformer_semantics_issues_for_candidate(candidate_edges)
        metadata_issues = candidate_metadata_issues(candidate)
        contradictory = contradictory_flag_issues(candidate, decision_by_candidate.get(candidate_id))
        extra_rows.extend(
            [
                check_row(candidate_id, area_id, "transformer_semantics", "exactly_one_mv_lv_transformer_element", transformer_semantics_issues),
                check_row(candidate_id, area_id, "metadata", "candidate_metadata_complete", metadata_issues),
                check_row(candidate_id, area_id, "labels", "no_contradictory_flags", contradictory),
            ]
        )
    if not qa_df.empty:
        qa_df = pd.concat([qa_df, pd.DataFrame(extra_rows)], ignore_index=True)
    else:
        qa_df = pd.DataFrame(extra_rows)
    qa_df.to_parquet(V3_QA_PARQUET, index=False)

    area_failures = (
        qa_df[qa_df["status"].astype(str).eq("fail")]
        .groupby("topology_candidate_id")["check_id"]
        .apply(list)
        .to_dict()
    )
    for area in report.get("areas", []):
        candidate_id = str(area["topology_candidate_id"])
        extra_failed = area_failures.get(candidate_id, [])
        area["failed_check_ids"] = sorted(set(list(area.get("failed_check_ids", [])) + extra_failed))
        area["topology_qa_pass"] = not bool(area["failed_check_ids"])

    report["artifact"] = "pylovo_v3_topology_qa_report"
    report["snapshot_id"] = V3_SNAPSHOT_ID
    report["check_row_count"] = int(len(qa_df))
    report["failed_check_count"] = int((qa_df["status"].astype(str) == "fail").sum())
    report["warning_check_count"] = int((qa_df["status"].astype(str) == "warn").sum())
    report["topology_qa_pass_count"] = int(sum(bool(item.get("topology_qa_pass")) for item in report.get("areas", [])))
    report["topology_qa_failed_area_count"] = int(sum(not bool(item.get("topology_qa_pass")) for item in report.get("areas", [])))
    report["checks"] = clean(qa_df.to_dict(orient="records"))
    report["v3_acceptance_checks"] = {
        "graph_connectedness": report["topology_qa_failed_area_count"] == 0,
        "no_mixed_voltage_lines": int(report.get("mixed_voltage_line_or_service_count", 0)) == 0,
        "valid_transformer_connection_semantics": not any(row["check_id"] == "exactly_one_mv_lv_transformer_element" and row["status"] == "fail" for row in extra_rows),
        "reachable_production_loads": not any(row["check_id"] == "every_demand_load_bus_reachable_from_transformer_lv_bus" and row["status"] == "fail" for row in report["checks"]),
        "reachable_public_ev_loads": not any(row["check_id"] == "public_ev_has_reachable_load_or_explicit_review_flag" and row["status"] == "fail" for row in report["checks"]),
        "no_disconnected_components": not any(row["check_id"] == "no_disconnected_feeder_component" and row["status"] == "fail" for row in report["checks"]),
        "no_contradictory_flags": not any(row["check_id"] == "no_contradictory_flags" and row["status"] == "fail" for row in extra_rows),
        "metadata_completeness": not any(row["check_id"] in {"required_edge_metadata_complete", "connector_sizing_metadata_complete", "candidate_metadata_complete"} and row["status"] == "fail" for row in report["checks"]),
    }
    write_json(V3_QA_JSON, report)
    V3_QA_MD.write_text(render_topology_qa_md(report), encoding="utf-8")
    return report


def transformer_semantics_issues_for_candidate(edges: pd.DataFrame) -> list[str]:
    transformers = edges[edges["element_type"].astype(str).eq("transformer")]
    valid = transformers[
        (pd.to_numeric(transformers["from_vn_kv"], errors="coerce") >= 1.0)
        & (pd.to_numeric(transformers["to_vn_kv"], errors="coerce") < 1.0)
        & transformers["transformer_type_id"].notna()
    ]
    if len(valid) != 1:
        return [f"expected exactly one valid MV/LV transformer element, found {len(valid)}"]
    line_service = edges[edges["element_type"].astype(str).isin(["line", "service"])]
    mixed = line_service[
        (pd.to_numeric(line_service["from_vn_kv"], errors="coerce") - pd.to_numeric(line_service["to_vn_kv"], errors="coerce")).abs() > 1e-6
    ]
    if not mixed.empty:
        return mixed["electrical_edge_id"].astype(str).tolist()
    return []


def candidate_metadata_issues(candidate: dict[str, Any]) -> list[str]:
    required = ["candidate_class", "label_valid_for_pf", "label_valid_for_gnn", "label_valid_for_training", "truth_status", "caveat"]
    return [col for col in required if missing_text(candidate.get(col))]


def contradictory_flag_issues(candidate: dict[str, Any], decision: dict[str, Any] | None) -> list[str]:
    klass = str(candidate.get("candidate_class") or "")
    label_gnn = bool(candidate.get("label_valid_for_gnn"))
    label_pf = bool(candidate.get("label_valid_for_pf"))
    issues: list[str] = []
    if klass in {"quarantined_connector_artifact", "no_load_review_only", "topology_only_no_load", "invalid_unusable"} and (label_pf or label_gnn):
        issues.append(f"{klass} has label-valid flag")
    if bool(candidate.get("repaired_connector_flag")) and label_gnn:
        issues.append("repaired connector candidate is marked valid for GNN")
    if decision and decision["decision"] == "quarantine_unusable" and klass != "quarantined_connector_artifact":
        issues.append("quarantined decision does not match candidate class")
    return issues


def check_row(candidate_id: str, area_id: str, group: str, check_id: str, issues: list[Any]) -> dict[str, Any]:
    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_id,
        "check_group": group,
        "check_id": check_id,
        "status": "fail" if issues else "pass",
        "affected_count": len(issues),
        "details_json": json.dumps(clean(issues)),
    }


def write_v3_base_powerflow_report(
    results: pd.DataFrame,
    topology_qa: dict[str, Any],
    decisions: list[dict[str, Any]],
) -> None:
    records = []
    for row in results.to_dict(orient="records"):
        item = clean(row)
        item["max_line_loading_percent"] = item.get("line_loading_max_percent")
        item["max_trafo_loading_percent"] = item.get("trafo_loading_max_percent")
        item["critical_element"] = {
            "type": item.get("critical_element_type"),
            "id": item.get("critical_element_id"),
            "source_class": item.get("critical_element_source_class"),
        }
        if not item.get("pf_converged"):
            item["pf_status"] = "infeasible_or_nonconverged"
        elif item.get("pf_threshold_pass"):
            item["pf_status"] = "converged_threshold_pass"
        else:
            item["pf_status"] = "converged_threshold_violation"
        records.append(item)

    report = {
        "artifact": "pylovo_v3_base_powerflow_report",
        "snapshot_id": V3_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "scope": "bounded_20_area_pylovo_v3_topology_ready_snapshot",
        "runpp_engine": "pandapower.runpp via src.phase3_9.pylovo_to_pandapower",
        "thresholds": {
            "v_min_pu": V_MIN_HARD_PU,
            "v_max_pu": V_MAX_HARD_PU,
            "line_loading_percent": MAX_LINE_LOADING_PERCENT,
            "trafo_loading_percent": MAX_TRAFO_LOADING_PERCENT,
        },
        "candidate_count": int(len(results)),
        "quarantined_skipped_count": sum(1 for item in decisions if item["decision"] == "quarantine_unusable"),
        "converged_count": int(results["pf_converged"].fillna(False).astype(bool).sum()) if not results.empty else 0,
        "topology_qa_pass_count": int(topology_qa.get("topology_qa_pass_count", 0)),
        "pf_threshold_pass_count": int(results["pf_threshold_pass"].fillna(False).astype(bool).sum()) if not results.empty else 0,
        "v_min_pu": finite_float(results["v_min_pu"].min(), None) if not results.empty else None,
        "v_max_pu": finite_float(results["v_max_pu"].max(), None) if not results.empty else None,
        "max_line_loading_percent": finite_float(results["line_loading_max_percent"].max(), None) if not results.empty else None,
        "max_trafo_loading_percent": finite_float(results["trafo_loading_max_percent"].max(), None) if not results.empty else None,
        "failure_reasons": results["failure_reason"].fillna("").value_counts().to_dict() if not results.empty else {},
        "records": records,
    }
    write_json(V3_PF_JSON, report)
    V3_PF_MD.write_text(render_base_pf_md(report), encoding="utf-8")


def write_v3_classification_reports(classification: dict[str, Any]) -> None:
    write_json(V3_CLASSIFICATION_JSON, classification)
    V3_CLASSIFICATION_MD.write_text(render_classification_md(classification), encoding="utf-8")


def qa_pass_map(report: dict[str, Any]) -> dict[str, bool]:
    return {str(item["topology_candidate_id"]): bool(item.get("topology_qa_pass")) for item in report.get("areas", [])}


def edge_length_m(edge: pd.Series | dict[str, Any]) -> float:
    value = finite_float(edge.get("geometry_length_m"), math.nan)
    if math.isfinite(value) and value > 0:
        return value
    return finite_float(edge.get("length_km"), 0.0) * 1000.0


def required_current_ka(p_kw: Any, q_kvar: Any) -> float:
    p = finite_float(p_kw, 0.0)
    q = finite_float(q_kvar, 0.0)
    kva = math.hypot(p, q)
    return kva / (math.sqrt(3.0) * LV_NOMINAL_KV * 1000.0) if kva > 0 else 0.0


def ampacity_margin(max_i_ka: Any, required_i_ka: Any) -> float | None:
    max_i = finite_float(max_i_ka, math.nan)
    required = finite_float(required_i_ka, math.nan)
    if not math.isfinite(max_i) or not math.isfinite(required):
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
    r = finite_float(edge.get("r_ohm_per_km"), 0.0)
    x = finite_float(edge.get("x_ohm_per_km"), 0.0)
    return math.sqrt(3.0) * required_ka * length_km * ((r * cos_phi) + (x * sin_phi)) / LV_NOMINAL_KV


def service_connector_class(length_m: float, p_kw: float, margin: float | None) -> str:
    if length_m > 100.0:
        return "long_service_pcc_review_required"
    if margin is not None and margin < -0.05:
        return "service_connector_sizing_review_required"
    if p_kw <= 0:
        return "service_connector_load_mapping_review_required"
    return "standard_synthetic_service_pcc"


def append_reason(value: Any, reason: str) -> str:
    parts = [part for part in str(value or "").split(";") if part]
    parts.extend(part for part in reason.split(";") if part)
    return ";".join(dict.fromkeys(parts))


def missing_text(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value) == ""


def finite_float(value: Any, default: float | None = 0.0) -> float | None:
    try:
        if value is None or pd.isna(value):
            return default
        result = float(value)
    except Exception:
        return default
    return result if math.isfinite(result) else default


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding="utf-8")


def source_file_map(input_paths: dict[str, Path | None]) -> dict[str, str | None]:
    return {key: str(path.relative_to(REPO_ROOT)) if path else None for key, path in input_paths.items()}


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
            return str(value)
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def render_topology_qa_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 Topology QA Report",
        "",
        f"- Snapshot: `{report.get('snapshot_id', V3_SNAPSHOT_ID)}`",
        f"- Candidate count: {report.get('candidate_count', 0)}",
        f"- Topology QA pass: {report.get('topology_qa_pass_count', 0)}/{report.get('candidate_count', 0)}",
        f"- Failed checks: {report.get('failed_check_count', 0)}",
        f"- Warning checks: {report.get('warning_check_count', 0)}",
        f"- Mixed-voltage line/service edges: {report.get('mixed_voltage_line_or_service_count', 0)}",
        f"- Connector metadata missing rows: {report.get('connector_metadata_missing_count', 0)}",
        "",
        "## Acceptance Checks",
        "",
    ]
    for key, value in report.get("v3_acceptance_checks", {}).items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Area Summary", "", "| Area | QA pass | Loads | Public EV | Failed checks |", "|---|---:|---:|---:|---|"])
    for area in report.get("areas", []):
        lines.append(
            f"| `{area['secondary_area_id']}` | {area.get('topology_qa_pass')} | {area.get('load_bus_count')} | {area.get('public_ev_count')} | `{', '.join(area.get('failed_check_ids', []))}` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_base_pf_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 Base Powerflow Report",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Candidates run: {report['candidate_count']}",
        f"- Quarantined skipped: {report['quarantined_skipped_count']}",
        f"- Converged: {report['converged_count']}/{report['candidate_count']}",
        f"- PF threshold pass: {report['pf_threshold_pass_count']}/{report['candidate_count']}",
        f"- v_min_pu: {fmt(report.get('v_min_pu'), 6)}",
        f"- v_max_pu: {fmt(report.get('v_max_pu'), 6)}",
        f"- max line loading percent: {fmt(report.get('max_line_loading_percent'), 2)}",
        f"- max transformer loading percent: {fmt(report.get('max_trafo_loading_percent'), 2)}",
        "",
        "## Failure Reasons",
        "",
    ]
    for reason, count in report.get("failure_reasons", {}).items():
        lines.append(f"- `{reason or 'none'}`: {count}")
    lines.extend(["", "## Candidate Results", "", "| Area | Converged | v_min | v_max | Line max % | Trafo max % | Critical element | Status |", "|---|---:|---:|---:|---:|---:|---|---|"])
    for row in report["records"]:
        lines.append(
            "| {area} | {conv} | {vmin} | {vmax} | {line} | {trafo} | `{crit}` | `{status}` |".format(
                area=row["secondary_area_id"],
                conv=row.get("pf_converged"),
                vmin=fmt(row.get("v_min_pu"), 6),
                vmax=fmt(row.get("v_max_pu"), 6),
                line=fmt(row.get("max_line_loading_percent"), 2),
                trafo=fmt(row.get("max_trafo_loading_percent"), 2),
                crit=row.get("critical_element_id") or "",
                status=row.get("pf_status") or "",
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_classification_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 Violation Classification",
        "",
        f"- Verdict: `{report['verdict']}`",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Candidate count: {report['summary']['candidate_count']}",
        f"- Label-valid for PF: {report['summary']['label_valid_for_pf_count']}",
        f"- Label-valid for GNN: {report['summary']['label_valid_for_gnn_count']}",
        "",
        "## Class Counts",
        "",
    ]
    for klass, count in report["summary"]["candidate_class_counts"].items():
        lines.append(f"- `{klass}`: {count}")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Area Classes", "", "| Area | Class | PF label | GNN label | Repaired | Failure |", "|---|---|---:|---:|---:|---|"])
    for row in report["records"]:
        lines.append(
            f"| `{row['area_functional_location']}` | `{row['candidate_class']}` | {row['label_valid_for_pf']} | {row['label_valid_for_gnn']} | {row['repaired_connector_flag']} | `{row['failure_reason']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def fmt(value: Any, digits: int) -> str:
    numeric = finite_float(value, None)
    if numeric is None:
        return ""
    return f"{numeric:.{digits}f}"


if __name__ == "__main__":
    main()
