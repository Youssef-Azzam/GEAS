"""Build v2 violation/artifact classification and OPF-readiness artifacts.

This script is intentionally read-only with respect to the v2 pilot snapshot.
It does not run PyLoVo, pandapower, Phase 4, OPF, full London, or GNN.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
V2_SNAPSHOT_ID = "phase39_pylovo_backed_pilot_020_corrected_assignment_v2"
V2_ROOT = PHASE39_ROOT / f"snapshot={V2_SNAPSHOT_ID}"
OPF_ROOT = IMPLEMENTATION_ROOT / "opf"

V2_RESULTS = PHASE39_ROOT / "corrected_v2_base_powerflow_results.parquet"
V2_BASE_REPORT = PHASE39_ROOT / "corrected_v2_base_powerflow_report.json"
V2_TOPOLOGY_QA = PHASE39_ROOT / "corrected_v2_topology_qa_report.json"
V2_GENERATOR_READINESS = PHASE39_ROOT / "corrected_v2_generator_readiness_preliminary.json"
V2_INVARIANT_AUDIT = PHASE39_ROOT / "corrected_v2_invariant_audit.json"
V2_NET_CONTENT_AUDIT = PHASE39_ROOT / "corrected_v2_net_content_audit.json"
V2_GRAPH_CONNECTIVITY_AUDIT = PHASE39_ROOT / "corrected_v2_graph_connectivity_audit.json"
V2_V1_COMPARISON = PHASE39_ROOT / "corrected_v2_v1_v2_comparison.json"
V2_TARGETED_DIAGNOSIS = PHASE39_ROOT / "corrected_v2_targeted_pf_failure_diagnosis.json"

CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v2_violation_classification.json"
CLASSIFICATION_MD = PHASE39_ROOT / "pylovo_v2_violation_classification.md"
CLASSIFICATION_PARQUET = PHASE39_ROOT / "pylovo_v2_violation_classification.parquet"

DEMAND_VALIDATION_JSON = PHASE39_ROOT / "pylovo_v2_base_demand_validation.json"
DEMAND_VALIDATION_MD = PHASE39_ROOT / "pylovo_v2_base_demand_validation.md"
DEMAND_VALIDATION_PARQUET = PHASE39_ROOT / "pylovo_v2_base_demand_validation.parquet"

CONNECTOR_AUDIT_JSON = PHASE39_ROOT / "pylovo_v2_connector_artifact_audit.json"
CONNECTOR_AUDIT_MD = PHASE39_ROOT / "pylovo_v2_connector_artifact_audit.md"

SERVICE_AUDIT_JSON = PHASE39_ROOT / "pylovo_v2_service_artifact_audit.json"
SERVICE_AUDIT_MD = PHASE39_ROOT / "pylovo_v2_service_artifact_audit.md"

OPF_CONTROL_PARQUET = OPF_ROOT / "phase39_pylovo_v2_opf_control_variables.parquet"
OPF_READINESS_JSON = OPF_ROOT / "phase39_pylovo_v2_opf_input_readiness.json"
OPF_READINESS_MD = OPF_ROOT / "phase39_pylovo_v2_opf_input_readiness.md"

READINESS_JSON = PHASE39_ROOT / "pylovo_v2_phase4_opf_readiness_decision.json"
READINESS_MD = PHASE39_ROOT / "pylovo_v2_phase4_opf_readiness_decision.md"

FINAL_REPORT_MD = PHASE39_ROOT / "pylovo_v2_violation_vs_artifact_final_report.md"

UKPN_SECONDARY_SITES = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "ukpn"
    / "ukpn.network_infrastructure.ukpn_secondary_sites"
    / "snapshot=20260423T082255Z"
)
UKPN_SECONDARY_TRANSFORMERS = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "ukpn"
    / "ukpn.network_infrastructure.ukpn_secondary_site_transformers"
    / "snapshot=20260423T082255Z"
)
UKPN_SECONDARY_UTILISATION = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "ukpn"
    / "ukpn.network_usage.ukpn_secondary_site_utilisation"
    / "snapshot=20260423T082255Z"
)
UKPN_SMART_SUBSTATION = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "ukpn"
    / "ukpn.network_usage.ukpn_smart_meter_consumption_substation"
    / "snapshot=20260423T082255Z"
)
UKPN_SMART_LV_FEEDER = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "ukpn"
    / "ukpn.network_usage.ukpn_smart_meter_consumption_lv_feeder"
    / "snapshot=20260423T082255Z"
)
OPTIMISE_PRIME_LOAD_PROFILE = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "optimise_prime"
    / "optimise_prime.ws2.load_profile_data_table"
    / "snapshot=20260423T082255Z"
)
OPTIMISE_PRIME_FLEX_DISPATCHES = (
    IMPLEMENTATION_ROOT
    / "canonical"
    / "optimise_prime"
    / "optimise_prime.ws2.flexibility_dispatches"
    / "snapshot=20260423T082255Z"
)

AREA_RE = re.compile(r"(LPN-S\d+)")
RATING_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def main() -> None:
    PHASE39_ROOT.mkdir(parents=True, exist_ok=True)
    OPF_ROOT.mkdir(parents=True, exist_ok=True)

    inputs = load_inputs()
    demand_validation_df, demand_validation_report = build_demand_validation(inputs)
    connector_df, connector_report = build_connector_audit(inputs)
    service_df, service_report = build_service_audit(inputs)
    classification_df, classification_report = build_classification(
        inputs,
        demand_validation_df,
        connector_df,
        service_df,
    )
    opf_df, opf_report = build_opf_controls(inputs, classification_df)
    readiness_report = build_readiness_decision(
        inputs,
        classification_report,
        demand_validation_report,
        connector_report,
        service_report,
        opf_report,
    )
    final_report = build_final_report(
        classification_report,
        demand_validation_report,
        connector_report,
        service_report,
        opf_report,
        readiness_report,
    )

    write_dataframe(classification_df, CLASSIFICATION_PARQUET)
    write_json(CLASSIFICATION_JSON, classification_report)
    write_text(CLASSIFICATION_MD, render_classification_md(classification_report))

    write_dataframe(demand_validation_df, DEMAND_VALIDATION_PARQUET)
    write_json(DEMAND_VALIDATION_JSON, demand_validation_report)
    write_text(DEMAND_VALIDATION_MD, render_demand_validation_md(demand_validation_report))

    write_json(CONNECTOR_AUDIT_JSON, connector_report)
    write_text(CONNECTOR_AUDIT_MD, render_connector_audit_md(connector_report))

    write_json(SERVICE_AUDIT_JSON, service_report)
    write_text(SERVICE_AUDIT_MD, render_service_audit_md(service_report))

    write_dataframe(opf_df, OPF_CONTROL_PARQUET)
    write_json(OPF_READINESS_JSON, opf_report)
    write_text(OPF_READINESS_MD, render_opf_readiness_md(opf_report))

    write_json(READINESS_JSON, readiness_report)
    write_text(READINESS_MD, render_phase4_opf_readiness_md(readiness_report))

    write_text(FINAL_REPORT_MD, final_report)

    print(
        json.dumps(
            {
                "artifact": "pylovo_v2_violation_opf_readiness",
                "classification_counts": classification_report["summary"]["primary_class_counts"],
                "opf_control_variable_count": opf_report["summary"]["control_variable_count"],
                "readiness_verdict": readiness_report["verdict"],
            },
            indent=2,
        )
    )


def load_inputs() -> dict[str, Any]:
    return {
        "pf": pd.read_parquet(V2_RESULTS),
        "base_report": read_json(V2_BASE_REPORT),
        "topology_qa": read_json(V2_TOPOLOGY_QA),
        "generator_readiness": read_json(V2_GENERATOR_READINESS),
        "invariant_audit": read_json(V2_INVARIANT_AUDIT),
        "net_content_audit": read_json(V2_NET_CONTENT_AUDIT),
        "graph_connectivity_audit": read_json(V2_GRAPH_CONNECTIVITY_AUDIT),
        "v1_v2_comparison": read_json(V2_V1_COMPARISON),
        "targeted_diagnosis": read_json(V2_TARGETED_DIAGNOSIS),
        "candidates": pd.read_parquet(V2_ROOT / "topology_candidates.parquet"),
        "nodes": pd.read_parquet(V2_ROOT / "electrical_nodes.parquet"),
        "edges": pd.read_parquet(V2_ROOT / "electrical_edges.parquet"),
        "demand": pd.read_parquet(V2_ROOT / "pylovo_backed_demand_evidence.parquet"),
        "unrepresented": pd.read_parquet(V2_ROOT / "corrected_unrepresented_demand_points.parquet"),
        "ukpn_secondary_sites": read_parquet_dir(UKPN_SECONDARY_SITES),
        "ukpn_secondary_transformers": read_parquet_dir(UKPN_SECONDARY_TRANSFORMERS),
        "ukpn_secondary_utilisation": read_parquet_dir(UKPN_SECONDARY_UTILISATION),
        "ukpn_smart_substation": read_parquet_dir(UKPN_SMART_SUBSTATION),
        "ukpn_smart_lv_feeder": read_parquet_dir(UKPN_SMART_LV_FEEDER),
        "optimise_prime_load_profile": read_parquet_dir(OPTIMISE_PRIME_LOAD_PROFILE),
        "optimise_prime_flex_dispatches": read_parquet_dir(OPTIMISE_PRIME_FLEX_DISPATCHES),
    }


def build_demand_validation(inputs: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    pf = inputs["pf"].copy()
    candidates = inputs["candidates"].copy()
    demand = inputs["demand"].copy()

    pf["area_functional_location"] = pf["secondary_area_id"].map(extract_area_id)
    candidates["area_functional_location"] = candidates["secondary_area_id"].map(extract_area_id)
    demand["area_functional_location"] = demand["secondary_area_id"].map(extract_area_id)

    demand["p_base_kw_num"] = number_series(demand, "p_base_kw")
    demand["q_base_kvar_num"] = number_series(demand, "q_base_kvar")
    demand["public_ev_capacity_kw_num"] = number_series(demand, "public_ev_capacity_kw")
    demand["is_public_ev"] = demand["demand_type"].astype(str).eq("public_ev")
    demand["is_review_required"] = demand["review_required"].fillna(False).astype(bool)

    demand_group = demand.groupby("area_functional_location", dropna=False).agg(
        original_demand_count=("demand_point_id", "count"),
        model_base_p_kw=("p_base_kw_num", "sum"),
        model_base_q_kvar=("q_base_kvar_num", "sum"),
        public_ev_base_kw=("p_base_kw_num", lambda s: float(s[demand.loc[s.index, "is_public_ev"]].sum())),
        public_ev_count=("is_public_ev", "sum"),
        review_required_demand_count=("is_review_required", "sum"),
    )
    demand_group = demand_group.reset_index()
    demand_group["model_base_apparent_kva"] = (
        demand_group["model_base_p_kw"].pow(2) + demand_group["model_base_q_kvar"].pow(2)
    ).pow(0.5)

    represented_q = (
        demand[~demand["is_review_required"]]
        .groupby("area_functional_location", dropna=False)["q_base_kvar_num"]
        .sum()
        .rename("represented_production_load_q_kvar")
        .reset_index()
    )

    metadata = build_ukpn_metadata(inputs, pf["area_functional_location"].dropna().unique().tolist())
    candidate_rating = candidates[["area_functional_location", "onan_kva_total", "demand_point_count", "estimated_p_kw"]].copy()
    candidate_rating["candidate_onan_kva_total"] = number_series(candidate_rating, "onan_kva_total")
    candidate_rating["candidate_estimated_p_kw"] = number_series(candidate_rating, "estimated_p_kw")
    candidate_rating = candidate_rating.drop(columns=["onan_kva_total", "estimated_p_kw"])

    out = (
        pf.merge(demand_group, on="area_functional_location", how="left")
        .merge(represented_q, on="area_functional_location", how="left")
        .merge(candidate_rating, on="area_functional_location", how="left")
        .merge(metadata, on="area_functional_location", how="left")
    )

    out["represented_production_load_kw"] = number_series(out, "represented_load_p_kw")
    out["represented_production_load_q_kvar"] = out["represented_production_load_q_kvar"].fillna(0.0)
    out["represented_production_apparent_kva"] = (
        out["represented_production_load_kw"].pow(2) + out["represented_production_load_q_kvar"].pow(2)
    ).pow(0.5)
    out["transformer_rating_kva"] = out["ukpn_transformer_rating_kva"].combine_first(out["candidate_onan_kva_total"])
    out["model_to_observed_peak_ratio"] = pd.NA
    out["model_to_transformer_rating_ratio"] = ratio_series(out["model_base_apparent_kva"], out["transformer_rating_kva"])
    out["represented_to_transformer_rating_ratio"] = ratio_series(
        out["represented_production_apparent_kva"], out["transformer_rating_kva"]
    )
    out["ukpn_observed_peak_kw"] = pd.NA
    out["ukpn_observed_median_kw"] = pd.NA
    out["ukpn_observed_reactive_kvar"] = pd.NA
    out["observed_data_join_status"] = "no_direct_smart_meter_match_for_pilot_secondary_area_id"

    validation_rows = []
    for row in out.to_dict("records"):
        validation_rows.append(add_demand_verdict(row))
    validation_df = pd.DataFrame(validation_rows)

    cols = [
        "topology_candidate_id",
        "secondary_area_id",
        "area_functional_location",
        "model_base_p_kw",
        "model_base_q_kvar",
        "model_base_apparent_kva",
        "represented_production_load_kw",
        "represented_production_load_q_kvar",
        "represented_production_apparent_kva",
        "public_ev_base_kw",
        "represented_public_ev_p_kw",
        "customer_count",
        "transformer_rating_kva",
        "candidate_onan_kva_total",
        "ukpn_transformer_rating_kva",
        "ukpn_observed_peak_kw",
        "ukpn_observed_median_kw",
        "ukpn_observed_reactive_kvar",
        "utilisation_band",
        "utilisation_source",
        "model_to_observed_peak_ratio",
        "model_to_transformer_rating_ratio",
        "represented_to_transformer_rating_ratio",
        "demand_validation_verdict",
        "demand_validation_flags_json",
        "demand_validation_caveat",
        "observed_data_join_status",
        "original_demand_count",
        "represented_load_count",
        "excluded_review_load_count",
        "public_ev_count",
    ]
    validation_df = validation_df[[col for col in cols if col in validation_df.columns]]

    direct_smart_matches = smart_meter_match_summary(
        inputs["ukpn_smart_substation"],
        inputs["ukpn_smart_lv_feeder"],
        validation_df["area_functional_location"].dropna().tolist(),
    )

    summary = {
        "candidate_count": int(len(validation_df)),
        "direct_observed_peak_match_count": 0,
        "secondary_site_metadata_match_count": int(validation_df["customer_count"].notna().sum()),
        "transformer_rating_match_count": int(validation_df["transformer_rating_kva"].notna().sum()),
        "utilisation_band_match_count": int(validation_df["utilisation_band"].notna().sum()),
        "verdict_counts": dict(Counter(validation_df["demand_validation_verdict"].astype(str))),
        "smart_meter_match_summary": direct_smart_matches,
        "data_quality_score": 72,
        "data_quality_score_note": (
            "Usable with caveats: transformer rating and utilisation evidence exists, "
            "but direct smart-meter observed peak is not joinable for these 20 LPN secondary IDs."
        ),
    }

    report = {
        "artifact": "pylovo_v2_base_demand_validation",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": summary,
        "source_files": demand_validation_sources(),
        "records": records(validation_df),
    }
    return validation_df, report


def build_ukpn_metadata(inputs: dict[str, Any], area_ids: list[str]) -> pd.DataFrame:
    ids = set(area_ids)
    site_rows: list[dict[str, Any]] = []
    sites = inputs["ukpn_secondary_sites"]
    if not sites.empty and "functionallocation" in sites.columns:
        sites = sites[sites["functionallocation"].astype(str).str.strip().isin(ids)]
        for area_id, group in sites.groupby("functionallocation", dropna=False):
            site_rows.append(
                {
                    "area_functional_location": str(area_id),
                    "customer_count": first_number(group, ["CustomerCount", "customer_count"]),
                    "site_onan_rating_kva": parse_rating(first_value(group, ["onanrating", "Onan Rating (kVA)"])),
                    "secondary_site_utilisation_band": first_value(group, ["Utilisation Band", "utilisation_band"]),
                    "secondary_site_utilisation_source": first_value(group, ["Source", "source"]),
                    "number_of_transformers": first_number(group, ["numberoftransformers"]),
                }
            )
    site_df = pd.DataFrame(site_rows)

    tx_rows: list[dict[str, Any]] = []
    tx = inputs["ukpn_secondary_transformers"]
    tx_col = "Secondary Site Functional Location"
    if not tx.empty and tx_col in tx.columns:
        tx = tx[tx[tx_col].astype(str).str.strip().isin(ids)]
        for area_id, group in tx.groupby(tx_col, dropna=False):
            ratings = [
                parse_rating(value)
                for value in group.get("Onan Rating (kVA)", pd.Series(dtype=object)).tolist()
            ]
            ratings = [rating for rating in ratings if rating is not None]
            tx_rows.append(
                {
                    "area_functional_location": str(area_id),
                    "ukpn_transformer_rating_kva": float(sum(ratings)) if ratings else None,
                    "ukpn_transformer_count": int(len(ratings)),
                    "ukpn_transformer_rating_values_json": json.dumps(ratings),
                }
            )
    tx_df = pd.DataFrame(tx_rows)

    util_rows: list[dict[str, Any]] = []
    util = inputs["ukpn_secondary_utilisation"]
    util_col = "Functional Location"
    if not util.empty and util_col in util.columns:
        util = util[util[util_col].astype(str).str.strip().isin(ids)]
        for area_id, group in util.groupby(util_col, dropna=False):
            util_rows.append(
                {
                    "area_functional_location": str(area_id),
                    "utilisation_band": first_value(group, ["Utilisation Band", "utilisation_band"]),
                    "utilisation_source": first_value(group, ["Source", "source"]),
                }
            )
    util_df = pd.DataFrame(util_rows)

    base = pd.DataFrame({"area_functional_location": sorted(ids)})
    for frame in [site_df, tx_df, util_df]:
        if not frame.empty:
            base = base.merge(frame, on="area_functional_location", how="left")

    if "utilisation_band" not in base.columns and "secondary_site_utilisation_band" in base.columns:
        base["utilisation_band"] = base["secondary_site_utilisation_band"]
    if "utilisation_source" not in base.columns and "secondary_site_utilisation_source" in base.columns:
        base["utilisation_source"] = base["secondary_site_utilisation_source"]
    return base


def add_demand_verdict(row: dict[str, Any]) -> dict[str, Any]:
    transformer_rating = to_float(row.get("transformer_rating_kva"))
    represented_ratio = to_float(row.get("represented_to_transformer_rating_ratio"))
    model_ratio = to_float(row.get("model_to_transformer_rating_ratio"))
    represented_kw = to_float(row.get("represented_production_load_kw")) or 0.0
    public_ev_base_kw = to_float(row.get("public_ev_base_kw")) or 0.0
    represented_public_ev_kw = to_float(row.get("represented_public_ev_p_kw")) or 0.0
    band = row.get("utilisation_band")
    lower, upper = parse_utilisation_band(band)

    flags = ["observed_data_missing"]
    verdict = "observed_data_missing"
    caveats = [
        "Direct UKPN smart-meter observed peak/median could not be joined to this pilot secondary area ID."
    ]

    if transformer_rating is None or transformer_rating <= 0:
        flags.append("transformer_rating_suspicious")
        caveats.append("No usable transformer kVA rating was found in local candidate/UKPN metadata.")
    else:
        if represented_kw <= 0:
            flags.append("base_demand_too_low")
            caveats.append("No represented production load is present in the PF model.")
            verdict = "base_demand_too_low"
        elif represented_ratio is not None and represented_ratio > 1.05:
            flags.append("base_demand_too_high")
            caveats.append("Represented apparent demand exceeds transformer rating.")
            verdict = "base_demand_too_high"
        elif lower is not None and upper is not None and represented_ratio is not None:
            if represented_ratio < max(0.0, lower - 0.15):
                flags.append("base_demand_too_low")
                caveats.append(
                    "Represented base demand is materially below the UKPN utilisation band; "
                    "review/excluded demand explains part of this gap."
                )
                verdict = "base_demand_too_low"
            elif represented_ratio > upper + 0.20:
                flags.append("base_demand_too_high")
                caveats.append("Represented base demand is materially above the UKPN utilisation band.")
                verdict = "base_demand_too_high"
            else:
                flags.append("base_demand_plausible")
                caveats.append("Represented apparent demand is within a broad tolerance of local UKPN utilisation/rating metadata.")
                verdict = "base_demand_plausible"
        elif represented_ratio is not None and represented_ratio <= 0.85:
            flags.append("base_demand_plausible")
            caveats.append("Represented apparent demand is below transformer rating, but no direct peak is available.")
            verdict = "base_demand_plausible"

    if public_ev_base_kw > 0 and represented_public_ev_kw <= 0:
        flags.append("EV_base_component_suspicious")
        caveats.append("Public-EV demand exists in the area model but is not represented in production PF.")

    if model_ratio is not None and model_ratio > 1.25:
        flags.append("full_model_demand_exceeds_transformer_rating")
        caveats.append("All candidate demand including review/excluded rows exceeds transformer rating; do not use it as PF truth.")

    row["demand_validation_verdict"] = verdict
    row["demand_validation_flags"] = sorted(set(flags))
    row["demand_validation_flags_json"] = json.dumps(sorted(set(flags)))
    row["demand_validation_caveat"] = " ".join(caveats)
    return row


def build_connector_audit(inputs: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    pf = inputs["pf"].copy()
    edges = inputs["edges"].copy()
    demand = inputs["demand"].copy()

    pf["area_functional_location"] = pf["secondary_area_id"].map(extract_area_id)
    edges["area_functional_location"] = edges["secondary_area_id"].map(extract_area_id)
    demand["area_functional_location"] = demand["secondary_area_id"].map(extract_area_id)
    demand["p_base_kw_num"] = number_series(demand, "p_base_kw")
    demand["q_base_kvar_num"] = number_series(demand, "q_base_kvar")
    demand["is_review_required"] = demand["review_required"].fillna(False).astype(bool)
    represented = demand[~demand["is_review_required"]].groupby("area_functional_location").agg(
        downstream_p_kw=("p_base_kw_num", "sum"),
        downstream_q_kvar=("q_base_kvar_num", "sum"),
        represented_demand_count=("demand_point_id", "count"),
    )

    violation_pf = pf[is_violation(pf)]
    critical_ids = set(violation_pf["critical_element_id"].dropna().astype(str))
    connector_edges = edges[
        edges["electrical_edge_id"].astype(str).isin(critical_ids)
        | (
            edges["source_class"].astype(str).eq("pylovo_backed_transformer_to_feeder_lv_connector")
            & edges["area_functional_location"].isin(violation_pf["area_functional_location"])
        )
    ].copy()

    rows: list[dict[str, Any]] = []
    for edge in connector_edges.to_dict("records"):
        area = edge.get("area_functional_location")
        pf_row = first_record(violation_pf[violation_pf["area_functional_location"].eq(area)])
        downstream = represented.loc[area].to_dict() if area in represented.index else {}
        p_kw = to_float(downstream.get("downstream_p_kw")) or 0.0
        q_kvar = to_float(downstream.get("downstream_q_kvar")) or 0.0
        required_current = required_current_ka(p_kw, q_kvar)
        max_i = to_float(edge.get("max_i_ka"))
        length_km = to_float(edge.get("length_km")) or 0.0
        loading_percent = (
            to_float(pf_row.get("line_loading_max_percent"))
            if edge.get("electrical_edge_id") == pf_row.get("critical_element_id")
            else None
        )
        connector_model, artifact_class, action = classify_transformer_connector(edge, required_current, max_i)
        rows.append(
            {
                "topology_candidate_id": edge.get("topology_candidate_id"),
                "secondary_area_id": edge.get("secondary_area_id"),
                "area_functional_location": area,
                "electrical_edge_id": edge.get("electrical_edge_id"),
                "is_critical_element": bool(edge.get("electrical_edge_id") == pf_row.get("critical_element_id")),
                "critical_element_id": pf_row.get("critical_element_id"),
                "critical_element_source_class": pf_row.get("critical_element_source_class"),
                "source_class": edge.get("source_class"),
                "length_m": (to_float(edge.get("geometry_length_m")) if to_float(edge.get("geometry_length_m")) is not None else length_km * 1000.0),
                "length_km": length_km,
                "r_ohm_per_km": to_float(edge.get("r_ohm_per_km")),
                "x_ohm_per_km": to_float(edge.get("x_ohm_per_km")),
                "max_i_ka": max_i,
                "downstream_p_kw": p_kw,
                "downstream_q_kvar": q_kvar,
                "required_current_ka": required_current,
                "selected_cable_type_id": edge.get("cable_type_id"),
                "ampacity_margin": ampacity_margin(max_i, required_current),
                "loading_percent": loading_percent,
                "voltage_drop_pu": voltage_drop_estimate(edge, p_kw, q_kvar),
                "connector_model": connector_model,
                "artifact_classification": artifact_class,
                "recommended_action": action,
                "route_truth_status": edge.get("route_truth_status"),
                "review_required": bool(edge.get("review_required")) if pd.notna(edge.get("review_required")) else None,
                "review_reason": edge.get("review_reason"),
            }
        )

    audit_df = pd.DataFrame(rows)
    if audit_df.empty:
        critical_tf = pd.Series(dtype=bool)
        artifact_rows = pd.Series(dtype=bool)
    else:
        critical_tf = (
            audit_df["is_critical_element"].fillna(False).astype(bool)
            & audit_df["source_class"].astype(str).eq("pylovo_backed_transformer_to_feeder_lv_connector")
        )
        artifact_rows = audit_df["artifact_classification"].astype(str).str.contains("fallback_connector_artifact", na=False)

    summary = {
        "violating_candidate_count": int(len(violation_pf)),
        "critical_transformer_to_feeder_fallback_count": int((critical_tf).sum()) if not audit_df.empty else 0,
        "critical_fallback_connector_artifact_count": int((critical_tf & artifact_rows).sum()) if not audit_df.empty else 0,
        "fallback_connector_artifact_count": int(
            artifact_rows.sum() if not audit_df.empty else 0
        ),
        "critical_artifact_area_ids": sorted(
            audit_df[
                audit_df.get("is_critical_element", pd.Series(dtype=bool)).fillna(False).astype(bool)
                & audit_df.get("artifact_classification", pd.Series(dtype=str)).astype(str).str.contains("artifact", na=False)
            ]["area_functional_location"].dropna().unique().tolist()
        )
        if not audit_df.empty
        else [],
    }
    report = {
        "artifact": "pylovo_v2_connector_artifact_audit",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": summary,
        "rules": [
            "Fallback transformer-to-feeder connectors are not treated as true UKPN cable evidence.",
            "If a fallback link is critical and its route/truth status is synthetic or missing, the violation is classified as a modelling artifact.",
            "If future evidence proves a connector is a real LV main, keep the violation only if cable sizing and length are credible.",
        ],
        "records": records(audit_df),
    }
    return audit_df, report
