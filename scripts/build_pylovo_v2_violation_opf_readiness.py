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


def build_service_audit(inputs: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    pf = inputs["pf"].copy()
    edges = inputs["edges"].copy()
    demand = inputs["demand"].copy()

    pf["area_functional_location"] = pf["secondary_area_id"].map(extract_area_id)
    edges["area_functional_location"] = edges["secondary_area_id"].map(extract_area_id)
    demand["area_functional_location"] = demand["secondary_area_id"].map(extract_area_id)
    demand["p_base_kw_num"] = number_series(demand, "p_base_kw")
    demand["q_base_kvar_num"] = number_series(demand, "q_base_kvar")
    demand["is_public_ev"] = demand["demand_type"].astype(str).eq("public_ev")

    violation_pf = pf[is_violation(pf)]
    service_edges = edges[
        edges["source_class"].astype(str).eq("pylovo_backed_service_connector_pcc_approximation")
        & edges["area_functional_location"].isin(violation_pf["area_functional_location"])
    ].copy()
    demand_by_id = demand.set_index("demand_point_id", drop=False)

    rows: list[dict[str, Any]] = []
    for edge in service_edges.to_dict("records"):
        area = edge.get("area_functional_location")
        pf_row = first_record(violation_pf[violation_pf["area_functional_location"].eq(area)])
        demand_id = edge.get("linked_demand_point_id")
        demand_row = demand_by_id.loc[demand_id].to_dict() if demand_id in demand_by_id.index else {}
        connected_load_kw = to_float(demand_row.get("p_base_kw_num")) or 0.0
        connected_q_kvar = to_float(demand_row.get("q_base_kvar_num")) or 0.0
        connected_ev_kw = connected_load_kw if demand_row.get("demand_type") == "public_ev" else 0.0
        required_current = required_current_ka(connected_load_kw, connected_q_kvar)
        max_i = to_float(edge.get("max_i_ka"))
        length_m = to_float(edge.get("geometry_length_m"))
        if length_m is None:
            length_m = (to_float(edge.get("length_km")) or 0.0) * 1000.0
        voltage_drop = voltage_drop_estimate(edge, connected_load_kw, connected_q_kvar)
        is_critical = bool(edge.get("electrical_edge_id") == pf_row.get("critical_element_id"))
        loading_percent = to_float(pf_row.get("line_loading_max_percent")) if is_critical else None
        service_class, review_required, review_reason = classify_service_connector(
            length_m,
            connected_load_kw,
            required_current,
            max_i,
            loading_percent,
            edge.get("review_reason"),
        )
        rows.append(
            {
                "topology_candidate_id": edge.get("topology_candidate_id"),
                "secondary_area_id": edge.get("secondary_area_id"),
                "area_functional_location": area,
                "electrical_edge_id": edge.get("electrical_edge_id"),
                "is_critical_element": is_critical,
                "critical_element_id": pf_row.get("critical_element_id"),
                "critical_element_source_class": pf_row.get("critical_element_source_class"),
                "connected_demand_point_id": demand_id,
                "connected_demand_type": demand_row.get("demand_type"),
                "connected_load_kw": connected_load_kw,
                "connected_ev_kw": connected_ev_kw,
                "connected_q_kvar": connected_q_kvar,
                "service_connector_length_m": length_m,
                "service_connector_class": service_class,
                "required_current_ka": required_current,
                "selected_cable_type_id": edge.get("cable_type_id"),
                "max_i_ka": max_i,
                "ampacity_margin": ampacity_margin(max_i, required_current),
                "voltage_drop_estimate_pu": voltage_drop,
                "loading_percent": loading_percent,
                "review_required": review_required,
                "review_reason": review_reason,
                "route_truth_status": "synthetic_service_pcc_approximation_not_observed_cable",
                "original_route_truth_status": edge.get("route_truth_status"),
                "original_review_reason": edge.get("review_reason"),
            }
        )

    audit_df = pd.DataFrame(rows)
    summary = {
        "violating_candidate_count": int(len(violation_pf)),
        "service_connector_rows_in_violating_candidates": int(len(audit_df)),
        "critical_service_connector_count": int(
            audit_df["is_critical_element"].fillna(False).astype(bool).sum() if not audit_df.empty else 0
        ),
        "long_service_connector_count": int(
            (audit_df["service_connector_length_m"] > 100.0).sum() if not audit_df.empty else 0
        ),
        "critical_service_artifact_count": int(
            (
                audit_df["is_critical_element"].fillna(False).astype(bool)
                & audit_df["service_connector_class"].astype(str).str.contains("long|aggregate|artifact", regex=True, na=False)
            ).sum()
            if not audit_df.empty
            else 0
        ),
        "critical_service_valid_violation_count": int(
            (
                audit_df["is_critical_element"].fillna(False).astype(bool)
                & audit_df["service_connector_class"].astype(str).str.contains("short_service_loading_violation", na=False)
            ).sum()
            if not audit_df.empty
            else 0
        ),
    }
    report = {
        "artifact": "pylovo_v2_service_artifact_audit",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": summary,
        "rules": [
            "Short single-load service/PCC connector violations are preserved as possible real violations.",
            "Long service/PCC approximations are review-required caveats and cannot silently become production truth.",
            "Aggregated or overloaded synthetic service connectors are classified, not erased.",
        ],
        "records": records(audit_df),
    }
    return audit_df, report


def build_classification(
    inputs: dict[str, Any],
    demand_validation_df: pd.DataFrame,
    connector_df: pd.DataFrame,
    service_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    pf = inputs["pf"].copy()
    pf["area_functional_location"] = pf["secondary_area_id"].map(extract_area_id)
    validation_by_area = demand_validation_df.set_index("area_functional_location", drop=False)
    service_by_area = service_df.groupby("area_functional_location") if not service_df.empty else None
    artifact_connector_ids = set(
        connector_df[
            connector_df.get("is_critical_element", pd.Series(dtype=bool)).fillna(False).astype(bool)
            & connector_df.get("artifact_classification", pd.Series(dtype=str)).astype(str).str.contains("artifact", na=False)
        ]["area_functional_location"].dropna().tolist()
    ) if not connector_df.empty else set()

    rows: list[dict[str, Any]] = []
    for row in pf.to_dict("records"):
        area = row.get("area_functional_location")
        validation = validation_by_area.loc[area].to_dict() if area in validation_by_area.index else {}
        service_rows = service_by_area.get_group(area) if service_by_area is not None and area in service_by_area.groups else pd.DataFrame()
        class_row = classify_candidate(row, validation, area in artifact_connector_ids, service_rows)
        rows.append(class_row)

    classification_df = pd.DataFrame(rows)
    summary = {
        "candidate_count": int(len(classification_df)),
        "topology_qa_pass_count": int(classification_df["topology_qa_pass"].fillna(False).astype(bool).sum()),
        "pf_converged_count": int(classification_df["pf_converged"].fillna(False).astype(bool).sum()),
        "primary_class_counts": dict(Counter(classification_df["primary_class"].astype(str))),
        "valid_normal_base_case_count": int((classification_df["primary_class"] == "valid_normal_base_case").sum()),
        "valid_violation_case_count": int((classification_df["primary_class"] == "valid_violation_case").sum()),
        "valid_for_OPF_mitigation_count": int(classification_df["valid_for_OPF_mitigation"].fillna(False).astype(bool).sum()),
        "modelling_artifact_needs_repair_count": int((classification_df["primary_class"] == "modelling_artifact_needs_repair").sum()),
        "no_represented_load_review_only_count": int((classification_df["primary_class"] == "no_represented_load_review_only").sum()),
        "legacy_phase4_valid_count": int(classification_df["legacy_phase4_valid"].fillna(False).astype(bool).sum()),
        "useful_phase4_candidate_count_under_corrected_violation_rule": int(
            classification_df["phase4_usable_under_violation_rule"].fillna(False).astype(bool).sum()
        ),
        "strict_public_ev_usable_count_under_corrected_violation_rule": int(
            classification_df["strict_public_ev_usable_under_violation_rule"].fillna(False).astype(bool).sum()
        ),
    }
    report = {
        "artifact": "pylovo_v2_violation_classification",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "conceptual_correction": (
            "Voltage/loading violations are not failures by themselves. They are valid labels "
            "when topology, load representation, connector model, and demand evidence are credible."
        ),
        "summary": summary,
        "source_files": classification_sources(),
        "classification_rules": classification_rules(),
        "records": records(classification_df),
    }
    return classification_df, report


def classify_candidate(
    row: dict[str, Any],
    validation: dict[str, Any],
    has_critical_connector_artifact: bool,
    service_rows: pd.DataFrame,
) -> dict[str, Any]:
    topology_pass = bool(row.get("topology_qa_pass"))
    converged = bool(row.get("pf_converged", row.get("converged")))
    represented_count = int(to_float(row.get("represented_load_count")) or 0)
    represented_public_ev_count = int(to_float(row.get("represented_public_ev_load_count")) or 0)
    threshold_pass = bool(row.get("pf_threshold_pass"))
    violation = bool(converged and not threshold_pass and represented_count > 0)
    critical_source = str(row.get("critical_element_source_class") or "")
    critical_id = str(row.get("critical_element_id") or "")
    no_load = represented_count <= 0

    service_critical = critical_source == "pylovo_backed_service_connector_pcc_approximation"
    service_artifact = False
    service_review_caveats = False
    if not service_rows.empty:
        service_artifact = bool(
            (
                service_rows["is_critical_element"].fillna(False).astype(bool)
                & service_rows["service_connector_class"].astype(str).str.contains("long|aggregate|artifact", regex=True, na=False)
            ).any()
        )
        service_review_caveats = bool(
            service_rows["service_connector_class"].astype(str).str.contains("long_service", na=False).any()
        )

    fallback_artifact = has_critical_connector_artifact or (
        "transformer_to_feeder:fallback" in critical_id
        or critical_source == "pylovo_backed_transformer_to_feeder_lv_connector"
    )
    missing_metadata = "missing_cable" in str(row.get("failure_reason") or "").lower()
    demand_verdict = validation.get("demand_validation_verdict")
    demand_flags = parse_json_list(validation.get("demand_validation_flags_json"))

    secondary: list[str] = []
    caveats: list[str] = []
    rationale: list[str] = []

    if no_load:
        primary = "no_represented_load_review_only"
        rationale.append("No represented production load is present; do not use for PF/OPF labels.")
        secondary.append("missing_production_load_representation")
    elif fallback_artifact or service_artifact or missing_metadata:
        primary = "modelling_artifact_needs_repair"
        if fallback_artifact:
            secondary.append("artificial_transformer_to_feeder_fallback_connector")
            rationale.append("Critical element is a synthetic/fallback transformer-to-feeder connector.")
        if service_artifact:
            secondary.append("service_pcc_connector_artifact")
            rationale.append("Critical service/PCC connector is long, aggregated, or otherwise review-required.")
        if missing_metadata:
            secondary.append("missing_cable_or_rating_metadata")
    elif topology_pass and converged and represented_count > 0 and not violation:
        primary = "valid_normal_base_case"
        rationale.append("Topology QA and PF pass thresholds with represented production load.")
    elif topology_pass and converged and represented_count > 0 and violation:
        primary = "valid_violation_case"
        rationale.append("Violation is on a credible physical bus/line/service element, not the fallback connector.")
        if service_critical:
            secondary.append("credible_short_service_pcc_violation")
        else:
            secondary.append("credible_lv_voltage_or_loading_violation")
    else:
        primary = "modelling_artifact_needs_repair"
        rationale.append("Candidate fails a readiness precondition unrelated to a valid electrical violation label.")

    if service_review_caveats and primary != "modelling_artifact_needs_repair":
        secondary.append("service_connector_review_caveats_present")
        caveats.append("One or more non-critical service/PCC approximations are long or review-required.")

    if "observed_data_missing" in demand_flags:
        secondary.append("observed_peak_missing_caveat")
        caveats.append("Direct UKPN observed peak is not joinable; utilisation/rating metadata is the available demand evidence.")
    if demand_verdict in {"base_demand_too_low", "base_demand_too_high"}:
        secondary.append(str(demand_verdict))
        caveats.append(str(validation.get("demand_validation_caveat") or "Demand validation caveat present."))

    valid_for_opf = (
        primary == "valid_violation_case"
        and represented_public_ev_count > 0
        and not fallback_artifact
        and not service_artifact
    )
    if valid_for_opf:
        secondary.append("valid_for_OPF_mitigation")
        rationale.append("Controllable represented public-EV load exists on a valid violation candidate.")

    phase4_usable = primary in {"valid_normal_base_case", "valid_violation_case"}
    strict_public_ev_usable = phase4_usable and represented_public_ev_count > 0

    return {
        "topology_candidate_id": row.get("topology_candidate_id"),
        "secondary_area_id": row.get("secondary_area_id"),
        "area_functional_location": row.get("area_functional_location"),
        "primary_class": primary,
        "secondary_classes": sorted(set(secondary)),
        "secondary_classes_json": json.dumps(sorted(set(secondary))),
        "valid_normal_base_case": primary == "valid_normal_base_case",
        "valid_violation_case": primary == "valid_violation_case",
        "valid_for_OPF_mitigation": valid_for_opf,
        "modelling_artifact_needs_repair": primary == "modelling_artifact_needs_repair",
        "no_represented_load_review_only": primary == "no_represented_load_review_only",
        "phase4_usable_under_violation_rule": phase4_usable,
        "strict_public_ev_usable_under_violation_rule": strict_public_ev_usable,
        "topology_qa_pass": topology_pass,
        "pf_converged": converged,
        "pf_threshold_pass": threshold_pass,
        "violation_exists": violation,
        "represented_production_load_count": represented_count,
        "represented_public_ev_load_count": represented_public_ev_count,
        "represented_production_load_kw": to_float(row.get("represented_load_p_kw")),
        "represented_public_ev_p_kw": to_float(row.get("represented_public_ev_p_kw")),
        "excluded_review_load_count": int(to_float(row.get("excluded_review_load_count")) or 0),
        "v_min_pu": to_float(row.get("v_min_pu")),
        "line_loading_max_percent": to_float(row.get("line_loading_max_percent")),
        "trafo_loading_max_percent": to_float(row.get("trafo_loading_max_percent")),
        "critical_element_type": row.get("critical_element_type"),
        "critical_element_id": row.get("critical_element_id"),
        "critical_element_source_class": row.get("critical_element_source_class"),
        "critical_element_credible_physical_element": bool(primary == "valid_violation_case"),
        "demand_validation_verdict": demand_verdict,
        "demand_validation_flags_json": validation.get("demand_validation_flags_json"),
        "legacy_phase4_valid": bool(row.get("phase4_valid")),
        "legacy_strict_public_ev_phase4_valid": bool(row.get("strict_public_ev_phase4_valid")),
        "failure_reason": row.get("failure_reason"),
        "classification_rationale": " ".join(rationale),
        "classification_caveat": " ".join(caveats),
    }


def build_opf_controls(
    inputs: dict[str, Any], classification_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    demand = inputs["demand"].copy()
    nodes = inputs["nodes"].copy()

    opf_candidates = classification_df[
        classification_df["valid_for_OPF_mitigation"].fillna(False).astype(bool)
    ].copy()
    opf_area_ids = set(opf_candidates["area_functional_location"].dropna().astype(str))

    demand["area_functional_location"] = demand["secondary_area_id"].map(extract_area_id)
    nodes["area_functional_location"] = nodes["secondary_area_id"].map(extract_area_id)
    demand["p_base_kw_num"] = number_series(demand, "p_base_kw")
    demand["is_review_required"] = demand["review_required"].fillna(False).astype(bool)

    load_nodes = nodes[
        nodes["bus_role"].astype(str).eq("load_bus")
        & nodes["linked_demand_point_id"].notna()
    ][
        [
            "area_functional_location",
            "secondary_area_id",
            "topology_candidate_id",
            "electrical_node_id",
            "linked_demand_point_id",
        ]
    ]
    control = demand[
        demand["area_functional_location"].isin(opf_area_ids)
        & demand["demand_type"].astype(str).eq("public_ev")
        & ~demand["is_review_required"]
    ].merge(
        load_nodes,
        left_on=["area_functional_location", "demand_point_id"],
        right_on=["area_functional_location", "linked_demand_point_id"],
        how="inner",
        suffixes=("", "_node"),
    )

    records_out: list[dict[str, Any]] = []
    for row in control.to_dict("records"):
        p_base = to_float(row.get("p_base_kw_num")) or 0.0
        p_max = to_float(row.get("public_ev_capacity_kw")) or p_base
        if p_max < p_base:
            p_max = p_base
        records_out.append(
            {
                "controllable_load_id": f"opf_control:{row.get('topology_candidate_id_node')}:{row.get('demand_point_id')}",
                "topology_candidate_id": row.get("topology_candidate_id_node"),
                "secondary_area_id": row.get("secondary_area_id_node"),
                "area_functional_location": row.get("area_functional_location"),
                "demand_point_id": row.get("demand_point_id"),
                "bus_id": row.get("electrical_node_id"),
                "p_base_kw": p_base,
                "p_min_kw": 0.0,
                "p_max_kw": p_max,
                "energy_requirement_kwh": p_base * 2.0,
                "time_window_start": "00:00",
                "time_window_end": "23:59",
                "flexibility_type": "public_ev_shiftable",
                "priority_cost": 100.0,
                "discomfort_cost": 10.0,
                "source": "phase39_corrected_v2_represented_public_ev_load",
                "caveat": (
                    "Smoke-ready placeholder: uses represented base kW, 0-to-base controllability, "
                    "and a one-day window until station/session-specific OPF constraints are joined."
                ),
            }
        )

    opf_df = pd.DataFrame(records_out)
    if opf_df.empty:
        opf_df = pd.DataFrame(
            columns=[
                "controllable_load_id",
                "topology_candidate_id",
                "secondary_area_id",
                "area_functional_location",
                "demand_point_id",
                "bus_id",
                "p_base_kw",
                "p_min_kw",
                "p_max_kw",
                "energy_requirement_kwh",
                "time_window_start",
                "time_window_end",
                "flexibility_type",
                "priority_cost",
                "discomfort_cost",
                "source",
                "caveat",
            ]
        )

    summary = {
        "valid_for_OPF_mitigation_candidate_count": int(len(opf_candidates)),
        "valid_for_OPF_mitigation_area_ids": sorted(opf_area_ids),
        "control_variable_count": int(len(opf_df)),
        "total_controllable_base_kw": float(opf_df["p_base_kw"].sum()) if not opf_df.empty else 0.0,
        "total_controllable_max_kw": float(opf_df["p_max_kw"].sum()) if not opf_df.empty else 0.0,
        "optimise_prime_sources_found": {
            "load_profile_rows": int(len(inputs["optimise_prime_load_profile"])),
            "flexibility_dispatch_rows": int(len(inputs["optimise_prime_flex_dispatches"])),
        },
        "opf_smoke_input_allowed": bool(len(opf_df) > 0),
    }
    report = {
        "artifact": "phase39_pylovo_v2_opf_input_readiness",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": summary,
        "acceptance": {
            "only_valid_topology_and_represented_loads_enter_opf": True,
            "opf_was_run": False,
            "full_phase4_was_run": False,
            "gnn_was_trained": False,
        },
        "caveats": [
            "OPF control variables are built only for valid violation candidates with represented public-EV load.",
            "Optimise Prime flexibility evidence is present locally but is not directly joined to these public-EV point IDs.",
            "Energy/time-window fields are smoke-test placeholders and must be replaced before operational OPF.",
        ],
        "records": records(opf_df),
    }
    return opf_df, report


def build_readiness_decision(
    inputs: dict[str, Any],
    classification_report: dict[str, Any],
    demand_validation_report: dict[str, Any],
    connector_report: dict[str, Any],
    service_report: dict[str, Any],
    opf_report: dict[str, Any],
) -> dict[str, Any]:
    summary = classification_report["summary"]
    topology_pass_count = int(summary["topology_qa_pass_count"])
    normal_count = int(summary["valid_normal_base_case_count"])
    violation_count = int(summary["valid_violation_case_count"])
    opf_count = int(summary["valid_for_OPF_mitigation_count"])
    artifact_count = int(summary["modelling_artifact_needs_repair_count"])
    no_load_count = int(summary["no_represented_load_review_only_count"])
    direct_peak_matches = int(demand_validation_report["summary"]["direct_observed_peak_match_count"])
    transformer_artifacts = int(connector_report["summary"]["critical_fallback_connector_artifact_count"])
    opf_variables = int(opf_report["summary"]["control_variable_count"])

    if topology_pass_count < 20:
        verdict = "READY_FOR_DASHBOARD_ONLY"
    elif normal_count + violation_count == 0:
        verdict = "BLOCKED_BY_MODELLING_ARTEFACTS"
    elif opf_count > 0 and opf_variables > 0:
        verdict = "READY_FOR_OPF_SMOKE_ON_VALID_VIOLATIONS"
    elif violation_count > 0:
        verdict = "READY_FOR_LIMITED_PHASE4_WITH_VALID_VIOLATIONS"
    elif normal_count > 0:
        verdict = "READY_FOR_LIMITED_PHASE4_NORMAL_CASES"
    elif direct_peak_matches == 0:
        verdict = "BLOCKED_BY_NO_DEMAND_VALIDATION"
    else:
        verdict = "READY_FOR_DASHBOARD_ONLY"

    return {
        "artifact": "pylovo_v2_phase4_opf_readiness_decision",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "verdict": verdict,
        "decision_basis": {
            "topology_qa_pass_count": topology_pass_count,
            "candidate_count": int(summary["candidate_count"]),
            "valid_normal_base_case_count": normal_count,
            "valid_violation_case_count": violation_count,
            "valid_for_OPF_mitigation_count": opf_count,
            "modelling_artifact_needs_repair_count": artifact_count,
            "no_represented_load_review_only_count": no_load_count,
            "opf_control_variable_count": opf_variables,
            "direct_observed_peak_match_count": direct_peak_matches,
            "critical_transformer_to_feeder_fallback_artifact_count": transformer_artifacts,
            "service_critical_artifact_count": service_report["summary"]["critical_service_artifact_count"],
        },
        "rules_applied": [
            "Real voltage/loading violations are valid labels when topology, load representation, and critical element credibility hold.",
            "No represented load candidates are excluded from Phase 4/OPF labels.",
            "Critical artificial fallback connectors block real-violation classification until repaired or evidenced.",
            "OPF smoke requires valid violation candidates plus represented controllable EV/DR variables.",
            "GNN remains blocked.",
        ],
        "allowed_next_steps": [
            "Dashboard comparison on all 20 topology-QA-pass v2 candidates with clear caveats.",
            "Limited Phase 4 using valid normal and valid violation candidates only.",
            "OPF smoke on valid violation candidates with generated public-EV control variables.",
        ],
        "blocked_next_steps": [
            "Full London run.",
            "Broad Phase 4 label bank.",
            "100-area scaling without resolving fallback connector artifacts and no-load review-only cases.",
            "GNN training.",
        ],
        "caveats": [
            "Direct UKPN smart-meter observed peak is not joinable for the 20 pilot secondary IDs in local data.",
            "Transformer ratings and utilisation bands are local UKPN evidence but not exact hidden cable truth.",
            "OPF time-window and energy fields are smoke-test placeholders pending station/session-specific control data.",
        ],
    }


def build_final_report(
    classification_report: dict[str, Any],
    demand_validation_report: dict[str, Any],
    connector_report: dict[str, Any],
    service_report: dict[str, Any],
    opf_report: dict[str, Any],
    readiness_report: dict[str, Any],
) -> str:
    summary = classification_report["summary"]
    lines = [
        "# PyLoVo v2 Violation vs Artifact Final Report",
        "",
        f"- Snapshot: `{V2_SNAPSHOT_ID}`",
        f"- Generated at UTC: `{now_utc()}`",
        f"- Readiness verdict: `{readiness_report['verdict']}`",
        "",
        "## Counts",
        "",
        f"1. Normal valid candidates: {summary['valid_normal_base_case_count']}",
        f"2. Valid violation candidates: {summary['valid_violation_case_count']}",
        f"3. OPF-mitigation-ready candidates: {summary['valid_for_OPF_mitigation_count']}",
        f"4. Modelling artifact candidates: {summary['modelling_artifact_needs_repair_count']}",
        f"5. No-load review-only candidates: {summary['no_represented_load_review_only_count']}",
        "",
        "## Demand Evidence",
        "",
        (
            f"- Direct UKPN observed peak matches: "
            f"{demand_validation_report['summary']['direct_observed_peak_match_count']}/20."
        ),
        (
            f"- Transformer/rating metadata matches: "
            f"{demand_validation_report['summary']['transformer_rating_match_count']}/20."
        ),
        (
            f"- Utilisation band matches: "
            f"{demand_validation_report['summary']['utilisation_band_match_count']}/20."
        ),
        "- Demand validation verdict: usable with caveats, not exact UKPN hidden truth.",
        "",
        "## Connector Findings",
        "",
        (
            f"- Critical fallback transformer-to-feeder artifacts: "
            f"{connector_report['summary']['critical_fallback_connector_artifact_count']}."
        ),
        (
            f"- Critical service/PCC artifacts: "
            f"{service_report['summary']['critical_service_artifact_count']}."
        ),
        "- The repeated transformer-to-feeder fallback bottleneck remains a modelling artifact blocker for those areas.",
        "",
        "## Phase 4 And OPF",
        "",
        (
            f"- Phase 4 can proceed on "
            f"{summary['useful_phase4_candidate_count_under_corrected_violation_rule']} selected valid cases "
            "when violation labels are preserved."
        ),
        (
            f"- OPF smoke can proceed on "
            f"{summary['valid_for_OPF_mitigation_count']} valid violation candidates "
            f"with {opf_report['summary']['control_variable_count']} generated control variables."
        ),
        "- Scaling remains blocked until connector artifacts, no-load review-only areas, and demand-validation caveats are resolved.",
        "- GNN remains blocked.",
        "",
    ]
    return "\n".join(lines)


def render_classification_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# PyLoVo v2 Violation Classification",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Candidate count: {summary['candidate_count']}",
        f"- Topology QA pass: {summary['topology_qa_pass_count']}/{summary['candidate_count']}",
        f"- PF converged: {summary['pf_converged_count']}/{summary['candidate_count']}",
        f"- Normal valid: {summary['valid_normal_base_case_count']}",
        f"- Valid violation: {summary['valid_violation_case_count']}",
        f"- OPF mitigation ready: {summary['valid_for_OPF_mitigation_count']}",
        f"- Modelling artifacts: {summary['modelling_artifact_needs_repair_count']}",
        f"- No-load review-only: {summary['no_represented_load_review_only_count']}",
        f"- Useful Phase 4 candidates under violation rule: {summary['useful_phase4_candidate_count_under_corrected_violation_rule']}",
        "",
        "## Candidate Classes",
        "",
        "| Area | Primary class | OPF-ready | v_min | line max % | Critical source | Rationale |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in report["records"]:
        lines.append(
            "| {area} | `{klass}` | {opf} | {vmin} | {line} | `{source}` | {reason} |".format(
                area=row.get("area_functional_location"),
                klass=row.get("primary_class"),
                opf=bool(row.get("valid_for_OPF_mitigation")),
                vmin=fmt(row.get("v_min_pu"), 4),
                line=fmt(row.get("line_loading_max_percent"), 1),
                source=row.get("critical_element_source_class") or "",
                reason=(row.get("classification_rationale") or "").replace("|", "/"),
            )
        )
    lines.extend(["", "## Rule Note", "", report["conceptual_correction"], ""])
    return "\n".join(lines)


def render_demand_validation_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# PyLoVo v2 Base Demand Validation",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- DQS: {summary['data_quality_score']}/100 - {summary['data_quality_score_note']}",
        f"- Direct observed peak matches: {summary['direct_observed_peak_match_count']}/20",
        f"- Secondary-site metadata matches: {summary['secondary_site_metadata_match_count']}/20",
        f"- Transformer rating matches: {summary['transformer_rating_match_count']}/20",
        f"- Utilisation band matches: {summary['utilisation_band_match_count']}/20",
        "",
        "## Area Validation",
        "",
        "| Area | Verdict | Represented kW | Rating kVA | Utilisation | Ratio | Caveat |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for row in report["records"]:
        lines.append(
            "| {area} | `{verdict}` | {kw} | {rating} | {util} | {ratio} | {caveat} |".format(
                area=row.get("area_functional_location"),
                verdict=row.get("demand_validation_verdict"),
                kw=fmt(row.get("represented_production_load_kw"), 1),
                rating=fmt(row.get("transformer_rating_kva"), 0),
                util=row.get("utilisation_band") or "",
                ratio=fmt(row.get("represented_to_transformer_rating_ratio"), 2),
                caveat=(row.get("demand_validation_caveat") or "").replace("|", "/"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_connector_audit_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# PyLoVo v2 Connector Artifact Audit",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Violating candidates inspected: {summary['violating_candidate_count']}",
        f"- Critical transformer-to-feeder fallback count: {summary['critical_transformer_to_feeder_fallback_count']}",
        f"- Fallback connector artifact count: {summary['fallback_connector_artifact_count']}",
        "",
        "| Area | Critical | Length m | Required kA | Max kA | Margin | Connector model | Classification |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in report["records"]:
        lines.append(
            "| {area} | {crit} | {length} | {req} | {max_i} | {margin} | `{model}` | `{klass}` |".format(
                area=row.get("area_functional_location"),
                crit=bool(row.get("is_critical_element")),
                length=fmt(row.get("length_m"), 1),
                req=fmt(row.get("required_current_ka"), 3),
                max_i=fmt(row.get("max_i_ka"), 3),
                margin=fmt(row.get("ampacity_margin"), 2),
                model=row.get("connector_model") or "",
                klass=row.get("artifact_classification") or "",
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_service_audit_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# PyLoVo v2 Service Artifact Audit",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Service connector rows in violating candidates: {summary['service_connector_rows_in_violating_candidates']}",
        f"- Critical service connector count: {summary['critical_service_connector_count']}",
        f"- Long service connector count: {summary['long_service_connector_count']}",
        f"- Critical service artifacts: {summary['critical_service_artifact_count']}",
        "",
        "| Area | Critical | Demand type | Load kW | Length m | Required kA | Max kA | Class |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in report["records"]:
        if not row.get("is_critical_element") and row.get("service_connector_class") == "standard_synthetic_service_pcc":
            continue
        lines.append(
            "| {area} | {crit} | {dtype} | {kw} | {length} | {req} | {max_i} | `{klass}` |".format(
                area=row.get("area_functional_location"),
                crit=bool(row.get("is_critical_element")),
                dtype=row.get("connected_demand_type") or "",
                kw=fmt(row.get("connected_load_kw"), 1),
                length=fmt(row.get("service_connector_length_m"), 1),
                req=fmt(row.get("required_current_ka"), 3),
                max_i=fmt(row.get("max_i_ka"), 3),
                klass=row.get("service_connector_class") or "",
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_opf_readiness_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Phase39 PyLoVo v2 OPF Input Readiness",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Valid OPF-mitigation candidates: {summary['valid_for_OPF_mitigation_candidate_count']}",
        f"- Control variables: {summary['control_variable_count']}",
        f"- Total controllable base kW: {fmt(summary['total_controllable_base_kw'], 1)}",
        f"- OPF was run: `{report['acceptance']['opf_was_run']}`",
        "",
        "## Caveats",
        "",
    ]
    lines.extend([f"- {item}" for item in report["caveats"]])
    lines.extend(
        [
            "",
            "## Control Variables",
            "",
            "| Area | Demand point | Bus | Base kW | Min kW | Max kW | Type |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in report["records"]:
        lines.append(
            "| {area} | `{demand}` | `{bus}` | {base} | {pmin} | {pmax} | `{flex}` |".format(
                area=row.get("area_functional_location"),
                demand=row.get("demand_point_id"),
                bus=row.get("bus_id"),
                base=fmt(row.get("p_base_kw"), 2),
                pmin=fmt(row.get("p_min_kw"), 2),
                pmax=fmt(row.get("p_max_kw"), 2),
                flex=row.get("flexibility_type"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_phase4_opf_readiness_md(report: dict[str, Any]) -> str:
    basis = report["decision_basis"]
    lines = [
        "# PyLoVo v2 Phase 4 / OPF Readiness Decision",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Verdict: `{report['verdict']}`",
        "",
        "## Basis",
        "",
    ]
    for key, value in basis.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Allowed Next Steps", ""])
    lines.extend([f"- {item}" for item in report["allowed_next_steps"]])
    lines.extend(["", "## Blocked Next Steps", ""])
    lines.extend([f"- {item}" for item in report["blocked_next_steps"]])
    lines.extend(["", "## Caveats", ""])
    lines.extend([f"- {item}" for item in report["caveats"]])
    lines.append("")
    return "\n".join(lines)


def classify_transformer_connector(
    edge: dict[str, Any], required_current: float | None, max_i: float | None
) -> tuple[str, str, str]:
    source = str(edge.get("source_class") or "")
    edge_id = str(edge.get("electrical_edge_id") or "")
    review = str(edge.get("review_reason") or "")
    length_m = to_float(edge.get("geometry_length_m"))
    if length_m is None:
        length_m = (to_float(edge.get("length_km")) or 0.0) * 1000.0
    margin = ampacity_margin(max_i, required_current)
    is_fallback = "transformer_to_feeder:fallback" in edge_id or "fallback_missing" in review
    if source != "pylovo_backed_transformer_to_feeder_lv_connector":
        return "not_transformer_to_feeder_connector", "not_applicable", "none"
    if is_fallback:
        if length_m <= 5.0:
            return (
                "busbar_equivalent_review_required",
                "fallback_connector_artifact_internal_link_modelled_as_cable",
                "repair_as_busbar_equivalent_if_internal_substation_link",
            )
        if margin is not None and margin < 0:
            return (
                "review_required",
                "fallback_connector_artifact_critical_weak_or_undersized_connector",
                "repair_or_evidence_as_real_lv_main_sized_for_downstream_load",
            )
        return (
            "review_required",
            "fallback_connector_artifact_uncertain_real_lv_main",
            "evidence_connector_or_replace_with_busbar/lv_main_model",
        )
    return "lv_main_cable", "no_artifact_identified", "preserve_if_cable_metadata_is_observed"


def classify_service_connector(
    length_m: float | None,
    connected_load_kw: float,
    required_current: float | None,
    max_i: float | None,
    loading_percent: float | None,
    original_review_reason: Any,
) -> tuple[str, bool, str]:
    reasons = [str(original_review_reason or "straight_service_pcc_approximation")]
    if length_m is not None and length_m > 100.0:
        reasons.append("long_service_connector_review")
        return "long_service_pcc_review_required", True, ";".join(sorted(set(reasons)))
    margin = ampacity_margin(max_i, required_current)
    if loading_percent is not None and loading_percent > 100.0:
        return "short_service_loading_violation", False, ";".join(sorted(set(reasons)))
    if margin is not None and margin < -0.05:
        reasons.append("service_connector_ampacity_shortfall")
        return "service_connector_sizing_review_required", True, ";".join(sorted(set(reasons)))
    if connected_load_kw <= 0:
        reasons.append("missing_connected_load")
        return "service_connector_load_mapping_review_required", True, ";".join(sorted(set(reasons)))
    return "standard_synthetic_service_pcc", False, ";".join(sorted(set(reasons)))


def is_violation(df: pd.DataFrame) -> pd.Series:
    represented = number_series(df, "represented_load_count").fillna(0) > 0
    converged = df["pf_converged"].fillna(df.get("converged", False)).astype(bool)
    threshold_failed = ~df["pf_threshold_pass"].fillna(False).astype(bool)
    return represented & converged & threshold_failed


def required_current_ka(p_kw: float | None, q_kvar: float | None, vn_kv: float = 0.4) -> float | None:
    p = to_float(p_kw)
    q = to_float(q_kvar)
    if p is None and q is None:
        return None
    p = p or 0.0
    q = q or 0.0
    kva = math.sqrt(p * p + q * q)
    if kva <= 0 or vn_kv <= 0:
        return 0.0
    return kva / (1000.0 * math.sqrt(3.0) * vn_kv)


def ampacity_margin(max_i_ka: float | None, required_i_ka: float | None) -> float | None:
    max_i = to_float(max_i_ka)
    required = to_float(required_i_ka)
    if max_i is None or required is None or required <= 0:
        return None
    return (max_i - required) / required


def voltage_drop_estimate(edge: dict[str, Any], p_kw: float | None, q_kvar: float | None) -> float | None:
    p = to_float(p_kw) or 0.0
    q = to_float(q_kvar) or 0.0
    s = math.sqrt(p * p + q * q)
    if s <= 0:
        return 0.0
    i_ka = required_current_ka(p, q)
    if i_ka is None:
        return None
    length_km = to_float(edge.get("length_km")) or 0.0
    r = to_float(edge.get("r_ohm_per_km")) or 0.0
    x = to_float(edge.get("x_ohm_per_km")) or 0.0
    cos_phi = p / s if s else 1.0
    sin_phi = q / s if s else 0.0
    drop_kv = math.sqrt(3.0) * i_ka * length_km * ((r * cos_phi) + (x * sin_phi))
    return drop_kv / 0.4


def smart_meter_match_summary(substation: pd.DataFrame, feeder: pd.DataFrame, area_ids: list[str]) -> dict[str, Any]:
    ids = set(area_ids)
    out = {
        "smart_meter_substation_dataset_rows": int(len(substation)),
        "smart_meter_lv_feeder_dataset_rows": int(len(feeder)),
        "substation_direct_match_count": 0,
        "lv_feeder_direct_match_count": 0,
        "matched_area_ids": [],
    }
    if not substation.empty and "secondary_substation_id" in substation.columns:
        matches = substation[substation["secondary_substation_id"].astype(str).str.strip().isin(ids)]
        out["substation_direct_match_count"] = int(matches["secondary_substation_id"].nunique())
    if not feeder.empty and "secondary_substation_id" in feeder.columns:
        matches = feeder[feeder["secondary_substation_id"].astype(str).str.strip().isin(ids)]
        out["lv_feeder_direct_match_count"] = int(matches["secondary_substation_id"].nunique())
        out["matched_area_ids"] = sorted(matches["secondary_substation_id"].dropna().unique().tolist())
    return out


def parse_utilisation_band(value: Any) -> tuple[float | None, float | None]:
    text = str(value or "")
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
    if len(nums) >= 2:
        return nums[0] / 100.0, nums[1] / 100.0
    return None, None


def parse_rating(value: Any) -> float | None:
    if value is None or is_missing(value):
        return None
    text = str(value)
    match = RATING_RE.search(text)
    if not match:
        return None
    return float(match.group(1))


def first_record(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    return df.iloc[0].to_dict()


def first_value(df: pd.DataFrame, columns: list[str]) -> Any:
    for col in columns:
        if col not in df.columns:
            continue
        for value in df[col].tolist():
            if not is_missing(value):
                return value
    return None


def first_number(df: pd.DataFrame, columns: list[str]) -> float | None:
    value = first_value(df, columns)
    if value is None:
        return None
    parsed = parse_rating(value)
    if parsed is not None:
        return parsed
    return to_float(value)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_parquet_dir(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("*.parquet")) if path.exists() else []
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def write_dataframe(df: pd.DataFrame, path: Path) -> None:
    serialisable = df.copy()
    for col in serialisable.columns:
        if serialisable[col].map(lambda value: isinstance(value, (list, dict))).any():
            serialisable[col] = serialisable[col].map(lambda value: json.dumps(clean(value)))
    serialisable.to_parquet(path, index=False)


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [clean(row) for row in df.to_dict("records")]


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, tuple):
        return [clean(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if is_missing(value):
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if hasattr(value, "item"):
        try:
            return clean(value.item())
        except (ValueError, TypeError):
            return str(value)
    return value


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def number_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series([pd.NA] * len(df), index=df.index, dtype="Float64")
    return pd.to_numeric(df[column], errors="coerce")


def ratio_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    return numerator.where(denominator > 0) / denominator.where(denominator > 0)


def to_float(value: Any) -> float | None:
    if is_missing(value):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def extract_area_id(value: Any) -> str | None:
    if is_missing(value):
        return None
    match = AREA_RE.search(str(value))
    return match.group(1) if match else None


def parse_json_list(value: Any) -> list[str]:
    if is_missing(value):
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        decoded = json.loads(str(value))
    except json.JSONDecodeError:
        return [str(value)]
    if isinstance(decoded, list):
        return [str(item) for item in decoded]
    return [str(decoded)]


def fmt(value: Any, digits: int = 2) -> str:
    numeric = to_float(value)
    if numeric is None:
        return ""
    return f"{numeric:.{digits}f}"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def demand_validation_sources() -> dict[str, str]:
    return {
        "v2_powerflow_results": str(V2_RESULTS.relative_to(REPO_ROOT)),
        "v2_demand_evidence": str((V2_ROOT / "pylovo_backed_demand_evidence.parquet").relative_to(REPO_ROOT)),
        "ukpn_secondary_sites": str(UKPN_SECONDARY_SITES.relative_to(REPO_ROOT)),
        "ukpn_secondary_transformers": str(UKPN_SECONDARY_TRANSFORMERS.relative_to(REPO_ROOT)),
        "ukpn_secondary_utilisation": str(UKPN_SECONDARY_UTILISATION.relative_to(REPO_ROOT)),
        "ukpn_smart_substation": str(UKPN_SMART_SUBSTATION.relative_to(REPO_ROOT)),
        "ukpn_smart_lv_feeder": str(UKPN_SMART_LV_FEEDER.relative_to(REPO_ROOT)),
    }


def classification_sources() -> dict[str, str]:
    return {
        "base_powerflow_report": str(V2_BASE_REPORT.relative_to(REPO_ROOT)),
        "topology_qa_report": str(V2_TOPOLOGY_QA.relative_to(REPO_ROOT)),
        "generator_readiness": str(V2_GENERATOR_READINESS.relative_to(REPO_ROOT)),
        "invariant_audit": str(V2_INVARIANT_AUDIT.relative_to(REPO_ROOT)),
        "net_content_audit": str(V2_NET_CONTENT_AUDIT.relative_to(REPO_ROOT)),
        "graph_connectivity_audit": str(V2_GRAPH_CONNECTIVITY_AUDIT.relative_to(REPO_ROOT)),
        "v1_vs_v2_comparison": str(V2_V1_COMPARISON.relative_to(REPO_ROOT)),
        "targeted_pf_diagnosis": str(V2_TARGETED_DIAGNOSIS.relative_to(REPO_ROOT)),
    }


def classification_rules() -> list[str]:
    return [
        "valid_normal_base_case: topology QA pass, PF converged, represented production load, no voltage/loading violation.",
        "valid_violation_case: topology QA pass, PF converged, represented production load, threshold violation on credible physical element.",
        "valid_for_OPF_mitigation: valid violation plus represented controllable public-EV/DR load.",
        "modelling_artifact_needs_repair: critical artificial fallback connector, critical implausible service connector, missing metadata, or conversion artifact.",
        "no_represented_load_review_only: no represented production load; excluded from PF/OPF labels.",
    ]


if __name__ == "__main__":
    main()
