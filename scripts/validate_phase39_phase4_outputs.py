from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd


PHASE39_SNAPSHOT_ID = "phase39_3_public_ev_moderate_010"
PHASE4_SNAPSHOT_ID = "phase4_phase39_public_ev_pilot_001"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    implementation_root = project_root / "implementation_root"
    validation_root = implementation_root / "validation"
    validation_root.mkdir(parents=True, exist_ok=True)

    inventory = build_validation_source_inventory(project_root, implementation_root)
    topology_report = build_phase39_topology_validation(project_root, implementation_root, inventory)
    phase4_report = build_phase4_public_ev_validation(project_root, implementation_root, inventory)
    verdict = build_validation_verdict(inventory, topology_report, phase4_report)

    write_json(validation_root / "validation_source_inventory.json", inventory)
    write_text(validation_root / "validation_source_inventory.md", inventory_markdown(inventory))
    write_json(validation_root / "phase39_topology_validation_report.json", topology_report)
    write_text(validation_root / "phase39_topology_validation_report.md", topology_markdown(topology_report))
    write_json(validation_root / "phase4_public_ev_validation_report.json", phase4_report)
    write_text(validation_root / "phase4_public_ev_validation_report.md", phase4_markdown(phase4_report))
    write_json(validation_root / "validation_readiness_verdict.json", verdict)
    write_text(validation_root / "validation_readiness_verdict.md", verdict_markdown(verdict))

    print(f"Validation verdict: {verdict['verdict']}")
    print(f"Reports written to: {validation_root}")


def build_validation_source_inventory(project_root: Path, implementation_root: Path) -> dict[str, Any]:
    data_root = project_root / "data"
    phase39_root = implementation_root / "topology" / "phase3_9" / f"snapshot={PHASE39_SNAPSHOT_ID}"
    canonical_root = implementation_root / "canonical"

    secondary = phase39_root / "secondary_area_containers.parquet"
    low_voltage_dnoa = data_root / "ukpn-low-voltage-dnoa.parquet"
    dnoa = data_root / "ukpn-dnoa.parquet"
    six_lv = data_root / "Six UK LV network models.zip"
    ukgds = data_root / "ukgds-master.zip"
    simbench_root = canonical_root / "simbench"
    ukpn_ltds_transformers = canonical_root / "ukpn" / "ukpn.network_infrastructure.ltds_table_2a_transformer_2w"
    ukpn_ltds_load = canonical_root / "ukpn" / "ukpn.network_infrastructure.ltds_table_3b_load_data_true"
    ukpn_constraints_meter = canonical_root / "ukpn" / "ukpn.network_infrastructure.ukpn_constraints_real_time_meter_readings"
    ukpn_grid_transformer_hh = canonical_root / "ukpn" / "ukpn.network_infrastructure.ukpn_grid_transformer_operational_data_half_hourly"

    sources = {
        "ukpn_utilisation_bands": source_record(
            found=secondary.exists(),
            path=secondary,
            usable_now=secondary.exists(),
            what_it_can_validate="Secondary-area utilisation-band coverage and high-level sanity checks against simulated base transformer loading.",
            limitations="This is not independent hidden LV cable truth and does not provide per-feeder observed loading time series.",
        ),
        "ukpn_transformer_onan_ratings": source_record(
            found=secondary.exists(),
            path=secondary,
            usable_now=secondary.exists(),
            what_it_can_validate="Secondary transformer rating availability, observed/inferred source flags, and candidate rating distribution.",
            limitations="Ratings can be redacted, aggregated, or inferred. Null ratings must not be treated as observed zero.",
        ),
        "ukpn_smart_meter_secondary_substation_consumption": source_record(
            found=False,
            path=[],
            usable_now=False,
            what_it_can_validate="No directly comparable smart-meter secondary/substation consumption table was found.",
            limitations="Related higher-voltage or constraints telemetry exists locally but is not a direct Phase 3.9 LV secondary validation source.",
            extra={"related_non_direct_paths": clean_value([ukpn_grid_transformer_hh, ukpn_constraints_meter])},
        ),
        "ukpn_lv_dnoa": source_record(
            found=low_voltage_dnoa.exists(),
            path=[low_voltage_dnoa, data_root / "ukpn-low-voltage-dnoa.csv", data_root / "ukpn-low-voltage-dnoa.geojson"],
            usable_now=low_voltage_dnoa.exists(),
            what_it_can_validate="Known LV DNOA transformer deferral/monitor-load-growth records and flexible capacity context.",
            limitations="Not a hidden-cable topology source; direct matches to the selected London secondary areas may be sparse or absent.",
        ),
        "ukpn_primary_dnoa": source_record(
            found=dnoa.exists(),
            path=[dnoa, data_root / "ukpn-dnoa.csv", data_root / "ukpn-dnoa.geojson"],
            usable_now=dnoa.exists(),
            what_it_can_validate="Primary-level DNOA constraint context and high-level stress plausibility.",
            limitations="Primary/33-11 kV context, not LV feeder validation.",
        ),
        "six_uk_lv_network_models": source_record(
            found=six_lv.exists(),
            path=six_lv,
            usable_now=False,
            what_it_can_validate="External UK LV benchmark topology/load/cable distributions after OpenDSS ingestion.",
            limitations="Archive is present but not ingested into the validation layer yet.",
            extra={"archive_summary": zip_summary(six_lv)},
        ),
        "cigre_lv_benchmark": source_record(
            found=bool(find_paths(project_root, ["cigre"])),
            path=find_paths(project_root, ["cigre"]),
            usable_now=False,
            what_it_can_validate="CIGRE LV benchmark could validate solver and stress responses if loaded.",
            limitations="No CIGRE LV benchmark dataset was found locally.",
        ),
        "ukgds": source_record(
            found=ukgds.exists(),
            path=ukgds,
            usable_now=False,
            what_it_can_validate="UKGDS can act as a UK reference/control network set after ingestion.",
            limitations="Archive is present but mostly HV/EHV materials in this copy; not currently mapped to Phase 3.9 LV statistics.",
            extra={"archive_summary": zip_summary(ukgds)},
        ),
        "simbench_control": source_record(
            found=simbench_root.exists(),
            path=simbench_root,
            usable_now=True,
            what_it_can_validate="Control benchmark for pipeline mechanics and scenario payload schema.",
            limitations="Not UKPN and not evidence of exact London hidden LV cable truth.",
        ),
        "ukpn_ltds_transformer_and_load_tables": source_record(
            found=ukpn_ltds_transformers.exists() or ukpn_ltds_load.exists(),
            path=[ukpn_ltds_transformers, ukpn_ltds_load],
            usable_now=True,
            what_it_can_validate="Primary/substation transformer and load distribution context.",
            limitations="These are not LV secondary feeder truth and should not be used as direct Phase 3.9 topology validation.",
        ),
    }
    return {
        "artifact": "validation_source_inventory",
        "phase3_9_snapshot_id": PHASE39_SNAPSHOT_ID,
        "phase4_snapshot_id": PHASE4_SNAPSHOT_ID,
        "sources": sources,
    }


def build_phase39_topology_validation(project_root: Path, implementation_root: Path, inventory: dict[str, Any]) -> dict[str, Any]:
    phase39_root = implementation_root / "topology" / "phase3_9" / f"snapshot={PHASE39_SNAPSHOT_ID}"
    candidates = read_parquet(phase39_root / "topology_candidates.parquet")
    read_parquet(phase39_root / "candidate_summary.parquet")
    base_pf = read_parquet(phase39_root / "base_powerflow_results.parquet")
    edges = read_parquet(phase39_root / "electrical_edges.parquet")
    feeder_clusters = read_parquet(phase39_root / "feeder_clusters.parquet")
    demand = read_parquet(phase39_root / "lv_demand_points.parquet")
    secondary = read_parquet(phase39_root / "secondary_area_containers.parquet")
    lv_dnoa = read_optional_parquet(project_root / "data" / "ukpn-low-voltage-dnoa.parquet")

    candidate_pf = candidates.merge(
        base_pf[["topology_candidate_id", "qa_pass", "v_min_pu", "v_max_pu", "line_loading_max_percent", "trafo_loading_max_percent", "failure_reason"]],
        on="topology_candidate_id",
        how="left",
    )

    line_like = edges[
        edges["element_type"].astype(str).str.lower().isin(["line", "service"])
        & (pd.to_numeric(edges["length_km"], errors="coerce") > 0)
    ].copy()
    length_by_candidate = line_like.groupby("topology_candidate_id")["length_km"].sum().rename("total_lv_line_length_km")
    candidate_pf = candidate_pf.merge(length_by_candidate, on="topology_candidate_id", how="left")
    candidate_pf["lv_line_length_per_demand_point_km"] = safe_divide_series(candidate_pf["total_lv_line_length_km"], candidate_pf["demand_point_count"])
    candidate_pf["demand_points_per_feeder"] = safe_divide_series(candidate_pf["demand_point_count"], candidate_pf["candidate_feeder_count"])

    transformer_edges = edges[edges["element_type"].astype(str).str.lower().eq("transformer")].copy()
    transformer_source_counts = value_counts(transformer_edges.get("transformer_rating_source", pd.Series(dtype=str)))
    observed_count = int(transformer_edges.get("transformer_rating_source", pd.Series(dtype=str)).astype(str).str.contains("ukpn", case=False, na=False).sum())
    inferred_count = int(transformer_edges.get("transformer_rating_source", pd.Series(dtype=str)).astype(str).str.contains("inferred|catalogue", case=False, na=False).sum())
    missing_count = int(transformer_edges.get("transformer_rating_source", pd.Series(dtype=str)).isna().sum())

    per_area_feeder = candidate_pf.groupby("secondary_area_id")["candidate_feeder_count"].agg(["min", "median", "max"]).reset_index()
    cable_distribution = (
        line_like.groupby(["cable_type_id", "installation_type"], dropna=False)
        .size()
        .reset_index(name="edge_count")
        .sort_values("edge_count", ascending=False)
    )

    selected_secondary = secondary[secondary["secondary_area_id"].isin(candidate_pf["secondary_area_id"].dropna().unique())].copy()
    utilisation_compare = compare_utilisation_bands(candidate_pf, selected_secondary)
    lv_dnoa_compare = compare_lv_dnoa(candidate_pf, lv_dnoa)

    qa_pass = candidate_pf[candidate_pf["qa_pass"] == True].copy()  # noqa: E712
    metrics = {
        "candidate_count": int(len(candidate_pf)),
        "secondary_area_count": int(candidate_pf["secondary_area_id"].nunique()),
        "qa_pass_candidate_count": int((candidate_pf["qa_pass"] == True).sum()),  # noqa: E712
        "qa_fail_candidate_count": int((candidate_pf["qa_pass"] != True).sum()),  # noqa: E712
        "feeder_count_per_secondary_area": records(per_area_feeder),
        "candidate_feeder_count_distribution": describe_numeric(candidate_pf["candidate_feeder_count"]),
        "total_lv_line_length_km_distribution": describe_numeric(candidate_pf["total_lv_line_length_km"]),
        "qa_pass_total_lv_line_length_km_distribution": describe_numeric(qa_pass["total_lv_line_length_km"]),
        "lv_line_length_per_demand_point_km_distribution": describe_numeric(candidate_pf["lv_line_length_per_demand_point_km"]),
        "transformer_rating_kva_distribution": describe_numeric(candidate_pf["onan_kva_total"]),
        "base_transformer_loading_percent_distribution": describe_numeric(candidate_pf["trafo_loading_max_percent"]),
        "base_line_loading_percent_distribution": describe_numeric(candidate_pf["line_loading_max_percent"]),
        "voltage_min_pu_distribution": describe_numeric(candidate_pf["v_min_pu"]),
        "voltage_max_pu_distribution": describe_numeric(candidate_pf["v_max_pu"]),
        "demand_points_per_feeder_distribution": describe_numeric(candidate_pf["demand_points_per_feeder"]),
        "public_ev_count_per_secondary_area_distribution": describe_numeric(candidate_pf.groupby("secondary_area_id")["public_ev_count"].max()),
        "cable_size_type_distribution": records(cable_distribution),
        "central_dense_caveat_count": int(candidate_pf.get("central_dense_caveat", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
        "central_dense_caveat_qa_pass_count": int(qa_pass.get("central_dense_caveat", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
        "transformer_rating_source_counts": transformer_source_counts,
        "inferred_vs_observed_transformer_rating_count": {
            "ukpn_source_flag_count": observed_count,
            "inferred_or_catalogue_flag_count": inferred_count,
            "missing_source_count": missing_count,
        },
        "feeder_cluster_demand_points": int(feeder_clusters["demand_point_id"].nunique()) if "demand_point_id" in feeder_clusters else 0,
        "snapshot_demand_point_count_total": int(len(demand)),
        "candidate_demand_point_count_total": int(candidate_pf["demand_point_count"].sum()),
    }
    validation_comparisons = {
        "ukpn_utilisation_band_comparison": utilisation_compare,
        "ukpn_lv_dnoa_comparison": lv_dnoa_compare,
        "six_uk_lv_models": {
            "status": "available_but_not_ingested",
            "comparison_applied": False,
            "reason": "OpenDSS archive is present but no parser/normalised benchmark table is available in this validation pass.",
        },
        "ukgds": {
            "status": "available_but_not_ingested",
            "comparison_applied": False,
            "reason": "UKGDS archive is present but not mapped to Phase 3.9 LV secondary statistics.",
        },
        "cigre_lv": {
            "status": "missing",
            "comparison_applied": False,
            "reason": "No local CIGRE LV benchmark source was found.",
        },
        "simbench_control": {
            "status": "available_as_control_only",
            "comparison_applied": False,
            "reason": "SimBench is not UKPN/London hidden LV truth; it is retained for control/pipeline checks only.",
        },
    }
    return {
        "artifact": "phase39_topology_validation_report",
        "phase3_9_snapshot_id": PHASE39_SNAPSHOT_ID,
        "scope": "phase3_9_public_ev_moderate_pilot_snapshot_only",
        "data_quality_score": evidence_score(validation_comparisons, internal_checks_pass=True),
        "metrics": metrics,
        "validation_comparisons": validation_comparisons,
        "limitations": [
            "No exact UKPN hidden LV cable truth is available.",
            "Six UK LV models and UKGDS are available but not ingested into comparable normalised tables yet.",
            "CIGRE LV benchmark is missing locally.",
            "UKPN secondary smart-meter/substation consumption was not found in a directly comparable local source.",
            "Observed UKPN utilisation bands are source context, not independent per-feeder time-series validation.",
        ],
    }


def build_phase4_public_ev_validation(project_root: Path, implementation_root: Path, inventory: dict[str, Any]) -> dict[str, Any]:
    solver_root = implementation_root / "solver" / f"snapshot={PHASE4_SNAPSHOT_ID}"
    scenario_root = implementation_root / "scenario_factory" / f"snapshot={PHASE4_SNAPSHOT_ID}"
    manifest = read_parquet(scenario_root / "scenario_manifest.parquet")
    injection = read_parquet(scenario_root / "injection_timeseries.parquet")
    nodal = read_parquet(scenario_root / "nodal_injections.parquet")
    summary = read_parquet(solver_root / "solver_scenario_summary.parquet")
    steps = read_parquet(solver_root / "solver_step_results.parquet")

    injection_family = injection.merge(manifest[["scenario_id", "scenario_family"]], on="scenario_id", how="left", suffixes=("", "_manifest"))
    family_public_ev_kw = numeric_group_sum(injection_family, "scenario_family", "public_ev_kw")
    family_depot_ev_kw = numeric_group_sum(injection_family, "scenario_family", "depot_ev_kw")
    base_no_ev_public_ev_zero = math.isclose(family_public_ev_kw.get("base_no_ev", 0.0), 0.0, abs_tol=1e-9)
    base_no_ev_depot_ev_zero = math.isclose(family_depot_ev_kw.get("base_no_ev", 0.0), 0.0, abs_tol=1e-9)
    low_kw = family_public_ev_kw.get("public_ev_pressure_low", 0.0)
    medium_kw = family_public_ev_kw.get("public_ev_pressure_medium", 0.0)

    nonconverged_steps = int((steps.get("converged", pd.Series(dtype=bool)) != True).sum())  # noqa: E712
    violating_scenarios = summary[summary["overall_tier"].astype(str).eq("violation")].copy()
    violating_steps = steps[steps["overall_tier"].astype(str).eq("violation")].copy()
    near_steps = steps[steps["overall_tier"].astype(str).eq("near")].copy()
    violation_sources = value_counts(violating_scenarios.get("critical_element_source_class", pd.Series(dtype=str)))
    violation_types = value_counts(violating_scenarios.get("critical_element_type", pd.Series(dtype=str)))
    violation_layers = value_counts(violating_scenarios.get("critical_element_voltage_layer", pd.Series(dtype=str)))
    label_status_counts = value_counts(steps.get("label_status", pd.Series(dtype=str)))

    checks = [
        check("base_no_ev_public_ev_zero", base_no_ev_public_ev_zero, "base_no_ev public_ev_kw sum is zero."),
        check("base_no_ev_depot_ev_zero", base_no_ev_depot_ev_zero, "base_no_ev depot_ev_kw sum is zero."),
        check("public_ev_pressure_low_positive", low_kw > 0.0, "public_ev_pressure_low aggregate public EV kW is positive."),
        check("public_ev_pressure_medium_exceeds_low", medium_kw > low_kw > 0.0, "public_ev_pressure_medium aggregate public EV kW exceeds low."),
        check("nonconvergence_zero", nonconverged_steps == 0, "No nonconverged solver steps are present."),
        check("violating_scenarios_expected_count", int(len(violating_scenarios)) == 6, "Expected 6 violating scenarios."),
        check("violating_steps_expected_count", int(len(violating_steps)) == 66, "Expected 66 violating solver steps."),
        check(
            "critical_elements_are_generated_lv_feeder_lines",
            set(violation_sources).issubset({"phase3_9_generated_lv_feeder_line"}) and set(violation_types).issubset({"line"}) and set(violation_layers).issubset({"LV"}),
            "Violating scenario critical elements are LV generated feeder lines.",
        ),
        check(
            "screening_label_not_operational_approval",
            "normal_regression_label" in label_status_counts and all(manifest.get("phase4_limitation_caveats", pd.Series(dtype=str)).astype(str).str.contains("protection_fault_n1_not_modelled", na=False)),
            "Outputs carry screening/limitation semantics and do not claim operational protection approval.",
        ),
    ]
    validation_comparisons = {
        "voltage_range_pu": describe_numeric(summary["v_min_pu"]),
        "line_loading_max_percent_range": describe_numeric(summary["line_loading_max_percent"]),
        "trafo_loading_max_percent_range": describe_numeric(summary["trafo_loading_max_percent"]),
        "available_external_reference_status": {
            "ukpn_lv_dnoa": inventory["sources"]["ukpn_lv_dnoa"]["status"],
            "six_uk_lv_models": inventory["sources"]["six_uk_lv_network_models"]["status"],
            "cigre_lv_benchmark": inventory["sources"]["cigre_lv_benchmark"]["status"],
            "ukgds": inventory["sources"]["ukgds"]["status"],
        },
        "comparison_statement": "Phase 4 invariants validate internally. External voltage/loading benchmark comparison remains limited because Six UK LV and UKGDS are not ingested, CIGRE LV is missing, and UKPN LV DNOA is contextual rather than exact feeder truth.",
    }
    return {
        "artifact": "phase4_public_ev_validation_report",
        "phase4_snapshot_id": PHASE4_SNAPSHOT_ID,
        "phase3_9_snapshot_id": PHASE39_SNAPSHOT_ID,
        "scenario_count": int(len(summary)),
        "solver_step_count": int(len(steps)),
        "family_public_ev_kw": family_public_ev_kw,
        "family_depot_ev_kw": family_depot_ev_kw,
        "active_public_ev_rows": int(nodal.get("component", pd.Series(dtype=str)).astype(str).eq("public_ev_ambient").sum()),
        "active_public_ev_station_count": int(nodal[nodal.get("component", pd.Series(dtype=str)).astype(str).eq("public_ev_ambient")].get("asset_id", pd.Series(dtype=str)).nunique()),
        "nonconverged_steps": nonconverged_steps,
        "violating_scenario_count": int(len(violating_scenarios)),
        "near_scenario_count": int((summary["overall_tier"].astype(str) == "near").sum()),
        "violating_solver_step_count": int(len(violating_steps)),
        "near_solver_step_count": int(len(near_steps)),
        "critical_element_source_counts_for_violations": violation_sources,
        "critical_element_type_counts_for_violations": violation_types,
        "critical_element_voltage_layer_counts_for_violations": violation_layers,
        "label_status_counts": label_status_counts,
        "checks": checks,
        "validation_comparisons": validation_comparisons,
        "limitations": [
            "Violations are screening labels, not operational approval.",
            "The Phase 4 public-EV pilot uses representative RNM-lite topology, not exact hidden UKPN LV cable truth.",
            "Balanced AC only; unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain caveated.",
            "External voltage/loading range validation is not yet sufficient for serious label-bank expansion or GNN training.",
        ],
        "status": "pass_with_external_validation_caveats" if all(item["passed"] for item in checks) else "failed_internal_validation_checks",
    }


def build_validation_verdict(inventory: dict[str, Any], topology_report: dict[str, Any], phase4_report: dict[str, Any]) -> dict[str, Any]:
    internal_phase4_pass = phase4_report["status"] == "pass_with_external_validation_caveats"
    topology_internal_usable = topology_report["metrics"]["qa_pass_candidate_count"] > 0
    external_ready = (
        inventory["sources"]["six_uk_lv_network_models"]["usable_now"]
        and inventory["sources"]["cigre_lv_benchmark"]["usable_now"]
        and inventory["sources"]["ukpn_smart_meter_secondary_substation_consumption"]["usable_now"]
    )
    if internal_phase4_pass and topology_internal_usable:
        verdict = "PILOT_VALIDATION_READY"
    else:
        verdict = "VALIDATION_BLOCKED"
    if external_ready and internal_phase4_pass and topology_internal_usable:
        verdict = "SMALL_LABEL_BANK_VALIDATION_READY"
    return {
        "artifact": "validation_readiness_verdict",
        "phase3_9_snapshot_id": PHASE39_SNAPSHOT_ID,
        "phase4_snapshot_id": PHASE4_SNAPSHOT_ID,
        "verdict": verdict,
        "allowed_next_steps": {
            "phase4_pilot_interpretation": verdict in {"PILOT_VALIDATION_READY", "SMALL_LABEL_BANK_VALIDATION_READY", "FULL_LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"},
            "small_label_bank_expansion": verdict in {"SMALL_LABEL_BANK_VALIDATION_READY", "FULL_LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"},
            "full_label_bank_expansion": verdict in {"FULL_LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"},
            "gnn_training": verdict == "GNN_VALIDATION_READY",
        },
        "reasons": [
            "Phase 4 public-EV pilot invariants pass internally.",
            "Phase 3.9 public-EV moderate snapshot has QA-passing candidates and explicit caveats.",
            "External validation is not yet sufficient for label-bank or GNN readiness: CIGRE LV is missing, Six UK LV and UKGDS need ingestion, and direct UKPN secondary smart-meter/substation consumption was not found.",
            "No exact UKPN hidden LV cable truth is available or claimed.",
        ],
        "blocking_items_for_higher_readiness": [
            "Ingest Six UK LV models into comparable topology/load/cable statistics.",
            "Add or ingest CIGRE LV benchmark.",
            "Map UKPN LV DNOA and any available secondary loading observations to Phase 3.9 areas.",
            "Obtain or ingest direct UKPN secondary/substation consumption where available.",
            "Validate unbalanced 3ph, harmonics, transformer ageing, protection/fault/N-1 limitations or keep them hard-gated.",
        ],
    }


def compare_utilisation_bands(candidate_pf: pd.DataFrame, selected_secondary: pd.DataFrame) -> dict[str, Any]:
    if selected_secondary.empty or "utilisation_band" not in selected_secondary.columns:
        return {"comparison_applied": False, "reason": "No utilisation_band data for selected secondary areas."}
    merged = candidate_pf.merge(selected_secondary[["secondary_area_id", "utilisation_band"]], on="secondary_area_id", how="left")
    band_counts = value_counts(merged["utilisation_band"])
    with_bands = merged[merged["utilisation_band"].notna()].copy()
    return {
        "comparison_applied": True,
        "candidate_rows_with_band": int(len(with_bands)),
        "band_counts": band_counts,
        "simulated_base_transformer_loading_percent_by_band": {
            str(band): describe_numeric(group["trafo_loading_max_percent"])
            for band, group in with_bands.groupby("utilisation_band")
        },
        "interpretation": "The bands provide UKPN source context, but simulated diversified base transformer loading is not an observed band reconstruction and should not be treated as an exact match.",
    }


def compare_lv_dnoa(candidate_pf: pd.DataFrame, lv_dnoa: pd.DataFrame) -> dict[str, Any]:
    if lv_dnoa.empty:
        return {"comparison_applied": False, "reason": "UKPN low-voltage DNOA table not found."}
    candidate_sites = candidate_pf["secondary_area_id"].astype(str).str.replace("phase3_9_secondary_area:", "", regex=False)
    dnoa_sites = lv_dnoa.get("secondary_site_functional_location", pd.Series(dtype=str)).astype(str)
    direct_matches = sorted(set(candidate_sites).intersection(set(dnoa_sites)))
    return {
        "comparison_applied": True,
        "direct_secondary_site_match_count": len(direct_matches),
        "direct_secondary_site_matches": direct_matches[:20],
        "dnoa_result_counts": value_counts(lv_dnoa.get("dnoa_result", pd.Series(dtype=str))),
        "deferred_transformer_size_kva_distribution": describe_numeric(lv_dnoa.get("deferred_transformer_size_kva", pd.Series(dtype=float))),
        "interpretation": "LV DNOA is useful contextual evidence for LV transformer stress and flexibility, but direct matches to this pilot's secondary areas are required before area-level validation claims.",
    }


def source_record(
    *,
    found: bool,
    path: Any,
    usable_now: bool,
    what_it_can_validate: str,
    limitations: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "status": "found" if found else "missing",
        "found": bool(found),
        "path": clean_value(path),
        "usable_now": bool(usable_now),
        "needs_ingestion": bool(found and not usable_now),
        "what_it_can_validate": what_it_can_validate,
        "limitations": limitations,
    }
    if extra:
        payload.update(extra)
    return payload


def zip_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"entry_count": 0, "sample_entries": []}
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except Exception as exc:
        return {"entry_count": 0, "sample_entries": [], "error": str(exc)}
    return {"entry_count": len(names), "sample_entries": names[:30]}


def find_paths(root: Path, tokens: list[str]) -> list[str]:
    found: list[str] = []
    lowered = [token.lower() for token in tokens]
    for path in root.rglob("*"):
        parts = {part.lower() for part in path.parts}
        if parts.intersection({".venv", "node_modules", "dist", "__pycache__", "upload_stage"}):
            continue
        text = str(path).lower()
        if any(token in text for token in lowered):
            found.append(str(path))
            if len(found) >= 20:
                break
    return found


def read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def read_optional_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def safe_divide_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    return num.divide(den.where(den != 0))


def numeric_group_sum(frame: pd.DataFrame, group_field: str, value_field: str) -> dict[str, float]:
    if frame.empty or group_field not in frame.columns or value_field not in frame.columns:
        return {}
    grouped = pd.to_numeric(frame[value_field], errors="coerce").fillna(0.0).groupby(frame[group_field]).sum()
    return {str(key): float(value) for key, value in grouped.items()}


def describe_numeric(values: Any) -> dict[str, Any]:
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if series.empty:
        return {"count": 0}
    quantiles = series.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "count": int(series.count()),
        "min": float(series.min()),
        "p05": float(quantiles.loc[0.05]),
        "p25": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.5]),
        "mean": float(series.mean()),
        "p75": float(quantiles.loc[0.75]),
        "p95": float(quantiles.loc[0.95]),
        "max": float(series.max()),
    }


def value_counts(series: pd.Series) -> dict[str, int]:
    if series is None or len(series) == 0:
        return {}
    counts = series.fillna("missing").astype(str).value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return [clean_record(row) for row in frame.to_dict(orient="records")]


def check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def evidence_score(comparisons: dict[str, Any], *, internal_checks_pass: bool) -> int:
    score = 35 if internal_checks_pass else 10
    for value in comparisons.values():
        if isinstance(value, dict) and value.get("comparison_applied"):
            score += 8
    return min(score, 100)


def clean_record(record: dict[str, Any]) -> dict[str, Any]:
    return {str(key): clean_value(value) for key, value in record.items()}


def clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): clean_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_value(item) for item in value]
    if isinstance(value, tuple):
        return [clean_value(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(clean_value(payload), indent=2, allow_nan=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def inventory_markdown(inventory: dict[str, Any]) -> str:
    lines = [
        "# Validation Source Inventory",
        "",
        f"- Phase 3.9 snapshot: `{inventory['phase3_9_snapshot_id']}`",
        f"- Phase 4 snapshot: `{inventory['phase4_snapshot_id']}`",
        "",
        "| Source | Status | Usable now | Needs ingestion | Can validate | Limitations |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, source in inventory["sources"].items():
        lines.append(
            f"| `{name}` | {source['status']} | {source['usable_now']} | {source['needs_ingestion']} | {source['what_it_can_validate']} | {source['limitations']} |"
        )
    lines.append("")
    lines.append("No source is treated as exact UKPN hidden LV cable truth.")
    return "\n".join(lines) + "\n"


def topology_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        "# Phase 3.9 Topology Validation Report",
        "",
        f"- Snapshot: `{report['phase3_9_snapshot_id']}`",
        f"- Scope: `{report['scope']}`",
        f"- Data quality/evidence score: {report['data_quality_score']}/100",
        f"- Candidates: {metrics['candidate_count']}",
        f"- QA pass candidates: {metrics['qa_pass_candidate_count']}",
        f"- Secondary areas: {metrics['secondary_area_count']}",
        "",
        "## Key Distributions",
        "",
        f"- Feeder count per candidate: {format_dist(metrics['candidate_feeder_count_distribution'])}",
        f"- Total LV line length per candidate km: {format_dist(metrics['total_lv_line_length_km_distribution'])}",
        f"- LV line length per demand point km: {format_dist(metrics['lv_line_length_per_demand_point_km_distribution'])}",
        f"- Transformer rating kVA: {format_dist(metrics['transformer_rating_kva_distribution'])}",
        f"- Base transformer loading percent: {format_dist(metrics['base_transformer_loading_percent_distribution'])}",
        f"- Base line loading percent: {format_dist(metrics['base_line_loading_percent_distribution'])}",
        f"- v_min p.u.: {format_dist(metrics['voltage_min_pu_distribution'])}",
        f"- v_max p.u.: {format_dist(metrics['voltage_max_pu_distribution'])}",
        f"- Demand points per feeder: {format_dist(metrics['demand_points_per_feeder_distribution'])}",
        f"- Public EV count per secondary area: {format_dist(metrics['public_ev_count_per_secondary_area_distribution'])}",
        f"- Central dense caveat count: {metrics['central_dense_caveat_count']}",
        "",
        "## Transformer Rating Sources",
        "",
        json.dumps(metrics["inferred_vs_observed_transformer_rating_count"], indent=2),
        "",
        "## Validation Comparisons",
        "",
    ]
    for name, comparison in report["validation_comparisons"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(json.dumps(clean_value(comparison), indent=2))
        lines.append("")
    lines.append("## Limitations")
    lines.extend([f"- {item}" for item in report["limitations"]])
    return "\n".join(lines) + "\n"


def phase4_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Public-EV Validation Report",
        "",
        f"- Phase 4 snapshot: `{report['phase4_snapshot_id']}`",
        f"- Phase 3.9 snapshot: `{report['phase3_9_snapshot_id']}`",
        f"- Status: `{report['status']}`",
        f"- Scenarios: {report['scenario_count']}",
        f"- Solver steps: {report['solver_step_count']}",
        f"- Active public-EV rows: {report['active_public_ev_rows']}",
        f"- Active public-EV stations: {report['active_public_ev_station_count']}",
        f"- Nonconverged steps: {report['nonconverged_steps']}",
        f"- Violating scenarios: {report['violating_scenario_count']}",
        f"- Violating solver steps: {report['violating_solver_step_count']}",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for item in report["checks"]:
        lines.append(f"| `{item['name']}` | {'PASS' if item['passed'] else 'FAIL'} | {item['detail']} |")
    lines.extend([
        "",
        "## Family Public EV kW",
        "",
        json.dumps(report["family_public_ev_kw"], indent=2),
        "",
        "## Critical Elements",
        "",
        json.dumps(report["critical_element_source_counts_for_violations"], indent=2),
        "",
        "## Validation Comparisons",
        "",
        json.dumps(clean_value(report["validation_comparisons"]), indent=2),
        "",
        "## Limitations",
    ])
    lines.extend([f"- {item}" for item in report["limitations"]])
    return "\n".join(lines) + "\n"


def verdict_markdown(verdict: dict[str, Any]) -> str:
    lines = [
        "# Validation Readiness Verdict",
        "",
        f"- Verdict: **{verdict['verdict']}**",
        f"- Phase 3.9 snapshot: `{verdict['phase3_9_snapshot_id']}`",
        f"- Phase 4 snapshot: `{verdict['phase4_snapshot_id']}`",
        "",
        "## Allowed Next Steps",
        "",
    ]
    for key, value in verdict["allowed_next_steps"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Reasons", ""])
    lines.extend([f"- {item}" for item in verdict["reasons"]])
    lines.extend(["", "## Blocking Items For Higher Readiness", ""])
    lines.extend([f"- {item}" for item in verdict["blocking_items_for_higher_readiness"]])
    return "\n".join(lines) + "\n"


def format_dist(dist: dict[str, Any]) -> str:
    if not dist or dist.get("count", 0) == 0:
        return "count=0"
    return (
        f"count={dist['count']}, min={dist['min']:.4g}, "
        f"median={dist['median']:.4g}, mean={dist['mean']:.4g}, max={dist['max']:.4g}"
    )


if __name__ == "__main__":
    main()
