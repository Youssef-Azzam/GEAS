from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from implementation_root.scenario_factory.v3 import (
    BOUNDARY_HEAVY_RECOVERY_FAMILY_SPECS,
    EMPIRICAL_BALANCED_V2_FAMILY_SPECS,
    GENERATOR_FAMILIES,
    ScenarioFactoryV3Config,
    family_specs_for_mode,
    write_pf_surrogate_v3_canary_scenarios,
)


def test_v3_canary_scenario_builder_writes_ev_active_contract(tmp_path: Path) -> None:
    report_root = tmp_path / "reports"
    report_root.mkdir()
    _synthetic_ev_sessions().to_parquet(report_root / "ev_session_library.parquet", index=False)
    _synthetic_pcc_assignments().to_parquet(report_root / "pcc_assignment.parquet", index=False)
    _synthetic_base_loads().to_parquet(report_root / "base_load_calibration.parquet", index=False)

    outputs = write_pf_surrogate_v3_canary_scenarios(
        report_root=report_root,
        output_root=tmp_path / "scenario_factory" / "snapshot=pf_surrogate_v3_canary",
        area_count=5,
    )

    assert outputs["scenarios"].exists()
    assert outputs["scenario_manifest"].exists()
    scenarios = pd.read_parquet(outputs["scenarios"])
    manifest = json.loads(outputs["scenario_manifest"].read_text(encoding="utf-8"))

    assert not scenarios.empty
    assert scenarios["ev_activity_present"].all()
    assert (scenarios["session_count"] > 0).all()
    assert (scenarios["total_ev_energy_kwh"] > 0).all()
    assert (scenarios["total_ev_peak_kw"] > 0).all()
    assert not scenarios["global_alpha_used"].any()
    assert scenarios["count_growth_used"].all()
    assert scenarios["boundary_search_used"].all()
    assert scenarios["empirical_replay_used"].all()
    assert scenarios["stratified_sampling_used"].all()
    assert {"session_sampling_policy", "session_use_case_mix_json", "charger_current_mix_json"} <= set(scenarios.columns)
    assert scenarios["session_use_case_mix_json"].astype(str).str.startswith("{").all()
    assert scenarios["charger_current_mix_json"].astype(str).str.startswith("{").all()
    assert set(manifest["generator_families"]) == set(GENERATOR_FAMILIES)
    assert all(manifest["generator_family_coverage"].values())
    assert manifest["all_scenarios_have_ev_activity"] is True
    assert manifest["global_alpha_used"] is False
    assert manifest["full_generation_started"] is False
    assert manifest["active_learning_hook_present"] is True
    assert manifest["do_not_claim_hidden_ukpn_lv_cable_truth"] is True


def test_v3_canary_scenario_builder_records_search_and_reduction_metadata(tmp_path: Path) -> None:
    report_root = tmp_path / "reports"
    report_root.mkdir()
    _synthetic_ev_sessions().to_parquet(report_root / "ev_session_library.parquet", index=False)
    _synthetic_pcc_assignments().to_parquet(report_root / "pcc_assignment.parquet", index=False)
    _synthetic_base_loads().to_parquet(report_root / "base_load_calibration.parquet", index=False)

    outputs = write_pf_surrogate_v3_canary_scenarios(
        report_root=report_root,
        output_root=tmp_path / "scenario_factory" / "snapshot=pf_surrogate_v3_canary",
        area_count=5,
    )
    scenarios = pd.read_parquet(outputs["scenarios"])

    evaluated_counts = scenarios["boundary_evaluated_counts_json"].map(json.loads)
    count_ladders = scenarios["count_growth_ladder_json"].map(json.loads)

    assert evaluated_counts.map(len).gt(0).all()
    assert evaluated_counts.map(lambda values: all(isinstance(value, int) for value in values)).all()
    assert count_ladders.map(len).gt(0).all()
    assert scenarios["scenario_reduction_selected"].any()
    assert scenarios["representative_weight"].sum() > 0
    assert scenarios["rare_event_sampling_used"].any()
    assert scenarios["active_learning_hook_used"].any()
    assert "rare_event_iteration" in json.loads(outputs["scenario_manifest"].read_text(encoding="utf-8"))


def test_boundary_heavy_recovery_mode_marks_boundary_training_and_keeps_alpha_off(tmp_path: Path) -> None:
    report_root = tmp_path / "reports"
    report_root.mkdir()
    _synthetic_ev_sessions().to_parquet(report_root / "ev_session_library.parquet", index=False)
    _synthetic_pcc_assignments().to_parquet(report_root / "pcc_assignment.parquet", index=False)
    _synthetic_base_loads().to_parquet(report_root / "base_load_calibration.parquet", index=False)

    cfg = ScenarioFactoryV3Config(
        project_root=tmp_path,
        class_balance_mode="boundary_heavy_recovery",
        canary_area_min=1,
        canary_area_max=5,
    )
    outputs = write_pf_surrogate_v3_canary_scenarios(
        report_root=report_root,
        output_root=tmp_path / "scenario_factory" / "snapshot=pf_surrogate_v3_boundary_heavy",
        config=cfg,
        area_count=5,
    )
    scenarios = pd.read_parquet(outputs["scenarios"])

    assert len(BOUNDARY_HEAVY_RECOVERY_FAMILY_SPECS) == 14
    assert scenarios["class_balance_mode"].eq("boundary_heavy_recovery").all()
    assert not scenarios["global_alpha_used"].any()
    assert "boundary_training" in set(scenarios["scenario_generation_role"])
    assert scenarios.loc[scenarios["scenario_group"].eq("boundary"), "pcc_cap_multiplier"].max() > 1.0
    assert scenarios["boundary_evaluated_counts_json"].map(json.loads).map(len).gt(0).all()


def test_empirical_balanced_v2_mode_has_unique_recipe_and_forced_infeasible_probe() -> None:
    cfg = ScenarioFactoryV3Config(class_balance_mode="empirical_balanced_v2")
    cfg.validate()

    specs = family_specs_for_mode("empirical_balanced_v2")
    names = [spec.scenario_family for spec in specs]
    target_counts = pd.Series([spec.target_tier for spec in specs]).value_counts().to_dict()

    assert specs == EMPIRICAL_BALANCED_V2_FAMILY_SPECS
    assert len(specs) == 14
    assert len(set(names)) == len(names)
    assert target_counts == {"NEAR": 9, "VIOLATION": 4, "INFEASIBLE": 1}
    assert sum(spec.force_classification_infeasible for spec in specs) == 1
    assert [spec.scenario_family for spec in specs if spec.force_classification_infeasible] == [
        "rare_infeasible_probe_eb2_01"
    ]


def _synthetic_ev_sessions() -> pd.DataFrame:
    rows = []
    sources = ["acn_data", "dundee_public_sessions", "optimise_prime_ws1_fleet_charging"]
    for idx in range(60):
        rows.append(
            {
                "session_id": f"s-{idx:03d}",
                "source_dataset": sources[idx % len(sources)],
                "site_type": "public" if idx % 3 else "fleet",
                "arrival_step": idx % 48,
                "duration_steps": 2 + idx % 6,
                "energy_kwh": 5.0 + idx % 12,
                "peak_kw": 3.5 + idx % 8,
                "charger_rating_kw": 22.0,
                "power_factor": 0.98,
                "source_path": "synthetic_test",
                "quality": "observed",
                "session_use_case": (
                    "workplace_ac"
                    if sources[idx % len(sources)] == "acn_data"
                    else "public_dc"
                    if sources[idx % len(sources)] == "dundee_public_sessions"
                    else "home_residential_ac"
                ),
                "charger_current_type": "dc" if sources[idx % len(sources)] == "dundee_public_sessions" else "ac",
            }
        )
    return pd.DataFrame(rows)


def _synthetic_pcc_assignments() -> pd.DataFrame:
    rows = []
    for area_idx in range(5):
        area_id = f"area-{area_idx}"
        for station_idx in range(4):
            rows.append(
                {
                    "asset_id": f"station-{area_idx}-{station_idx}",
                    "station_type": "public",
                    "requested_peak_kw": 7.4 + station_idx,
                    "requested_energy_kwh": 10.0,
                    "secondary_area_id": area_id,
                    "source_node_id": f"source-{area_idx}-{station_idx}",
                    "source_dataset": "ukpn_public_ev_station_inventory",
                    "pcc_node_id": f"pcc-{area_idx}",
                    "connection_role": "secondary_pcc",
                    "pcc_max_connection_kw": 300.0,
                    "pcc_path_thermal_headroom_kw": 250.0,
                    "pcc_voltage_headroom_pu": 0.05,
                    "pcc_evidence_quality": "unit_test",
                    "status": "assigned",
                    "reasons": "",
                    "utilisation_percent": 10.0,
                }
            )
    return pd.DataFrame(rows)


def _synthetic_base_loads() -> pd.DataFrame:
    rows = []
    for area_idx in range(5):
        rows.append(
            {
                "secondary_area_id": f"area-{area_idx}",
                "secondary_site_id": f"site-{area_idx}",
                "base_peak_kw": 40.0 + area_idx,
                "base_mean_kw": 20.0,
                "daily_energy_kwh": 480.0,
                "transformer_kva": 500.0,
                "customer_count": 100,
                "utilisation_band": "20-40%",
                "utilisation_midpoint_pct": 30.0,
                "utilisation_alignment_error": 0.0,
                "evidence_quality": "unit_test",
                "base_load_quality": "ukpn_utilisation_calibrated",
                "source_dataset": "unit_test",
                "load_shape_source": "unit_test",
                "scaling_factor": 1.0,
                "measured_load_claim": False,
                "proxy_only": False,
                "caveat": "unit test",
            }
        )
    return pd.DataFrame(rows)
