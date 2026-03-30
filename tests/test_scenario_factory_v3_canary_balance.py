from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from implementation_root.scenario_factory.v3.canary_balance import (
    evaluate_canary_balance,
    run_iterative_canary_balance,
    run_scenario_factory_canary_balance_loop,
    write_canary_balance_artifacts,
)
from implementation_root.surrogate.pf_opf_v2.class_policy import PRIMARY_SUBCLASSES, stamp_class_policy


def test_canary_balance_accepts_all_subclasses_and_infeasible_target(tmp_path: Path) -> None:
    labels = _balanced_labels()

    decision = evaluate_canary_balance(labels, full_run=True)

    assert decision["class_balance_pass"] is True
    assert decision["subclass_coverage_pass"] is True
    assert decision["subclass_min_share_pass"] is True
    assert decision["infeasible_target_pass"] is True
    assert decision["accepted_for_full_run"] is True
    assert decision["next_iteration_recommendation"] == "promote_to_20_area_all48_validation_canary"

    outputs = write_canary_balance_artifacts(labels, tmp_path, full_run=True)
    assert set(outputs) == {
        "class_distribution",
        "class_distribution_json",
        "class_distribution_md",
        "subclass_distribution",
        "canary_balance_decision",
    }
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    class_distribution = pd.read_parquet(outputs["class_distribution"])
    subclass_distribution = pd.read_parquet(outputs["subclass_distribution"])
    artifact_decision = json.loads(outputs["canary_balance_decision"].read_text(encoding="utf-8"))

    assert set(class_distribution["primary_class"]) == {"SAFE", "NEAR", "VIOLATION", "INFEASIBLE"}
    assert set(subclass_distribution["primary_subclass"]) == set(PRIMARY_SUBCLASSES)
    assert artifact_decision["accepted_for_full_run"] is True


def test_canary_balance_recommends_missing_violation_and_infeasible_rows() -> None:
    labels = pd.DataFrame(
        [
            {
                "scenario_id": f"safe-{idx}",
                "primary_class": "SAFE",
                "pf_converged": True,
                "v_min_pu": 1.0,
                "v_max_pu": 1.0,
                "max_line_loading_percent": 50.0,
                "max_trafo_loading_percent": 50.0,
            }
            for idx in range(20)
        ]
        + [
            {
                "scenario_id": f"near-{idx}",
                "primary_class": "NEAR",
                "pf_converged": True,
                "v_min_pu": 0.965,
                "v_max_pu": 1.0,
                "max_line_loading_percent": 91.0,
                "max_trafo_loading_percent": 50.0,
            }
            for idx in range(5)
        ]
    )

    decision = evaluate_canary_balance(labels)

    assert decision["accepted_for_full_run"] is False
    assert decision["infeasible_target_pass"] is False
    assert decision["subclass_coverage_pass"] is False
    assert decision["next_iteration_recommendation"].startswith("too_much_safe:")


def test_infeasible_is_classification_only_not_regression_eligible() -> None:
    labels = stamp_class_policy(_balanced_labels())
    infeasible = labels[labels["primary_class_canonical"].eq("INFEASIBLE")]
    converged = labels[labels["primary_class_canonical"].ne("INFEASIBLE")]

    assert not infeasible.empty
    assert bool(infeasible["regression_eligible"].any()) is False
    assert bool(converged["regression_eligible"].all()) is True


def test_iterative_canary_balance_stops_when_iteration_passes(tmp_path: Path) -> None:
    def runner(iteration: int, recommendation: str) -> dict[str, object]:
        if iteration == 1:
            labels = pd.DataFrame(
                [
                    {
                        "scenario_id": "too-safe",
                        "primary_class": "SAFE",
                        "pf_converged": True,
                        "v_min_pu": 1.0,
                        "v_max_pu": 1.0,
                        "max_line_loading_percent": 50.0,
                        "max_trafo_loading_percent": 50.0,
                    }
                ]
            )
        else:
            labels = _balanced_labels()
        labels["iteration_recommendation_seen"] = recommendation
        return {"labels": labels}

    report = run_iterative_canary_balance(runner, tmp_path, max_iterations=5)

    assert report["accepted_for_full_run"] is True
    assert report["iteration_count"] == 2
    assert (tmp_path / "canary_loop_report.json").exists()
    assert (tmp_path / "iteration_01" / "canary_balance_decision.json").exists()
    assert (tmp_path / "iteration_02" / "canary_balance_decision.json").exists()


def test_concrete_scenario_factory_canary_loop_writes_iteration_artifacts(tmp_path: Path) -> None:
    report = run_scenario_factory_canary_balance_loop(
        report_root=tmp_path / "reports",
        project_root=tmp_path,
        output_root=tmp_path / "loop_report",
        scenario_base_root=tmp_path / "scenario_factory",
        solver_base_root=tmp_path / "solver",
        qa_report_root=tmp_path / "qa",
        area_count=5,
        max_iterations=3,
        ev_sessions=_synthetic_ev_sessions(),
        pcc_assignments=_synthetic_pcc_assignments(),
        base_loads=_synthetic_base_loads(),
    )

    assert report["iteration_count"] == 2
    assert report["accepted_for_full_run"] is True
    assert report["pf_campaign_mode"] == "sampled6"
    final_iteration = report["history"][-1]
    assert final_iteration["pf_detail_mode"] == "sampled"
    assert Path(final_iteration["solver_root"]).exists()
    assert not final_iteration["missing_subclasses"]
    labels = pd.read_parquet(final_iteration["solver_outputs"]["labels"])
    per_step = pd.read_parquet(final_iteration["solver_outputs"]["per_step_summary"])
    assert set(labels["pf_detail_mode"]) == {"sampled"}
    assert set(per_step["time_index"].unique()) == {0, 8, 16, 24, 32, 40}
    assert len(per_step) == len(labels) * 6
    assert (tmp_path / "loop_report" / "scenario_factory_canary_loop_report.json").exists()
    assert (tmp_path / "loop_report" / "iteration_02" / "class_distribution.parquet").exists()
    assert (tmp_path / "qa" / "iteration_02" / "qa_gate_rows.parquet").exists()


def _balanced_labels() -> pd.DataFrame:
    cases = {
        "SAFE-1": (1.000, 1.000, 50.0, 50.0, True),
        "SAFE-2": (0.985, 1.000, 50.0, 50.0, True),
        "SAFE-3": (0.971, 1.000, 88.0, 50.0, True),
        "NEAR-1": (0.965, 1.000, 91.0, 50.0, True),
        "NEAR-2": (0.955, 1.000, 95.0, 50.0, True),
        "NEAR-3": (0.951, 1.000, 99.0, 50.0, True),
        "VIOLATION-1": (0.949, 1.000, 101.0, 50.0, True),
        "VIOLATION-2": (0.935, 1.000, 107.0, 50.0, True),
        "VIOLATION-3": (0.920, 1.000, 115.0, 50.0, True),
        "INFEASIBLE": (None, None, None, None, False),
    }
    rows = []
    for subclass, (v_min, v_max, line, trafo, converged) in cases.items():
        repeat = 10
        primary = "INFEASIBLE" if subclass == "INFEASIBLE" else subclass.split("-")[0]
        for idx in range(repeat):
            rows.append(
                {
                    "scenario_id": f"{subclass}-{idx}",
                    "primary_class": primary,
                    "pf_converged": converged,
                    "v_min_pu": v_min,
                    "v_max_pu": v_max,
                    "max_line_loading_percent": line,
                    "max_trafo_loading_percent": trafo,
                }
            )
    return pd.DataFrame(rows)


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
                "session_use_case": "public_dc" if idx % 3 else "fleet_depot",
                "charger_current_type": "dc" if idx % 3 else "ac",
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
                    "source_dataset": "unit_test",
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
