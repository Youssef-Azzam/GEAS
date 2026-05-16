from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"


def _latest_phase4_metadata() -> dict:
    latest_path = IMPLEMENTATION_ROOT / "solver" / "latest_snapshot.json"
    assert latest_path.exists(), "Phase 4 latest snapshot pointer is missing."
    metadata = json.loads(latest_path.read_text(encoding="utf-8-sig"))
    assert not str(metadata["scenario_batch_id"]).startswith("smoke_")
    return metadata


def _paths(metadata: dict) -> dict[str, Path]:
    return {
        "scenario_root": Path(metadata["scenario_root"]),
        "solver_root": Path(metadata["solver_root"]),
        "reports_root": Path(metadata["reports_root"]),
        "docs_root": Path(metadata["docs_root"]),
    }


def _load_phase4_tables() -> dict[str, pd.DataFrame]:
    metadata = _latest_phase4_metadata()
    paths = _paths(metadata)
    for name, path in paths.items():
        assert path.exists(), f"Phase 4 {name} does not exist: {path}"

    scenario_root = paths["scenario_root"]
    solver_root = paths["solver_root"]
    reports_root = paths["reports_root"]
    return {
        "metadata": pd.DataFrame([metadata]),
        "scenario_manifest": pd.read_csv(scenario_root / "scenario_manifest.csv"),
        "time_grid": pd.read_csv(scenario_root / "time_grid.csv"),
        "source_time_policy": pd.read_csv(scenario_root / "source_time_policy.csv"),
        "public_ev_behaviour_profile": pd.read_csv(scenario_root / "public_ev_behaviour_profile.csv"),
        "injection_timeseries": pd.read_csv(scenario_root / "injection_timeseries.csv"),
        "nodal_injections": pd.read_csv(scenario_root / "nodal_injections.csv"),
        "solver_step_results": pd.read_csv(solver_root / "solver_step_results.csv"),
        "solver_scenario_summary": pd.read_csv(solver_root / "solver_scenario_summary.csv"),
        "stress_metrics": pd.read_csv(solver_root / "stress_metrics.csv"),
        "repair_actions": pd.read_csv(solver_root / "repair_actions.csv"),
        "convergence_log": pd.read_csv(solver_root / "convergence_log.csv"),
        "qa_report": pd.read_csv(reports_root / "phase4_qa_report.csv"),
    }


def test_phase4_latest_snapshot_points_to_completed_batch() -> None:
    metadata = _latest_phase4_metadata()
    assert metadata["scenario_batch_id"]
    assert metadata["bridge_snapshot_id"]
    assert metadata["topology_snapshot_id"]
    assert metadata["topology_consumed"] is True
    assert metadata["graph_snapshot_id"]
    assert metadata["canonical_snapshot_id"]
    assert Path(metadata["scenario_root"]).name == f"snapshot={metadata['scenario_batch_id']}"
    assert Path(metadata["solver_root"]).name == f"snapshot={metadata['scenario_batch_id']}"


def test_phase4_tables_are_readable_and_row_complete() -> None:
    tables = _load_phase4_tables()
    manifest = tables["scenario_manifest"]
    time_grid = tables["time_grid"]
    public_profile = tables["public_ev_behaviour_profile"]
    injection = tables["injection_timeseries"]
    solver_steps = tables["solver_step_results"]
    solver_summary = tables["solver_scenario_summary"]

    assert len(manifest) >= 500
    assert len(time_grid) == 48
    assert len(public_profile) == len(time_grid)
    assert set(time_grid["time_resolution_minutes"]).issubset({15, 30})
    assert len(injection) == len(manifest) * len(time_grid)
    assert len(solver_steps) == len(manifest) * len(time_grid)
    assert len(solver_summary) == len(manifest)
    assert set(manifest["topology_consumed"].astype(str).str.lower()) == {"true"}
    assert set(manifest["topology_source"]).issubset(
        {
            "phase3_9_london_rnm_lite",
            "phase3_8_electrical_node_topology",
            "phase3_7_road_constrained_synthetic_cables",
            "phase3_6_synthetic_underground_cables",
        }
    )
    assert "latin_hypercube_probabilistic_coverage" in set(manifest["scenario_sampling_method"])
    assert manifest["route_truth_status"].astype(str).str.contains("not_observed_ukpn_cable", regex=False).all()


def test_phase4_scenario_family_and_injection_contract() -> None:
    tables = _load_phase4_tables()
    manifest = tables["scenario_manifest"]
    injection = tables["injection_timeseries"]
    nodal = tables["nodal_injections"]

    required_families = {
        "base_no_ev",
        "depot_historical_replay",
        "depot_unmanaged",
        "depot_smart",
        "public_ev_pressure_medium",
        "public_ev_pressure_low",
        "public_ev_pressure_high",
        "stress_boundary",
        "uncertainty_bridge_alternative",
        "repair_case",
    }
    assert required_families.issubset(set(manifest["scenario_family"]))
    assert injection["depot_background_kw"].sum() > 0
    assert injection["depot_ev_kw"].sum() > 0
    assert injection["public_ev_kw"].sum() > 0
    assert "duration_aware" in str(tables["public_ev_behaviour_profile"]["profile_source"].iloc[0])
    assert tables["public_ev_behaviour_profile"]["dundee_sessions_used"].iloc[0] > 0
    assert {"depot_background", "depot_ev", "public_ev_ambient"}.issubset(set(nodal["component"]))
    assert nodal["active_power_kw"].sum() > 0
    assert nodal["confidence"].between(0, 1).all()


def test_phase4_solver_and_repair_outputs_are_complete() -> None:
    tables = _load_phase4_tables()
    manifest = tables["scenario_manifest"]
    solver_steps = tables["solver_step_results"]
    solver_summary = tables["solver_scenario_summary"]
    repairs = tables["repair_actions"]
    stress = tables["stress_metrics"]
    convergence = tables["convergence_log"]

    assert set(solver_summary["scenario_id"]) == set(manifest["scenario_id"])
    assert set(stress["scenario_id"]) == set(manifest["scenario_id"])
    assert set(repairs["scenario_id"]) == set(manifest["scenario_id"])
    assert len(convergence) == len(solver_steps)
    assert solver_steps["converged"].astype(str).str.lower().isin(["true", "1"]).any()
    assert solver_summary["overall_tier"].isin(["safe", "near", "violation", "infeasible"]).all()
    assert stress["stress_max"].ge(0).all()


def test_phase4_qa_report_and_docs_are_valid() -> None:
    metadata = _latest_phase4_metadata()
    paths = _paths(metadata)
    qa = pd.read_csv(paths["reports_root"] / "phase4_qa_report.csv")
    status_statement = (paths["docs_root"] / "phase4_status_statement.md").read_text(encoding="utf-8")
    data_dictionary = (paths["docs_root"] / "phase4_data_dictionary.md").read_text(encoding="utf-8")

    assert set(qa["status"]).issubset({"pass", "fail"})
    assert len(qa) > 0
    assert "Phase 5 validation" in status_statement
    assert "engineering draft results" in status_statement
    assert "`scenario_manifest`" in data_dictionary
    assert "`solver_step_results`" in data_dictionary
