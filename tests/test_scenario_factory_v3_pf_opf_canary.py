from __future__ import annotations

import builtins
import json
from pathlib import Path

import pandas as pd
import pytest

from implementation_root.scenario_factory.v3 import (
    ACPFResult,
    deterministic_canary_ac_pf,
    solve_ev_curtailment_proxy,
    write_pf_opf_canary_outputs,
    write_pf_opf_solver_outputs_from_scenario_snapshot,
)
from implementation_root.scenario_factory.v3.pf_runner import run_ac_pf


def test_pf_wrapper_handles_missing_pandapower_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "pandapower":
            raise ImportError("unit-test missing pandapower")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    result = run_ac_pf(net=object())

    assert not result.converged
    assert result.error is not None
    assert result.error.startswith("pandapower_unavailable:ImportError")


def test_opf_proxy_is_deterministic_and_preserves_energy_balance() -> None:
    def evaluator(served_fraction: float) -> ACPFResult:
        return deterministic_canary_ac_pf(4.0, served_fraction=served_fraction)

    left = solve_ev_curtailment_proxy(64.0, evaluator, max_iterations=12)
    right = solve_ev_curtailment_proxy(64.0, evaluator, max_iterations=12)

    assert left.served_fraction == right.served_fraction
    assert left.served_ev_kwh == right.served_ev_kwh
    assert left.curtailed_ev_kwh == right.curtailed_ev_kwh
    assert left.served_ev_kwh + left.curtailed_ev_kwh == pytest.approx(64.0)
    assert left.post_control_feasible


def test_pf_opf_canary_writes_required_label_contracts(tmp_path: Path) -> None:
    solver_root = tmp_path / "solver" / "snapshot=pf_surrogate_v3_canary"
    scenario_root = tmp_path / "scenario_factory" / "snapshot=pf_surrogate_v3_canary"

    outputs = write_pf_opf_canary_outputs(
        scenario_root=scenario_root,
        solver_root=solver_root,
        area_count=5,
    )

    required = {
        "labels",
        "pf_node_labels",
        "pf_edge_labels",
        "per_step_summary",
        "timeseries_margins",
        "boundary_ladder_summary",
        "opf_proxy_labels",
        "run_manifest",
        "class_distribution",
        "class_distribution_json",
        "class_distribution_md",
        "subclass_distribution",
        "canary_balance_decision",
    }
    assert required == set(outputs)
    for path in outputs.values():
        assert path.exists(), path
        assert path.stat().st_size > 0

    labels = pd.read_parquet(outputs["labels"])
    node_labels = pd.read_parquet(outputs["pf_node_labels"])
    edge_labels = pd.read_parquet(outputs["pf_edge_labels"])
    opf_labels = pd.read_parquet(outputs["opf_proxy_labels"])
    class_distribution = pd.read_parquet(outputs["class_distribution"])
    subclass_distribution = pd.read_parquet(outputs["subclass_distribution"])
    balance_decision = json.loads(outputs["canary_balance_decision"].read_text(encoding="utf-8"))
    manifest = json.loads(outputs["run_manifest"].read_text(encoding="utf-8"))

    assert len(labels) == 15
    assert len(node_labels) == 45
    assert len(edge_labels) == 30
    assert len(opf_labels) == 15
    assert set(labels["scenario_suite"]) == {"pf_surrogate_v3"}
    assert {"primary_class_canonical", "primary_subclass", "regression_eligible"} <= set(labels.columns)
    assert labels["primary_subclass"].astype(str).str.contains("-|INFEASIBLE", regex=True).all()
    assert bool(labels.loc[labels["primary_class_canonical"].eq("INFEASIBLE"), "regression_eligible"].any()) is False
    assert set(labels["pf_detail_mode"]) == {"critical"}
    assert labels["ac_pf_before_control_recorded"].all()
    assert labels["critical_pf_not_full_timeslice"].all()
    assert opf_labels["opf_proxy_recorded"].all()
    assert opf_labels["post_control_ac_pf_validation_recorded"].all()
    assert opf_labels["opf_proxy_is_not_full_ac_opf"].all()
    assert {"post_control_primary_class_canonical", "post_control_primary_subclass", "false_feasible"} <= set(opf_labels.columns)
    assert (
        opf_labels["served_ev_kwh"] + opf_labels["curtailed_ev_kwh"]
    ).equals(opf_labels["requested_ev_kwh"])
    assert not class_distribution.empty
    assert not subclass_distribution.empty
    assert {"class_balance_pass", "subclass_coverage_pass", "infeasible_target_pass"} <= set(balance_decision)
    assert manifest["status"] == "complete"
    assert manifest["full_generation_started"] is False
    assert manifest["opf_proxy_is_not_full_ac_opf"] is True
    assert manifest["critical_pf_not_full_timeslice"] is True
    assert "does not claim hidden UKPN LV cable truth" in manifest["note"]


def test_pf_opf_canary_consumes_agent05_scenario_snapshot(tmp_path: Path) -> None:
    scenario_root = tmp_path / "scenario_factory" / "snapshot=pf_surrogate_v3_canary"
    scenario_root.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "scenario_id": "agent05::area-1::safe",
                "graph_id": "agent05::area-1::safe",
                "secondary_area_id": "area-1",
                "scenario_family": "production_current_public_ev_proxy",
                "target_tier": "SAFE",
                "total_ev_energy_kwh": 12.0,
                "total_ev_peak_kw": 7.4,
                "boundary_selected_score": 0.40,
            },
            {
                "scenario_id": "agent05::area-1::near",
                "graph_id": "agent05::area-1::near",
                "secondary_area_id": "area-1",
                "scenario_family": "boundary_near_2",
                "target_tier": "NEAR",
                "total_ev_energy_kwh": 24.0,
                "total_ev_peak_kw": 22.0,
                "boundary_selected_score": 0.95,
            },
        ]
    ).to_parquet(scenario_root / "scenarios.parquet", index=False)

    outputs = write_pf_opf_canary_outputs(
        scenario_root=scenario_root,
        solver_root=tmp_path / "solver" / "snapshot=pf_surrogate_v3_canary",
        area_count=5,
    )

    labels = pd.read_parquet(outputs["labels"])
    opf = pd.read_parquet(outputs["opf_proxy_labels"])
    manifest = json.loads(outputs["run_manifest"].read_text(encoding="utf-8"))

    assert len(labels) == 2
    assert len(opf) == 2
    assert set(labels["scenario_source"]) == {"agent05_scenario_snapshot"}
    assert set(labels["scenario_id"]) == {"agent05::area-1::safe", "agent05::area-1::near"}
    assert manifest["canary_type"] == "agent05_scenario_snapshot"
    assert manifest["scenario_count"] == 2


def test_solver_snapshot_writer_requires_scenarios_by_default(tmp_path: Path) -> None:
    missing = tmp_path / "scenario_factory" / "snapshot=missing"

    with pytest.raises(FileNotFoundError, match="Missing V3 scenario snapshot"):
        write_pf_opf_solver_outputs_from_scenario_snapshot(
            scenario_root=missing,
            solver_root=tmp_path / "solver" / "snapshot=missing",
        )


def test_pf_opf_canary_outputs_are_deterministic(tmp_path: Path) -> None:
    left = write_pf_opf_canary_outputs(
        scenario_root=tmp_path / "left_scenarios",
        solver_root=tmp_path / "left_solver",
        area_count=5,
    )
    right = write_pf_opf_canary_outputs(
        scenario_root=tmp_path / "right_scenarios",
        solver_root=tmp_path / "right_solver",
        area_count=5,
    )

    left_labels = pd.read_parquet(left["labels"])
    right_labels = pd.read_parquet(right["labels"])
    left_opf = pd.read_parquet(left["opf_proxy_labels"])
    right_opf = pd.read_parquet(right["opf_proxy_labels"])

    pd.testing.assert_frame_equal(left_labels, right_labels)
    pd.testing.assert_frame_equal(left_opf, right_opf)
