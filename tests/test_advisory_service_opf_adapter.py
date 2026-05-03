from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.opf_adapter import (
    OpfAdapterError,
    OpfProposalAdapter,
    PreparedOpfProposal,
    _build_isolated_injections,
)


def _prepared(tmp_path: Path) -> PreparedOpfProposal:
    output = tmp_path / "opf_output"
    output.mkdir()
    return PreparedOpfProposal(
        job_root=tmp_path,
        topology_root=tmp_path,
        scenario_root=tmp_path,
        pf_label_root=tmp_path,
        solver_output_root=output,
        scenario_id="opf-fallback-scenario",
        baseline_scenario_id="scenario-safe",
        node_id="node-a",
        input_hash="sha256:input",
    )


def _write_outputs(prepared: PreparedOpfProposal, *, converged: bool = True) -> None:
    pd.DataFrame(
        [
            {
                "scenario_id": prepared.scenario_id,
                "solver_status_detail": "solved",
                "valid_for_regression": True,
                "all48_complete": True,
                "total_served_ev_kwh": 240.0,
                "total_unserved_ev_kwh": 0.0,
                "energy_conservation_error_kwh": 0.0,
            }
        ]
    ).to_parquet(prepared.solver_output_root / "opf_ac_schedule_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": prepared.scenario_id,
                "controllable_terminal_id": "node-a",
                "time_index": step,
                "optimized_ev_p_kw": 10.0,
            }
            for step in range(48)
        ]
    ).to_parquet(prepared.solver_output_root / "opf_ac_terminal_labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": prepared.scenario_id,
                "time_index": step,
                "post_control_pf_converged": converged,
                "post_control_v_min_pu": 0.98,
                "post_control_max_line_loading_percent": 70.0,
                "post_control_max_trafo_loading_percent": 72.0,
                "voltage_constraints_satisfied": True,
                "thermal_constraints_satisfied": True,
                "line_constraints_satisfied": True,
                "trafo_constraints_satisfied": True,
            }
            for step in range(48)
        ]
    ).to_parquet(prepared.solver_output_root / "opf_ac_constraint_labels.parquet", index=False)
    pd.DataFrame([{"scenario_id": prepared.scenario_id, "runtime_seconds": 2.0}]).to_parquet(
        prepared.solver_output_root / "opf_ac_solver_status.parquet",
        index=False,
    )


def test_exact_solver_outputs_build_a_48_step_validated_result(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    _write_outputs(prepared)
    proposal = demo_proposal("safe").model_copy(
        update={
            "metadata": {"scenario_id": "scenario-safe"},
            "submitted_schedule": [
                step.model_copy(update={"node_id": "node-a"})
                for step in demo_proposal("safe").submitted_schedule
            ],
        }
    )

    result = OpfProposalAdapter(AdvisorySettings(fallback_output_root=tmp_path)).result_from_outputs(
        proposal=proposal,
        job_id="fallback-1",
        prepared=prepared,
        runtime_seconds=2.0,
    )

    assert result.status == "complete"
    assert result.exact_proposal_match is True
    assert result.feasible is True
    assert result.ac_pf_validation_status == "passed"
    assert len(result.counter_offer.recommended_max_ev_kw_by_time) == 48
    assert result.manifest_hash.startswith("sha256:")


def test_nonconverged_ac_pf_result_fails_closed(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    _write_outputs(prepared, converged=False)
    proposal = demo_proposal("safe")

    result = OpfProposalAdapter(AdvisorySettings(fallback_output_root=tmp_path)).result_from_outputs(
        proposal=proposal,
        job_id="fallback-1",
        prepared=prepared,
        runtime_seconds=2.0,
    )

    assert result.status == "failed"
    assert result.feasible is False
    assert result.ac_pf_validation_status == "failed"


def test_tiny_solver_energy_residual_uses_campaign_tolerance(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    _write_outputs(prepared)
    schedule_path = prepared.solver_output_root / "opf_ac_schedule_labels.parquet"
    schedule = pd.read_parquet(schedule_path)
    schedule["energy_conservation_error_kwh"] = 1e-5
    schedule["total_original_ev_kwh"] = 240.0
    schedule.to_parquet(schedule_path, index=False)

    result = OpfProposalAdapter(AdvisorySettings(fallback_output_root=tmp_path)).result_from_outputs(
        proposal=demo_proposal("safe"),
        job_id="fallback-1",
        prepared=prepared,
        runtime_seconds=2.0,
    )

    assert result.status == "complete"
    assert result.energy_conservation_passed is True


def test_missing_exact_terminal_result_is_rejected(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    _write_outputs(prepared)
    terminal_path = prepared.solver_output_root / "opf_ac_terminal_labels.parquet"
    terminal = pd.read_parquet(terminal_path)
    terminal["controllable_terminal_id"] = "different-node"
    terminal.to_parquet(terminal_path, index=False)

    with pytest.raises(OpfAdapterError, match="exact selected station/PCC terminal"):
        OpfProposalAdapter(AdvisorySettings(fallback_output_root=tmp_path)).result_from_outputs(
            proposal=demo_proposal("safe"),
            job_id="fallback-1",
            prepared=prepared,
            runtime_seconds=2.0,
        )


def test_isolated_runtime_ev_rows_add_controllable_flag_when_source_schema_lacks_it() -> None:
    baseline = pd.DataFrame(
        [
            {
                "scenario_id": "scenario-safe",
                "electrical_node_id": "node-base",
                "time_index": step,
                "injection_type": "base_calibrated_load",
                "p_kw": 1.0,
                "q_kvar": 0.2,
                "synthetic_ev_session": False,
            }
            for step in range(48)
        ]
    )
    proposal = demo_proposal("safe").model_copy(
        update={
            "submitted_schedule": [
                step.model_copy(update={"node_id": "node-a"})
                for step in demo_proposal("safe").submitted_schedule
            ],
        }
    )

    isolated = _build_isolated_injections(
        baseline,
        proposal,
        node_id="node-a",
        fallback_scenario_id="opf-fallback-scenario",
    )

    runtime_rows = isolated[isolated["injection_type"].eq("runtime_opf_fallback_ev")]
    assert "controllable" in isolated.columns
    assert len(runtime_rows) == 48
    assert runtime_rows["controllable"].all()
    assert not isolated[isolated["injection_type"].eq("base_calibrated_load")]["controllable"].any()
