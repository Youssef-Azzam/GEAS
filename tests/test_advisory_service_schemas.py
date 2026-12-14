from __future__ import annotations

import compileall
from pathlib import Path

import pytest
from pydantic import ValidationError

from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.schemas import (
    AdvisoryResponse,
    EvCompanyScheduleRequest,
    PredictionSeries,
    ProposalRequest,
)


def test_all_advisory_modules_compile() -> None:
    package_root = Path(__file__).parents[1] / "implementation_root" / "advisory_service"

    assert compileall.compile_dir(package_root, quiet=1, force=True)


def test_proposal_requires_exact_48_step_schedule() -> None:
    proposal = demo_proposal()

    parsed = ProposalRequest.model_validate(proposal.model_dump())

    assert len(parsed.submitted_schedule) == 48
    assert parsed.horizon_steps == 48


def test_proposal_rejects_short_or_negative_schedule() -> None:
    proposal = demo_proposal()
    too_short = proposal.model_copy(update={"submitted_schedule": proposal.submitted_schedule[:47]})
    with pytest.raises(ValidationError):
        ProposalRequest.model_validate(too_short.model_dump())

    bad_step = proposal.submitted_schedule[0].model_copy(update={"ev_kw": -0.1})
    negative = proposal.model_copy(update={"submitted_schedule": [bad_step, *proposal.submitted_schedule[1:]]})
    with pytest.raises(ValidationError):
        ProposalRequest.model_validate(negative.model_dump())


def test_ev_company_schedule_converts_to_canonical_proposal() -> None:
    request = EvCompanyScheduleRequest(
        request_id="presentation-001",
        client_id="ev-company-demo",
        area_id="area-1",
        scenario_id="scenario-1",
        station_id="station-1",
        snapshot_id="snapshot-1",
        node_id="node-1",
        schedule_kw=[12.5] * 48,
    )

    proposal = request.to_proposal()

    assert proposal.proposal_id == "ev-company-presentation-001"
    assert proposal.metadata["source"] == "ev_company_schedule_api"
    assert proposal.metadata["scenario_id"] == "scenario-1"
    assert proposal.requested_energy_kwh == 300.0
    assert [step.step for step in proposal.submitted_schedule] == list(range(48))


def test_ev_company_schedule_requires_exact_nonnegative_horizon() -> None:
    base = {
        "request_id": "presentation-001",
        "client_id": "ev-company-demo",
        "area_id": "area-1",
        "scenario_id": "scenario-1",
        "station_id": "station-1",
        "snapshot_id": "snapshot-1",
    }
    with pytest.raises(ValidationError):
        EvCompanyScheduleRequest(**base, schedule_kw=[10.0] * 47)
    with pytest.raises(ValidationError):
        EvCompanyScheduleRequest(**base, schedule_kw=[-1.0, *([10.0] * 47)])
    with pytest.raises(ValidationError):
        EvCompanyScheduleRequest(**base, schedule_kw=[float("nan"), *([10.0] * 47)])
    with pytest.raises(ValidationError):
        EvCompanyScheduleRequest(**base, schedule_kw=[float("inf"), *([10.0] * 47)])


def test_prediction_series_requires_dashboard_ready_arrays() -> None:
    with pytest.raises(ValidationError):
        PredictionSeries(
            v_min_pu=[1.0] * 47,
            v_max_pu=[1.02] * 48,
            worst_edge_loading_percent=[40.0] * 48,
            worst_trafo_loading_percent=[38.0] * 48,
            stress_score=[0.2] * 48,
        )


def test_prediction_series_allows_unavailable_max_voltage_without_inventing_values() -> None:
    predictions = PredictionSeries(
        v_min_pu=[0.98] * 48,
        v_max_pu=[None] * 48,
        worst_edge_loading_percent=[40.0] * 48,
        worst_trafo_loading_percent=[38.0] * 48,
        stress_score=[0.2] * 48,
    )

    assert predictions.v_max_pu == [None] * 48


def test_response_serializes_dashboard_contract() -> None:
    response = AdvisoryResponse.mock_for_tests(demo_proposal().proposal_id)
    dumped = response.model_dump(mode="json")

    assert dumped["proposal_id"] == "proposal-demo-safe"
    assert dumped["verdict"] in {"OK", "CAUTIOUS", "REJECT"}
    assert len(dumped["predictions"]["v_min_pu"]) == 48
    assert dumped["provenance"]["schema_version"] == "grid_ev_advisory.v1"
