from __future__ import annotations

from datetime import datetime

import pytest

from grid_advisory.contracts import GridSchedulePoint, GridScheduleProposal
from grid_advisory.service import GridAdvisoryService


def _proposal() -> GridScheduleProposal:
    return GridScheduleProposal(
        request_id="request-1",
        episode_id="episode-1",
        station_id="station-a",
        area_id="area-a",
        start_timestamp=datetime(2024, 1, 1, 12, 0),
        timebase_minutes=30,
        duration_steps=2,
        requested_energy_kwh=24.0,
        charger_kw=22.0,
        ev_schedule=[GridSchedulePoint(time_index=0, p_kw=22.0)],
    )


def test_grid_advisory_app_exposes_required_routes() -> None:
    pytest.importorskip("fastapi")
    from grid_advisory.api import create_app

    app = create_app()
    paths = {route.path for route in app.routes}

    assert "/v1/health" in paths
    assert "/v1/model-card" in paths
    assert "/v1/proposals/evaluate" in paths
    assert "/v1/proposals/batch-evaluate" in paths
    assert "/v1/constraints/envelope" in paths


def test_grid_advisory_service_returns_mock_response() -> None:
    service = GridAdvisoryService()

    response = service.evaluate(_proposal())

    assert response.model_version == "mock_local_v1"
    assert response.verdict in {"OK", "CAUTIOUS", "REJECT"}
    assert response.risk_class in {"SAFE", "NEAR", "VIOLATION"}
    assert response.advisory_available is True
    assert response.post_v_min_pu <= response.baseline_v_min_pu
    assert response.delta_max_line_loading_percent >= 0.0
    assert response.delta_max_trafo_loading_percent >= 0.0
    assert response.evaluation_mode_used in {"mock", "surrogate", "ac_pf", "opf", "hybrid"}


def test_grid_advisory_stress_increases_for_larger_load() -> None:
    service = GridAdvisoryService()
    small = _proposal()
    large = small.model_copy(
        update={
            "request_id": "request-large",
            "requested_energy_kwh": 80.0,
            "charger_kw": 120.0,
            "ev_schedule": [GridSchedulePoint(time_index=0, p_kw=120.0)],
        }
    )

    small_response = service.evaluate(small)
    large_response = service.evaluate(large)

    assert large_response.stress_score > small_response.stress_score
    assert large_response.max_allowed_kw <= 120.0


def test_grid_advisory_engine_modes_are_explicitly_labeled() -> None:
    service = GridAdvisoryService()
    proposal = _proposal().model_copy(
        update={
            "node_id": "node-a",
            "demand_point_id": "dp-a",
            "secondary_area_id": "area-a",
            "evaluation_mode": "ac_pf",
        }
    )

    response = service.evaluate(proposal)

    assert response.evaluation_mode_used == "ac_pf"
    assert response.model_version == "digitaltwin_ac_pf_adapter_proxy_v1"
    assert "not_full_solver_execution" in response.reason_codes
    assert response.advisory_available is True


def test_grid_advisory_engine_mode_rejects_missing_node() -> None:
    service = GridAdvisoryService()
    proposal = _proposal().model_copy(update={"evaluation_mode": "opf"})

    response = service.evaluate(proposal)

    assert response.verdict == "REJECT"
    assert response.advisory_available is False
    assert "missing_node_or_demand_point_for_grid_engine" in response.reason_codes
