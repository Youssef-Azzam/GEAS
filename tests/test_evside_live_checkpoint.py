from __future__ import annotations

import math
from pathlib import Path

from src.evside_advisory_bridge.api import default_service


ROOT = Path(__file__).resolve().parents[1]


def _request() -> dict:
    area = "phase3_9_secondary_area:LPN-S000000008099"
    return {
        "request_id": "live-checkpoint-contract",
        "scenario_id": "scenario-live-test",
        "time_index": 36,
        "current_station_id": "5083338",
        "candidate_stations": [
            {"station_id": "5083338", "area_id": area, "capacity_kw": 22.0, "available": True},
            {"station_id": "5083339", "area_id": area, "capacity_kw": 22.0, "available": True},
        ],
        "advisory_by_station": {
            "5083338": {"verdict": "CAUTIOUS", "source": "checkpoint_provisional", "stress_score": 0.35},
            "5083339": {"verdict": "OK", "source": "physics_fallback", "stress_score": 0.1},
        },
        "session_context": {
            "requested_energy_kwh": 13.0,
            "slack_minutes": 150.0,
            "battery_kwh": 44.33333333,
            "current_soc": 0.22,
            "target_soc": 0.53016484,
            "max_ac_kw": 22.0,
            "max_dc_kw": 50.0,
        },
        "driver_context": {"area_id": area},
    }


def test_packaged_maskable_ppo_checkpoint_runs_deterministically_on_cpu() -> None:
    service = default_service()
    status = service.status()
    assert status["mode"] == "live"
    assert status["live_checkpoint"]["ready"] is True
    assert status["live_checkpoint"]["checkpoint_hash"].startswith("sha256:")

    first = service.recommend(_request())
    second = service.recommend(_request())

    assert first.mode == "live"
    assert first.selected_station_id == second.selected_station_id
    assert len(first.candidates) == 2
    scores = [candidate.rl_score for candidate in first.candidates]
    assert all(score is not None and math.isfinite(score) for score in scores)
    assert math.isclose(sum(float(score) for score in scores), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert first.source_artifacts["live_checkpoint_hash"].startswith("sha256:")
    assert not any(":\\" in value or value.startswith("/") for value in first.source_artifacts.values())


def test_live_checkpoint_respects_digitaltwin_reject_mask() -> None:
    service = default_service()
    payload = _request()
    payload["advisory_by_station"]["5083338"]["verdict"] = "REJECT"
    result = service.recommend(payload)

    rejected = next(candidate for candidate in result.candidates if candidate.dashboard_station_id == "5083338")
    assert result.mode == "live"
    assert rejected.action_available is False
    assert "grid_advisory_reject" in rejected.mask_reasons
    assert result.selected_station_id == "5083339"


def test_unmapped_dashboard_station_falls_back_to_replay_truthfully() -> None:
    service = default_service()
    result = service.recommend(
        {
            "request_id": "unmapped-live-fallback",
            "scenario_id": "boundary_safe_2",
            "time_index": 36,
            "candidate_stations": [
                {
                    "station_id": "137778",
                    "area_id": "phase3_9_secondary_area:LPN-S000000006019",
                    "available": True,
                }
            ],
            "advisory_by_station": {},
        }
    )

    assert result.mode == "replay"
    assert result.selected_station_id is None
    assert "station_action_mapping_missing" in result.candidates[0].mask_reasons
