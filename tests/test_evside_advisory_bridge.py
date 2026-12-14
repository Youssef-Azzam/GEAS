from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from scripts.build_evside_station_action_crosswalk import build_action_crosswalk
from src.evside_advisory_bridge.api import create_app
from src.evside_advisory_bridge.service import RecommendationService


def _assets(root: Path) -> Path:
    region = root / "phase3_9_secondary_area_LPN-S000000008099"
    region.mkdir(parents=True)
    (region / "assets.json").write_text(
        json.dumps(
            [
                {
                    "station_id": "5083338",
                    "asset_id": "5083338",
                    "secondary_area_id": "phase3_9_secondary_area:LPN-S000000008099",
                    "asset_pcc_synthetic_bus_id": "node-1",
                    "assigned_kw": 22.0,
                    "asset_type": "public_ev_station",
                }
            ]
        ),
        encoding="utf-8",
    )
    return root


def _action_catalog(path: Path) -> Path:
    pd.DataFrame(
        [
            {
                "station_id": "dt_public_ev:phase3_9_secondary_area:LPN-S000000008099:phase3_9_demand:public_ev:5083338",
                "secondary_area_id": "phase3_9_secondary_area:LPN-S000000008099",
                "demand_point_id": "phase3_9_demand:public_ev:5083338",
                "node_id": "node-1",
                "public_ev_capacity_kw": 22.0,
                "mapping_confidence": "exact",
            }
        ]
    ).to_parquet(path, index=False)
    return path


def test_action_crosswalk_maps_demand_point_suffix_deterministically(tmp_path: Path) -> None:
    output = tmp_path / "crosswalk.csv"
    report = build_action_crosswalk(
        action_catalog_path=_action_catalog(tmp_path / "actions.parquet"),
        station_assets_root=_assets(tmp_path / "assets"),
        output_path=output,
    )

    assert report["matched_count"] == 1
    row = pd.read_csv(output).iloc[0]
    assert str(row["dashboard_station_id"]) == "5083338"
    assert row["join_status"] == "exact_area_station_suffix"
    assert row["confidence"] == 1.0


def test_recommendation_api_returns_replay_mode_and_separate_grid_risk(tmp_path: Path) -> None:
    crosswalk = tmp_path / "crosswalk.csv"
    build_action_crosswalk(
        action_catalog_path=_action_catalog(tmp_path / "actions.parquet"),
        station_assets_root=_assets(tmp_path / "assets"),
        output_path=crosswalk,
    )
    replay = tmp_path / "replay.parquet"
    pd.DataFrame(
        [
            {
                "station_id": "dt_public_ev:phase3_9_secondary_area:LPN-S000000008099:phase3_9_demand:public_ev:5083338",
                "secondary_area_id": "phase3_9_secondary_area:LPN-S000000008099",
                "confidence_score": 0.8,
                "stress_score": 0.2,
                "verdict": "OK",
                "reason_codes": "[]",
                "evaluation_mode_used": "replay",
            }
        ]
    ).to_parquet(replay, index=False)
    service = RecommendationService(crosswalk_path=crosswalk, replay_path=replay)
    client = TestClient(create_app(service=service))

    response = client.post(
        "/v1/recommendations",
        json={
            "request_id": "request-1",
            "scenario_id": "scenario-1",
            "time_index": 4,
            "candidate_stations": [
                {
                    "station_id": "5083338",
                    "area_id": "phase3_9_secondary_area:LPN-S000000008099",
                    "capacity_kw": 22.0,
                    "available": True,
                }
            ],
            "advisory_by_station": {
                "5083338": {
                    "verdict": "CAUTIOUS",
                    "source": "provisional surrogate",
                    "stress_score": 0.35,
                }
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "replay"
    assert payload["candidates"][0]["dashboard_station_id"] == "5083338"
    assert payload["candidates"][0]["rl_score"] is not None
    assert payload["candidates"][0]["grid_risk_contribution"] == 0.35
    assert "does_not_solve_power_flow" in payload["limitations"]


def test_rejected_advisory_masks_candidate_action(tmp_path: Path) -> None:
    crosswalk = tmp_path / "crosswalk.csv"
    build_action_crosswalk(
        action_catalog_path=_action_catalog(tmp_path / "actions.parquet"),
        station_assets_root=_assets(tmp_path / "assets"),
        output_path=crosswalk,
    )
    service = RecommendationService(crosswalk_path=crosswalk, replay_path=tmp_path / "missing.parquet")
    result = service.recommend(
        {
            "request_id": "request-2",
            "scenario_id": "scenario-1",
            "time_index": 0,
            "candidate_stations": [
                {
                    "station_id": "5083338",
                    "area_id": "phase3_9_secondary_area:LPN-S000000008099",
                    "available": True,
                }
            ],
            "advisory_by_station": {"5083338": {"verdict": "REJECT", "stress_score": 1.0}},
        }
    )

    candidate = result.candidates[0]
    assert candidate.action_available is False
    assert "grid_advisory_reject" in candidate.mask_reasons
