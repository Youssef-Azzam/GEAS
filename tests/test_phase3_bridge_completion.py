"""Tests for rebuilt graph-first Phase 3 bridge completion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.phase3.bridge_completion import (  # noqa: E402
    _classify_simbench_network_id,
    _parse_root_network_id,
    _score_region_candidate,
)


def test_parse_root_network_id_handles_simbench_subnets():
    assert _parse_root_network_id("MV1.102_Feeder1") == "MV1.102"
    assert _parse_root_network_id("MV1.102_LV1.101_eq") == "MV1.102"
    assert _parse_root_network_id("LV3.214") == "LV3.214"
    assert _parse_root_network_id("HV1_MV1.102") == "HV1"


def test_classify_simbench_network_id():
    assert _classify_simbench_network_id("LV3.214") == "LV"
    assert _classify_simbench_network_id("MV1.102") == "MV"
    assert _classify_simbench_network_id("HV1") == "HV"
    assert _classify_simbench_network_id("EHV1") == "EHV"


def test_region_candidate_scoring_penalizes_undersized_candidate():
    region = pd.Series(
        {
            "region_voltage_class": "MV",
            "region_required_capacity_kva": 5000.0,
            "demand_proxy_kva": 2500.0,
            "topology_richness": 200.0,
            "phase3_public_station_count": 10.0,
            "phase3_depot_count": 1.0,
        }
    )
    strong = pd.Series(
        {
            "simbench_voltage_class": "MV",
            "candidate_capacity_kva": 5000.0,
            "connected_load_total_kw": 2500.0,
            "topology_richness": 200.0,
            "simbench_load_count": 50.0,
        }
    )
    weak = strong.copy()
    weak["candidate_capacity_kva"] = 100.0
    weak["connected_load_total_kw"] = 100.0

    strong_score = _score_region_candidate(region, strong)
    weak_score = _score_region_candidate(region, weak)

    assert 0.0 <= strong_score["score"] <= 1.0
    assert 0.0 <= weak_score["score"] <= 1.0
    assert strong_score["score"] > weak_score["score"]
    assert weak_score["undersized_penalty"] > strong_score["undersized_penalty"]


def test_latest_phase3_snapshot_outputs_pass_if_present():
    repo_root = Path(__file__).resolve().parents[1]
    latest_path = repo_root / "implementation_root" / "bridge" / "phase3" / "latest_snapshot.json"
    if not latest_path.exists():
        pytest.skip("No rebuilt Phase 3 snapshot has been generated in this workspace.")

    metadata = json.loads(latest_path.read_text(encoding="utf-8"))
    reports_root = Path(metadata["reports_root"])
    bridge_root = Path(metadata["bridge_root"])
    summary = json.loads((reports_root / "phase3_bridge_summary.json").read_text(encoding="utf-8"))
    qa = pd.read_csv(reports_root / "phase3_bridge_qa_report.csv")

    assert summary["overall_status"] == "pass"
    assert qa["status"].eq("pass").all()
    assert (bridge_root / "depot_to_ukpn_final.parquet").exists()
    assert (bridge_root / "public_station_to_ukpn_final.parquet").exists()
    assert (bridge_root / "ukpn_region_to_simbench_final.parquet").exists()
    assert (bridge_root / "asset_node_placements.parquet").exists()
