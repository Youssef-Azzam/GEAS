from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.build_station_session_timeline import build_station_session_timeline


def _assets(root: Path) -> Path:
    region = root / "area-a"
    region.mkdir(parents=True)
    (region / "assets.json").write_text(
        json.dumps(
            [
                {
                    "station_id": "station-1",
                    "asset_id": "station-1",
                    "secondary_area_id": "area:a",
                    "electrical_node_id": "node-1",
                    "asset_pcc_synthetic_bus_id": "pcc-1",
                    "asset_type": "public_ev_station",
                }
            ]
        ),
        encoding="utf-8",
    )
    return root


def _scenarios(path: Path) -> Path:
    path.write_text(
        json.dumps(
            [
                {
                    "scenario_id": "scenario-1",
                    "region_key": "area-a",
                    "secondary_area_id": "area:a",
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def _session_source(path: Path, *, station_id: str = "station-1") -> Path:
    pd.DataFrame(
        [
            {
                "station_id": station_id,
                "connector_id": "connector-1",
                "session_id": "session-1",
                "scenario_id": "scenario-1",
                "time_index": 4,
                "timestamp": "2026-06-18T02:00:00Z",
                "p_kw": 12.0,
                "q_kvar": 2.4,
                "energy_kwh": 6.0,
                "source_dataset": "observed_test_sessions",
                "observed_or_synthetic": "observed",
                "scenario_derived": False,
            }
        ]
    ).to_parquet(path, index=False)
    return path


def test_dry_run_never_writes_ledger(tmp_path: Path) -> None:
    output = tmp_path / "station_session_timeline.parquet"
    report = build_station_session_timeline(
        station_assets_root=_assets(tmp_path / "assets"),
        session_sources=[_session_source(tmp_path / "sessions.parquet")],
        scenario_index_path=_scenarios(tmp_path / "scenarios.json"),
        output_parquet=output,
        failures_path=tmp_path / "failures.csv",
        report_path=tmp_path / "report.json",
        dry_run=True,
    )

    assert report["dry_run"] is True
    assert report["eligible_ledger_row_count"] == 1
    assert report["generated_parquet"] is False
    assert not output.exists()


def test_builder_writes_only_exact_station_scenario_time_joins(tmp_path: Path) -> None:
    output = tmp_path / "station_session_timeline.parquet"
    report = build_station_session_timeline(
        station_assets_root=_assets(tmp_path / "assets"),
        session_sources=[_session_source(tmp_path / "sessions.parquet")],
        scenario_index_path=_scenarios(tmp_path / "scenarios.json"),
        output_parquet=output,
        failures_path=tmp_path / "failures.csv",
        report_path=tmp_path / "report.json",
        dry_run=False,
    )

    assert report["generated_parquet"] is True
    ledger = pd.read_parquet(output)
    assert len(ledger) == 1
    assert ledger.iloc[0]["join_status"] == "exact_station_scenario_time"
    assert ledger.iloc[0]["confidence"] == 1.0
    assert ledger.iloc[0]["observed_or_synthetic"] == "observed"


def test_unproven_station_join_emits_failure_and_no_parquet(tmp_path: Path) -> None:
    output = tmp_path / "station_session_timeline.parquet"
    failures = tmp_path / "failures.csv"
    report = build_station_session_timeline(
        station_assets_root=_assets(tmp_path / "assets"),
        session_sources=[_session_source(tmp_path / "sessions.parquet", station_id="unknown")],
        scenario_index_path=_scenarios(tmp_path / "scenarios.json"),
        output_parquet=output,
        failures_path=failures,
        report_path=tmp_path / "report.json",
        dry_run=False,
    )

    assert report["eligible_ledger_row_count"] == 0
    assert report["generated_parquet"] is False
    assert not output.exists()
    failure_rows = pd.read_csv(failures)
    assert "station_join_unproven" in set(failure_rows["failure_reason"])
