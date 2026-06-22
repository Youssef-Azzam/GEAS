from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts import serve_pf_surrogate_dashboard as support


def _trace(*, object_found: bool = True) -> dict:
    return {
        "station_id": "station-1",
        "area_id": "area:a",
        "scenario_id": "scenario-1",
        "mode": "station_pcc_trace",
        "source_status": "scenario-derived",
        "object_found": object_found,
        "message": "Trace only.",
        "time_series": [{"step": 0, "active_power_kw": 8.0, "reactive_power_kvar": 1.6}],
        "session_ids": ["scenario-session"],
    }


def test_unknown_station_returns_typed_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(support, "_station_trace_payload", lambda *args, **kwargs: _trace(object_found=False))

    payload = support._station_sessions_payload(
        object(),
        {"role": "ev_provider"},
        "area-a",
        "unknown",
        scenario_id="scenario-1",
    )

    assert payload["mode"] == "unavailable"
    assert payload["ledger_available"] is False
    assert "Unknown station" in payload["message"]


def test_missing_ledger_preserves_station_trace_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(support, "_station_trace_payload", lambda *args, **kwargs: _trace())
    monkeypatch.setattr(support, "DEFAULT_STATION_SESSION_LEDGER", tmp_path / "missing.parquet")
    monkeypatch.setattr(support, "DEFAULT_STATION_SESSION_REPORT", tmp_path / "missing.json")

    payload = support._station_sessions_payload(
        object(),
        {"role": "ev_provider"},
        "area-a",
        "station-1",
        scenario_id="scenario-1",
    )

    assert payload["mode"] == "station_pcc_trace"
    assert payload["ledger_available"] is False
    assert payload["timeline"][0]["p_ev_kw"] == 8.0


def test_valid_ledger_returns_redacted_operator_rows_and_raw_admin_rows(monkeypatch, tmp_path: Path) -> None:
    ledger = tmp_path / "station_session_timeline.parquet"
    report = tmp_path / "report.json"
    pd.DataFrame(
        [
            {
                "station_id": "station-1",
                "scenario_id": "scenario-1",
                "connector_id": "connector-raw",
                "session_id": "session-raw",
                "time_index": 0,
                "p_kw": 12.0,
                "q_kvar": 2.4,
                "energy_kwh": 6.0,
                "duration_minutes": 30.0,
                "source_dataset": "observed_source",
                "observed_or_synthetic": "observed",
                "scenario_derived": False,
                "confidence": 1.0,
                "join_status": "exact_station_scenario_time",
            }
        ]
    ).to_parquet(ledger, index=False)
    report.write_text(
        json.dumps(
            {
                "generated_parquet": True,
                "artifact_hash": support._file_sha256(ledger),
                "eligible_ledger_row_count": 1,
                "failure_record_count": 2,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(support, "_station_trace_payload", lambda *args, **kwargs: _trace())
    monkeypatch.setattr(support, "DEFAULT_STATION_SESSION_LEDGER", ledger)
    monkeypatch.setattr(support, "DEFAULT_STATION_SESSION_REPORT", report)
    monkeypatch.setattr(support, "DEFAULT_STATION_SESSION_FAILURES", tmp_path / "missing.csv")

    operator = support._station_sessions_payload(
        object(),
        {"role": "ev_provider"},
        "area-a",
        "station-1",
        scenario_id="scenario-1",
    )
    admin = support._station_sessions_payload(
        object(),
        {"role": "admin"},
        "area-a",
        "station-1",
        scenario_id="scenario-1",
    )

    assert operator["mode"] == "full_session_ledger"
    assert operator["sessions"][0]["session_ref"].startswith("session-")
    assert "session_id" not in operator["sessions"][0]
    assert admin["sessions"][0]["session_id"] == "session-raw"
    assert operator["timeline"][0]["active_session_count"] == 1
