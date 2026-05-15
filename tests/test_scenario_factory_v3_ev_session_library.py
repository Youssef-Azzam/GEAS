from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from implementation_root.scenario_factory.v3.ev_session_library import (
    build_ev_session_library,
    infer_charger_rating_kw,
    sample_sessions,
    sessions_from_frame,
    write_ev_session_library_outputs,
)


def test_heterogeneous_input_columns_normalize_into_evsession() -> None:
    frame = pd.DataFrame(
        [
            {
                "session_id": "s1",
                "Consum(kWh)": 14.8,
                "Duration": "02:00:00",
                "Start": "2025-01-01 18:30:00",
                "Connector Type": "AC",
            },
            {
                "id": "s2",
                "kwhDelivered": 50.0,
                "connectionTime": "Wed, 25 Apr 2018 11:08:04 GMT",
                "disconnectTime": "Wed, 25 Apr 2018 13:08:04 GMT",
                "charger_rating_kw": 22.0,
            },
        ]
    )

    sessions = sessions_from_frame(frame, "unit_test", default_site_type="public")

    assert len(sessions) == 2
    assert sessions[0].arrival_step == 37
    assert sessions[0].duration_steps == 4
    assert sessions[0].energy_kwh == 14.8
    assert sessions[0].peak_kw <= sessions[0].charger_rating_kw
    assert sessions[1].duration_steps == 4


def test_sampling_is_deterministic_with_fixed_rng_seed() -> None:
    sessions = sessions_from_frame(
        pd.DataFrame(
            [
                {"session_id": "a", "energy_kwh": 5.0, "duration_steps": 2, "peak_kw": 2.5},
                {"session_id": "b", "energy_kwh": 6.0, "duration_steps": 2, "peak_kw": 3.0},
                {"session_id": "c", "energy_kwh": 7.0, "duration_steps": 2, "peak_kw": 3.5},
            ]
        ),
        "unit_test",
    )

    left = sample_sessions(sessions, 5, np.random.default_rng(123))
    right = sample_sessions(sessions, 5, np.random.default_rng(123))

    assert [session.session_id for session in left] == [session.session_id for session in right]


def test_peak_kw_is_capped_by_charger_rating() -> None:
    sessions = sessions_from_frame(
        pd.DataFrame(
            [
                {
                    "session_id": "too-high",
                    "energy_kwh": 100.0,
                    "duration_steps": 2,
                    "peak_kw": 100.0,
                    "charger_rating_kw": 7.4,
                }
            ]
        ),
        "unit_test",
    )

    assert sessions[0].peak_kw == 7.4
    assert infer_charger_rating_kw("Ultra-Rapid") == 150.0


def test_build_ev_session_library_keeps_sources_distinguishable(tmp_path: Path) -> None:
    acn = tmp_path / "4- ACN-Data-Static-main"
    dundee = tmp_path / "5-Dundee"
    op = tmp_path / "1- OptimizePrime"
    (acn / "session data").mkdir(parents=True)
    dundee.mkdir()
    (op / "WS1" / "Table 06 - bg-fleet-charging").mkdir(parents=True)

    (acn / "session data" / "Caltech_sessions.json").write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "acn-1",
                        "connectionTime": "Wed, 25 Apr 2018 11:00:00 GMT",
                        "disconnectTime": "Wed, 25 Apr 2018 12:00:00 GMT",
                        "kWhDelivered": 6.0,
                        "siteID": "0002",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"Site": "Dundee", "CP ID": "cp-1", "Connector Type": "Rapid", "Consum(kWh)": 20, "Duration": "00:30:00", "Start": "2025-01-01 12:00:00"}]
    ).to_csv(dundee / "2025-01-sessions.csv", index=False)
    (op / "WS1" / "Table 06 - bg-fleet-charging" / "bg_fleet_charging_202201.csv").write_text(
        "ingestion_id;charger_id;transaction_id;start_date_time;end_date_time;charge_duration;charge_duration_minutes;total_kwh;plug_duration;plug_duration_minutes\n"
        "1;HIVE1;t1;2022/01/01 10:00:00.000000000;2022/01/01 11:00:00.000000000;;60;4.0;1:00;60\n",
        encoding="utf-8",
    )

    library = build_ev_session_library(acn, dundee, op)

    assert {"acn_data", "dundee_public_sessions", "optimise_prime_ws1_fleet_charging"}.issubset(
        set(library["source_dataset"])
    )
    assert (library["energy_kwh"] >= 0).all()
    assert (library["duration_steps"] > 0).all()
    assert (library["peak_kw"] <= library["charger_rating_kw"]).all()


def test_source_specific_session_policy_tags_use_case_and_current_type(tmp_path: Path) -> None:
    acn = tmp_path / "4- ACN-Data-Static-main"
    dundee = tmp_path / "5-Dundee"
    op = tmp_path / "1- OptimizePrime"
    (acn / "session data").mkdir(parents=True)
    dundee.mkdir()
    (op / "WS1" / "Table 99 - home charging").mkdir(parents=True)

    (acn / "session data" / "JPL_sessions.json").write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "acn-work-1",
                        "connectionTime": "Wed, 25 Apr 2018 09:00:00 GMT",
                        "disconnectTime": "Wed, 25 Apr 2018 12:00:00 GMT",
                        "kWhDelivered": 12.0,
                        "siteID": "0001",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "Site": "Dundee",
                "CP ID": "rapid-1",
                "Connector Type": "Rapid DC",
                "Consum(kWh)": 32.0,
                "Duration": "00:45:00",
                "Start": "2025-01-01 14:00:00",
            }
        ]
    ).to_csv(dundee / "2025-rapid-sessions.csv", index=False)
    (op / "WS1" / "Table 99 - home charging" / "home_charging_202201.csv").write_text(
        "ingestion_id;charger_id;transaction_id;start_date_time;end_date_time;charge_duration_minutes;total_kwh;plug_duration_minutes\n"
        "1;HOME1;h1;2022/01/01 19:00:00.000000000;2022/01/01 22:00:00.000000000;180;9.0;180\n",
        encoding="utf-8",
    )

    library = build_ev_session_library(acn, dundee, op)
    by_source = library.set_index("source_dataset")

    assert by_source.loc["acn_data", "session_use_case"] == "workplace_ac"
    assert by_source.loc["acn_data", "charger_current_type"] == "ac"
    assert by_source.loc["dundee_public_sessions", "session_use_case"] == "public_dc"
    assert by_source.loc["dundee_public_sessions", "charger_current_type"] == "dc"
    assert (
        by_source.loc["optimise_prime_ws1_home_residential_charging", "session_use_case"]
        == "home_residential_ac"
    )
    assert by_source.loc["optimise_prime_ws1_home_residential_charging", "charger_current_type"] == "ac"


def test_write_ev_session_library_outputs(tmp_path: Path) -> None:
    acn = tmp_path / "acn"
    dundee = tmp_path / "dundee"
    op = tmp_path / "op"
    (acn / "session data").mkdir(parents=True)
    dundee.mkdir()
    op.mkdir()
    (acn / "session data" / "Office1_sessions.json").write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "acn-1",
                        "connectionTime": "Wed, 25 Apr 2018 11:00:00 GMT",
                        "disconnectTime": "Wed, 25 Apr 2018 12:00:00 GMT",
                        "kWhDelivered": 6.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    output = write_ev_session_library_outputs(acn, dundee, op, report_dir=tmp_path / "reports")

    assert len(output) == 1
    assert (tmp_path / "reports" / "ev_session_library.parquet").exists()
    assert (tmp_path / "reports" / "ev_session_library_report.md").exists()
