from __future__ import annotations

import pandas as pd

from implementation_root.scenario_factory.v3.pf_modes import (
    campaign_modes_dataframe,
    normalize_pf_campaign_mode,
)
from implementation_root.solver.run_pylovo_backbone_uprn_simbench_pf_labels import _selected_policy_times


def test_pf_campaign_mode_aliases_and_contracts() -> None:
    assert normalize_pf_campaign_mode("critical").name == "peak_critical"
    assert normalize_pf_campaign_mode("sampled").name == "sampled6"
    assert normalize_pf_campaign_mode("A48").name == "all48"
    assert normalize_pf_campaign_mode("A96").name == "all96"

    sampled = normalize_pf_campaign_mode("sampled6")
    assert sampled.pf_mode == "sampled6"
    assert sampled.pf_detail_mode == "sampled"
    assert sampled.expected_pf_steps_per_scenario == 6

    all48 = normalize_pf_campaign_mode("all48")
    assert all48.pf_mode == "full48"
    assert all48.pf_detail_mode == "all"
    assert all48.expected_pf_steps_per_scenario == 48

    all96 = normalize_pf_campaign_mode("all96")
    assert all96.pf_mode == "full96"
    assert all96.pf_detail_mode == "all"
    assert all96.expected_pf_steps_per_scenario == 96


def test_campaign_modes_dataframe_lists_all_public_modes() -> None:
    frame = campaign_modes_dataframe()
    assert set(frame["pf_campaign_mode"]) == {"peak_critical", "sampled6", "sampled12", "all48", "all96"}
    assert frame.set_index("pf_campaign_mode").loc["sampled12", "expected_pf_steps_per_scenario"] == 12
    assert frame.set_index("pf_campaign_mode").loc["all96", "expected_pf_steps_per_scenario"] == 96


def test_sampled_policy_times_are_deterministic_and_include_peak_evidence() -> None:
    rows = []
    for time_index in range(48):
        rows.append(
            {
                "scenario_id": "s1",
                "time_index": time_index,
                "injection_type": "base_load",
                "p_kw": 100.0 if time_index == 10 else 20.0,
                "synthetic_ev_session": False,
            }
        )
        rows.append(
            {
                "scenario_id": "s1",
                "time_index": time_index,
                "injection_type": "ev_station",
                "p_kw": 140.0 if time_index == 30 else 5.0,
                "synthetic_ev_session": True,
            }
        )
    scenario = pd.Series({"scenario_id": "s1", "scenario_seed": 123, "critical_time_index": 20})
    injections = pd.DataFrame(rows)

    first = _selected_policy_times(scenario, injections, sample_count=6)
    second = _selected_policy_times(scenario, injections, sample_count=6)

    assert first == second
    assert len(first) == 6
    assert 10 in first
    assert 20 in first
    assert 30 in first
