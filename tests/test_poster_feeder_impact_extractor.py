from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "poster_results_redesign" / "extract_feeder_impact_case.py"
SPEC = importlib.util.spec_from_file_location("extract_feeder_impact_case", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_exact_fallback_case_has_complete_truthful_48_step_contract() -> None:
    cases = MODULE.discover_exact_fallback_cases(ROOT, scenario_id=None, station_id=None)
    assert cases
    selected = max(cases, key=lambda item: (item.score, str(item.source_path)))
    frame = MODULE.normalize_frame(selected.frame)
    metadata = MODULE.enrich_metadata(
        selected.metadata,
        frame,
        selected,
        ROOT,
        list(selected.warnings),
    )

    assert len(frame) == 48
    assert frame["step"].nunique() == 48
    assert frame[MODULE.NORMALIZED_COLUMNS[1:]].notna().all().all()
    assert metadata["data_state"] == "full_48_step_before_after"
    assert metadata["original_verdict"] == "NEAR"
    assert metadata["after_verdict"] == "VIOLATION"
    assert metadata["final_verdict"] == "REJECT"
    assert metadata["socp_steps_solved"] == 48
    assert metadata["acpf_steps_converged"] == 48
    assert metadata["physical_constraints_passed"] is False
    assert metadata["candidate_label"] == "candidate repair"


def test_station_filter_selects_the_known_exact_case() -> None:
    cases = MODULE.discover_exact_fallback_cases(
        ROOT,
        scenario_id="boundary_safe_2",
        station_id="137778",
    )
    assert len(cases) == 1
    assert cases[0].metadata["job_id"] == "fallback-e5768df3dc2247c5"


def test_normalization_preserves_missing_values_instead_of_inventing_data() -> None:
    partial = pd.DataFrame(
        {
            "step": [0, 1],
            "original_ev_kw": [10.0, 11.0],
            "min_voltage_after_pu": [1.0, 0.99],
        }
    )
    normalized = MODULE.normalize_frame(partial)

    assert len(normalized) == 48
    assert normalized.loc[0, "original_ev_kw"] == 10.0
    assert normalized.loc[1, "min_voltage_after_pu"] == 0.99
    assert np.isnan(normalized.loc[0, "max_line_loading_original_pct"])
    assert normalized["advisory_or_candidate_ev_kw"].isna().all()


def test_unknown_station_yields_typed_unavailable_case() -> None:
    exact = MODULE.discover_exact_fallback_cases(
        ROOT,
        scenario_id=None,
        station_id="definitely-not-a-real-station",
    )
    overlays = MODULE.discover_overlay_cases(
        ROOT,
        scenario_id=None,
        station_id="definitely-not-a-real-station",
    )
    unavailable = MODULE.unavailable_case(
        ROOT,
        scenario_id=None,
        station_id="definitely-not-a-real-station",
    )

    assert exact == []
    assert overlays == []
    assert unavailable.metadata["data_state"] == "unavailable"
    assert unavailable.metadata["final_verdict"] == "UNAVAILABLE"
    assert MODULE.normalize_frame(unavailable.frame)[MODULE.NORMALIZED_COLUMNS[1:]].isna().all().all()
