"""
TDD Tests for validation checklist - Pre-generation checks.

Tests verify:
1. Schema validation checks
2. Match report assertions
3. Session quality gates
4. Baseline PF gates
5. EV placement sanity
6. Scenario diversity metrics
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from offline.validation_checklist import (
    ValidationChecklist,
    CheckResult,
    SchemaCheck,
    MatchReportCheck,
    SessionQualityCheck,
    BaselinePFCheck,
    PlacementSanityCheck,
    DiversityCheck,
)


class TestSchemaChecks:
    """Tests for schema validation checks."""
    
    def test_sessions_json_parseable(self, valid_session_json):
        """Sessions JSON should parse without error."""
        check = SchemaCheck()
        result = check.validate_sessions_json(valid_session_json)
        
        assert result.passed
        assert result.error is None
    
    def test_sessions_json_invalid_rejected(self, invalid_session_json):
        """Invalid JSON should fail with clear error."""
        check = SchemaCheck()
        result = check.validate_sessions_json(invalid_session_json)
        
        assert not result.passed
        assert "parse" in result.error.lower() or "json" in result.error.lower()
    
    def test_timeseries_parseable(self, valid_timeseries_file):
        """Time series CSV should parse without error."""
        check = SchemaCheck()
        result = check.validate_timeseries(valid_timeseries_file)
        
        assert result.passed
    
    def test_timestamps_monotonic(self, non_monotonic_timeseries):
        """Non-monotonic timestamps should be flagged."""
        check = SchemaCheck()
        result = check.validate_timeseries(non_monotonic_timeseries)
        
        assert not result.passed
        assert "monotonic" in result.error.lower()


class TestMatchReportCheck:
    """Tests for match report validation."""
    
    def test_match_rate_above_threshold_passes(self):
        """Match rate >= threshold should pass."""
        check = MatchReportCheck(min_match_rate=0.85)
        
        match_report = {
            "caltech": {"matched": 980, "total": 1000, "rate": 0.98},
            "jpl": {"matched": 900, "total": 1000, "rate": 0.90},
        }
        
        result = check.validate(match_report)
        
        assert result.passed
    
    def test_match_rate_below_threshold_fails(self):
        """Match rate < threshold should fail."""
        check = MatchReportCheck(min_match_rate=0.85)
        
        match_report = {
            "caltech": {"matched": 500, "total": 1000, "rate": 0.50},
        }
        
        result = check.validate(match_report)
        
        assert not result.passed
        assert "50" in result.error or "0.5" in result.error
    
    def test_prints_match_table(self, capsys):
        """Should print formatted match table."""
        check = MatchReportCheck()
        
        match_report = {
            "caltech": {"matched": 980, "total": 1000, "rate": 0.98},
            "jpl": {"matched": 900, "total": 1000, "rate": 0.90},
        }
        
        check.validate(match_report, verbose=True)
        
        captured = capsys.readouterr()
        assert "caltech" in captured.out
        assert "98" in captured.out or "0.98" in captured.out


class TestSessionQualityCheck:
    """Tests for session quality gates (Path A)."""
    
    def test_gap_fraction_threshold(self):
        """Sessions with gap_fraction > threshold should fail."""
        check = SessionQualityCheck(max_gap_fraction=0.2)
        
        sessions = [
            {"session_id": "s1", "gap_fraction": 0.1, "peak_kw": 7.0},
            {"session_id": "s2", "gap_fraction": 0.3, "peak_kw": 7.0},  # Fail
        ]
        
        result = check.validate(sessions)
        
        assert not result.passed
        assert "s2" in result.failed_sessions
    
    def test_peak_exceeds_station_cap(self):
        """Peak power > station_cap * 1.05 should flag."""
        check = SessionQualityCheck(station_cap_kw=7.2, cap_tolerance=1.05)
        
        sessions = [
            {"session_id": "s1", "gap_fraction": 0.0, "peak_kw": 7.0},
            {"session_id": "s2", "gap_fraction": 0.0, "peak_kw": 15.0},  # Exceeds
        ]
        
        result = check.validate(sessions)
        
        assert "s2" in result.flagged_sessions
    
    def test_energy_plausibility(self):
        """Energy should be plausible (not negative, not absurd)."""
        check = SessionQualityCheck(max_energy_kwh=200.0)
        
        sessions = [
            {"session_id": "s1", "energy_kwh": 50.0, "gap_fraction": 0.0, "peak_kw": 7.0},
            {"session_id": "s2", "energy_kwh": -5.0, "gap_fraction": 0.0, "peak_kw": 7.0},  # Negative
            {"session_id": "s3", "energy_kwh": 500.0, "gap_fraction": 0.0, "peak_kw": 7.0},  # Too high
        ]
        
        result = check.validate(sessions)
        
        assert "s2" in result.flagged_sessions
        assert "s3" in result.flagged_sessions


class TestBaselinePFCheck:
    """Tests for baseline power flow gates."""
    
    def test_feasible_window_threshold(self):
        """Should require >= threshold feasible windows."""
        check = BaselinePFCheck(min_feasible_rate=0.90)
        
        window_results = [
            {"start_step": i, "feasible": i < 45}
            for i in range(50)
        ]  # 45/50 = 90% feasible
        
        result = check.validate(window_results)
        
        assert result.passed
    
    def test_fails_if_too_few_feasible(self):
        """Should fail if feasible rate < threshold."""
        check = BaselinePFCheck(min_feasible_rate=0.90)
        
        window_results = [
            {"start_step": i, "feasible": i < 40}
            for i in range(50)
        ]  # 40/50 = 80% feasible
        
        result = check.validate(window_results)
        
        assert not result.passed
        assert "80" in result.error or "0.8" in result.error
    
    def test_returns_valid_start_steps(self):
        """Should return list of valid start steps."""
        check = BaselinePFCheck()
        
        window_results = [
            {"start_step": 100, "feasible": True},
            {"start_step": 200, "feasible": False},
            {"start_step": 300, "feasible": True},
        ]
        
        result = check.validate(window_results)
        
        assert 100 in result.valid_start_steps
        assert 300 in result.valid_start_steps
        assert 200 not in result.valid_start_steps


class TestPlacementSanityCheck:
    """Tests for EV placement sanity checks."""
    
    def test_warns_on_red_bus_placement(self):
        """Should warn if EVs placed on already-stressed buses."""
        check = PlacementSanityCheck()
        
        bus_status = {
            1: "green",
            2: "red",  # Already stressed
            3: "yellow",
        }
        
        ev_placements = [
            {"bus": 1, "session_id": "s1"},
            {"bus": 2, "session_id": "s2"},  # Placed on red
        ]
        
        result = check.validate(ev_placements, bus_status)
        
        assert len(result.warnings) > 0
        assert any("red" in w.lower() or "stressed" in w.lower() for w in result.warnings)
    
    def test_allows_red_for_stress_test_mode(self):
        """Stress test mode should allow red bus placement."""
        check = PlacementSanityCheck(allow_stress_test=True)
        
        bus_status = {1: "red", 2: "red"}
        ev_placements = [{"bus": 1}, {"bus": 2}]
        
        result = check.validate(ev_placements, bus_status)
        
        assert result.passed


class TestDiversityCheck:
    """Tests for scenario diversity metrics."""
    
    def test_detects_all_violation_scenarios(self):
        """Should flag if all scenarios are violations."""
        check = DiversityCheck(
            target_mix={"safe": 0.3, "near": 0.4, "violation": 0.3}
        )
        
        scenarios = [
            {"label": "violation"} for _ in range(100)
        ]
        
        result = check.validate(scenarios)
        
        assert not result.passed
        assert "violation" in result.error.lower() or "100%" in result.error
    
    def test_checks_bus_distribution(self):
        """Should flag if all scenarios on same bus."""
        check = DiversityCheck()
        
        scenarios = [
            {"bus": 5, "label": "safe"} for _ in range(100)
        ]
        
        result = check.validate(scenarios)
        
        assert len(result.warnings) > 0
        assert any("bus" in w.lower() or "distribution" in w.lower() for w in result.warnings)
    
    def test_checks_site_distribution(self):
        """Should flag if only one site used."""
        check = DiversityCheck()
        
        scenarios = [
            {"site": "caltech", "label": "safe"} for _ in range(100)
        ]
        
        result = check.validate(scenarios)
        
        # Should warn about single site
        assert len(result.warnings) > 0
    
    def test_checks_energy_bin_distribution(self):
        """Should flag if all sessions from same energy bin."""
        check = DiversityCheck()
        
        scenarios = [
            {"energy_kwh": 10.5, "label": "safe"} for _ in range(100)
        ]  # All same energy
        
        result = check.validate(scenarios)
        
        # Should warn about lack of energy diversity


class TestValidationChecklist:
    """Integration tests for full validation checklist."""
    
    def test_run_all_checks(self, complete_validation_data):
        """Should run all checks and return summary."""
        checklist = ValidationChecklist()
        
        results = checklist.run_all(complete_validation_data)
        
        assert "schema" in results
        assert "match_report" in results
        assert "session_quality" in results
        assert "baseline_pf" in results
        assert "placement" in results
        assert "diversity" in results
    
    def test_summary_shows_pass_fail(self, complete_validation_data):
        """Summary should clearly show pass/fail status."""
        checklist = ValidationChecklist()
        
        results = checklist.run_all(complete_validation_data)
        summary = checklist.get_summary(results)
        
        assert "PASS" in summary or "FAIL" in summary
        assert "green" in summary.lower() or "passed" in summary.lower() or \
               "red" in summary.lower() or "failed" in summary.lower()


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def valid_session_json(tmp_path):
    """Create valid session JSON file."""
    import json
    
    data = {
        "_meta": {"site": "test"},
        "_items": [{"sessionID": "s1", "kWhDelivered": 10.0}]
    }
    
    path = tmp_path / "sessions.json"
    with open(path, "w") as f:
        json.dump(data, f)
    
    return path


@pytest.fixture
def invalid_session_json(tmp_path):
    """Create invalid JSON file."""
    path = tmp_path / "invalid.json"
    with open(path, "w") as f:
        f.write("not valid json {{{")
    
    return path


@pytest.fixture
def valid_timeseries_file(tmp_path):
    """Create valid time series CSV."""
    import gzip
    
    df = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=60, freq="1min"),
        "Power (kW)": np.ones(60) * 7.2
    })
    
    path = tmp_path / "ts.csv.gz"
    df.to_csv(path, compression="gzip", index=False)
    
    return path


@pytest.fixture
def non_monotonic_timeseries(tmp_path):
    """Create time series with non-monotonic timestamps."""
    import gzip
    
    timestamps = pd.date_range("2023-01-01", periods=60, freq="1min").tolist()
    # Swap two timestamps to break monotonicity
    timestamps[30], timestamps[31] = timestamps[31], timestamps[30]
    
    df = pd.DataFrame({
        "timestamp": timestamps,
        "Power (kW)": np.ones(60) * 7.2
    })
    
    path = tmp_path / "non_mono.csv.gz"
    df.to_csv(path, compression="gzip", index=False)
    
    return path


@pytest.fixture
def complete_validation_data(tmp_path, valid_session_json, valid_timeseries_file):
    """Create complete validation data structure."""
    return {
        "sessions_json": valid_session_json,
        "timeseries_files": [valid_timeseries_file],
        "match_report": {
            "test": {"matched": 95, "total": 100, "rate": 0.95}
        },
        "sessions": [
            {"session_id": "s1", "gap_fraction": 0.05, "peak_kw": 7.0, "energy_kwh": 10.0}
        ],
        "baseline_windows": [
            {"start_step": i, "feasible": True} for i in range(50)
        ],
        "bus_status": {1: "green", 2: "yellow"},
        "ev_placements": [{"bus": 1, "session_id": "s1"}],
        "scenarios": [
            {"label": "safe", "bus": 1, "site": "test", "energy_kwh": 10.0},
            {"label": "near", "bus": 2, "site": "test", "energy_kwh": 20.0},
        ],
    }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
