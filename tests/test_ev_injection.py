"""
Tests for ev_injection.py - Source tracking and integrity guardrails.

TDD Verification:
1. Source path tracking (Path A/B/C)
2. Charger power clamping
3. Injection spec provenance
4. Summary statistics with path breakdown
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from offline.ev_injection import (
    SourcePath,
    InjectionMethod,
    EvInjectionSpec,
    clamp_power_to_charger_cap,
    EVProfileMechanism,
)
from offline.acn.session_loader import Session


class TestSourcePath:
    """Tests for SourcePath enum."""
    
    def test_path_values(self):
        """Verify source path enum values."""
        assert SourcePath.PATH_A.value == "pathA"
        assert SourcePath.PATH_B.value == "pathB"
        assert SourcePath.PATH_C.value == "pathC"
        assert SourcePath.UNKNOWN.value == "unknown"


class TestInjectionMethod:
    """Tests for InjectionMethod dataclass."""
    
    def test_is_synthetic_pathA(self):
        """Path A should not be synthetic."""
        method = InjectionMethod(
            method="measured",
            source_path=SourcePath.PATH_A,
        )
        assert not method.is_synthetic
    
    def test_is_synthetic_pathB(self):
        """Path B should be synthetic."""
        method = InjectionMethod(
            method="approximated",
            source_path=SourcePath.PATH_B,
        )
        assert method.is_synthetic
    
    def test_is_synthetic_pathC(self):
        """Path C should be synthetic."""
        method = InjectionMethod(
            method="approximated",
            source_path=SourcePath.PATH_C,
        )
        assert method.is_synthetic
    
    def test_default_charger_cap(self):
        """Default charger cap should be 7.2 kW."""
        method = InjectionMethod(method="measured")
        assert method.charger_kw_cap == 7.2


class TestEvInjectionSpec:
    """Tests for EvInjectionSpec dataclass."""
    
    def test_to_dict(self):
        """Verify to_dict includes all fields."""
        spec = EvInjectionSpec(
            bus_idx=5,
            session_id="TEST-001",
            source_path=SourcePath.PATH_A,
            site="caltech",
            charger_kw_cap=6.6,
            scale=1.0,
            energy_kwh=15.5,
            duration_hours=2.5,
            max_power_kw=6.2,
            has_gaps=False,
            is_suspicious=False,
            clamped=True,
            energy_conserved=True,
        )
        d = spec.to_dict()
        
        assert d['bus_idx'] == 5
        assert d['session_id'] == "TEST-001"
        assert d['source_path'] == "pathA"
        assert d['site'] == "caltech"
        assert d['charger_kw_cap'] == 6.6
        assert d['clamped'] is True
        assert d['energy_conserved'] is True


class TestClampPowerToChargerCap:
    """Tests for power clamping function."""
    
    def test_clamp_above_cap(self):
        """Power above cap should be clamped."""
        power = np.array([5.0, 7.5, 10.0, 3.0])
        clamped, was_clamped = clamp_power_to_charger_cap(power, 7.2)
        
        assert was_clamped == True  # Use == instead of is for numpy bool
        assert clamped[0] == 5.0  # Unchanged
        assert clamped[1] == 7.2  # Clamped from 7.5
        assert clamped[2] == 7.2  # Clamped from 10.0
        assert clamped[3] == 3.0  # Unchanged
    
    def test_no_clamp_needed(self):
        """Power below cap should not be clamped."""
        power = np.array([5.0, 6.0, 7.0])
        clamped, was_clamped = clamp_power_to_charger_cap(power, 7.2)
        
        assert was_clamped == False  # Use == instead of is for numpy bool
        np.testing.assert_array_equal(clamped, power)
    
    def test_clamp_negative_to_zero(self):
        """Negative power should be clamped to zero."""
        power = np.array([-1.0, 5.0, -0.5])
        clamped, _ = clamp_power_to_charger_cap(power, 7.2)
        
        assert clamped[0] == 0.0
        assert clamped[2] == 0.0


class TestEVProfileMechanism:
    """Tests for EVProfileMechanism with source tracking."""
    
    @pytest.fixture
    def sample_sessions(self):
        """Create sample sessions for testing."""
        now = datetime(2024, 1, 15, 8, 0, tzinfo=timezone.utc)
        sessions = [
            Session(
                session_id="CAL-001",
                station_id="CA-001",
                connection_time=pd.Timestamp(now),
                disconnect_time=pd.Timestamp(now) + pd.Timedelta(hours=4),
                done_charging_time=pd.Timestamp(now) + pd.Timedelta(hours=3),
                kwh_delivered=15.0,
                site_id="caltech",
            ),
            Session(
                session_id="JPL-001",
                station_id="JP-001",
                connection_time=pd.Timestamp(now),
                disconnect_time=pd.Timestamp(now) + pd.Timedelta(hours=6),
                done_charging_time=pd.Timestamp(now) + pd.Timedelta(hours=4),
                kwh_delivered=25.0,
                site_id="jpl",
            ),
        ]
        return sessions
    
    def test_pathA_when_ts_available(self, sample_sessions, tmp_path):
        """Should use Path A when time-series data is available."""
        # Create a mock time-series file
        ts_file = tmp_path / "caltech" / "CA-001" / "CAL-001.csv"
        ts_file.parent.mkdir(parents=True)
        
        # Create mock time-series data
        times = pd.date_range("2024-01-15 08:00", periods=12, freq="15min", tz="UTC")
        power = np.array([0, 2, 4, 5, 6, 6, 5, 4, 3, 2, 1, 0])
        df = pd.DataFrame({'timestamp': times, 'power_kw': power})
        df.to_csv(ts_file, index=False)
        
        ts_index = {"CAL-001": str(ts_file)}
        
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index=ts_index,
        )
        
        series, method = mechanism.power_series_for_session("CAL-001")
        
        assert method.source_path == SourcePath.PATH_A
        assert method.method == "measured"
        assert not method.is_synthetic
    
    def test_pathB_when_ts_not_available(self, sample_sessions):
        """Should use Path B (flagged) when no time-series available."""
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index={},  # No time-series
        )
        
        series, method = mechanism.power_series_for_session("CAL-001")
        
        assert method.source_path == SourcePath.PATH_B
        assert method.method == "approximated"
        assert method.is_synthetic
        assert "SYNTHETIC" in method.notes
    
    def test_clamping_applied(self, sample_sessions, tmp_path):
        """Power should be clamped to charger capacity."""
        # Create mock time-series with power exceeding cap
        ts_file = tmp_path / "caltech" / "CA-001" / "CAL-001.csv"
        ts_file.parent.mkdir(parents=True)
        
        times = pd.date_range("2024-01-15 08:00", periods=4, freq="15min", tz="UTC")
        power = np.array([5.0, 8.0, 10.0, 6.0])  # Some exceed 7.2
        df = pd.DataFrame({'timestamp': times, 'power_kw': power})
        df.to_csv(ts_file, index=False)
        
        ts_index = {"CAL-001": str(ts_file)}
        
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index=ts_index,
        )
        
        series, method = mechanism.power_series_for_session("CAL-001", apply_clamping=True)
        
        assert series.max() <= 7.2
        assert "clamped" in method.notes.lower()
    
    def test_site_specific_charger_caps(self, sample_sessions):
        """Should use site-specific charger capacities."""
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index={},
            site_charger_caps={'caltech': 6.6, 'jpl': 7.2}
        )
        
        # Caltech should use 6.6
        _, method_cal = mechanism.power_series_for_session("CAL-001")
        assert method_cal.charger_kw_cap == 6.6
        
        # JPL should use 7.2
        _, method_jpl = mechanism.power_series_for_session("JPL-001")
        assert method_jpl.charger_kw_cap == 7.2
    
    def test_injection_summary_includes_path_breakdown(self, sample_sessions):
        """Summary should include Path A/B/C breakdown."""
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index={},
        )
        
        # Process both sessions
        mechanism.power_series_for_session("CAL-001")
        mechanism.power_series_for_session("JPL-001")
        
        summary = mechanism.get_injection_summary()
        
        assert 'pathA_count' in summary
        assert 'pathB_count' in summary
        assert 'pathC_count' in summary
        assert 'pathA_fraction' in summary
        assert summary['pathB_count'] == 2  # Both using Path B
        assert summary['pathA_count'] == 0
    
    def test_get_pathA_fraction(self, sample_sessions):
        """Should correctly calculate Path A fraction."""
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index={},
        )
        
        # Process sessions (both will be Path B)
        mechanism.power_series_for_session("CAL-001")
        mechanism.power_series_for_session("JPL-001")
        
        assert mechanism.get_pathA_fraction() == 0.0
    
    def test_get_synthetic_sessions(self, sample_sessions):
        """Should return list of synthetic session IDs."""
        mechanism = EVProfileMechanism(
            sessions=sample_sessions,
            ts_index={},
        )
        
        mechanism.power_series_for_session("CAL-001")
        mechanism.power_series_for_session("JPL-001")
        
        synthetic = mechanism.get_synthetic_sessions()
        assert "CAL-001" in synthetic
        assert "JPL-001" in synthetic


class TestBuildInjectionMatrix:
    """Tests for build_injection_matrix with provenance tracking."""
    
    @pytest.fixture
    def mechanism_with_sessions(self):
        """Create mechanism with sample sessions."""
        now = datetime(2024, 1, 15, 8, 0, tzinfo=timezone.utc)
        sessions = [
            Session(
                session_id="TEST-001",
                station_id="ST-001",
                connection_time=pd.Timestamp(now),
                disconnect_time=pd.Timestamp(now) + pd.Timedelta(hours=4),
                done_charging_time=pd.Timestamp(now) + pd.Timedelta(hours=3),
                kwh_delivered=15.0,
                site_id="caltech",
            ),
        ]
        return EVProfileMechanism(sessions=sessions, ts_index={})
    
    def test_returns_injection_specs(self, mechanism_with_sessions):
        """Should return list of EvInjectionSpec."""
        timeline = pd.date_range("2024-01-15 08:00", periods=16, freq="15min", tz="UTC")
        scenario = {
            'evs': [
                {'bus': 5, 'session_id': 'TEST-001', 'scale': 1.0},
            ]
        }
        
        injections, specs = mechanism_with_sessions.build_injection_matrix(
            timeline, scenario
        )
        
        assert len(specs) == 1
        assert isinstance(specs[0], EvInjectionSpec)
        assert specs[0].bus_idx == 5
        assert specs[0].session_id == "TEST-001"
        assert specs[0].source_path == SourcePath.PATH_B  # No ts_index
    
    def test_injection_spec_has_provenance(self, mechanism_with_sessions):
        """EvInjectionSpec should have full provenance."""
        timeline = pd.date_range("2024-01-15 08:00", periods=16, freq="15min", tz="UTC")
        scenario = {
            'evs': [
                {'bus': 5, 'session_id': 'TEST-001', 'scale': 1.0},
            ]
        }
        
        _, specs = mechanism_with_sessions.build_injection_matrix(timeline, scenario)
        
        spec = specs[0]
        assert spec.energy_kwh == 15.0
        assert spec.duration_hours is not None
        assert spec.max_power_kw is not None
        assert spec.energy_conserved is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
