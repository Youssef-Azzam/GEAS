"""
TDD Tests for session_to_timeseries.py - Energy-conserving resampling.

Tests verify:
1. Energy conservation during resampling
2. Quality flags for gap detection
3. Negative value handling
4. Session integrity checks
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import gzip
from datetime import datetime, timedelta

# Import module under test (will be implemented)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from offline.acn.session_to_timeseries import (
    resample_power_energy_conserving,
    SessionQuality,
    SessionToTimeSeries,
)


class TestEnergyConservingResample:
    """Tests for energy-conserving resampling function."""
    
    def test_energy_conservation_constant_power(self):
        """Energy must be preserved for constant power signal."""
        # 1 hour of 10 kW constant power = 10 kWh
        timestamps = pd.date_range("2023-01-01 10:00", periods=60, freq="1min")
        power_kw = np.ones(60) * 10.0
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min")
        
        # Total energy should be ~10 kWh (1 hour at 10 kW)
        energy_kwh = result["power_kw_15min"].sum() * 0.25  # 15 min = 0.25 hr
        assert abs(energy_kwh - 10.0) < 0.1, f"Energy not conserved: {energy_kwh} != 10.0 kWh"
    
    def test_energy_conservation_varying_power(self):
        """Energy must be preserved for varying power signal."""
        # Create ramp: 0 kW to 20 kW over 1 hour
        timestamps = pd.date_range("2023-01-01 10:00", periods=61, freq="1min")
        power_kw = np.linspace(0, 20, 61)
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        # Calculate expected energy using trapezoidal integration
        # E = integral of P dt ≈ mean(P) * duration = 10 kW * 1 hr = 10 kWh
        expected_energy = np.trapz(power_kw, dx=1/60)  # in kWh
        
        result = resample_power_energy_conserving(df, interval="15min")
        
        actual_energy = result["power_kw_15min"].sum() * 0.25
        assert abs(actual_energy - expected_energy) < 0.5, \
            f"Energy not conserved: {actual_energy} != {expected_energy} kWh"
    
    def test_handles_gaps_correctly(self):
        """Missing data should be detected and flagged."""
        timestamps = pd.date_range("2023-01-01 10:00", periods=30, freq="1min")
        timestamps = timestamps.delete([10, 11, 12, 13, 14])  # 5-minute gap
        power_kw = np.ones(25) * 10.0
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min")
        
        assert result["quality"].gap_fraction > 0.1, "Gap should be detected"
        assert result["quality"].n_missing_bins >= 1, "Missing bins should be counted"
    
    def test_clamps_tiny_negatives(self):
        """Small negative values (noise) should be clamped to zero."""
        timestamps = pd.date_range("2023-01-01 10:00", periods=60, freq="1min")
        power_kw = np.ones(60) * 10.0
        power_kw[30] = -0.1  # Small negative (noise)
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min")
        
        assert result["power_kw_15min"].min() >= 0.0, "Tiny negatives should be clamped"
    
    def test_flags_large_negatives(self):
        """Large negative values should flag session as suspicious."""
        timestamps = pd.date_range("2023-01-01 10:00", periods=60, freq="1min")
        power_kw = np.ones(60) * 10.0
        power_kw[30] = -5.0  # Large negative (suspicious)
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min")
        
        assert result["quality"].is_suspicious, "Large negative should flag as suspicious"


class TestSessionQuality:
    """Tests for session quality assessment."""
    
    def test_quality_for_good_session(self):
        """Good session should have positive quality metrics."""
        timestamps = pd.date_range("2023-01-01 10:00", periods=120, freq="1min")
        power_kw = np.ones(120) * 7.2  # Typical L2 charger
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min")
        quality = result["quality"]
        
        assert quality.gap_fraction < 0.05, "Good session should have low gap fraction"
        assert not quality.has_big_gaps, "Good session should have no big gaps"
        assert not quality.is_suspicious, "Good session should not be suspicious"
        assert abs(quality.peak_kw - 7.2) < 0.1, "Peak power should match input"
        assert abs(quality.energy_kwh - 14.4) < 0.5, "Energy should be ~14.4 kWh (2h at 7.2kW)"
    
    def test_quality_flags_big_gap(self):
        """Session with 30+ minute gap should be flagged."""
        timestamps = list(pd.date_range("2023-01-01 10:00", periods=30, freq="1min"))
        timestamps += list(pd.date_range("2023-01-01 10:45", periods=30, freq="1min"))  # 15 min gap
        timestamps = pd.DatetimeIndex(timestamps)
        power_kw = np.ones(60) * 10.0
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min")
        
        assert result["quality"].has_big_gaps, "30+ min gap should flag has_big_gaps"
    
    def test_quality_peak_exceeds_station_cap(self):
        """Peak power exceeding station cap should flag suspicious."""
        timestamps = pd.date_range("2023-01-01 10:00", periods=60, freq="1min")
        power_kw = np.ones(60) * 10.0
        power_kw[30] = 50.0  # Spike exceeding typical station (7.2 kW L2)
        df = pd.DataFrame({"timestamp": timestamps, "power_kw": power_kw})
        
        result = resample_power_energy_conserving(df, interval="15min", station_cap_kw=7.2)
        
        assert result["quality"].is_suspicious, "Peak exceeding station cap should be suspicious"


class TestSessionToTimeSeries:
    """Integration tests for full session loading."""
    
    def test_loads_gzip_csv_correctly(self, tmp_path):
        """Should correctly load and parse gzip CSV file."""
        # Create test CSV
        timestamps = pd.date_range("2023-01-01 10:00", periods=60, freq="1min")
        df = pd.DataFrame({
            "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "Power (kW)": np.ones(60) * 7.2
        })
        
        csv_path = tmp_path / "test_session.csv.gz"
        df.to_csv(csv_path, compression="gzip", index=False)
        
        result = SessionToTimeSeries(str(csv_path))
        
        assert len(result["power_kw_15min"]) > 0, "Should return power array"
        assert result["quality"] is not None, "Should return quality object"
    
    def test_returns_empty_on_corrupt_file(self, tmp_path):
        """Should handle corrupt files gracefully."""
        csv_path = tmp_path / "corrupt.csv.gz"
        with gzip.open(csv_path, "wt") as f:
            f.write("garbage data not csv")
        
        result = SessionToTimeSeries(str(csv_path))
        
        assert len(result.get("power_kw_15min", [])) == 0, "Should return empty array on error"
        assert result.get("error") is not None, "Should indicate error"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
