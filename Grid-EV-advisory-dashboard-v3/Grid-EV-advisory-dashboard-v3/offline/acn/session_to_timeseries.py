
import pandas as pd
import numpy as np
import datetime
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple


@dataclass
class SessionQuality:
    """
    Quality metrics for a charging session time-series.
    
    Used to gate session inclusion in Path A (matched sessions).
    Sessions with poor quality can be filtered or flagged.
    """
    gap_fraction: float = 0.0  # Fraction of expected samples missing
    n_missing_bins: int = 0    # Number of resampled bins with no data
    peak_kw: float = 0.0       # Maximum power observed
    energy_kwh: float = 0.0    # Total energy delivered
    n_segments: int = 1        # Number of contiguous segments
    has_big_gaps: bool = False # True if any gap > 30 minutes
    is_suspicious: bool = False  # True if data looks invalid
    n_large_negatives: int = 0  # Count of large negative values
    notes: str = ""            # Additional quality notes


def resample_power_energy_conserving(
    df: pd.DataFrame,
    interval: str = "15min",
    power_col: str = "power_kw",
    ts_col: str = "timestamp",
    station_cap_kw: Optional[float] = None,
    timezone: str = "UTC",
) -> Dict[str, Any]:
    """
    Resample power time-series with energy conservation.
    
    This is the CORRECT way to resample power data:
    1. Convert power to energy (P * dt)
    2. Sum energy into bins
    3. Convert back to average power per bin
    
    Unlike simple mean resampling, this preserves total energy.
    
    Args:
        df: DataFrame with timestamp and power columns
        interval: Target resample interval (e.g., "15min")
        power_col: Name of power column
        ts_col: Name of timestamp column
        station_cap_kw: Optional station capacity for validation
        timezone: Timezone for parsing timestamps
        
    Returns:
        Dict with:
            - power_kw_15min: np.array of resampled power values
            - quality: SessionQuality object
            - timestamps: DatetimeIndex of bin edges
            - error: Error message if any
    """
    result = {
        "power_kw_15min": np.array([]),
        "quality": SessionQuality(),
        "timestamps": None,
        "error": None,
    }
    
    try:
        # Make a copy and prepare data
        data = df.copy()
        
        # Parse timestamps
        if ts_col in data.columns:
            data["dt"] = pd.to_datetime(data[ts_col], errors="coerce")
        else:
            # Assume first column is timestamp
            data["dt"] = pd.to_datetime(data.iloc[:, 0], errors="coerce")
        
        # Find power column
        if power_col not in data.columns:
            # Try common alternatives
            for alt in ["Power (kW)", "power", "kW", "charging_rate", "pilot_signal"]:
                if alt in data.columns:
                    power_col = alt
                    break
            else:
                # Use last numeric column
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    power_col = numeric_cols[-1]
                else:
                    result["error"] = "No power column found"
                    return result
        
        # Clean data
        data = data.dropna(subset=["dt"])
        data = data.drop_duplicates(subset=["dt"])
        data = data.sort_values("dt").reset_index(drop=True)
        
        if len(data) < 2:
            result["error"] = "Insufficient data points"
            return result
        
        # Convert power to numeric
        data["power"] = pd.to_numeric(data[power_col], errors="coerce").fillna(0.0)
        
        # =====================================================================
        # ENERGY-CONSERVING RESAMPLE
        # =====================================================================
        
        # Step 1: Compute dt (hours) between samples
        data["dt_hours"] = data["dt"].diff().dt.total_seconds() / 3600.0
        data["dt_hours"] = data["dt_hours"].fillna(0.0)
        
        # Clamp unreasonable dt values (e.g., gaps > 1 hour)
        data["dt_hours"] = data["dt_hours"].clip(0, 1.0)
        
        # Step 2: Convert to energy (kWh)
        data["energy_kwh"] = data["power"] * data["dt_hours"]
        
        # Step 3: Set datetime index for resampling
        data = data.set_index("dt")
        
        # Step 4: Resample energy into bins (sum)
        interval_minutes = pd.Timedelta(interval).total_seconds() / 60
        hours_per_bin = interval_minutes / 60.0
        
        energy_binned = data["energy_kwh"].resample(interval).sum()
        
        # Step 5: Convert back to average power per bin
        power_resampled = energy_binned / hours_per_bin
        
        # =====================================================================
        # QUALITY ASSESSMENT
        # =====================================================================
        quality = SessionQuality()
        
        # Detect gaps
        time_diffs = data.index.to_series().diff().dropna()
        big_gap_threshold = pd.Timedelta(minutes=30)
        big_gaps = time_diffs[time_diffs > big_gap_threshold]
        quality.has_big_gaps = len(big_gaps) > 0
        quality.n_segments = len(big_gaps) + 1
        
        # Gap fraction: compare actual samples to expected
        total_duration = (data.index.max() - data.index.min()).total_seconds() / 60
        expected_samples = total_duration  # Assuming ~1 sample/minute
        actual_samples = len(data)
        quality.gap_fraction = max(0, 1 - actual_samples / max(expected_samples, 1))
        
        # Missing bins (bins with zero samples)
        sample_counts = data["power"].resample(interval).count()
        quality.n_missing_bins = (sample_counts == 0).sum()
        
        # Power statistics
        quality.peak_kw = data["power"].max()
        quality.energy_kwh = data["energy_kwh"].sum()
        
        # Check for negative values
        large_negatives = data["power"][data["power"] < -0.2]
        quality.n_large_negatives = len(large_negatives)
        
        # Suspicious checks
        if quality.n_large_negatives > 0:
            quality.is_suspicious = True
            quality.notes += "Large negative power values detected. "
        
        if quality.gap_fraction > 0.3:
            quality.is_suspicious = True
            quality.notes += f"High gap fraction ({quality.gap_fraction:.1%}). "
        
        if station_cap_kw is not None and quality.peak_kw > station_cap_kw * 1.05:
            quality.is_suspicious = True
            quality.notes += f"Peak ({quality.peak_kw:.1f} kW) exceeds station cap ({station_cap_kw} kW). "
        
        # =====================================================================
        # CLEANUP: Clamp tiny negatives, handle suspicious values
        # =====================================================================
        
        # Clamp tiny negatives (floating point noise) to zero
        power_resampled = power_resampled.clip(lower=0.0)
        
        # Fill NaN bins with zero
        power_resampled = power_resampled.fillna(0.0)
        
        result["power_kw_15min"] = power_resampled.values
        result["quality"] = quality
        result["timestamps"] = power_resampled.index
        
        return result
        
    except Exception as e:
        result["error"] = str(e)
        return result


def SessionToTimeSeries(
    file_path: str,
    interval_minutes: int = 15,
    station_cap_kw: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Reads an ACN session file (csv.gz), parses timestamps, resamples with energy conservation.
    
    Returns dict with:
        - power_kw_15min: np.array of power values in kW
        - quality: SessionQuality object
        - timestamps: DatetimeIndex
        - error: Error message if any
    
    This is the main entry point for loading time-series data.
    Uses energy-conserving resampling to preserve total energy.
    """
    result = {
        "power_kw_15min": np.array([]),
        "quality": SessionQuality(),
        "timestamps": None,
        "error": None,
    }
    
    try:
        # Read CSV with flexible header detection
        df = pd.read_csv(file_path, compression='gzip', header=None)
        
        # Find header row
        header_row_idx = -1
        for i in range(min(5, len(df))):
            row_vals = df.iloc[i].astype(str).tolist()
            if any("Power" in s for s in row_vals):
                header_row_idx = i
                break
        
        if header_row_idx != -1:
            df.columns = df.iloc[header_row_idx]
            df = df.iloc[header_row_idx+1:].reset_index(drop=True)
        
        # Find power column
        power_col = None
        for c in df.columns:
            cs = str(c)
            if 'Power (kW)' in cs or 'power' in cs.lower():
                power_col = c
                break
        
        if power_col is None:
            power_col = df.columns[-1]
        
        # Find timestamp column (usually first column)
        ts_col = df.columns[0]
        
        # Rename for consistency
        df = df.rename(columns={ts_col: "timestamp", power_col: "power_kw"})
        
        # Call energy-conserving resample
        result = resample_power_energy_conserving(
            df,
            interval=f"{interval_minutes}min",
            power_col="power_kw",
            ts_col="timestamp",
            station_cap_kw=station_cap_kw,
        )
        
        return result
        
    except Exception as e:
        result["error"] = f"Error converting {file_path}: {e}"
        return result


# =============================================================================
# LEGACY COMPATIBILITY: Return just the array for backward compatibility
# =============================================================================

def SessionToTimeSeriesLegacy(file_path: str, interval_minutes: int = 15) -> np.ndarray:
    """
    Legacy function that returns just the power array.
    
    Use SessionToTimeSeries() for full quality information.
    """
    result = SessionToTimeSeries(file_path, interval_minutes)
    return result.get("power_kw_15min", np.array([]))
