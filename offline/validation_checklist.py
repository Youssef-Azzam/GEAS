"""
Validation Checklist - Pre-generation sanity checks for Phase 1 dataset.

This module provides a comprehensive checklist to validate:
1. Schema validation (JSON parseable, timestamps monotonic)
2. Match report assertions (session-to-timeseries match rate)
3. Session quality gates (gap fraction, peak power, energy plausibility)
4. Baseline power flow gates (feasible time windows)
5. EV placement sanity (red bus warnings)
6. Scenario diversity metrics (label, bus, site, energy distribution)

Usage:
    from offline.validation_checklist import ValidationChecklist
    
    checklist = ValidationChecklist()
    results = checklist.run_all(validation_data)
    summary = checklist.get_summary(results)
    
    if not all(r.passed for r in results.values()):
        raise ValidationError("Validation failed")
"""

import json
import logging
import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any, Optional, Set
from collections import Counter

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class CheckResult:
    """
    Result of a validation check.
    
    Attributes:
        passed: Whether the check passed
        error: Error message if failed
        warnings: List of warning messages (check can pass with warnings)
        details: Additional details for reporting
        failed_sessions: List of session IDs that failed (for session quality)
        flagged_sessions: List of session IDs that were flagged (suspicious but not failing)
        valid_start_steps: List of valid start steps (for baseline PF check)
    """
    passed: bool
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    failed_sessions: List[str] = field(default_factory=list)
    flagged_sessions: List[str] = field(default_factory=list)
    valid_start_steps: List[int] = field(default_factory=list)


# ============================================================================
# SCHEMA CHECK
# ============================================================================

class SchemaCheck:
    """
    Validates data file schemas.
    
    Checks:
    - JSON files are parseable
    - Required fields are present
    - Timestamps are monotonic
    """
    
    def validate_sessions_json(self, json_path: Path) -> CheckResult:
        """
        Validate sessions JSON file.
        
        Args:
            json_path: Path to sessions JSON file
            
        Returns:
            CheckResult with validation status
        """
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # Check required structure
            if "_items" not in data and not isinstance(data, list):
                return CheckResult(
                    passed=False,
                    error=f"Sessions JSON missing '_items' key or is not a list: {json_path}"
                )
            
            return CheckResult(passed=True, details={"n_items": len(data.get("_items", data))})
            
        except json.JSONDecodeError as e:
            return CheckResult(
                passed=False,
                error=f"JSON parse error in {json_path}: {str(e)}"
            )
        except Exception as e:
            return CheckResult(
                passed=False,
                error=f"Error reading {json_path}: {str(e)}"
            )
    
    def validate_timeseries(self, ts_path: Path) -> CheckResult:
        """
        Validate time series file.
        
        Args:
            ts_path: Path to time series CSV (optionally gzipped)
            
        Returns:
            CheckResult with validation status
        """
        try:
            # Read file (handle gzip)
            if str(ts_path).endswith('.gz'):
                df = pd.read_csv(ts_path, compression='gzip')
            else:
                df = pd.read_csv(ts_path)
            
            warnings = []
            
            # Check for timestamp column
            ts_col = None
            for col in ['timestamp', 'Timestamp', 'datetime', 'DateTime', 'time', 'Time']:
                if col in df.columns:
                    ts_col = col
                    break
            
            if ts_col is None:
                return CheckResult(
                    passed=False,
                    error=f"No timestamp column found in {ts_path}. Columns: {list(df.columns)}"
                )
            
            # Parse timestamps
            df[ts_col] = pd.to_datetime(df[ts_col])
            
            # Check monotonicity
            if not df[ts_col].is_monotonic_increasing:
                # Find where it's not monotonic
                diffs = df[ts_col].diff()
                non_mono_idx = diffs[diffs < pd.Timedelta(0)].index.tolist()
                
                return CheckResult(
                    passed=False,
                    error=f"Timestamps not monotonic in {ts_path}. First violation at index {non_mono_idx[0] if non_mono_idx else 'unknown'}",
                    details={"non_monotonic_indices": non_mono_idx[:10]}  # First 10
                )
            
            # Check for power column
            power_col = None
            for col in ['Power (kW)', 'power_kw', 'Power', 'power', 'kW', 'kw']:
                if col in df.columns:
                    power_col = col
                    break
            
            if power_col is None:
                warnings.append(f"No power column found in {ts_path}")
            
            return CheckResult(
                passed=True,
                warnings=warnings,
                details={
                    "n_rows": len(df),
                    "ts_col": ts_col,
                    "power_col": power_col,
                    "start": str(df[ts_col].iloc[0]) if len(df) > 0 else None,
                    "end": str(df[ts_col].iloc[-1]) if len(df) > 0 else None,
                }
            )
            
        except Exception as e:
            return CheckResult(
                passed=False,
                error=f"Error reading time series {ts_path}: {str(e)}"
            )


# ============================================================================
# MATCH REPORT CHECK
# ============================================================================

class MatchReportCheck:
    """
    Validates session-to-timeseries match rates.
    
    Phase 1 requirement: match_rate >= 85% for Path A to be viable.
    """
    
    def __init__(self, min_match_rate: float = 0.85):
        """
        Args:
            min_match_rate: Minimum acceptable match rate (default 0.85)
        """
        self.min_match_rate = min_match_rate
    
    def validate(
        self, 
        match_report: Dict[str, Dict[str, Any]], 
        verbose: bool = False
    ) -> CheckResult:
        """
        Validate match report.
        
        Args:
            match_report: Dict mapping site -> {matched, total, rate}
            verbose: If True, print formatted table
            
        Returns:
            CheckResult with validation status
        """
        warnings = []
        failed_sites = []
        
        for site, stats in match_report.items():
            rate = stats.get("rate", stats.get("matched", 0) / max(stats.get("total", 1), 1))
            
            if rate < self.min_match_rate:
                failed_sites.append(site)
            
            if verbose:
                status = "✓" if rate >= self.min_match_rate else "✗"
                print(f"{status} {site}: {stats.get('matched', 0)}/{stats.get('total', 0)} ({rate:.1%})")
        
        if failed_sites:
            # Get actual rates for failed sites
            rates_str = ", ".join([
                f"{site}: {match_report[site].get('rate', 0):.0%}" 
                for site in failed_sites
            ])
            return CheckResult(
                passed=False,
                error=f"Sites below {self.min_match_rate:.0%} match rate: {failed_sites} ({rates_str}). "
                      f"Consider using Path B fallback for these sites.",
                details={"failed_sites": failed_sites, "match_report": match_report}
            )
        
        return CheckResult(
            passed=True,
            details={"match_report": match_report}
        )


# ============================================================================
# SESSION QUALITY CHECK
# ============================================================================

class SessionQualityCheck:
    """
    Validates session quality for Path A viability.
    
    Gates:
    - gap_fraction <= max_gap_fraction (default 0.2)
    - peak_kw <= station_cap_kw * cap_tolerance
    - energy_kwh in plausible range (0, max_energy_kwh)
    """
    
    def __init__(
        self,
        max_gap_fraction: float = 0.2,
        station_cap_kw: float = 7.2,
        cap_tolerance: float = 1.05,
        max_energy_kwh: float = 200.0,
    ):
        """
        Args:
            max_gap_fraction: Maximum acceptable gap fraction in time series
            station_cap_kw: Nominal station capacity in kW
            cap_tolerance: Multiplier for station cap (1.05 = 5% tolerance)
            max_energy_kwh: Maximum plausible energy per session
        """
        self.max_gap_fraction = max_gap_fraction
        self.station_cap_kw = station_cap_kw
        self.cap_tolerance = cap_tolerance
        self.max_energy_kwh = max_energy_kwh
    
    def validate(self, sessions: List[Dict[str, Any]]) -> CheckResult:
        """
        Validate session quality.
        
        Args:
            sessions: List of session dicts with session_id, gap_fraction, peak_kw, energy_kwh
            
        Returns:
            CheckResult with failed and flagged sessions
        """
        failed_sessions = []
        flagged_sessions = []
        warnings = []
        
        for session in sessions:
            session_id = session.get("session_id", "unknown")
            
            # Check gap fraction
            gap_frac = session.get("gap_fraction", 0.0)
            if gap_frac > self.max_gap_fraction:
                failed_sessions.append(session_id)
                continue  # Already failed, no need to check more
            
            # Check peak power
            peak_kw = session.get("peak_kw", 0.0)
            max_allowed = self.station_cap_kw * self.cap_tolerance
            if peak_kw > max_allowed:
                flagged_sessions.append(session_id)
                warnings.append(f"Session {session_id} peak {peak_kw:.1f} kW exceeds {max_allowed:.1f} kW limit")
            
            # Check energy plausibility
            energy = session.get("energy_kwh", 0.0)
            if energy < 0:
                flagged_sessions.append(session_id)
                warnings.append(f"Session {session_id} has negative energy: {energy:.1f} kWh")
            elif energy > self.max_energy_kwh:
                flagged_sessions.append(session_id)
                warnings.append(f"Session {session_id} energy {energy:.1f} kWh exceeds {self.max_energy_kwh} kWh limit")
        
        passed = len(failed_sessions) == 0
        error = None
        if not passed:
            error = f"{len(failed_sessions)} sessions failed quality gates (gap_fraction > {self.max_gap_fraction})"
        
        return CheckResult(
            passed=passed,
            error=error,
            warnings=warnings,
            failed_sessions=failed_sessions,
            flagged_sessions=flagged_sessions,
            details={
                "total_sessions": len(sessions),
                "n_failed": len(failed_sessions),
                "n_flagged": len(flagged_sessions),
            }
        )


# ============================================================================
# BASELINE PF CHECK
# ============================================================================

class BaselinePFCheck:
    """
    Validates baseline power flow feasibility.
    
    Phase 1 requirement: Baseline (no EVs) should be feasible.
    If baseline already has violations, we can't isolate EV impact.
    """
    
    def __init__(self, min_feasible_rate: float = 0.90):
        """
        Args:
            min_feasible_rate: Minimum fraction of windows that must be feasible
        """
        self.min_feasible_rate = min_feasible_rate
    
    def validate(self, window_results: List[Dict[str, Any]]) -> CheckResult:
        """
        Validate baseline power flow results.
        
        Args:
            window_results: List of dicts with start_step, feasible
            
        Returns:
            CheckResult with valid start steps
        """
        if not window_results:
            return CheckResult(
                passed=False,
                error="No baseline window results provided"
            )
        
        feasible_windows = [w for w in window_results if w.get("feasible", False)]
        feasible_rate = len(feasible_windows) / len(window_results)
        
        valid_start_steps = [w["start_step"] for w in feasible_windows]
        
        if feasible_rate < self.min_feasible_rate:
            return CheckResult(
                passed=False,
                error=f"Only {feasible_rate:.0%} of baseline windows feasible (need {self.min_feasible_rate:.0%}). "
                      f"Grid may be under stress even without EVs.",
                valid_start_steps=valid_start_steps,
                details={
                    "feasible_rate": feasible_rate,
                    "n_feasible": len(feasible_windows),
                    "n_total": len(window_results),
                }
            )
        
        return CheckResult(
            passed=True,
            valid_start_steps=valid_start_steps,
            details={
                "feasible_rate": feasible_rate,
                "n_feasible": len(feasible_windows),
                "n_total": len(window_results),
            }
        )


# ============================================================================
# PLACEMENT SANITY CHECK
# ============================================================================

class PlacementSanityCheck:
    """
    Validates EV placement decisions.
    
    Warnings:
    - Placing EVs on red (already stressed) buses
    - All EVs on same bus
    - EVs on invalid bus IDs
    """
    
    def __init__(self, allow_stress_test: bool = False):
        """
        Args:
            allow_stress_test: If True, allow placement on red buses (for intentional stress testing)
        """
        self.allow_stress_test = allow_stress_test
    
    def validate(
        self, 
        ev_placements: List[Dict[str, Any]], 
        bus_status: Dict[int, str]
    ) -> CheckResult:
        """
        Validate EV placement.
        
        Args:
            ev_placements: List of dicts with bus, session_id
            bus_status: Dict mapping bus_id -> status (green/yellow/red)
            
        Returns:
            CheckResult with warnings
        """
        warnings = []
        
        # Check for red bus placements
        red_placements = []
        for placement in ev_placements:
            bus = placement.get("bus")
            if bus is not None and bus_status.get(bus) == "red":
                red_placements.append(bus)
        
        if red_placements and not self.allow_stress_test:
            warnings.append(
                f"EVs placed on {len(red_placements)} red (stressed) buses: {set(red_placements)}. "
                f"These buses already have issues before EV injection."
            )
        
        # Check bus distribution
        buses = [p.get("bus") for p in ev_placements if p.get("bus") is not None]
        if buses:
            bus_counts = Counter(buses)
            if len(bus_counts) == 1:
                warnings.append(
                    f"All {len(buses)} EVs placed on single bus {buses[0]}. "
                    f"Consider diversifying placement."
                )
        
        # Check for invalid bus IDs
        invalid_buses = [b for b in buses if b not in bus_status]
        if invalid_buses:
            warnings.append(f"Placements on unknown buses: {set(invalid_buses)}")
        
        return CheckResult(
            passed=True,  # Warnings don't cause failure
            warnings=warnings,
            details={
                "n_placements": len(ev_placements),
                "n_unique_buses": len(set(buses)) if buses else 0,
                "n_red_placements": len(red_placements),
            }
        )


# ============================================================================
# DIVERSITY CHECK
# ============================================================================

class DiversityCheck:
    """
    Validates scenario diversity for balanced dataset.
    
    Checks:
    - Label distribution not severely imbalanced
    - Bus distribution not concentrated
    - Site distribution (multi-site usage)
    - Energy bin distribution
    """
    
    def __init__(
        self,
        target_mix: Optional[Dict[str, float]] = None,
        min_label_fraction: float = 0.1,
    ):
        """
        Args:
            target_mix: Target label mix {"safe": 0.3, "near": 0.4, "violation": 0.3}
            min_label_fraction: Minimum fraction for any label (default 0.1 = 10%)
        """
        self.target_mix = target_mix or {"safe": 0.3, "near": 0.4, "violation": 0.3}
        self.min_label_fraction = min_label_fraction
    
    def validate(self, scenarios: List[Dict[str, Any]]) -> CheckResult:
        """
        Validate scenario diversity.
        
        Args:
            scenarios: List of scenario dicts with label, bus, site, energy_kwh
            
        Returns:
            CheckResult with warnings about diversity issues
        """
        warnings = []
        error = None
        passed = True
        
        if not scenarios:
            return CheckResult(
                passed=False,
                error="No scenarios to validate"
            )
        
        n_scenarios = len(scenarios)
        label_counts = {}
        
        # Check label distribution
        labels = [s.get("label") for s in scenarios if s.get("label") is not None]
        if labels:
            label_counts = Counter(labels)
            
            # Check for severe imbalance
            for label in set(labels):
                fraction = label_counts[label] / n_scenarios
                if fraction < self.min_label_fraction:
                    warnings.append(
                        f"Label '{label}' underrepresented: {fraction:.1%} "
                        f"(target: {self.min_label_fraction:.0%})"
                    )
            
            # Check for 100% same label (fail but continue checking other dimensions)
            if len(label_counts) == 1:
                passed = False
                error = f"All {n_scenarios} scenarios have same label: {list(label_counts.keys())[0]}. No diversity in labels."
        
        # Check bus distribution
        buses = [s.get("bus") for s in scenarios if s.get("bus") is not None]
        if buses:
            bus_counts = Counter(buses)
            if len(bus_counts) == 1:
                warnings.append(
                    f"All scenarios use single bus {list(bus_counts.keys())[0]}. "
                    f"Consider diversifying bus selection."
                )
            
            # Check for highly concentrated bus usage
            max_bus_frac = max(bus_counts.values()) / n_scenarios
            if max_bus_frac > 0.5:
                top_bus = max(bus_counts, key=bus_counts.get)
                warnings.append(
                    f"Bus {top_bus} used in {max_bus_frac:.0%} of scenarios. "
                    f"Consider more distributed placement."
                )
        
        # Check site distribution
        sites = [s.get("site") for s in scenarios if s.get("site") is not None]
        if sites:
            site_counts = Counter(sites)
            if len(site_counts) == 1:
                warnings.append(
                    f"Only one site used: {list(site_counts.keys())[0]}. "
                    f"Consider using multiple sites for diversity."
                )
        
        # Check energy bin distribution
        energies = [s.get("energy_kwh") for s in scenarios if s.get("energy_kwh") is not None]
        if energies:
            # Bin into quartiles
            q25, q50, q75 = np.percentile(energies, [25, 50, 75])
            
            # Check if all in same bin (very low diversity)
            energy_range = max(energies) - min(energies)
            if energy_range < 1.0:  # Less than 1 kWh spread
                warnings.append(
                    f"Very low energy diversity: range = {energy_range:.1f} kWh. "
                    f"All sessions have similar energy."
                )
        
        return CheckResult(
            passed=passed,
            error=error,
            warnings=warnings,
            details={
                "n_scenarios": n_scenarios,
                "label_counts": dict(label_counts) if labels else {},
                "n_unique_buses": len(set(buses)) if buses else 0,
                "n_unique_sites": len(set(sites)) if sites else 0,
            }
        )


# ============================================================================
# VALIDATION CHECKLIST (MAIN ORCHESTRATOR)
# ============================================================================

class ValidationChecklist:
    """
    Orchestrates all validation checks.
    
    Usage:
        checklist = ValidationChecklist()
        results = checklist.run_all(validation_data)
        summary = checklist.get_summary(results)
    """
    
    def __init__(
        self,
        min_match_rate: float = 0.85,
        max_gap_fraction: float = 0.2,
        min_feasible_rate: float = 0.90,
        allow_stress_test: bool = False,
    ):
        """
        Args:
            min_match_rate: For MatchReportCheck
            max_gap_fraction: For SessionQualityCheck
            min_feasible_rate: For BaselinePFCheck
            allow_stress_test: For PlacementSanityCheck
        """
        self.schema_check = SchemaCheck()
        self.match_check = MatchReportCheck(min_match_rate=min_match_rate)
        self.session_check = SessionQualityCheck(max_gap_fraction=max_gap_fraction)
        self.baseline_check = BaselinePFCheck(min_feasible_rate=min_feasible_rate)
        self.placement_check = PlacementSanityCheck(allow_stress_test=allow_stress_test)
        self.diversity_check = DiversityCheck()
    
    def run_all(self, validation_data: Dict[str, Any]) -> Dict[str, CheckResult]:
        """
        Run all validation checks.
        
        Args:
            validation_data: Dict with:
                - sessions_json: Path to sessions JSON
                - timeseries_files: List of time series file paths
                - match_report: Match report dict
                - sessions: List of session dicts
                - baseline_windows: List of window result dicts
                - bus_status: Bus status dict
                - ev_placements: List of placement dicts
                - scenarios: List of scenario dicts
                
        Returns:
            Dict mapping check name -> CheckResult
        """
        results = {}
        
        # Schema checks
        if "sessions_json" in validation_data:
            results["schema"] = self.schema_check.validate_sessions_json(
                validation_data["sessions_json"]
            )
        else:
            results["schema"] = CheckResult(passed=True, warnings=["No sessions_json provided"])
        
        # Timeseries validation
        if "timeseries_files" in validation_data:
            ts_results = []
            for ts_path in validation_data["timeseries_files"]:
                ts_results.append(self.schema_check.validate_timeseries(ts_path))
            
            # Aggregate
            all_passed = all(r.passed for r in ts_results)
            errors = [r.error for r in ts_results if r.error]
            results["timeseries"] = CheckResult(
                passed=all_passed,
                error="; ".join(errors) if errors else None,
                details={"n_files": len(ts_results), "n_passed": sum(r.passed for r in ts_results)}
            )
        else:
            results["timeseries"] = CheckResult(passed=True, warnings=["No timeseries_files provided"])
        
        # Match report check
        if "match_report" in validation_data:
            results["match_report"] = self.match_check.validate(
                validation_data["match_report"]
            )
        else:
            results["match_report"] = CheckResult(passed=True, warnings=["No match_report provided"])
        
        # Session quality check
        if "sessions" in validation_data:
            results["session_quality"] = self.session_check.validate(
                validation_data["sessions"]
            )
        else:
            results["session_quality"] = CheckResult(passed=True, warnings=["No sessions provided"])
        
        # Baseline PF check
        if "baseline_windows" in validation_data:
            results["baseline_pf"] = self.baseline_check.validate(
                validation_data["baseline_windows"]
            )
        else:
            results["baseline_pf"] = CheckResult(passed=True, warnings=["No baseline_windows provided"])
        
        # Placement sanity check
        if "ev_placements" in validation_data and "bus_status" in validation_data:
            results["placement"] = self.placement_check.validate(
                validation_data["ev_placements"],
                validation_data["bus_status"]
            )
        else:
            results["placement"] = CheckResult(passed=True, warnings=["No placement data provided"])
        
        # Diversity check
        if "scenarios" in validation_data:
            results["diversity"] = self.diversity_check.validate(
                validation_data["scenarios"]
            )
        else:
            results["diversity"] = CheckResult(passed=True, warnings=["No scenarios provided"])
        
        return results
    
    def get_summary(self, results: Dict[str, CheckResult]) -> str:
        """
        Generate human-readable summary.
        
        Args:
            results: Dict from run_all()
            
        Returns:
            Formatted summary string
        """
        lines = ["=" * 60, "VALIDATION CHECKLIST SUMMARY", "=" * 60]
        
        all_passed = True
        total_warnings = 0
        
        for name, result in results.items():
            status = "✓ PASS" if result.passed else "✗ FAIL"
            if not result.passed:
                all_passed = False
            
            lines.append(f"\n{name.upper()}: {status}")
            
            if result.error:
                lines.append(f"  ERROR: {result.error}")
            
            if result.warnings:
                for warning in result.warnings:
                    lines.append(f"  WARNING: {warning}")
                    total_warnings += 1
            
            if result.details:
                for key, value in result.details.items():
                    if not isinstance(value, (dict, list)) or len(str(value)) < 100:
                        lines.append(f"  {key}: {value}")
        
        lines.append("\n" + "=" * 60)
        
        overall = "GREEN - All checks passed" if all_passed else "RED - Some checks failed"
        lines.append(f"OVERALL: {overall}")
        lines.append(f"Total warnings: {total_warnings}")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def run_and_print(self, validation_data: Dict[str, Any]) -> bool:
        """
        Run all checks and print summary.
        
        Args:
            validation_data: Validation data dict
            
        Returns:
            True if all checks passed
        """
        results = self.run_all(validation_data)
        print(self.get_summary(results))
        return all(r.passed for r in results.values())
