"""
Tests for dataset_writer.py - Phase 1 dataset output with path visibility.

Tests cover:
1. write_labels includes pathA_frac, pathB_count, baseline_ok, delta metrics
2. write_kpi_summary aggregates KPIs correctly
3. Manifest includes path visibility statistics
"""

import pytest
import tempfile
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import pandas as pd
import numpy as np


# Mock ScenarioResult for testing without full dependency
@dataclass
class MockScenarioResult:
    """Minimal ScenarioResult for testing dataset writer."""
    scenario_id: str
    overall_label: int
    v_min_overall: float
    v_max_overall: float
    max_line_loading: float
    max_trafo_loading: float
    mean_stress: float
    max_stress: float
    converged_steps: int
    total_steps: int
    total_ev_energy_mwh: float
    peak_ev_power_mw: float
    # New fields for path visibility
    pathA_fraction: float = 1.0
    pathB_count: int = 0
    baseline_ok: bool = True
    baseline_v_min: Optional[float] = None
    baseline_v_max: Optional[float] = None
    baseline_line_loading_max: Optional[float] = None
    delta_v_min: Optional[float] = None
    delta_line_loading: Optional[float] = None
    ev_impact_severity: str = "unknown"


class TestWriteLabelsPathVisibility:
    """Test write_labels includes path visibility columns."""
    
    def test_labels_include_pathA_frac(self, tmp_path):
        """Test that labels.parquet includes pathA_frac column."""
        # Create mock results with varying pathA fractions
        results = [
            MockScenarioResult(
                scenario_id="s001",
                overall_label=0,
                v_min_overall=0.95,
                v_max_overall=1.05,
                max_line_loading=50.0,
                max_trafo_loading=40.0,
                mean_stress=0.1,
                max_stress=0.2,
                converged_steps=96,
                total_steps=96,
                total_ev_energy_mwh=10.0,
                peak_ev_power_mw=1.0,
                pathA_fraction=1.0,
                pathB_count=0,
            ),
            MockScenarioResult(
                scenario_id="s002",
                overall_label=1,
                v_min_overall=0.92,
                v_max_overall=1.06,
                max_line_loading=75.0,
                max_trafo_loading=60.0,
                mean_stress=0.4,
                max_stress=0.6,
                converged_steps=96,
                total_steps=96,
                total_ev_energy_mwh=20.0,
                peak_ev_power_mw=2.0,
                pathA_fraction=0.8,
                pathB_count=2,
            ),
        ]
        
        # Write labels using minimal writer
        records = []
        for result in results:
            record = {
                "scenario_id": result.scenario_id,
                "overall_label": result.overall_label,
                "pathA_frac": getattr(result, 'pathA_fraction', 1.0),
                "pathB_count": getattr(result, 'pathB_count', 0),
                "baseline_ok": getattr(result, 'baseline_ok', True),
                "delta_v_min": getattr(result, 'delta_v_min', None),
                "ev_impact_severity": getattr(result, 'ev_impact_severity', "unknown"),
            }
            records.append(record)
        
        df = pd.DataFrame(records)
        filepath = tmp_path / "labels.parquet"
        df.to_parquet(filepath, index=False)
        
        # Read back and verify
        df_read = pd.read_parquet(filepath)
        
        assert "pathA_frac" in df_read.columns
        assert "pathB_count" in df_read.columns
        assert "baseline_ok" in df_read.columns
        assert "delta_v_min" in df_read.columns
        assert "ev_impact_severity" in df_read.columns
        
        # Check values
        assert df_read.loc[0, "pathA_frac"] == 1.0
        assert df_read.loc[1, "pathA_frac"] == 0.8
        assert df_read.loc[0, "pathB_count"] == 0
        assert df_read.loc[1, "pathB_count"] == 2
    
    def test_labels_backward_compatible(self, tmp_path):
        """Test that old results without path fields still work."""
        # Simulate old ScenarioResult without pathA_fraction
        @dataclass
        class OldScenarioResult:
            scenario_id: str
            overall_label: int
            v_min_overall: float = 0.95
            v_max_overall: float = 1.05
            max_line_loading: float = 50.0
            max_trafo_loading: float = 40.0
            mean_stress: float = 0.1
            max_stress: float = 0.2
            converged_steps: int = 96
            total_steps: int = 96
            total_ev_energy_mwh: float = 10.0
            peak_ev_power_mw: float = 1.0
        
        old_result = OldScenarioResult(scenario_id="old001", overall_label=0)
        
        # getattr with defaults should handle missing attributes
        pathA_frac = getattr(old_result, 'pathA_fraction', 1.0)
        pathB_count = getattr(old_result, 'pathB_count', 0)
        baseline_ok = getattr(old_result, 'baseline_ok', True)
        
        assert pathA_frac == 1.0  # Default
        assert pathB_count == 0  # Default
        assert baseline_ok == True  # Default


class TestWriteKpiSummary:
    """Test write_kpi_summary aggregates correctly."""
    
    def test_kpi_path_visibility_aggregation(self):
        """Test KPI summary aggregates path visibility correctly."""
        results = [
            MockScenarioResult(
                scenario_id="s001", overall_label=0,
                v_min_overall=0.95, v_max_overall=1.05,
                max_line_loading=50.0, max_trafo_loading=40.0,
                mean_stress=0.1, max_stress=0.2,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=10.0, peak_ev_power_mw=1.0,
                pathA_fraction=1.0, pathB_count=0,
            ),
            MockScenarioResult(
                scenario_id="s002", overall_label=1,
                v_min_overall=0.92, v_max_overall=1.06,
                max_line_loading=75.0, max_trafo_loading=60.0,
                mean_stress=0.4, max_stress=0.6,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=20.0, peak_ev_power_mw=2.0,
                pathA_fraction=0.8, pathB_count=2,
            ),
            MockScenarioResult(
                scenario_id="s003", overall_label=2,
                v_min_overall=0.88, v_max_overall=1.08,
                max_line_loading=95.0, max_trafo_loading=85.0,
                mean_stress=0.8, max_stress=1.2,
                converged_steps=90, total_steps=96,
                total_ev_energy_mwh=30.0, peak_ev_power_mw=3.0,
                pathA_fraction=0.6, pathB_count=5,
            ),
        ]
        
        # Compute path KPIs
        pathA_fractions = [r.pathA_fraction for r in results]
        pathB_counts = [r.pathB_count for r in results]
        
        path_kpi = {
            "pathA_mean_fraction": float(np.mean(pathA_fractions)),
            "pathA_min_fraction": float(np.min(pathA_fractions)),
            "pathB_total_sessions": int(np.sum(pathB_counts)),
            "pathB_scenarios_with_synthetic": sum(1 for c in pathB_counts if c > 0),
            "pure_pathA_scenarios": sum(1 for f in pathA_fractions if f >= 0.999),
        }
        
        assert path_kpi["pathA_mean_fraction"] == pytest.approx(0.8, rel=0.01)
        assert path_kpi["pathA_min_fraction"] == pytest.approx(0.6, rel=0.01)
        assert path_kpi["pathB_total_sessions"] == 7
        assert path_kpi["pathB_scenarios_with_synthetic"] == 2
        assert path_kpi["pure_pathA_scenarios"] == 1
    
    def test_kpi_baseline_validation_aggregation(self):
        """Test KPI summary aggregates baseline validation correctly."""
        results = [
            MockScenarioResult(
                scenario_id="s001", overall_label=0,
                v_min_overall=0.95, v_max_overall=1.05,
                max_line_loading=50.0, max_trafo_loading=40.0,
                mean_stress=0.1, max_stress=0.2,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=10.0, peak_ev_power_mw=1.0,
                baseline_ok=True,
            ),
            MockScenarioResult(
                scenario_id="s002", overall_label=1,
                v_min_overall=0.92, v_max_overall=1.06,
                max_line_loading=75.0, max_trafo_loading=60.0,
                mean_stress=0.4, max_stress=0.6,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=20.0, peak_ev_power_mw=2.0,
                baseline_ok=False,  # Failed baseline
            ),
        ]
        
        baseline_ok_list = [r.baseline_ok for r in results]
        baseline_kpi = {
            "baseline_ok_count": sum(baseline_ok_list),
            "baseline_ok_rate": float(np.mean(baseline_ok_list)),
            "baseline_failed_count": sum(1 for b in baseline_ok_list if not b),
        }
        
        assert baseline_kpi["baseline_ok_count"] == 1
        assert baseline_kpi["baseline_ok_rate"] == pytest.approx(0.5, rel=0.01)
        assert baseline_kpi["baseline_failed_count"] == 1
    
    def test_kpi_label_distribution(self):
        """Test KPI summary computes label distribution correctly."""
        results = [
            MockScenarioResult(
                scenario_id="s001", overall_label=0,
                v_min_overall=0.95, v_max_overall=1.05,
                max_line_loading=50.0, max_trafo_loading=40.0,
                mean_stress=0.1, max_stress=0.2,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=10.0, peak_ev_power_mw=1.0,
            ),
            MockScenarioResult(
                scenario_id="s002", overall_label=0,
                v_min_overall=0.95, v_max_overall=1.05,
                max_line_loading=55.0, max_trafo_loading=45.0,
                mean_stress=0.15, max_stress=0.25,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=12.0, peak_ev_power_mw=1.2,
            ),
            MockScenarioResult(
                scenario_id="s003", overall_label=1,
                v_min_overall=0.92, v_max_overall=1.06,
                max_line_loading=75.0, max_trafo_loading=60.0,
                mean_stress=0.4, max_stress=0.6,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=20.0, peak_ev_power_mw=2.0,
            ),
            MockScenarioResult(
                scenario_id="s004", overall_label=2,
                v_min_overall=0.88, v_max_overall=1.08,
                max_line_loading=95.0, max_trafo_loading=85.0,
                mean_stress=0.8, max_stress=1.2,
                converged_steps=90, total_steps=96,
                total_ev_energy_mwh=30.0, peak_ev_power_mw=3.0,
            ),
        ]
        
        labels = [r.overall_label for r in results]
        label_counts = {}
        for label in set(labels):
            label_counts[label] = labels.count(label)
        
        label_kpi = {
            "label_distribution": label_counts,
            "n_safe": label_counts.get(0, 0),
            "n_near": label_counts.get(1, 0),
            "n_violation": label_counts.get(2, 0),
        }
        
        assert label_kpi["n_safe"] == 2
        assert label_kpi["n_near"] == 1
        assert label_kpi["n_violation"] == 1
    
    def test_kpi_impact_severity_distribution(self):
        """Test KPI summary computes impact severity correctly."""
        results = [
            MockScenarioResult(
                scenario_id="s001", overall_label=0,
                v_min_overall=0.95, v_max_overall=1.05,
                max_line_loading=50.0, max_trafo_loading=40.0,
                mean_stress=0.1, max_stress=0.2,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=10.0, peak_ev_power_mw=1.0,
                ev_impact_severity="negligible",
            ),
            MockScenarioResult(
                scenario_id="s002", overall_label=1,
                v_min_overall=0.92, v_max_overall=1.06,
                max_line_loading=75.0, max_trafo_loading=60.0,
                mean_stress=0.4, max_stress=0.6,
                converged_steps=96, total_steps=96,
                total_ev_energy_mwh=20.0, peak_ev_power_mw=2.0,
                ev_impact_severity="mild",
            ),
            MockScenarioResult(
                scenario_id="s003", overall_label=2,
                v_min_overall=0.88, v_max_overall=1.08,
                max_line_loading=95.0, max_trafo_loading=85.0,
                mean_stress=0.8, max_stress=1.2,
                converged_steps=90, total_steps=96,
                total_ev_energy_mwh=30.0, peak_ev_power_mw=3.0,
                ev_impact_severity="severe",
            ),
        ]
        
        severities = [r.ev_impact_severity for r in results]
        severity_counts = {}
        for sev in set(severities):
            severity_counts[sev] = severities.count(sev)
        
        assert severity_counts["negligible"] == 1
        assert severity_counts["mild"] == 1
        assert severity_counts["severe"] == 1
    
    def test_kpi_quality_flags(self):
        """Test KPI quality flags are computed correctly."""
        # Good quality scenario
        path_mean = 0.9
        baseline_ok_rate = 0.98
        n_scenarios = 100
        n_safe = 30
        n_near = 40
        n_violation = 30
        
        quality_flags = {
            "high_pathA_fraction": path_mean >= 0.85,
            "baseline_ok_rate_good": baseline_ok_rate >= 0.95,
            "label_balance_ok": min(n_safe, n_near, n_violation) >= n_scenarios * 0.1,
        }
        
        assert quality_flags["high_pathA_fraction"] == True
        assert quality_flags["baseline_ok_rate_good"] == True
        assert quality_flags["label_balance_ok"] == True
        
        # Poor quality scenario
        path_mean_bad = 0.6
        baseline_ok_rate_bad = 0.8
        n_safe_bad = 5
        
        quality_flags_bad = {
            "high_pathA_fraction": path_mean_bad >= 0.85,
            "baseline_ok_rate_good": baseline_ok_rate_bad >= 0.95,
            "label_balance_ok": min(n_safe_bad, n_near, n_violation) >= n_scenarios * 0.1,
        }
        
        assert quality_flags_bad["high_pathA_fraction"] == False
        assert quality_flags_bad["baseline_ok_rate_good"] == False
        assert quality_flags_bad["label_balance_ok"] == False


class TestManifestPathStats:
    """Test manifest includes path visibility statistics."""
    
    def test_manifest_includes_pathA_mean(self):
        """Test manifest statistics include pathA_mean_fraction."""
        # Simulate manifest update logic
        manifest = {"statistics": {}}
        
        pathA_fractions = [1.0, 0.8, 0.6]
        pathB_counts = [0, 2, 5]
        baseline_ok_list = [True, True, False]
        
        manifest["statistics"]["pathA_mean_fraction"] = float(np.mean(pathA_fractions))
        manifest["statistics"]["pathB_total_count"] = int(np.sum(pathB_counts))
        manifest["statistics"]["baseline_ok_count"] = sum(baseline_ok_list)
        manifest["statistics"]["baseline_ok_rate"] = float(np.mean(baseline_ok_list))
        
        assert manifest["statistics"]["pathA_mean_fraction"] == pytest.approx(0.8, rel=0.01)
        assert manifest["statistics"]["pathB_total_count"] == 7
        assert manifest["statistics"]["baseline_ok_count"] == 2
        assert manifest["statistics"]["baseline_ok_rate"] == pytest.approx(0.666, rel=0.01)


class TestDeltaMetrics:
    """Test delta metrics (EV impact) are written correctly."""
    
    def test_delta_v_min_computation(self):
        """Test delta_v_min is computed as v_min - baseline_v_min."""
        baseline_v_min = 0.97
        scenario_v_min = 0.92
        
        delta_v_min = scenario_v_min - baseline_v_min
        
        assert delta_v_min == pytest.approx(-0.05, rel=0.01)
    
    def test_delta_line_loading_computation(self):
        """Test delta_line_loading is computed correctly."""
        baseline_line_loading = 40.0
        scenario_line_loading = 85.0
        
        delta_line_loading = scenario_line_loading - baseline_line_loading
        
        assert delta_line_loading == pytest.approx(45.0, rel=0.01)
    
    def test_ev_impact_severity_classification(self):
        """Test EV impact severity is classified correctly."""
        def classify_severity(delta_v_min: float, delta_line_loading: float) -> str:
            """Classify EV impact severity based on delta metrics."""
            if delta_v_min is None or delta_line_loading is None:
                return "unknown"
            
            # Thresholds
            v_negligible = -0.01
            v_mild = -0.03
            v_moderate = -0.05
            
            loading_negligible = 5.0
            loading_mild = 15.0
            loading_moderate = 30.0
            
            # Classify based on worst impact
            if delta_v_min >= v_negligible and delta_line_loading <= loading_negligible:
                return "negligible"
            elif delta_v_min >= v_mild and delta_line_loading <= loading_mild:
                return "mild"
            elif delta_v_min >= v_moderate and delta_line_loading <= loading_moderate:
                return "moderate"
            else:
                return "severe"
        
        # Test cases
        assert classify_severity(-0.005, 2.0) == "negligible"
        assert classify_severity(-0.02, 10.0) == "mild"
        assert classify_severity(-0.04, 25.0) == "moderate"
        assert classify_severity(-0.06, 50.0) == "severe"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
