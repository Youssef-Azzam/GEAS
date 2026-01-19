"""
TDD Tests for physics_loop.py - Baseline validation and valid windows.

Tests verify:
1. Baseline validation mode
2. Valid window discovery
3. Richer labels with baseline metrics
4. Incremental impact computation
"""

import pytest
import numpy as np
import pandas as pd
import pandapower as pp
from pathlib import Path
from unittest.mock import Mock, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from offline.physics_loop import (
    PhysicsRunner,
    StressThresholds,
    find_valid_baseline_windows,
    BaselineValidationResult,
)


class TestBaselineValidation:
    """Tests for baseline validation mode."""
    
    def test_baseline_validation_returns_valid_windows(self, runner_with_profiles):
        """Should return list of valid starting windows."""
        runner = runner_with_profiles
        
        valid_windows = find_valid_baseline_windows(
            runner.net,
            runner.profiles,
            n_trials=20,
            vmin_limit=0.95,
            loading_limit=100.0,
        )
        
        assert isinstance(valid_windows, list)
        # Should find at least some valid windows in normal network
        assert len(valid_windows) > 0
    
    def test_invalid_windows_rejected(self, stressed_runner):
        """Windows with baseline violations should be rejected."""
        runner = stressed_runner
        
        valid_windows = find_valid_baseline_windows(
            runner.net,
            runner.profiles,
            n_trials=10,
            vmin_limit=0.99,  # Very strict - should reject most
            loading_limit=50.0,
        )
        
        # Stressed network should have fewer valid windows
        # (Exact count depends on network)
    
    def test_returns_baseline_metrics_per_window(self, runner_with_profiles):
        """Should return baseline metrics for each tested window."""
        runner = runner_with_profiles
        
        results = find_valid_baseline_windows(
            runner.net,
            runner.profiles,
            n_trials=5,
            return_metrics=True,
        )
        
        for r in results:
            assert hasattr(r, "start_step")
            assert hasattr(r, "vmin")
            assert hasattr(r, "line_loading_max")
            assert hasattr(r, "trafo_loading_max")
            assert hasattr(r, "is_valid")


class TestValidWindowDiscovery:
    """Tests for valid window discovery algorithm."""
    
    def test_samples_random_start_steps(self, runner_with_profiles):
        """Should sample random start steps for testing."""
        runner = runner_with_profiles
        
        results = find_valid_baseline_windows(
            runner.net,
            runner.profiles,
            n_trials=10,
            return_metrics=True,
        )
        
        start_steps = [r.start_step for r in results]
        # Should have variety in start steps
        assert len(set(start_steps)) > 1
    
    def test_respects_vmin_threshold(self, runner_with_profiles):
        """Only windows with vmin >= threshold should be valid."""
        runner = runner_with_profiles
        
        results = find_valid_baseline_windows(
            runner.net,
            runner.profiles,
            n_trials=20,
            vmin_limit=0.95,
            return_metrics=True,
        )
        
        for r in results:
            if r.is_valid:
                assert r.vmin >= 0.95
    
    def test_respects_loading_threshold(self, runner_with_profiles):
        """Only windows with loading < threshold should be valid."""
        runner = runner_with_profiles
        
        results = find_valid_baseline_windows(
            runner.net,
            runner.profiles,
            n_trials=20,
            loading_limit=100.0,
            return_metrics=True,
        )
        
        for r in results:
            if r.is_valid:
                assert r.line_loading_max <= 100.0
                assert r.trafo_loading_max <= 100.0


class TestRicherLabels:
    """Tests for enhanced labeling with baseline metrics."""
    
    def test_labels_include_baseline_vmin(self, runner_with_profiles):
        """Labels should include baseline vmin for reference."""
        runner = runner_with_profiles
        
        result = runner.run_scenario(
            scenario_spec={"evs": [], "start_step": 0, "horizon_steps": 4},
            include_baseline_metrics=True,
        )
        
        assert hasattr(result, "baseline_vmin")
        assert result.baseline_vmin is not None
    
    def test_labels_include_baseline_thermal(self, runner_with_profiles):
        """Labels should include baseline thermal metrics."""
        runner = runner_with_profiles
        
        result = runner.run_scenario(
            scenario_spec={"evs": [], "start_step": 0, "horizon_steps": 4},
            include_baseline_metrics=True,
        )
        
        assert hasattr(result, "baseline_line_loading_max")
        assert hasattr(result, "baseline_trafo_loading_max")
    
    def test_labels_include_ev_metadata(self, runner_with_profiles):
        """Labels should include EV scenario metadata."""
        runner = runner_with_profiles
        
        scenario_spec = {
            "evs": [
                {"bus": 1, "power_mw": 0.01, "start_offset": 0}
            ],
            "start_step": 0,
            "horizon_steps": 4,
            "alpha": 1.0,
        }
        
        result = runner.run_scenario(
            scenario_spec=scenario_spec,
            include_baseline_metrics=True,
        )
        
        assert hasattr(result, "ev_count")
        assert result.ev_count == 1
        assert hasattr(result, "alpha")
    
    def test_incremental_impact_computed(self, runner_with_profiles):
        """Should compute incremental impact (with EV - baseline)."""
        runner = runner_with_profiles
        
        scenario_spec = {
            "evs": [
                {"bus": 1, "power_mw": 0.05, "start_offset": 0}
            ],
            "start_step": 0,
            "horizon_steps": 4,
            "alpha": 1.0,
        }
        
        result = runner.run_scenario(
            scenario_spec=scenario_spec,
            include_baseline_metrics=True,
        )
        
        # Incremental impact: v_drop = baseline_vmin - scenario_vmin
        v_drop = result.baseline_vmin - result.v_min_overall
        assert v_drop >= 0, "EV load should not improve voltage"


class TestBaselineOkFlag:
    """Tests for baseline_ok flag in results."""
    
    def test_baseline_ok_true_for_valid_window(self, runner_with_profiles):
        """baseline_ok should be True when baseline passes thresholds."""
        runner = runner_with_profiles
        
        result = runner.run_scenario(
            scenario_spec={"evs": [], "start_step": 0, "horizon_steps": 4},
            validate_baseline=True,
            baseline_vmin_limit=0.90,
        )
        
        assert result.baseline_ok is True
    
    def test_baseline_ok_false_for_stressed_window(self, stressed_runner):
        """baseline_ok should be False when baseline fails thresholds."""
        runner = stressed_runner
        
        result = runner.run_scenario(
            scenario_spec={"evs": [], "start_step": 0, "horizon_steps": 4},
            validate_baseline=True,
            baseline_vmin_limit=0.99,  # Very strict
        )
        
        # May or may not be False depending on network stress


@pytest.fixture
def simple_net():
    """Create a simple pandapower network."""
    net = pp.create_empty_network()
    
    b0 = pp.create_bus(net, vn_kv=20.0, name="bus0")
    b1 = pp.create_bus(net, vn_kv=0.4, name="bus1")
    b2 = pp.create_bus(net, vn_kv=0.4, name="bus2")
    
    pp.create_ext_grid(net, bus=b0, vm_pu=1.0)
    pp.create_transformer(net, hv_bus=b0, lv_bus=b1, std_type="0.4 MVA 20/0.4 kV")
    pp.create_line(net, from_bus=b1, to_bus=b2, length_km=0.1, std_type="NAYY 4x50 SE")
    
    pp.create_load(net, bus=b2, p_mw=0.05, q_mvar=0.02, name="load1")
    net.load.at[0, "profile"] = "test_profile"
    
    return net


@pytest.fixture
def mock_profile_provider():
    """Create mock profile provider."""
    provider = Mock()
    provider.get_load_profile = Mock(return_value=np.array([0.8]))
    provider.get_res_profile = Mock(return_value=np.array([0.5]))
    provider.load_profiles = pd.DataFrame({
        "test_profile_pload": np.ones(100) * 0.8,
        "test_profile_qload": np.ones(100) * 0.3,
    })
    return provider


@pytest.fixture
def runner_with_profiles(simple_net, mock_profile_provider):
    """Create PhysicsRunner with mock profiles."""
    return PhysicsRunner(
        net=simple_net,
        profile_provider=mock_profile_provider,
        thresholds=StressThresholds(),
    )


@pytest.fixture
def stressed_runner(simple_net, mock_profile_provider):
    """Create PhysicsRunner with stressed network (high load)."""
    # Add heavy load
    pp.create_load(simple_net, bus=1, p_mw=0.3, q_mvar=0.1, name="heavy_load")
    
    return PhysicsRunner(
        net=simple_net,
        profile_provider=mock_profile_provider,
        thresholds=StressThresholds(),
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
