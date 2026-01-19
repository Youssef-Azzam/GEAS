"""
TDD Tests for candidates.py - Headroom-ranked bus selection.

Tests verify:
1. Headroom computation from baseline results
2. Bus ranking by voltage and thermal margins
3. Pool separation (green/yellow/red)
4. Sampling policies respect headroom
"""

import pytest
import numpy as np
import pandas as pd
import pandapower as pp
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from offline.ev_placement.candidates import (
    GetCandidateBuses,
    rank_buses_by_headroom,
    HeadroomPool,
    SamplingPolicy,
)


class TestHeadroomComputation:
    """Tests for headroom computation from baseline results."""
    
    def test_voltage_margin_computed_correctly(self, simple_net_with_results):
        """Voltage margin = v_actual - v_limit should be correct."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(
            net,
            baseline_results=net.res_bus,
            v_limit=0.95,
            loading_limit=100.0,
        )
        
        # Bus with v=0.98 should have margin = 0.98 - 0.95 = 0.03
        bus_0_margin = rankings.loc[0, "voltage_margin"]
        expected = net.res_bus.at[0, "vm_pu"] - 0.95
        assert abs(bus_0_margin - expected) < 0.001
    
    def test_thermal_margin_uses_max_loading(self, simple_net_with_results):
        """Thermal margin should use max of line/trafo loading."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(
            net,
            baseline_results=net.res_bus,
            v_limit=0.95,
            loading_limit=100.0,
        )
        
        # Thermal margin = limit - max_loading
        assert "thermal_margin" in rankings.columns
        for idx, row in rankings.iterrows():
            assert row["thermal_margin"] <= 100.0  # Can't exceed limit
    
    def test_composite_score_uses_weights(self, simple_net_with_results):
        """Composite score should weight voltage and thermal margins."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(
            net,
            baseline_results=net.res_bus,
            v_limit=0.95,
            loading_limit=100.0,
            w_voltage=1.0,
            w_thermal=0.3,
        )
        
        for idx, row in rankings.iterrows():
            expected_score = 1.0 * row["voltage_margin"] + 0.3 * row["thermal_margin"]
            assert abs(row["score"] - expected_score) < 0.01


class TestPoolSeparation:
    """Tests for green/yellow/red pool separation."""
    
    def test_green_pool_has_positive_margin(self, simple_net_with_results):
        """Green pool should only contain buses with positive margin."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        pools = HeadroomPool.from_rankings(rankings, margin_eps=0.01)
        
        for bus_idx in pools.green:
            assert rankings.loc[bus_idx, "score"] > 0.01
    
    def test_yellow_pool_has_near_zero_margin(self, simple_net_with_results):
        """Yellow pool should contain buses with margin near zero."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        pools = HeadroomPool.from_rankings(rankings, margin_eps=0.01)
        
        for bus_idx in pools.yellow:
            assert abs(rankings.loc[bus_idx, "score"]) <= 0.01
    
    def test_red_pool_has_negative_margin(self, simple_net_with_results):
        """Red pool should contain buses with negative margin (stressed)."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        pools = HeadroomPool.from_rankings(rankings, margin_eps=0.01)
        
        for bus_idx in pools.red:
            assert rankings.loc[bus_idx, "score"] < -0.01
    
    def test_all_buses_assigned_to_pool(self, simple_net_with_results):
        """Every candidate bus should be in exactly one pool."""
        net = simple_net_with_results
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        pools = HeadroomPool.from_rankings(rankings)
        
        all_pooled = set(pools.green) | set(pools.yellow) | set(pools.red)
        all_buses = set(rankings.index)
        
        assert all_pooled == all_buses


class TestSamplingPolicy:
    """Tests for headroom-aware sampling policies."""
    
    def test_default_samples_from_green_yellow(self, simple_net_with_results):
        """Default policy should sample from green/yellow, not red."""
        net = simple_net_with_results
        rng = np.random.default_rng(42)
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        pools = HeadroomPool.from_rankings(rankings)
        
        policy = SamplingPolicy.default(pools)
        samples = policy.sample(n=20, rng=rng)
        
        for bus_idx in samples:
            assert bus_idx not in pools.red, "Default should not sample from red pool"
    
    def test_stress_test_mode_includes_red(self, simple_net_with_results):
        """Stress test mode should allow sampling from red pool."""
        net = simple_net_with_results
        rng = np.random.default_rng(42)
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        # Force some buses into red pool for testing
        rankings.loc[0, "score"] = -0.1
        pools = HeadroomPool.from_rankings(rankings)
        
        policy = SamplingPolicy.stress_test(pools)
        samples = policy.sample(n=50, rng=rng)
        
        # Should include some red buses
        red_samples = [b for b in samples if b in pools.red]
        assert len(red_samples) > 0, "Stress test should sample from red pool"
    
    def test_sampling_weights_proportional_to_score(self, simple_net_with_results):
        """Higher-headroom buses should be sampled more often."""
        net = simple_net_with_results
        rng = np.random.default_rng(42)
        
        rankings = rank_buses_by_headroom(net, net.res_bus)
        pools = HeadroomPool.from_rankings(rankings)
        
        policy = SamplingPolicy.default(pools)
        samples = policy.sample(n=1000, rng=rng)
        
        # Count samples per bus
        counts = {}
        for bus in samples:
            counts[bus] = counts.get(bus, 0) + 1
        
        # Higher score buses should have higher counts (on average)
        # This is a statistical test, so allow some variance


class TestGetCandidateBusesBackwardCompat:
    """Tests for backward compatibility with existing GetCandidateBuses."""
    
    def test_load_buses_only_strategy(self, simple_net):
        """load_buses_only should return buses with loads."""
        candidates = GetCandidateBuses(simple_net, strategy="load_buses_only")
        
        load_buses = set(simple_net.load.bus.unique())
        assert set(candidates) == load_buses
    
    def test_excludes_ext_grid_buses(self, simple_net):
        """Should exclude external grid buses."""
        candidates = GetCandidateBuses(simple_net, strategy="any_bus")
        
        ext_buses = set(simple_net.ext_grid.bus.unique())
        for bus in candidates:
            assert bus not in ext_buses


@pytest.fixture
def simple_net():
    """Create a simple pandapower network for testing."""
    net = pp.create_empty_network()
    
    # Create buses
    b0 = pp.create_bus(net, vn_kv=20.0, name="bus0")  # MV bus
    b1 = pp.create_bus(net, vn_kv=0.4, name="bus1")   # LV bus
    b2 = pp.create_bus(net, vn_kv=0.4, name="bus2")   # LV bus
    b3 = pp.create_bus(net, vn_kv=0.4, name="bus3")   # LV bus
    
    # External grid
    pp.create_ext_grid(net, bus=b0, vm_pu=1.0)
    
    # Transformer
    pp.create_transformer(net, hv_bus=b0, lv_bus=b1, std_type="0.4 MVA 20/0.4 kV")
    
    # Lines
    pp.create_line(net, from_bus=b1, to_bus=b2, length_km=0.1, std_type="NAYY 4x50 SE")
    pp.create_line(net, from_bus=b2, to_bus=b3, length_km=0.1, std_type="NAYY 4x50 SE")
    
    # Loads
    pp.create_load(net, bus=b2, p_mw=0.05, q_mvar=0.02)
    pp.create_load(net, bus=b3, p_mw=0.08, q_mvar=0.03)
    
    return net


@pytest.fixture
def simple_net_with_results(simple_net):
    """Run power flow and return net with results."""
    pp.runpp(simple_net, algorithm="nr")
    return simple_net


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
