"""
Tests for grid_index.py - Region/feeder discovery via BFS.

TDD Verification:
1. Region discovery from ext_grid
2. Bus/line/trafo region mapping
3. Feeder discovery from busbars
4. Zone building from transformers
"""

import pytest
import pandas as pd
import pandapower as pp

from offline.grid_index import (
    GridIndex,
    RegionInfo,
    ZoneDefinition,
)


class TestRegionInfo:
    """Tests for RegionInfo dataclass."""
    
    def test_n_buses(self):
        """Should count buses correctly."""
        region = RegionInfo(
            region_id="R0",
            buses=[1, 2, 3, 4, 5],
        )
        assert region.n_buses == 5
    
    def test_n_lines(self):
        """Should count lines correctly."""
        region = RegionInfo(
            region_id="R0",
            lines=[0, 1, 2],
        )
        assert region.n_lines == 3


class TestGridIndexRegionDiscovery:
    """Tests for region discovery via BFS."""
    
    @pytest.fixture
    def simple_net(self):
        """Create a simple network for testing."""
        net = pp.create_empty_network()
        
        # Create buses at MV level (20kV)
        b0 = pp.create_bus(net, vn_kv=20.0, name="Slack")
        b1 = pp.create_bus(net, vn_kv=20.0, name="MV1")
        b2 = pp.create_bus(net, vn_kv=20.0, name="MV2")
        
        # Create LV buses (0.4kV)
        b3 = pp.create_bus(net, vn_kv=0.4, name="LV1")
        b4 = pp.create_bus(net, vn_kv=0.4, name="LV2")
        
        # Create ext_grid
        pp.create_ext_grid(net, b0, vm_pu=1.0)
        
        # Create lines
        pp.create_line_from_parameters(net, b0, b1, length_km=1.0,
            r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=1.0)
        pp.create_line_from_parameters(net, b1, b2, length_km=1.0,
            r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=1.0)
        
        # Create transformer MV/LV
        pp.create_transformer_from_parameters(
            net, b2, b3, sn_mva=0.4, vn_hv_kv=20.0, vn_lv_kv=0.4,
            vk_percent=4.0, vkr_percent=1.5, pfe_kw=0.5, i0_percent=0.5
        )
        
        # Create LV line
        pp.create_line_from_parameters(net, b3, b4, length_km=0.1,
            r_ohm_per_km=0.3, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=0.2)
        
        # Create loads
        pp.create_load(net, b4, p_mw=0.01, q_mvar=0.003)
        
        return net
    
    def test_discover_regions_basic(self, simple_net):
        """Should discover one region from ext_grid."""
        gi = GridIndex()
        regions = gi.discover_regions(simple_net)
        
        assert len(regions) == 1
        assert 'R0' in regions
        region = regions['R0']
        assert region.n_buses == 5  # All 5 buses should be connected
    
    def test_bus_region_mapping(self, simple_net):
        """Each bus should be mapped to a region."""
        gi = GridIndex()
        gi.discover_regions(simple_net)
        
        assert len(gi.bus_region) == 5
        for bus_idx in simple_net.bus.index:
            assert bus_idx in gi.bus_region
            assert gi.bus_region[bus_idx] == 'R0'
    
    def test_line_region_mapping(self, simple_net):
        """Each line should be mapped to a region."""
        gi = GridIndex()
        gi.discover_regions(simple_net)
        
        assert len(gi.line_region) == 3  # 2 MV lines + 1 LV line
        for line_idx in simple_net.line.index:
            assert line_idx in gi.line_region
    
    def test_trafo_region_mapping(self, simple_net):
        """Each transformer should be mapped to a region."""
        gi = GridIndex()
        gi.discover_regions(simple_net)
        
        assert len(gi.trafo_region) == 1
        assert 0 in gi.trafo_region
    
    def test_region_root_bus(self, simple_net):
        """Region should have correct root bus (ext_grid bus)."""
        gi = GridIndex()
        regions = gi.discover_regions(simple_net)
        
        assert regions['R0'].root_bus == 0  # ext_grid bus
    
    def test_get_region_for_bus(self, simple_net):
        """Should return region ID for bus."""
        gi = GridIndex()
        gi.discover_regions(simple_net)
        
        assert gi.get_region_for_bus(0) == 'R0'
        assert gi.get_region_for_bus(99) is None


class TestGridIndexOrphanBuses:
    """Tests for handling orphan (disconnected) buses."""
    
    @pytest.fixture
    def net_with_orphan(self):
        """Create network with orphan bus."""
        net = pp.create_empty_network()
        
        # Connected part
        b0 = pp.create_bus(net, vn_kv=20.0)
        b1 = pp.create_bus(net, vn_kv=20.0)
        pp.create_ext_grid(net, b0)
        pp.create_line_from_parameters(net, b0, b1, length_km=1.0,
            r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=1.0)
        
        # Orphan bus (not connected)
        pp.create_bus(net, vn_kv=20.0, name="Orphan")
        
        return net
    
    def test_orphan_bus_in_orphan_region(self, net_with_orphan):
        """Orphan buses should be in ORPHAN region."""
        gi = GridIndex()
        regions = gi.discover_regions(net_with_orphan)
        
        assert 'ORPHAN' in regions
        assert 2 in regions['ORPHAN'].buses  # Bus index 2 is orphan


class TestGridIndexZoneBuilding:
    """Tests for zone building from transformers."""
    
    @pytest.fixture
    def net_with_lv_zones(self):
        """Create network with multiple LV zones."""
        net = pp.create_empty_network()
        
        # MV buses
        b0 = pp.create_bus(net, vn_kv=20.0)  # Slack
        b1 = pp.create_bus(net, vn_kv=20.0)  # MV busbar
        
        # LV zone 1
        b2 = pp.create_bus(net, vn_kv=0.4)
        b3 = pp.create_bus(net, vn_kv=0.4)
        
        # LV zone 2
        b4 = pp.create_bus(net, vn_kv=0.4)
        b5 = pp.create_bus(net, vn_kv=0.4)
        
        pp.create_ext_grid(net, b0)
        
        # MV line
        pp.create_line_from_parameters(net, b0, b1, length_km=1.0,
            r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=1.0)
        
        # Transformers
        pp.create_transformer_from_parameters(
            net, b1, b2, sn_mva=0.4, vn_hv_kv=20.0, vn_lv_kv=0.4,
            vk_percent=4.0, vkr_percent=1.5, pfe_kw=0.5, i0_percent=0.5
        )
        pp.create_transformer_from_parameters(
            net, b1, b4, sn_mva=0.4, vn_hv_kv=20.0, vn_lv_kv=0.4,
            vk_percent=4.0, vkr_percent=1.5, pfe_kw=0.5, i0_percent=0.5
        )
        
        # LV lines
        pp.create_line_from_parameters(net, b2, b3, length_km=0.1,
            r_ohm_per_km=0.3, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=0.2)
        pp.create_line_from_parameters(net, b4, b5, length_km=0.1,
            r_ohm_per_km=0.3, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=0.2)
        
        return net
    
    def test_build_zones_creates_lv_zones(self, net_with_lv_zones):
        """Should create LV zone for each MV/LV transformer."""
        gi = GridIndex()
        zones = gi.build_zones_from_transformers(net_with_lv_zones)
        
        # Should have 2 LV zones + 1 MV zone
        lv_zones = [z for z in zones.values() if z.zone_type == 'lv_area']
        assert len(lv_zones) == 2
    
    def test_lv_zone_contains_correct_buses(self, net_with_lv_zones):
        """Each LV zone should contain correct buses."""
        gi = GridIndex()
        zones = gi.build_zones_from_transformers(net_with_lv_zones)
        
        # LV_T0 should contain buses 2, 3
        # LV_T1 should contain buses 4, 5
        for zone in zones.values():
            if zone.zone_type == 'lv_area':
                assert zone.n_buses == 2
    
    def test_mv_zone_created(self, net_with_lv_zones):
        """MV buses should be in MV zone."""
        gi = GridIndex()
        zones = gi.build_zones_from_transformers(net_with_lv_zones)
        
        assert 'MV_MAIN' in zones
        mv_zone = zones['MV_MAIN']
        assert 0 in mv_zone.buses  # Slack bus
        assert 1 in mv_zone.buses  # MV busbar


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
