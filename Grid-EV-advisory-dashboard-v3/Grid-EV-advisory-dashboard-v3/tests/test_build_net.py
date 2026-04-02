"""
Tests for build_net.py - Network validation and sanity checks.

TDD Verification:
1. validate_net_sanity checks
2. ext_grid vm_pu handling
3. Transformer tap settings
"""

import pytest
import pandapower as pp

from offline.build_net import (
    NetSanityResult,
    validate_net_sanity,
    set_ext_grid_vm_pu,
    set_transformer_taps,
)


class TestValidateNetSanity:
    """Tests for validate_net_sanity function."""
    
    @pytest.fixture
    def valid_net(self):
        """Create a valid simple network."""
        net = pp.create_empty_network()
        
        b0 = pp.create_bus(net, vn_kv=20.0)
        b1 = pp.create_bus(net, vn_kv=20.0)
        b2 = pp.create_bus(net, vn_kv=0.4)
        
        pp.create_ext_grid(net, b0, vm_pu=1.0)
        
        pp.create_line_from_parameters(
            net, b0, b1, length_km=1.0,
            r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0, max_i_ka=1.0
        )
        
        pp.create_transformer_from_parameters(
            net, b1, b2, sn_mva=0.4, vn_hv_kv=20.0, vn_lv_kv=0.4,
            vk_percent=4.0, vkr_percent=1.5, pfe_kw=0.5, i0_percent=0.5
        )
        
        pp.create_load(net, b2, p_mw=0.01, q_mvar=0.003)
        
        return net
    
    def test_valid_net_passes(self, valid_net):
        """Valid network should pass sanity check."""
        result = validate_net_sanity(valid_net)
        
        assert result.is_valid
        assert len(result.errors) == 0
        assert result.n_buses == 3
        assert result.n_ext_grids == 1
    
    def test_no_ext_grid_fails(self):
        """Network without ext_grid should fail."""
        net = pp.create_empty_network()
        pp.create_bus(net, vn_kv=20.0)
        
        result = validate_net_sanity(net)
        
        assert not result.is_valid
        assert any("ext_grid" in e.lower() for e in result.errors)
    
    def test_unrealistic_vm_pu_fails(self, valid_net):
        """Unrealistic vm_pu should cause error."""
        valid_net.ext_grid.at[0, 'vm_pu'] = 0.5  # Too low
        
        result = validate_net_sanity(valid_net)
        
        assert not result.is_valid
        assert any("vm_pu" in e for e in result.errors)
    
    def test_invalid_bus_voltage_fails(self, valid_net):
        """Negative bus voltage should fail."""
        valid_net.bus.at[0, 'vn_kv'] = -20.0
        
        result = validate_net_sanity(valid_net)
        
        assert not result.is_valid
        assert any("vn_kv" in e for e in result.errors)
    
    def test_isolated_bus_warning(self, valid_net):
        """Isolated bus should generate warning."""
        # Add isolated bus
        pp.create_bus(valid_net, vn_kv=20.0, name="Isolated")
        
        result = validate_net_sanity(valid_net)
        
        # Should be valid but with warning
        assert result.is_valid
        assert len(result.warnings) > 0
        assert len(result.isolated_buses) == 1
    
    def test_result_string_representation(self, valid_net):
        """NetSanityResult should have readable string."""
        result = validate_net_sanity(valid_net)
        
        s = str(result)
        assert "VALID" in s
        assert "Buses:" in s


class TestSetExtGridVmPu:
    """Tests for set_ext_grid_vm_pu function."""
    
    def test_set_single_ext_grid(self):
        """Should set vm_pu for single ext_grid."""
        net = pp.create_empty_network()
        b0 = pp.create_bus(net, vn_kv=20.0)
        pp.create_ext_grid(net, b0, vm_pu=1.0)
        
        set_ext_grid_vm_pu(net, vm_pu=1.02, ext_grid_idx=0)
        
        assert net.ext_grid.at[0, 'vm_pu'] == 1.02
    
    def test_set_all_ext_grids(self):
        """Should set vm_pu for all ext_grids."""
        net = pp.create_empty_network()
        b0 = pp.create_bus(net, vn_kv=20.0)
        b1 = pp.create_bus(net, vn_kv=20.0)
        pp.create_ext_grid(net, b0, vm_pu=1.0)
        pp.create_ext_grid(net, b1, vm_pu=1.0)
        
        set_ext_grid_vm_pu(net, vm_pu=1.03)
        
        assert net.ext_grid.at[0, 'vm_pu'] == 1.03
        assert net.ext_grid.at[1, 'vm_pu'] == 1.03


class TestSetTransformerTaps:
    """Tests for set_transformer_taps function."""
    
    @pytest.fixture
    def net_with_trafo(self):
        """Create network with transformer."""
        net = pp.create_empty_network()
        b0 = pp.create_bus(net, vn_kv=20.0)
        b1 = pp.create_bus(net, vn_kv=0.4)
        pp.create_transformer_from_parameters(
            net, b0, b1, sn_mva=0.4, vn_hv_kv=20.0, vn_lv_kv=0.4,
            vk_percent=4.0, vkr_percent=1.5, pfe_kw=0.5, i0_percent=0.5
        )
        return net
    
    def test_set_tap_position(self, net_with_trafo):
        """Should set tap position."""
        set_transformer_taps(net_with_trafo, tap_pos=2)
        
        assert net_with_trafo.trafo.at[0, 'tap_pos'] == 2
    
    def test_set_tap_side(self, net_with_trafo):
        """Should set tap side."""
        set_transformer_taps(net_with_trafo, tap_pos=0, tap_side='lv')
        
        assert net_with_trafo.trafo.at[0, 'tap_side'] == 'lv'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
