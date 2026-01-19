"""
Tests for profile_provider.py - Strict P/Q profile mapping.

TDD Verification:
1. get_load_profiles returns P and Q tuple
2. Profile column name mapping
3. Validation of load profile mapping
4. Missing profile handling
"""

import pytest
import numpy as np
import pandas as pd

from offline.profile_provider import (
    ProfileProvider,
    ProfileConfig,
    PowerUnit,
)


class TestProfileConfig:
    """Tests for ProfileConfig dataclass."""
    
    def test_default_units_are_pu(self):
        """SimBench profiles should default to p.u."""
        config = ProfileConfig()
        assert config.load_profile_unit == PowerUnit.PU
        assert config.res_profile_unit == PowerUnit.PU
        assert config.output_unit == PowerUnit.PU
    
    def test_default_fallback_is_error(self):
        """Default should be hard fail on missing profiles."""
        config = ProfileConfig()
        assert config.fallback_on_missing == "error"


class TestProfileProvider:
    """Tests for ProfileProvider class."""
    
    @pytest.fixture
    def sample_tables(self):
        """Create sample profile tables."""
        # Load profiles with paired columns
        load_profiles = pd.DataFrame({
            'L1_pload': np.random.uniform(0.5, 1.0, 96),
            'L1_qload': np.random.uniform(0.1, 0.3, 96),
            'L2_pload': np.random.uniform(0.4, 0.9, 96),
            'L2_qload': np.random.uniform(0.1, 0.25, 96),
        })
        
        res_profiles = pd.DataFrame({
            'RES1': np.random.uniform(0, 1.0, 96),
            'RES2': np.random.uniform(0, 0.8, 96),
        })
        
        return {
            'load_profile': load_profiles,
            'res_profile': res_profiles,
        }
    
    @pytest.fixture
    def provider(self, sample_tables):
        """Create ProfileProvider with sample data."""
        config = ProfileConfig(
            fallback_on_missing="ones",  # Don't fail for testing
            verbose=False,
        )
        return ProfileProvider(sample_tables, config, strict_validation=False)
    
    def test_get_load_profile_returns_array(self, provider):
        """get_load_profile should return numpy array."""
        profile = provider.get_load_profile('L1_pload', 0, 16)
        assert isinstance(profile, np.ndarray)
        assert len(profile) == 16
    
    def test_get_load_profiles_returns_tuple(self, provider):
        """get_load_profiles should return (P, Q) tuple."""
        p_profile, q_profile = provider.get_load_profiles('L1', 0, 16)
        
        assert isinstance(p_profile, np.ndarray)
        assert isinstance(q_profile, np.ndarray)
        assert len(p_profile) == 16
        assert len(q_profile) == 16
    
    def test_get_load_profiles_maps_columns(self, provider):
        """Should map load_id to {load_id}_pload and {load_id}_qload."""
        p_profile, q_profile = provider.get_load_profiles('L1', 0, 4)
        
        # Verify values come from correct columns
        expected_p = provider.load_profiles['L1_pload'].values[:4]
        expected_q = provider.load_profiles['L1_qload'].values[:4]
        
        np.testing.assert_array_almost_equal(p_profile, expected_p)
        np.testing.assert_array_almost_equal(q_profile, expected_q)
    
    def test_get_load_profiles_missing_raises_error(self, sample_tables):
        """Should raise error if profile not found (strict mode)."""
        config = ProfileConfig(fallback_on_missing="error")
        provider = ProfileProvider(sample_tables, config, strict_validation=False)
        
        with pytest.raises(ValueError, match="P profile not found"):
            provider.get_load_profiles('NONEXISTENT', 0, 16)


class TestProfileValidation:
    """Tests for profile validation and mapping."""
    
    @pytest.fixture
    def provider_with_loads(self):
        """Create provider with realistic load profile names."""
        load_profiles = pd.DataFrame({
            'LOAD1_pload': np.random.uniform(0.5, 1.0, 96),
            'LOAD1_qload': np.random.uniform(0.1, 0.3, 96),
            'LOAD2_pload': np.random.uniform(0.5, 1.0, 96),
            'LOAD2_qload': np.random.uniform(0.1, 0.3, 96),
            # Missing LOAD3 profiles
        })
        
        config = ProfileConfig(fallback_on_missing="ones", verbose=False)
        return ProfileProvider({'load_profile': load_profiles}, config, strict_validation=False)
    
    def test_validate_load_profile_mapping(self, provider_with_loads):
        """Should identify matched and missing profiles."""
        result = provider_with_loads.validate_load_profile_mapping(
            ['LOAD1', 'LOAD2', 'LOAD3', 'LOAD4']
        )
        
        assert len(result['matched']) == 2
        assert len(result['missing']) == 2
        assert result['match_rate'] == 0.5
    
    def test_validation_returns_correct_columns(self, provider_with_loads):
        """Should return correct column names for matched profiles."""
        result = provider_with_loads.validate_load_profile_mapping(['LOAD1'])
        
        matched = result['matched'][0]
        assert matched[0] == 'LOAD1'  # load_id
        assert matched[1] == 'LOAD1_pload'  # p_col
        assert matched[2] == 'LOAD1_qload'  # q_col


class TestProfileSlicing:
    """Tests for profile data slicing and wrapping."""
    
    @pytest.fixture
    def short_profile_provider(self):
        """Create provider with short profile for wrap testing."""
        load_profiles = pd.DataFrame({
            'TEST_pload': [0.1, 0.2, 0.3, 0.4, 0.5],  # Only 5 values
            'TEST_qload': [0.01, 0.02, 0.03, 0.04, 0.05],
        })
        
        config = ProfileConfig(fallback_on_missing="error", verbose=False)
        return ProfileProvider({'load_profile': load_profiles}, config, strict_validation=False)
    
    def test_slice_with_wrap(self, short_profile_provider):
        """Should wrap around when horizon exceeds profile length."""
        # Profile has 5 values, requesting 7 starting at 3
        # Should give: [0.4, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5]
        profile = short_profile_provider.get_load_profile('TEST_pload', 3, 7)
        
        expected = np.array([0.4, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5])
        np.testing.assert_array_almost_equal(profile, expected)


class TestStrictValidation:
    """Tests for strict profile validation."""
    
    def test_rejects_absolute_power_values(self):
        """Should reject profiles that look like MW (not p.u.)."""
        # These values (5-10) look like absolute MW, not multipliers (0-1)
        bad_profiles = pd.DataFrame({
            'BAD_pload': [5.0, 8.0, 10.0, 7.0],  # Looks like MW
        })
        
        config = ProfileConfig()  # Default: strict
        
        with pytest.raises(ValueError, match="ABSOLUTE power"):
            ProfileProvider({'load_profile': bad_profiles}, config, strict_validation=True)
    
    def test_accepts_valid_multipliers(self):
        """Should accept valid relative multipliers."""
        good_profiles = pd.DataFrame({
            'GOOD_pload': [0.5, 0.8, 1.0, 0.7],  # Valid p.u. values
        })
        
        config = ProfileConfig()
        provider = ProfileProvider({'load_profile': good_profiles}, config, strict_validation=True)
        
        assert len(provider.get_available_load_profiles()) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
