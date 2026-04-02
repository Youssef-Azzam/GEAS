
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Literal, List
from enum import Enum


class PowerUnit(Enum):
    """Power unit enumeration for explicit unit handling."""
    MW = "MW"
    KW = "kW"
    PU = "pu"  # per-unit (normalized 0-1)


@dataclass
class ProfileConfig:
    """
    Configuration for profile units and behavior.
    
    Phase 1 Architecture REQUIREMENT (Section 3.2):
    - SimBench profiles are RELATIVE MULTIPLIERS (0-1 p.u.)
    - They are applied to base values: P_actual = P_base * profile[t]
    - physics_loop handles the multiplication
    - This class ONLY provides the multiplier values
    
    CRITICAL: Do NOT confuse profile values with absolute power values.
    A profile value of 0.8 means "80% of base power", not 0.8 MW.
    """
    
    # Input units (what the CSV files contain)
    # SimBench profiles are ALWAYS normalized 0-1 (relative multipliers)
    load_profile_unit: PowerUnit = PowerUnit.PU  # MUST be p.u. for SimBench
    res_profile_unit: PowerUnit = PowerUnit.PU   # MUST be p.u. for SimBench
    
    # Output units (what physics_loop expects)
    # Keep as p.u. - physics_loop multiplies by base power
    output_unit: PowerUnit = PowerUnit.PU
    
    # Scale factors (usually 1.0 for SimBench normalized profiles)
    # Only change if your profiles are not normalized
    load_scale_factor: float = 1.0
    res_scale_factor: float = 1.0
    
    # Timestep configuration
    steps_per_year: int = 35040  # 15-min resolution: 365 * 24 * 4
    minutes_per_step: int = 15
    
    # Missing profile behavior
    # Phase 1 Architecture: HARD FAIL on missing (to catch bugs early)
    fallback_on_missing: Literal["ones", "zeros", "error"] = "error"
    
    # Validation bounds (for catching unit errors)
    # NOTE: qload (reactive) profiles can have negative values, so we check pload only
    # NOTE: Small negative values (-0.001) are often floating point noise - allow small tolerance
    profile_min_valid: float = -0.01   # Allow tiny negative (floating point noise)
    profile_max_valid: float = 3.0     # Relaxed - some SimBench profiles peak higher
    warn_if_exceeds: float = 1.5       # Warn if multiplier > 1.5
    
    # Verbose flag - set to False to suppress missing profile warnings
    verbose: bool = False


class ProfileProvider:
    """
    Profile provider enforcing RELATIVE MULTIPLIER semantics.
    
    Phase 1 Architecture CRITICAL REQUIREMENT:
    
    SimBench profiles are RELATIVE MULTIPLIERS (normalized 0-1 p.u.).
    They represent the fraction of nominal/base power at each timestep.
    
    The equation in physics_loop is:
        P_actual[t] = P_nominal * profile[t]
    
    where:
        - P_nominal = base power from Load/RES table (in MW)
        - profile[t] = relative multiplier from profile (0-1 p.u.)
        - P_actual[t] = actual power at timestep t (in MW)
    
    This class ONLY returns profile values. It does NOT apply P_nominal.
    That multiplication happens in PhysicsRunner._apply_baseline().
    
    Example:
        If Load table has pLoad=2.0 MW and profile[t]=0.75,
        then actual power = 2.0 * 0.75 = 1.5 MW
    """
    
    def __init__(
        self,
        tables: dict,
        config: Optional[ProfileConfig] = None,
        strict_validation: bool = True,
    ):
        self.config = config or ProfileConfig()
        self.strict_validation = strict_validation
        
        # Load profiles from tables
        self.load_profiles = tables.get('load_profile', pd.DataFrame())
        self.res_profiles = tables.get('res_profile', pd.DataFrame())
        
        # Track which profiles have been accessed (for debugging)
        self._accessed_profiles: Dict[str, int] = {}
        
        # Validate and log
        self._validate_profiles()
    
    def _validate_profiles(self):
        """
        Validate profile data and enforce RELATIVE MULTIPLIER semantics.
        
        Phase 1 Architecture: Hard fail if profiles look like absolute values.
        
        NOTE: SimBench has qload (reactive power) profiles that can have
        negative values - this is physically valid for leading power factor.
        We only strictly check pload (active power) profiles for negatives.
        """
        errors = []
        warnings = []
        
        for profile_name, profile_df in [('load', self.load_profiles), ('res', self.res_profiles)]:
            if profile_df.empty:
                continue
            
            for col in profile_df.columns:
                if col.lower() in ['time', 'timestep', 'index', 'unnamed: 0']:
                    continue
                
                vals = profile_df[col].dropna()
                if len(vals) == 0:
                    continue
                
                vmin, vmax, vmean = vals.min(), vals.max(), vals.mean()
                
                # Skip qload/reactive profiles for negative value checks
                # Reactive power profiles CAN be negative (leading power factor)
                is_reactive = 'qload' in col.lower() or 'q_' in col.lower()
                
                # Check for significantly negative values (but allow qload negatives)
                # Also allow tiny negatives from floating point noise
                if not is_reactive and vmin < self.config.profile_min_valid:
                    errors.append(
                        f"{profile_name} profile '{col}': Has negative values (min={vmin:.3f}). "
                        f"Active power multipliers should be >= 0."
                    )
                
                # Check for suspiciously large values (probably MW, not p.u.)
                if vmax > self.config.profile_max_valid:
                    errors.append(
                        f"{profile_name} profile '{col}': max={vmax:.2f} exceeds valid range [0, {self.config.profile_max_valid}]. "
                        f"This looks like ABSOLUTE power (MW), not a RELATIVE MULTIPLIER (p.u.). "
                        f"SimBench profiles should be normalized 0-1."
                    )
                
                # Warn if exceeds typical range (but not an error)
                if vmax > self.config.warn_if_exceeds and vmax <= self.config.profile_max_valid:
                    warnings.append(
                        f"{profile_name} profile '{col}': max={vmax:.2f} > {self.config.warn_if_exceeds}. "
                        f"Verify this is intentional."
                    )
        
        # Print warnings (but don't fail)
        for w in warnings:
            print(f"WARNING: {w}")
        
        # Hard fail on errors if strict validation enabled
        if self.strict_validation and errors:
            error_msg = "\n".join(errors)
            raise ValueError(
                f"Profile validation FAILED (Phase 1 Architecture requires relative multipliers):\n{error_msg}"
            )
        elif errors:
            for e in errors:
                print(f"ERROR (ignored): {e}")
        
        # Log successful validation
        load_count = len(self.get_available_load_profiles())
        res_count = len(self.get_available_res_profiles())
        print(f"ProfileProvider: Validated {load_count} load profiles, {res_count} RES profiles")

    def get_load_profile(
        self,
        profile_id: str,
        start_step: int,
        horizon: int,
        apply_scale: bool = True,
    ) -> np.ndarray:
        """
        Returns RELATIVE MULTIPLIER values for load profile.
        
        These are NOT power values. They are multiplied by P_nominal
        in physics_loop to get actual power.
        
        Args:
            profile_id: Profile identifier (column name)
            start_step: Starting timestep (0-based)
            horizon: Number of timesteps to return
            apply_scale: Whether to apply config.load_scale_factor
        
        Returns:
            numpy array of RELATIVE MULTIPLIERS, length=horizon
        """
        # Track access for debugging
        self._accessed_profiles[f"load:{profile_id}"] = \
            self._accessed_profiles.get(f"load:{profile_id}", 0) + 1
        
        if profile_id not in self.load_profiles.columns:
            return self._handle_missing('load', profile_id, horizon)
            
        data = self.load_profiles[profile_id].values
        result = self._slice_data(data, start_step, horizon)
        
        if apply_scale:
            result = result * self.config.load_scale_factor
        
        return result

    def get_res_profile(
        self,
        profile_id: str,
        start_step: int,
        horizon: int,
        apply_scale: bool = True,
    ) -> np.ndarray:
        """
        Returns RELATIVE MULTIPLIER values for RES (renewable) profile.
        
        These are NOT power values. They are multiplied by P_nominal
        in physics_loop to get actual power.
        
        Args:
            profile_id: Profile identifier (column name)
            start_step: Starting timestep (0-based)
            horizon: Number of timesteps to return
            apply_scale: Whether to apply config.res_scale_factor
        
        Returns:
            numpy array of RELATIVE MULTIPLIERS, length=horizon
        """
        # Track access for debugging
        self._accessed_profiles[f"res:{profile_id}"] = \
            self._accessed_profiles.get(f"res:{profile_id}", 0) + 1
        
        if profile_id not in self.res_profiles.columns:
            return self._handle_missing('res', profile_id, horizon)
        
        data = self.res_profiles[profile_id].values
        result = self._slice_data(data, start_step, horizon)
        
        if apply_scale:
            result = result * self.config.res_scale_factor
        
        return result
    
    def _handle_missing(
        self,
        profile_type: str,
        profile_id: str,
        horizon: int,
    ) -> np.ndarray:
        """
        Handle missing profile according to config.
        
        Phase 1 Architecture: Default is HARD FAIL to catch bugs early.
        """
        if self.config.fallback_on_missing == "error":
            raise ValueError(
                f"Missing {profile_type} profile: '{profile_id}'. "
                f"Available profiles: {self.get_available_load_profiles() if profile_type == 'load' else self.get_available_res_profiles()}"
            )
        elif self.config.fallback_on_missing == "zeros":
            if self.config.verbose:
                print(f"WARNING: Using zeros for missing {profile_type} profile '{profile_id}'")
            return np.zeros(horizon)
        else:  # "ones"
            if self.config.verbose:
                print(f"WARNING: Using ones for missing {profile_type} profile '{profile_id}'")
            return np.ones(horizon)

    def _slice_data(self, data: np.ndarray, start: int, length: int) -> np.ndarray:
        """
        Slice profile data with circular wrapping.
        
        Handles year wraparound for multi-year simulations.
        """
        n = len(data)
        if n == 0:
            return np.zeros(length)
        
        indices = np.arange(start, start + length) % n
        return data[indices]
    
    def get_available_load_profiles(self) -> List[str]:
        """Return list of available load profile IDs."""
        return [c for c in self.load_profiles.columns 
                if c.lower() not in ['time', 'timestep', 'index', 'unnamed: 0']]
    
    def get_available_res_profiles(self) -> List[str]:
        """Return list of available RES profile IDs."""
        return [c for c in self.res_profiles.columns 
                if c.lower() not in ['time', 'timestep', 'index', 'unnamed: 0']]
    
    def get_load_profiles(
        self,
        load_id: str,
        start_step: int,
        horizon: int,
    ) -> tuple:
        """
        Get P and Q profiles for a load, with strict column mapping.
        
        Phase 1 Architecture REQUIREMENT:
        SimBench load profiles have paired columns:
        - {load_id}_pload → Active power multiplier (P)
        - {load_id}_qload → Reactive power multiplier (Q)
        
        This method returns BOTH profiles as a tuple.
        
        Args:
            load_id: Load identifier (will map to {load_id}_pload, {load_id}_qload)
            start_step: Starting timestep (0-based)
            horizon: Number of timesteps
            
        Returns:
            Tuple of (p_profile, q_profile) as numpy arrays
            
        Raises:
            ValueError: If required profile columns are missing
        """
        # Build expected column names
        p_col = f"{load_id}_pload"
        q_col = f"{load_id}_qload"
        
        # Check for exact match first
        if p_col in self.load_profiles.columns:
            p_profile = self.get_load_profile(p_col, start_step, horizon)
        elif load_id in self.load_profiles.columns:
            # Fallback: load_id itself is the column name
            p_profile = self.get_load_profile(load_id, start_step, horizon)
            p_col = load_id
        else:
            raise ValueError(
                f"P profile not found for load '{load_id}'. "
                f"Tried columns: ['{p_col}', '{load_id}']. "
                f"Available: {self.get_available_load_profiles()[:10]}"
            )
        
        # Get Q profile
        if q_col in self.load_profiles.columns:
            q_profile = self.get_load_profile(q_col, start_step, horizon)
        elif f"{load_id}_qload" in self.load_profiles.columns:
            q_profile = self.get_load_profile(f"{load_id}_qload", start_step, horizon)
        else:
            # Use default Q/P ratio (power factor assumption)
            # Typical residential PF ≈ 0.95 → Q/P ≈ 0.33
            if self.config.verbose:
                print(f"WARNING: Q profile '{q_col}' not found, using Q=0.33*P for load '{load_id}'")
            q_profile = p_profile * 0.33
        
        return p_profile, q_profile
    
    def validate_load_profile_mapping(
        self,
        load_ids: List[str],
    ) -> dict:
        """
        Validate that all required load profiles exist.
        
        Args:
            load_ids: List of load identifiers from net.load
            
        Returns:
            Dict with validation results:
            - matched: List of (load_id, p_col, q_col) tuples
            - missing: List of (load_id, expected_cols) tuples
        """
        matched = []
        missing = []
        
        for load_id in load_ids:
            p_col = f"{load_id}_pload"
            q_col = f"{load_id}_qload"
            
            p_found = p_col in self.load_profiles.columns or load_id in self.load_profiles.columns
            q_found = q_col in self.load_profiles.columns
            
            if p_found:
                actual_p = p_col if p_col in self.load_profiles.columns else load_id
                actual_q = q_col if q_found else "Q=0.33*P (default)"
                matched.append((load_id, actual_p, actual_q))
            else:
                missing.append((load_id, [p_col, q_col]))
        
        return {
            'matched': matched,
            'missing': missing,
            'match_rate': len(matched) / len(load_ids) if load_ids else 1.0,
        }
    
    def get_profile_stats(self) -> Dict:
        """Return statistics about loaded profiles."""
        stats = {
            "load_profiles_count": len(self.get_available_load_profiles()),
            "res_profiles_count": len(self.get_available_res_profiles()),
            "load_profiles_rows": len(self.load_profiles),
            "res_profiles_rows": len(self.res_profiles),
            "steps_per_year": self.config.steps_per_year,
            "minutes_per_step": self.config.minutes_per_step,
            "accessed_profiles": dict(self._accessed_profiles),
        }
        
        # Add value range stats for debugging
        for col in self.get_available_load_profiles()[:5]:  # First 5
            vals = self.load_profiles[col].dropna()
            if len(vals) > 0:
                stats[f"load_profile_{col}_range"] = (float(vals.min()), float(vals.max()))
        
        return stats
