"""
Physics Loop - Runs ACPF/ACOPF simulations with EV loads.

This is the core simulation engine for Phase 1. It:
1. Creates dedicated EV load elements in the network
2. Applies baseline load/generation profiles
3. Applies EV power injections
4. Runs power flow (ACPF) or optimal power flow (ACOPF)
5. Computes stress metrics and labels using margin-based severity system
"""

import pandapower as pp
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

# Import new stress score system
from offline.stress_score import (
    StressConfig,
    compute_timestep_stress,
    aggregate_scenario_stress,
    TimestepMetrics,
    ScenarioStressResult,
    OverallTier,
)


class StressLabel(Enum):
    """Grid stress classification labels."""
    SAFE = "safe"
    NEAR = "near"
    UNSAFE = "unsafe"
    INFEASIBLE = "infeasible"


@dataclass
class StressThresholds:
    """Thresholds for stress score computation and labeling."""
    # Voltage limits (p.u.)
    v_min: float = 0.95
    v_max: float = 1.05
    
    # Loading limits (%)
    line_loading_max: float = 100.0
    trafo_loading_max: float = 100.0
    
    # Stress score thresholds for labels (using linear penalties)
    # These represent fractional violations (e.g., 0.05 = 5% overload)
    stress_near_threshold: float = 0.05   # 5% violation - minor issues
    stress_unsafe_threshold: float = 0.20  # 20% violation - serious issues
    
    # Penalties
    nonconvergence_penalty: float = 1000.0


@dataclass
class TimestepResult:
    """Results for a single simulation timestep."""
    timestep: int
    converged: bool
    v_min: float
    v_max: float
    line_loading_max: float
    trafo_loading_max: float
    stress_score: float
    label: StressLabel
    total_load_mw: float = 0.0
    total_ev_load_mw: float = 0.0
    total_gen_mw: float = 0.0
    losses_mw: float = 0.0


@dataclass
class ScenarioResult:
    """
    Aggregated results for a complete scenario run.
    
    Enhanced with:
    - Baseline validation metrics
    - Source path visibility (Path A/B fraction)
    - Richer labels with baseline comparison
    """
    scenario_id: str
    converged_steps: int
    total_steps: int
    
    # Traces (per timestep)
    v_min_trace: List[float] = field(default_factory=list)
    v_max_trace: List[float] = field(default_factory=list)
    line_loading_trace: List[float] = field(default_factory=list)
    trafo_loading_trace: List[float] = field(default_factory=list)
    stress_trace: List[float] = field(default_factory=list)
    label_trace: List[str] = field(default_factory=list)
    
    # Summary statistics
    v_min_overall: float = 1.0
    v_max_overall: float = 1.0
    max_line_loading: float = 0.0
    max_trafo_loading: float = 0.0
    mean_stress: float = 0.0
    max_stress: float = 0.0
    
    # Overall label (worst case)
    overall_label: str = "safe"
    
    # EV metrics
    total_ev_energy_mwh: float = 0.0
    peak_ev_power_mw: float = 0.0
    
    # Baseline validation (Phase 1 Architecture requirement)
    baseline_ok: bool = True  # True if baseline had no violations
    baseline_v_min: Optional[float] = None  # Baseline voltage minimum
    baseline_v_max: Optional[float] = None  # Baseline voltage maximum
    baseline_line_loading_max: Optional[float] = None  # Baseline max line loading
    
    # Source path visibility (for transparency)
    pathA_fraction: float = 1.0  # Fraction of sessions using Path A
    pathB_count: int = 0  # Number of synthetic sessions (flagged)
    
    # Richer labels
    delta_v_min: Optional[float] = None  # v_min - baseline_v_min (negative = degradation)
    delta_line_loading: Optional[float] = None  # line_loading - baseline (positive = worse)
    ev_impact_severity: str = "none"  # 'none', 'minor', 'moderate', 'severe'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "scenario_id": self.scenario_id,
            "converged_steps": self.converged_steps,
            "total_steps": self.total_steps,
            "v_min_overall": self.v_min_overall,
            "v_max_overall": self.v_max_overall,
            "max_line_loading": self.max_line_loading,
            "max_trafo_loading": self.max_trafo_loading,
            "mean_stress": self.mean_stress,
            "max_stress": self.max_stress,
            "overall_label": self.overall_label,
            "total_ev_energy_mwh": self.total_ev_energy_mwh,
            "peak_ev_power_mw": self.peak_ev_power_mw,
            # Baseline metrics
            "baseline_ok": self.baseline_ok,
            "baseline_v_min": self.baseline_v_min,
            "baseline_v_max": self.baseline_v_max,
            "baseline_line_loading_max": self.baseline_line_loading_max,
            # Source path visibility
            "pathA_fraction": self.pathA_fraction,
            "pathB_count": self.pathB_count,
            # Richer labels
            "delta_v_min": self.delta_v_min,
            "delta_line_loading": self.delta_line_loading,
            "ev_impact_severity": self.ev_impact_severity,
            "traces": {
                "v_min": self.v_min_trace,
                "v_max": self.v_max_trace,
                "line_loading": self.line_loading_trace,
                "trafo_loading": self.trafo_loading_trace,
                "stress": self.stress_trace,
                "label": self.label_trace,
            }
        }


class PhysicsRunner:
    """
    Runs power flow simulations with EV load injections.
    
    This class manages:
    - EV load element creation and updates
    - Baseline profile application
    - Power flow execution
    - Stress metric computation
    """
    
    def __init__(
        self,
        net: pp.pandapowerNet,
        profile_provider,
        ev_profile_mechanism=None,
        ev_lib=None,  # Legacy support
        thresholds: Optional[StressThresholds] = None,
        time_resolution_minutes: int = 15,
    ):
        """
        Initialize the physics runner.
        
        Args:
            net: Pandapower network (will be modified)
            profile_provider: ProfileProvider for baseline load/gen profiles
            ev_profile_mechanism: EVProfileMechanism for EV power injection
            ev_lib: Legacy EVLibrary (for backward compatibility)
            thresholds: StressThresholds for scoring and labeling
            time_resolution_minutes: Simulation time resolution
        """
        self.net = net
        self.profiles = profile_provider
        self.ev_mechanism = ev_profile_mechanism
        self.ev_lib = ev_lib  # Legacy fallback
        self.thresholds = thresholds or StressThresholds()
        self.time_resolution_minutes = time_resolution_minutes
        
        # Store base values for loads and sgens (before any scaling)
        self._store_base_values()
        
        # EV load management
        self.ev_load_indices: Dict[int, int] = {}  # bus_idx -> load_idx in net.load
        self._ev_loads_created = False
    
    def _store_base_values(self):
        """Store original p_mw and q_mvar values for loads and sgens."""
        self.base_load_p = self.net.load['p_mw'].copy()
        self.base_load_q = self.net.load['q_mvar'].copy()
        
        if len(self.net.sgen) > 0:
            self.base_sgen_p = self.net.sgen['p_mw'].copy()
        else:
            self.base_sgen_p = pd.Series(dtype=float)
    
    def create_ev_loads(self, candidate_buses: List[int]) -> Dict[int, int]:
        """
        Create dedicated EV load elements for candidate buses.
        
        EV loads are modeled as pp.load (positive consumption), NOT sgen.
        This must be called before running scenarios.
        
        Args:
            candidate_buses: List of bus indices where EVs can be placed
            
        Returns:
            Dict mapping bus_idx -> load_idx in net.load
        """
        if self._ev_loads_created:
            # Already created, just return existing mapping
            return self.ev_load_indices
        
        for bus_idx in candidate_buses:
            # Check if EV load already exists for this bus
            existing = self.net.load[self.net.load['name'] == f"EV_{bus_idx}"]
            if not existing.empty:
                self.ev_load_indices[bus_idx] = existing.index[0]
                continue
            
            # Create new EV load
            load_idx = pp.create_load(
                self.net,
                bus=bus_idx,
                p_mw=0.0,
                q_mvar=0.0,
                name=f"EV_{bus_idx}",
                scaling=1.0,
                controllable=False,  # Set True for OPF
            )
            self.ev_load_indices[bus_idx] = load_idx
        
        self._ev_loads_created = True
        
        # Update base values to include new EV loads (with 0 power)
        self._store_base_values()
        
        return self.ev_load_indices
    
    def _reset_ev_loads(self):
        """Reset all EV loads to zero."""
        for bus_idx, load_idx in self.ev_load_indices.items():
            self.net.load.at[load_idx, 'p_mw'] = 0.0
            self.net.load.at[load_idx, 'q_mvar'] = 0.0
    
    def _apply_baseline_profiles(self, global_step: int):
        """
        Apply baseline load and generation profiles for the given timestep.
        
        Uses the 'profile' column in net.load and net.sgen to look up scaling factors.
        """
        # Reset to base values first
        self.net.load['p_mw'] = self.base_load_p.copy()
        self.net.load['q_mvar'] = self.base_load_q.copy()
        
        # Apply load profiles.
        # SimBench Load.csv 'profile' values are typically base IDs like 'G3-A' or 'lv_rural1',
        # while LoadProfile.csv columns are '<id>_pload' and '<id>_qload'.
        # We apply P and Q multipliers separately.
        if 'profile' in self.net.load.columns:
            load_profile_cols = set()
            load_profiles_df = getattr(self.profiles, 'load_profiles', None)
            if load_profiles_df is not None and hasattr(load_profiles_df, 'columns'):
                load_profile_cols = set(load_profiles_df.columns)

            unique_profiles = self.net.load['profile'].dropna().unique()
            for pid in unique_profiles:
                pid_str = str(pid)
                base_id = pid_str
                if pid_str.endswith('_pload') or pid_str.endswith('_qload'):
                    base_id = pid_str.rsplit('_', 1)[0]

                p_profile_id = pid_str
                q_profile_id = pid_str
                if load_profile_cols:
                    if p_profile_id not in load_profile_cols and f"{base_id}_pload" in load_profile_cols:
                        p_profile_id = f"{base_id}_pload"
                    if q_profile_id not in load_profile_cols and f"{base_id}_qload" in load_profile_cols:
                        q_profile_id = f"{base_id}_qload"

                p_scalar = self.profiles.get_load_profile(p_profile_id, global_step, 1)[0]
                q_scalar = self.profiles.get_load_profile(q_profile_id, global_step, 1)[0]

                mask = self.net.load['profile'] == pid
                self.net.load.loc[mask, 'p_mw'] = self.base_load_p[mask] * p_scalar
                self.net.load.loc[mask, 'q_mvar'] = self.base_load_q[mask] * q_scalar
        
        # Apply sgen (PV/Wind) profiles
        if len(self.net.sgen) > 0 and 'profile' in self.net.sgen.columns:
            self.net.sgen['p_mw'] = self.base_sgen_p.copy()
            unique_profiles = self.net.sgen['profile'].dropna().unique()
            for pid in unique_profiles:
                scalar = self.profiles.get_res_profile(str(pid), global_step, 1)[0]
                mask = self.net.sgen['profile'] == pid
                self.net.sgen.loc[mask, 'p_mw'] = self.base_sgen_p[mask] * scalar
    
    def _apply_ev_injections(self, ev_injections: Dict[int, float]):
        """
        Apply EV power injections for the current timestep.
        
        Args:
            ev_injections: Dict mapping bus_idx -> power in MW
        """
        for bus_idx, power_mw in ev_injections.items():
            if bus_idx in self.ev_load_indices:
                load_idx = self.ev_load_indices[bus_idx]
                self.net.load.at[load_idx, 'p_mw'] = power_mw
                # Assume unity power factor for EV charging
                self.net.load.at[load_idx, 'q_mvar'] = 0.0
    
    def _compute_stress_score(self) -> Tuple[float, Dict[str, float]]:
        """
        Compute stress score from current power flow results.
        
        Uses LINEAR penalties (not squared) for more interpretable results.
        Stress score represents the fractional violation magnitude.
        
        Returns:
            (stress_score, breakdown_dict)
        """
        th = self.thresholds
        
        # Voltage violations
        v_min = self.net.res_bus.vm_pu.min()
        v_max = self.net.res_bus.vm_pu.max()
        
        v_under = max(0, th.v_min - v_min)
        v_over = max(0, v_max - th.v_max)
        voltage_penalty = v_under + v_over  # Linear, not squared
        
        # Line loading violations
        if len(self.net.res_line) > 0:
            line_loading = self.net.res_line.loading_percent.max()
            line_excess = max(0, line_loading - th.line_loading_max)
        else:
            line_loading = 0.0
            line_excess = 0.0
        loading_penalty = line_excess / 100.0  # Convert to fraction
        
        # Transformer loading violations
        if len(self.net.res_trafo) > 0:
            trafo_loading = self.net.res_trafo.loading_percent.max()
            trafo_excess = max(0, trafo_loading - th.trafo_loading_max)
        else:
            trafo_loading = 0.0
            trafo_excess = 0.0
        trafo_penalty = trafo_excess / 100.0  # Convert to fraction
        
        total_stress = voltage_penalty + loading_penalty + trafo_penalty
        
        breakdown = {
            "voltage_penalty": voltage_penalty,
            "loading_penalty": loading_penalty,
            "trafo_penalty": trafo_penalty,
            "v_min": v_min,
            "v_max": v_max,
            "line_loading": line_loading,
            "trafo_loading": trafo_loading,
        }
        
        return total_stress, breakdown
    
    def _classify_stress(self, stress_score: float, converged: bool) -> StressLabel:
        """Classify stress score into a label."""
        if not converged:
            return StressLabel.INFEASIBLE
        
        th = self.thresholds
        if stress_score == 0:
            return StressLabel.SAFE
        elif stress_score < th.stress_near_threshold:
            return StressLabel.NEAR
        elif stress_score < th.stress_unsafe_threshold:
            return StressLabel.UNSAFE
        else:
            return StressLabel.INFEASIBLE
    
    # =========================================================================
    # BASELINE VALIDATION (Phase 1 Architecture Requirement)
    # =========================================================================
    
    def validate_baseline(
        self,
        start_step: int,
        horizon: int,
        max_violations: int = 0,
    ) -> dict:
        """
        Validate that the baseline (no EV) scenario has no constraint violations.
        
        This is a CRITICAL pre-check before EV injection. If the baseline
        already violates constraints, adding EVs will make it worse and
        the scenario is unusable for ML training.
        
        Args:
            start_step: Starting timestep
            horizon: Number of timesteps to check
            max_violations: Maximum allowed violations (default 0 = none allowed)
            
        Returns:
            Dict with:
            - baseline_ok: bool - True if baseline passes
            - violations: List of (step, violation_type, value)
            - summary: Dict with v_min_overall, v_max_overall, etc.
        """
        violations = []
        v_min_trace = []
        v_max_trace = []
        line_loading_trace = []
        converged_count = 0
        
        for t in range(horizon):
            global_step = start_step + t
            
            # Apply baseline profiles only (no EV)
            self._apply_baseline_profiles(global_step)
            self._reset_ev_loads()
            
            # Run power flow
            try:
                pp.runpp(self.net, algorithm="nr")
                converged = self.net.converged
            except:
                converged = False
            
            if not converged:
                violations.append((t, "non_convergence", None))
                continue
            
            converged_count += 1
            
            # Check voltage
            v_min = self.net.res_bus.vm_pu.min()
            v_max = self.net.res_bus.vm_pu.max()
            v_min_trace.append(v_min)
            v_max_trace.append(v_max)
            
            if v_min < self.thresholds.v_min:
                violations.append((t, "undervoltage", v_min))
            if v_max > self.thresholds.v_max:
                violations.append((t, "overvoltage", v_max))
            
            # Check line loading
            if len(self.net.res_line) > 0:
                line_loading = self.net.res_line.loading_percent.max()
                line_loading_trace.append(line_loading)
                if line_loading > self.thresholds.line_loading_max:
                    violations.append((t, "line_overload", line_loading))
            
            # Check trafo loading
            if len(self.net.res_trafo) > 0:
                trafo_loading = self.net.res_trafo.loading_percent.max()
                if trafo_loading > self.thresholds.trafo_loading_max:
                    violations.append((t, "trafo_overload", trafo_loading))
        
        baseline_ok = len(violations) <= max_violations
        
        return {
            'baseline_ok': baseline_ok,
            'violations': violations,
            'violation_count': len(violations),
            'converged_count': converged_count,
            'total_steps': horizon,
            'summary': {
                'v_min_overall': min(v_min_trace) if v_min_trace else None,
                'v_max_overall': max(v_max_trace) if v_max_trace else None,
                'line_loading_max': max(line_loading_trace) if line_loading_trace else None,
            }
        }
    
    def find_valid_baseline_windows(
        self,
        start_step: int,
        total_horizon: int,
        window_size: int = 96,  # 24 hours at 15-min resolution
        stride: int = 24,  # 6 hours
    ) -> List[dict]:
        """
        Find time windows where baseline has no violations.
        
        Use this to identify valid simulation windows for ML training.
        Avoids generating scenarios in time periods that already violate
        constraints without any EV load.
        
        Args:
            start_step: Starting timestep for search
            total_horizon: Total timesteps to search
            window_size: Size of each window
            stride: Stride between windows
            
        Returns:
            List of valid windows: [{'start': step, 'end': step+window_size, 'v_min': ...}, ...]
        """
        valid_windows = []
        
        step = start_step
        while step + window_size <= start_step + total_horizon:
            result = self.validate_baseline(step, window_size, max_violations=0)
            
            if result['baseline_ok']:
                valid_windows.append({
                    'start': step,
                    'end': step + window_size,
                    'v_min_overall': result['summary']['v_min_overall'],
                    'v_max_overall': result['summary']['v_max_overall'],
                    'line_loading_max': result['summary']['line_loading_max'],
                })
            
            step += stride
        
        return valid_windows
    
    def run_timestep(
        self,
        global_step: int,
        ev_injections: Dict[int, float],
        algorithm: str = "nr",
        init: str = "results"
    ) -> TimestepResult:
        """
        Run power flow for a single timestep.
        
        Args:
            global_step: Global timestep index (for profile lookup)
            ev_injections: Dict mapping bus_idx -> power in MW
            algorithm: Power flow algorithm ('nr', 'bfsw', etc.)
            init: Initialization method ('results', 'flat', 'dc')
            
        Returns:
            TimestepResult with all metrics
        """
        # Apply profiles
        self._apply_baseline_profiles(global_step)
        
        # Apply EV loads
        self._reset_ev_loads()
        self._apply_ev_injections(ev_injections)
        
        # Record totals before PF
        total_load_mw = self.net.load['p_mw'].sum()
        total_ev_mw = sum(ev_injections.values())
        total_gen_mw = self.net.sgen['p_mw'].sum() if len(self.net.sgen) > 0 else 0.0
        
        # Run power flow
        try:
            pp.runpp(self.net, algorithm=algorithm, init=init)
            converged = self.net.converged
        except pp.LoadflowNotConverged:
            converged = False
        except Exception as e:
            print(f"Warning: Power flow error at step {global_step}: {e}")
            converged = False
        
        # Compute metrics
        if converged:
            stress, breakdown = self._compute_stress_score()
            v_min = breakdown['v_min']
            v_max = breakdown['v_max']
            line_loading = breakdown['line_loading']
            trafo_loading = breakdown['trafo_loading']
            losses = self.net.res_line.pl_mw.sum() if len(self.net.res_line) > 0 else 0.0
        else:
            stress = self.thresholds.nonconvergence_penalty
            v_min = np.nan
            v_max = np.nan
            line_loading = np.nan
            trafo_loading = np.nan
            losses = np.nan
        
        label = self._classify_stress(stress, converged)
        
        return TimestepResult(
            timestep=global_step,
            converged=converged,
            v_min=v_min,
            v_max=v_max,
            line_loading_max=line_loading,
            trafo_loading_max=trafo_loading,
            stress_score=stress,
            label=label,
            total_load_mw=total_load_mw,
            total_ev_load_mw=total_ev_mw,
            total_gen_mw=total_gen_mw,
            losses_mw=losses,
        )
    
    def run_scenario(self, spec: Dict[str, Any]) -> ScenarioResult:
        """
        Run a complete scenario over the specified time horizon.
        
        Args:
            spec: Scenario specification dict with:
                - scenario_id: str
                - start_step: int (global starting timestep)
                - horizon_steps: int (number of timesteps)
                - evs: List of EV specs (bus, session_id, scale, start_offset)
                - timeline: Optional[pd.DatetimeIndex] (for EVProfileMechanism)
                
        Returns:
            ScenarioResult with all traces and summary
        """
        scenario_id = spec.get('scenario_id', 'unknown')
        start_step = spec['start_step']
        horizon = spec['horizon_steps']
        
        # Build EV injection matrix
        ev_matrix, injection_specs = self._build_ev_matrix(spec, horizon)
        
        # Initialize result containers
        results = []
        
        # Time loop
        for t in range(horizon):
            global_step = start_step + t
            
            # Get EV injections for this timestep
            ev_injections = {bus: arr[t] for bus, arr in ev_matrix.items() if arr[t] > 0}
            
            # Run timestep
            ts_result = self.run_timestep(global_step, ev_injections)
            results.append(ts_result)
        
        # Aggregate results (with injection specs for path visibility)
        return self._aggregate_results(scenario_id, results, ev_matrix, horizon, injection_specs)
    
    def run_scenario_with_baseline_check(
        self,
        spec: Dict[str, Any],
        validate_baseline: bool = True,
    ) -> ScenarioResult:
        """
        Run scenario with baseline validation and richer labels.
        
        This is the PREFERRED method for Phase 1 dataset generation.
        It validates the baseline first and computes delta metrics.
        
        Args:
            spec: Scenario specification
            validate_baseline: If True, validate baseline before running
            
        Returns:
            ScenarioResult with baseline metrics and richer labels
        """
        scenario_id = spec.get('scenario_id', 'unknown')
        start_step = spec['start_step']
        horizon = spec['horizon_steps']
        
        # Step 1: Validate baseline
        baseline_info = None
        if validate_baseline:
            baseline_info = self.validate_baseline(start_step, horizon, max_violations=0)
        
        # Step 2: Run scenario with EVs
        result = self.run_scenario(spec)
        
        # Step 3: Populate baseline metrics
        if baseline_info:
            result.baseline_ok = baseline_info['baseline_ok']
            result.baseline_v_min = baseline_info['summary'].get('v_min_overall')
            result.baseline_v_max = baseline_info['summary'].get('v_max_overall')
            result.baseline_line_loading_max = baseline_info['summary'].get('line_loading_max')
            
            # Compute delta metrics (richer labels)
            if result.baseline_v_min is not None:
                result.delta_v_min = result.v_min_overall - result.baseline_v_min
            if result.baseline_line_loading_max is not None:
                result.delta_line_loading = result.max_line_loading - result.baseline_line_loading_max
            
            # Classify EV impact severity
            result.ev_impact_severity = self._classify_ev_impact(
                result.delta_v_min,
                result.delta_line_loading,
            )
        
        return result
    
    def _classify_ev_impact(
        self,
        delta_v_min: Optional[float],
        delta_line_loading: Optional[float],
    ) -> str:
        """
        Classify EV impact severity based on delta metrics.
        
        Returns: 'none', 'minor', 'moderate', 'severe'
        """
        if delta_v_min is None and delta_line_loading is None:
            return "unknown"
        
        # Voltage degradation (negative = worse)
        v_impact = abs(delta_v_min) if delta_v_min and delta_v_min < 0 else 0
        
        # Loading increase (positive = worse)
        l_impact = delta_line_loading if delta_line_loading and delta_line_loading > 0 else 0
        
        # Combined severity
        if v_impact > 0.03 or l_impact > 30:  # >3% voltage drop or >30% loading increase
            return "severe"
        elif v_impact > 0.02 or l_impact > 20:
            return "moderate"
        elif v_impact > 0.01 or l_impact > 10:
            return "minor"
        else:
            return "none"
    
    def _build_ev_matrix(self, spec: Dict[str, Any], horizon: int) -> Tuple[Dict[int, np.ndarray], List[Any]]:
        """
        Build EV injection matrix from scenario spec.
        
        Supports both EVProfileMechanism and legacy EVLibrary.
        
        Returns:
            Tuple of (ev_matrix, injection_specs)
            - ev_matrix: Dict[bus_idx, power_array]
            - injection_specs: List of EvInjectionSpec (for path visibility)
        """
        ev_matrix: Dict[int, np.ndarray] = {}
        injection_specs = []
        
        # Try new EVProfileMechanism first
        if self.ev_mechanism is not None and 'timeline' in spec:
            ev_matrix, injection_specs = self.ev_mechanism.build_injection_matrix(
                timeline=spec['timeline'],
                scenario=spec,
                use_measured=True
            )
            return ev_matrix, injection_specs
        
        # Legacy path using EVLibrary
        evs = spec.get('evs', [])
        
        for ev in evs:
            bus_idx = ev['bus']
            session_id = ev['session_id']
            offset = ev.get('start_offset', 0)
            scale = ev.get('scale', 1.0)
            
            # Try to get curve from ev_lib
            if self.ev_lib is not None:
                curve_obj = self.ev_lib.get_curve(session_id)
                if curve_obj is not None:
                    p_curve = curve_obj.power_curve * scale / 1000.0  # kW -> MW
                    
                    if bus_idx not in ev_matrix:
                        ev_matrix[bus_idx] = np.zeros(horizon)
                    
                    # Apply with offset
                    p_len = len(p_curve)
                    remain = horizon - offset
                    take = min(p_len, remain)
                    if take > 0:
                        ev_matrix[bus_idx][offset:offset+take] += p_curve[:take]
        
        return ev_matrix, injection_specs
    
    def _aggregate_results(
        self,
        scenario_id: str,
        results: List[TimestepResult],
        ev_matrix: Dict[int, np.ndarray],
        horizon: int,
        injection_specs: Optional[List[Any]] = None,
    ) -> ScenarioResult:
        """Aggregate timestep results into scenario result."""
        
        # Extract traces
        v_min_trace = [r.v_min for r in results]
        v_max_trace = [r.v_max for r in results]
        line_trace = [r.line_loading_max for r in results]
        trafo_trace = [r.trafo_loading_max for r in results]
        stress_trace = [r.stress_score for r in results]
        label_trace = [r.label.value for r in results]
        
        # Converged count
        converged_steps = sum(1 for r in results if r.converged)
        
        # Summary stats (handle NaN)
        valid_v_min = [v for v in v_min_trace if not np.isnan(v)]
        valid_v_max = [v for v in v_max_trace if not np.isnan(v)]
        valid_line = [v for v in line_trace if not np.isnan(v)]
        valid_trafo = [v for v in trafo_trace if not np.isnan(v)]
        
        v_min_overall = min(valid_v_min) if valid_v_min else np.nan
        v_max_overall = max(valid_v_max) if valid_v_max else np.nan
        max_line = max(valid_line) if valid_line else np.nan
        max_trafo = max(valid_trafo) if valid_trafo else np.nan
        mean_stress = np.mean([s for s in stress_trace if s < self.thresholds.nonconvergence_penalty])
        max_stress = max(stress_trace)
        
        # Overall label (worst case)
        label_priority = {
            StressLabel.SAFE.value: 0,
            StressLabel.NEAR.value: 1,
            StressLabel.UNSAFE.value: 2,
            StressLabel.INFEASIBLE.value: 3,
        }
        worst_label = max(label_trace, key=lambda x: label_priority.get(x, 0))
        
        # EV metrics
        total_ev_mwh = 0.0
        peak_ev_mw = 0.0
        hours_per_step = self.time_resolution_minutes / 60.0
        
        for bus, arr in ev_matrix.items():
            total_ev_mwh += arr.sum() * hours_per_step
            peak_ev_mw = max(peak_ev_mw, arr.max())
        
        # Compute path visibility from injection specs
        pathA_fraction = 1.0
        pathB_count = 0
        if injection_specs:
            from offline.ev_injection import SourcePath
            total = len(injection_specs)
            pathA_count = sum(1 for s in injection_specs if s.source_path == SourcePath.PATH_A)
            pathB_count = sum(1 for s in injection_specs if s.source_path in (SourcePath.PATH_B, SourcePath.PATH_C))
            pathA_fraction = pathA_count / total if total > 0 else 1.0
        
        return ScenarioResult(
            scenario_id=scenario_id,
            converged_steps=converged_steps,
            total_steps=horizon,
            v_min_trace=v_min_trace,
            v_max_trace=v_max_trace,
            line_loading_trace=line_trace,
            trafo_loading_trace=trafo_trace,
            stress_trace=stress_trace,
            label_trace=label_trace,
            v_min_overall=float(v_min_overall) if not np.isnan(v_min_overall) else 0.0,
            v_max_overall=float(v_max_overall) if not np.isnan(v_max_overall) else 1.0,
            max_line_loading=float(max_line) if not np.isnan(max_line) else 0.0,
            max_trafo_loading=float(max_trafo) if not np.isnan(max_trafo) else 0.0,
            mean_stress=float(mean_stress) if not np.isnan(mean_stress) else 0.0,
            max_stress=float(max_stress),
            overall_label=worst_label,
            total_ev_energy_mwh=total_ev_mwh,
            peak_ev_power_mw=peak_ev_mw,
            pathA_fraction=pathA_fraction,
            pathB_count=pathB_count,
        )
    
    def run_opf_scenario(
        self,
        spec: Dict[str, Any],
        cost_per_mw: float = 100.0,
        curtailment_penalty: float = 1000.0,
    ) -> ScenarioResult:
        """
        Run scenario with AC Optimal Power Flow (ACOPF).
        
        This allows controllable EV loads to be curtailed if needed.
        
        NOTE: This is optional for Phase 1. Mark as TODO if too heavy.
        
        Args:
            spec: Scenario specification
            cost_per_mw: Cost coefficient for serving EV load
            curtailment_penalty: Penalty for not serving requested EV load
            
        Returns:
            ScenarioResult with OPF-specific metrics
        """
        # TODO: Implement ACOPF with controllable EV loads
        # For now, fall back to regular PF
        print("Warning: ACOPF not fully implemented, falling back to ACPF")
        return self.run_scenario(spec)


def compute_scenario_label(result: ScenarioResult) -> str:
    """
    Compute a single classification label for the scenario.
    
    This is the target variable for ML regression/classification.
    
    Returns one of: 'safe', 'near', 'unsafe', 'infeasible'
    """
    return result.overall_label


def compute_stress_features(result: ScenarioResult) -> Dict[str, float]:
    """
    Extract numerical features from scenario result for ML.
    
    These can be used as regression targets or feature engineering.
    """
    return {
        "v_min": result.v_min_overall,
        "v_max": result.v_max_overall,
        "max_line_loading": result.max_line_loading,
        "max_trafo_loading": result.max_trafo_loading,
        "mean_stress": result.mean_stress,
        "max_stress": result.max_stress,
        "convergence_rate": result.converged_steps / result.total_steps if result.total_steps > 0 else 0.0,
        "total_ev_energy_mwh": result.total_ev_energy_mwh,
        "peak_ev_power_mw": result.peak_ev_power_mw,
    }


# ============================================================================
# BASELINE VALIDATION GATE
# ============================================================================

@dataclass
class BaselineValidationResult:
    """Results of baseline validation check (no-EV PF sanity check)."""
    passed: bool
    n_trials: int
    n_converged: int
    
    # Per-trial metrics
    v_min_values: List[float] = field(default_factory=list)
    v_max_values: List[float] = field(default_factory=list)
    line_loading_max_values: List[float] = field(default_factory=list)
    trafo_loading_max_values: List[float] = field(default_factory=list)
    slack_p_mw_values: List[float] = field(default_factory=list)
    
    # Aggregates
    v_min_overall: float = 1.0
    v_max_overall: float = 1.0
    line_loading_max_overall: float = 0.0
    trafo_loading_max_overall: float = 0.0
    slack_p_mw_max: float = 0.0
    
    # Failure reasons (if any)
    failure_reasons: List[str] = field(default_factory=list)
    
    def summary(self) -> str:
        """Human-readable summary."""
        status = "PASSED ✓" if self.passed else "FAILED ✗"
        lines = [
            f"Baseline Validation: {status}",
            f"  Trials: {self.n_converged}/{self.n_trials} converged",
            f"  Voltage: [{min(self.v_min_values):.4f}, {max(self.v_max_values):.4f}] p.u.",
            f"  Line Loading: max {self.line_loading_max_overall:.1f}%",
            f"  Trafo Loading: max {self.trafo_loading_max_overall:.1f}%",
            f"  Slack Power: max {self.slack_p_mw_max:.2f} MW",
        ]
        if self.failure_reasons:
            lines.append("  Failure reasons:")
            for reason in self.failure_reasons:
                lines.append(f"    - {reason}")
        return "\n".join(lines)


def validate_baseline(
    net: pp.pandapowerNet,
    profiles,
    n_trials: int = 5,
    v_min_threshold: float = 0.90,
    v_max_threshold: float = 1.10,
    line_loading_threshold: float = 150.0,
    trafo_loading_threshold: float = 150.0,
    slack_p_max_mw: float = 50.0,
    timestep_range: Optional[Tuple[int, int]] = None,
    random_seed: int = 42,
) -> BaselineValidationResult:
    """
    Validate baseline grid (no EVs) meets sanity checks.
    
    THIS GATE MUST PASS BEFORE GENERATING ANY EV SCENARIOS.
    
    If baseline PF yields v_min ≈ 0.86 at random times with no EV, you have:
    - Incorrect vn_kv mapping
    - Wrong load profile scaling  
    - Mismatched units (kW vs MW)
    
    Args:
        net: Pandapower network
        profiles: ProfileProvider for baseline load/gen
        n_trials: Number of random timesteps to sample
        v_min_threshold: Minimum acceptable voltage (lenient, just for sanity)
        v_max_threshold: Maximum acceptable voltage
        line_loading_threshold: Max acceptable line loading %
        trafo_loading_threshold: Max acceptable trafo loading %
        slack_p_max_mw: Max acceptable slack bus power (for distribution scale)
        timestep_range: (min, max) timestep indices (default: 0 to 35040 = year)
        random_seed: For reproducibility
        
    Returns:
        BaselineValidationResult with detailed diagnostics
    """
    import copy
    rng = np.random.default_rng(random_seed)
    
    if timestep_range is None:
        timestep_range = (0, 35040)  # 15-min steps in a year
    
    # Sample random timesteps
    trial_steps = rng.integers(timestep_range[0], timestep_range[1], size=n_trials)
    
    # Store original values
    original_load_p = net.load['p_mw'].copy()
    original_load_q = net.load['q_mvar'].copy()
    original_sgen_p = net.sgen['p_mw'].copy() if len(net.sgen) > 0 else pd.Series(dtype=float)
    
    result = BaselineValidationResult(passed=True, n_trials=n_trials, n_converged=0)
    
    for step in trial_steps:
        # Apply baseline profiles
        net.load['p_mw'] = original_load_p.copy()
        net.load['q_mvar'] = original_load_q.copy()
        
        if 'profile' in net.load.columns:
            for pid in net.load['profile'].dropna().unique():
                try:
                    scalar = profiles.get_load_profile(str(pid), int(step), 1)[0]
                    mask = net.load['profile'] == pid
                    net.load.loc[mask, 'p_mw'] = original_load_p[mask] * scalar
                    net.load.loc[mask, 'q_mvar'] = original_load_q[mask] * scalar
                except Exception:
                    pass  # Use base values if profile fails
        
        if len(net.sgen) > 0 and 'profile' in net.sgen.columns:
            net.sgen['p_mw'] = original_sgen_p.copy()
            for pid in net.sgen['profile'].dropna().unique():
                try:
                    scalar = profiles.get_res_profile(str(pid), int(step), 1)[0]
                    mask = net.sgen['profile'] == pid
                    net.sgen.loc[mask, 'p_mw'] = original_sgen_p[mask] * scalar
                except Exception:
                    pass
        
        # Run power flow
        try:
            pp.runpp(net, algorithm='nr', init='flat', numba=True)
            converged = net.converged
        except Exception:
            converged = False
        
        if not converged:
            result.failure_reasons.append(f"Step {step}: PF did not converge (baseline)")
            continue
        
        result.n_converged += 1
        
        # Extract metrics
        v_min = net.res_bus['vm_pu'].min()
        v_max = net.res_bus['vm_pu'].max()
        
        line_loading_max = net.res_line['loading_percent'].max() if len(net.res_line) > 0 else 0.0
        trafo_loading_max = net.res_trafo['loading_percent'].max() if len(net.res_trafo) > 0 else 0.0
        
        # Slack power
        slack_idx = net.ext_grid.index[0] if len(net.ext_grid) > 0 else None
        slack_p = net.res_ext_grid.at[slack_idx, 'p_mw'] if slack_idx is not None else 0.0
        
        result.v_min_values.append(v_min)
        result.v_max_values.append(v_max)
        result.line_loading_max_values.append(line_loading_max)
        result.trafo_loading_max_values.append(trafo_loading_max)
        result.slack_p_mw_values.append(slack_p)
        
        # Check thresholds
        if v_min < v_min_threshold:
            result.failure_reasons.append(
                f"Step {step}: v_min={v_min:.4f} < {v_min_threshold} (NO EV!) - check vn_kv or profiles"
            )
            result.passed = False
        
        if v_max > v_max_threshold:
            result.failure_reasons.append(
                f"Step {step}: v_max={v_max:.4f} > {v_max_threshold}"
            )
            result.passed = False
        
        if line_loading_max > line_loading_threshold:
            result.failure_reasons.append(
                f"Step {step}: line_loading={line_loading_max:.1f}% > {line_loading_threshold}%"
            )
            result.passed = False
            
        if trafo_loading_max > trafo_loading_threshold:
            result.failure_reasons.append(
                f"Step {step}: trafo_loading={trafo_loading_max:.1f}% > {trafo_loading_threshold}%"
            )
            result.passed = False
        
        if abs(slack_p) > slack_p_max_mw:
            result.failure_reasons.append(
                f"Step {step}: |slack_p|={abs(slack_p):.2f} MW > {slack_p_max_mw} MW (scale issue?)"
            )
            result.passed = False
    
    # Restore original values
    net.load['p_mw'] = original_load_p
    net.load['q_mvar'] = original_load_q
    if len(net.sgen) > 0:
        net.sgen['p_mw'] = original_sgen_p
    
    # Compute aggregates
    if result.v_min_values:
        result.v_min_overall = min(result.v_min_values)
        result.v_max_overall = max(result.v_max_values)
        result.line_loading_max_overall = max(result.line_loading_max_values)
        result.trafo_loading_max_overall = max(result.trafo_loading_max_values)
        result.slack_p_mw_max = max(abs(p) for p in result.slack_p_mw_values)
    
    # Final convergence check
    if result.n_converged < n_trials // 2:
        result.failure_reasons.append(
            f"Only {result.n_converged}/{n_trials} trials converged - grid topology issue?"
        )
        result.passed = False
    
    return result


# ============================================================================
# Enhanced Physics Runner using new margin-based stress system
# ============================================================================

class PhysicsRunnerV2:
    """
    Enhanced physics runner using the new margin-based stress scoring system.
    
    Key differences from PhysicsRunner:
    - Uses StressConfig instead of StressThresholds
    - Computes proper margins and severities (not squared penalties)
    - Multi-band tier classification (Safe-*/Near-*/Violation-*)
    - Stores margin traces for explainability
    """
    
    def __init__(
        self,
        net: pp.pandapowerNet,
        profile_provider,
        ev_lib=None,
        ev_mechanism=None,
        stress_config: Optional[StressConfig] = None,
        time_resolution_minutes: int = 15,
    ):
        self.net = net
        self.profiles = profile_provider
        self.ev_lib = ev_lib
        self.ev_mechanism = ev_mechanism
        self.stress_config = stress_config or StressConfig()
        self.time_resolution_minutes = time_resolution_minutes
        
        # Store base values
        self.base_load_p = self.net.load['p_mw'].copy()
        self.base_load_q = self.net.load['q_mvar'].copy()
        self.base_sgen_p = self.net.sgen['p_mw'].copy() if len(self.net.sgen) > 0 else pd.Series(dtype=float)
        
        # EV load management
        self.ev_load_indices: Dict[int, int] = {}
        self._ev_loads_created = False
    
    def create_ev_loads(self, candidate_buses: List[int]) -> Dict[int, int]:
        """Create EV load elements at candidate buses."""
        if self._ev_loads_created:
            return self.ev_load_indices
        
        for bus_idx in candidate_buses:
            existing = self.net.load[self.net.load['name'] == f"EV_{bus_idx}"]
            if not existing.empty:
                self.ev_load_indices[bus_idx] = existing.index[0]
                continue
            
            load_idx = pp.create_load(
                self.net,
                bus=bus_idx,
                p_mw=0.0,
                q_mvar=0.0,
                name=f"EV_{bus_idx}",
            )
            self.ev_load_indices[bus_idx] = load_idx
        
        self._ev_loads_created = True
        self.base_load_p = self.net.load['p_mw'].copy()
        self.base_load_q = self.net.load['q_mvar'].copy()
        return self.ev_load_indices
    
    def _apply_baseline(self, global_step: int):
        """Apply baseline load and generation profiles."""
        self.net.load['p_mw'] = self.base_load_p.copy()
        self.net.load['q_mvar'] = self.base_load_q.copy()
        
        if 'profile' in self.net.load.columns:
            load_profile_cols = set()
            load_profiles_df = getattr(self.profiles, 'load_profiles', None)
            if load_profiles_df is not None and hasattr(load_profiles_df, 'columns'):
                load_profile_cols = set(load_profiles_df.columns)

            for pid in self.net.load['profile'].dropna().unique():
                pid_str = str(pid)
                base_id = pid_str
                if pid_str.endswith('_pload') or pid_str.endswith('_qload'):
                    base_id = pid_str.rsplit('_', 1)[0]

                p_profile_id = pid_str
                q_profile_id = pid_str
                if load_profile_cols:
                    if p_profile_id not in load_profile_cols and f"{base_id}_pload" in load_profile_cols:
                        p_profile_id = f"{base_id}_pload"
                    if q_profile_id not in load_profile_cols and f"{base_id}_qload" in load_profile_cols:
                        q_profile_id = f"{base_id}_qload"

                p_scalar = self.profiles.get_load_profile(p_profile_id, global_step, 1)[0]
                q_scalar = self.profiles.get_load_profile(q_profile_id, global_step, 1)[0]

                mask = self.net.load['profile'] == pid
                self.net.load.loc[mask, 'p_mw'] = self.base_load_p[mask] * p_scalar
                self.net.load.loc[mask, 'q_mvar'] = self.base_load_q[mask] * q_scalar
        
        if len(self.net.sgen) > 0 and 'profile' in self.net.sgen.columns:
            self.net.sgen['p_mw'] = self.base_sgen_p.copy()
            for pid in self.net.sgen['profile'].dropna().unique():
                scalar = self.profiles.get_res_profile(str(pid), global_step, 1)[0]
                mask = self.net.sgen['profile'] == pid
                self.net.sgen.loc[mask, 'p_mw'] = self.base_sgen_p[mask] * scalar
    
    def _apply_ev_injections(self, ev_injections: Dict[int, float]):
        """Apply EV power injections."""
        for bus_idx, power_mw in ev_injections.items():
            if bus_idx in self.ev_load_indices:
                load_idx = self.ev_load_indices[bus_idx]
                self.net.load.at[load_idx, 'p_mw'] = power_mw
                self.net.load.at[load_idx, 'q_mvar'] = 0.0
    
    def _reset_ev_loads(self):
        """Reset EV loads to zero."""
        for bus_idx, load_idx in self.ev_load_indices.items():
            self.net.load.at[load_idx, 'p_mw'] = 0.0
            self.net.load.at[load_idx, 'q_mvar'] = 0.0
    
    def run_timestep(
        self,
        global_step: int,
        ev_injections: Dict[int, float],
    ) -> TimestepMetrics:
        """
        Run power flow for a single timestep.
        
        Returns TimestepMetrics with full margin/severity breakdown.
        """
        self._apply_baseline(global_step)
        self._apply_ev_injections(ev_injections)
        
        # Run power flow
        try:
            pp.runpp(self.net, algorithm='nr', init='results', numba=True)
            converged = self.net.converged
        except Exception:
            try:
                pp.runpp(self.net, algorithm='nr', init='flat', numba=True)
                converged = self.net.converged
            except Exception:
                converged = False
        
        # Extract results
        if converged:
            v_min = float(self.net.res_bus.vm_pu.min())
            v_max = float(self.net.res_bus.vm_pu.max())
            line_max = float(self.net.res_line.loading_percent.max()) if len(self.net.res_line) > 0 else 0.0
            trafo_max = float(self.net.res_trafo.loading_percent.max()) if len(self.net.res_trafo) > 0 else 0.0
        else:
            v_min = np.nan
            v_max = np.nan
            line_max = np.nan
            trafo_max = np.nan
        
        # Compute stress using new system
        return compute_timestep_stress(
            v_min=v_min if not np.isnan(v_min) else 0.0,
            v_max=v_max if not np.isnan(v_max) else 1.0,
            line_loading_max=line_max if not np.isnan(line_max) else 0.0,
            trafo_loading_max=trafo_max if not np.isnan(trafo_max) else 0.0,
            converged=converged,
            timestep=global_step,
            config=self.stress_config,
        )
    
    def _build_ev_matrix(self, spec: Dict[str, Any], horizon: int) -> Dict[int, np.ndarray]:
        """
        Build EV injection matrix from scenario spec.
        
        Supports both legacy EVLibrary (get_curve) and new EVLibrary (sample_sessions).
        """
        ev_matrix: Dict[int, np.ndarray] = {}
        
        evs = spec.get('evs', [])
        for ev in evs:
            bus_idx = ev['bus']
            session_id = ev['session_id']
            offset = ev.get('start_offset', 0)
            scale = ev.get('scale', 1.0)
            
            p_curve = None
            
            if self.ev_lib is not None:
                # Try new EVLibrary API first (sessions list with EVSessionRecord)
                if hasattr(self.ev_lib, 'sessions') and isinstance(self.ev_lib.sessions, list):
                    # New API: sessions is a list of EVSessionRecord
                    for sess in self.ev_lib.sessions:
                        if sess.session_id == session_id:
                            # Use energy-preserving 15-min binned curve
                            p_curve = sess.p_kw_15m * scale / 1000.0  # kW -> MW
                            break
                
                # Try legacy API (get_curve method)
                elif hasattr(self.ev_lib, 'get_curve'):
                    curve_obj = self.ev_lib.get_curve(session_id)
                    if curve_obj is not None:
                        p_curve = curve_obj.power_curve * scale / 1000.0  # kW -> MW
            
            # Apply curve to matrix if found
            if p_curve is not None and len(p_curve) > 0:
                if bus_idx not in ev_matrix:
                    ev_matrix[bus_idx] = np.zeros(horizon)
                
                p_len = len(p_curve)
                remain = horizon - offset
                take = min(p_len, remain)
                if take > 0:
                    ev_matrix[bus_idx][offset:offset+take] += p_curve[:take]
        
        return ev_matrix
    
    def run_scenario(self, spec: Dict[str, Any]) -> ScenarioStressResult:
        """
        Run a complete scenario with the new stress system.
        
        Returns ScenarioStressResult with full margin/severity breakdown.
        Includes per-element worst-case arrays for dashboard visualization.
        """
        scenario_id = spec.get('scenario_id', 'unknown')
        start_step = spec['start_step']
        horizon = spec['horizon_steps']
        
        # Build EV matrix
        ev_matrix = self._build_ev_matrix(spec, horizon)
        
        # Initialize per-element tracking arrays
        # These will store the min/max value for each element across all timesteps
        bus_order = list(self.net.bus.index)
        line_order = list(self.net.line.index)
        trafo_order = list(self.net.trafo.index)
        
        n_buses = len(bus_order)
        n_lines = len(line_order)
        n_trafos = len(trafo_order)
        
        # Initialize with extreme values (will be updated with min/max)
        bus_vmin = np.ones(n_buses) * 2.0  # Start high, track min
        line_loading_max = np.zeros(n_lines)  # Start low, track max
        trafo_loading_max = np.zeros(n_trafos)  # Start low, track max
        
        # Run timesteps
        timestep_metrics = []
        for t in range(horizon):
            global_step = start_step + t
            ev_injections = {bus: arr[t] for bus, arr in ev_matrix.items() if arr[t] > 0}
            
            # Apply baseline and EV injections
            self._apply_baseline(global_step)
            self._apply_ev_injections(ev_injections)
            
            # Run power flow
            try:
                pp.runpp(self.net, algorithm='nr', init='results', numba=True)
                converged = self.net.converged
            except Exception:
                try:
                    pp.runpp(self.net, algorithm='nr', init='flat', numba=True)
                    converged = self.net.converged
                except Exception:
                    converged = False
            
            # Extract results and update per-element tracking
            if converged:
                v_min_t = float(self.net.res_bus.vm_pu.min())
                v_max_t = float(self.net.res_bus.vm_pu.max())
                line_max_t = float(self.net.res_line.loading_percent.max()) if len(self.net.res_line) > 0 else 0.0
                trafo_max_t = float(self.net.res_trafo.loading_percent.max()) if len(self.net.res_trafo) > 0 else 0.0
                
                # Update per-bus min voltage (track worst/lowest voltage)
                for i, bus_idx in enumerate(bus_order):
                    if bus_idx in self.net.res_bus.index:
                        v_bus = self.net.res_bus.at[bus_idx, 'vm_pu']
                        bus_vmin[i] = min(bus_vmin[i], v_bus)
                
                # Update per-line max loading (track worst/highest loading)
                for i, line_idx in enumerate(line_order):
                    if line_idx in self.net.res_line.index:
                        loading = self.net.res_line.at[line_idx, 'loading_percent']
                        line_loading_max[i] = max(line_loading_max[i], loading)
                
                # Update per-trafo max loading
                for i, trafo_idx in enumerate(trafo_order):
                    if trafo_idx in self.net.res_trafo.index:
                        loading = self.net.res_trafo.at[trafo_idx, 'loading_percent']
                        trafo_loading_max[i] = max(trafo_loading_max[i], loading)
            else:
                v_min_t = np.nan
                v_max_t = np.nan
                line_max_t = np.nan
                trafo_max_t = np.nan
            
            # Compute stress metrics for this timestep
            metrics = compute_timestep_stress(
                v_min=v_min_t if not np.isnan(v_min_t) else 0.0,
                v_max=v_max_t if not np.isnan(v_max_t) else 1.0,
                line_loading_max=line_max_t if not np.isnan(line_max_t) else 0.0,
                trafo_loading_max=trafo_max_t if not np.isnan(trafo_max_t) else 0.0,
                converged=converged,
                timestep=global_step,
                config=self.stress_config,
            )
            timestep_metrics.append(metrics)
        
        # Compute EV energy
        hours_per_step = self.time_resolution_minutes / 60.0
        total_ev_mwh = sum(arr.sum() * hours_per_step for arr in ev_matrix.values())
        peak_ev_mw = max((arr.max() for arr in ev_matrix.values()), default=0.0)
        
        # Convert tracking arrays to lists for JSON serialization
        # Replace uninitialized values (buses never visited) with None/NaN
        bus_vmin_list = [float(v) if v < 2.0 else float('nan') for v in bus_vmin]
        line_loading_list = [float(l) for l in line_loading_max]
        trafo_loading_list = [float(t) for t in trafo_loading_max]
        
        # Aggregate using new stress system with dashboard arrays
        return aggregate_scenario_stress(
            timestep_metrics=timestep_metrics,
            scenario_id=scenario_id,
            ev_energy_mwh=total_ev_mwh,
            peak_ev_mw=peak_ev_mw,
            # Dashboard support arrays
            bus_vmin_over_horizon=bus_vmin_list,
            line_loading_max_over_horizon=line_loading_list,
            trafo_loading_max_over_horizon=trafo_loading_list,
            bus_order=bus_order,
            line_order=line_order,
            trafo_order=trafo_order,
        )
    
    def run_scenario_with_alpha(
        self,
        spec: Dict[str, Any],
        alpha: float = 1.0
    ) -> ScenarioStressResult:
        """
        Run scenario with scaled EV power (for boundary sampling).
        
        Args:
            spec: Scenario specification
            alpha: Scale factor for EV power (0 = no EVs, 1 = full power)
        
        Returns:
            ScenarioStressResult
        """
        # Modify spec with scaled EVs
        scaled_spec = spec.copy()
        if 'evs' in scaled_spec:
            scaled_evs = []
            for ev in scaled_spec['evs']:
                scaled_ev = ev.copy()
                scaled_ev['scale'] = ev.get('scale', 1.0) * alpha
                scaled_evs.append(scaled_ev)
            scaled_spec['evs'] = scaled_evs
        
        return self.run_scenario(scaled_spec)
    
    def find_boundary_alpha(
        self,
        spec: Dict[str, Any],
        target_tier: str = "near",
        alpha_min: float = 0.0,
        alpha_max: float = 5.0,
        tolerance: float = 0.1,
        max_iterations: int = 10,
    ) -> Tuple[float, ScenarioStressResult]:
        """
        Binary search for alpha that produces a target stress tier.
        
        This is the boundary-focused sampling algorithm.
        
        Args:
            spec: Scenario specification
            target_tier: Target tier ("safe", "near", "violation")
            alpha_min: Minimum alpha value
            alpha_max: Maximum alpha value
            tolerance: Convergence tolerance
            max_iterations: Maximum binary search iterations
        
        Returns:
            (alpha, result) that achieves approximately the target tier
        """
        tier_order = ["safe", "near", "violation", "infeasible"]
        target_idx = tier_order.index(target_tier)
        
        for _ in range(max_iterations):
            alpha_mid = (alpha_min + alpha_max) / 2
            result = self.run_scenario_with_alpha(spec, alpha_mid)
            current_idx = tier_order.index(result.overall_tier)
            
            if current_idx == target_idx:
                return alpha_mid, result
            elif current_idx < target_idx:
                # Need more stress, increase alpha
                alpha_min = alpha_mid
            else:
                # Too much stress, decrease alpha
                alpha_max = alpha_mid
            
            if alpha_max - alpha_min < tolerance:
                break
        
        # Return best found
        return alpha_mid, result
    
    def run_opf_timestep(
        self,
        global_step: int,
        ev_injections: Dict[int, float],
    ) -> Tuple[TimestepMetrics, Dict[int, float]]:
        """
        Run OPF for a single timestep to compute optimal EV curtailment.
        
        Uses pandapower's ACOPF with controllable EV loads.
        
        Args:
            global_step: Global timestep index
            ev_injections: Dict of bus_idx -> requested EV power (MW)
        
        Returns:
            (metrics, curtailed_injections) where:
            - metrics: TimestepMetrics from resulting power flow
            - curtailed_injections: Dict of bus_idx -> actual served power (MW)
        """
        self._apply_baseline(global_step)
        
        # Store original controllability
        original_controllable = {}
        original_min_p = {}
        original_max_p = {}
        
        # Make EV loads controllable for OPF
        for bus_idx, power_mw in ev_injections.items():
            if bus_idx in self.ev_load_indices:
                load_idx = self.ev_load_indices[bus_idx]
                
                # Store original values
                original_controllable[load_idx] = self.net.load.at[load_idx, 'controllable'] if 'controllable' in self.net.load.columns else False
                original_min_p[load_idx] = self.net.load.at[load_idx, 'min_p_mw'] if 'min_p_mw' in self.net.load.columns else 0.0
                original_max_p[load_idx] = self.net.load.at[load_idx, 'max_p_mw'] if 'max_p_mw' in self.net.load.columns else 0.0
                
                # Set up for OPF
                self.net.load.at[load_idx, 'p_mw'] = power_mw
                self.net.load.at[load_idx, 'q_mvar'] = 0.0
                self.net.load.at[load_idx, 'controllable'] = True
                self.net.load.at[load_idx, 'min_p_mw'] = 0.0  # Can curtail to zero
                self.net.load.at[load_idx, 'max_p_mw'] = power_mw  # Max is requested
        
        # Run OPF
        try:
            pp.runopp(self.net, verbose=False)
            converged = self.net.OPF_converged
        except Exception as e:
            converged = False
        
        # Extract curtailed power
        curtailed_injections = {}
        if converged:
            for bus_idx, power_mw in ev_injections.items():
                if bus_idx in self.ev_load_indices:
                    load_idx = self.ev_load_indices[bus_idx]
                    curtailed_injections[bus_idx] = float(self.net.res_load.at[load_idx, 'p_mw'])
            
            v_min = float(self.net.res_bus.vm_pu.min())
            v_max = float(self.net.res_bus.vm_pu.max())
            line_max = float(self.net.res_line.loading_percent.max()) if len(self.net.res_line) > 0 else 0.0
            trafo_max = float(self.net.res_trafo.loading_percent.max()) if len(self.net.res_trafo) > 0 else 0.0
        else:
            # OPF failed - return original injections and infeasible metrics
            curtailed_injections = ev_injections.copy()
            v_min = np.nan
            v_max = np.nan
            line_max = np.nan
            trafo_max = np.nan
        
        # Restore original controllability
        for load_idx, ctrl in original_controllable.items():
            self.net.load.at[load_idx, 'controllable'] = ctrl
            self.net.load.at[load_idx, 'min_p_mw'] = original_min_p.get(load_idx, 0.0)
            self.net.load.at[load_idx, 'max_p_mw'] = original_max_p.get(load_idx, 0.0)
        
        # Compute metrics
        metrics = compute_timestep_stress(
            v_min=v_min if not np.isnan(v_min) else 0.0,
            v_max=v_max if not np.isnan(v_max) else 1.0,
            line_loading_max=line_max if not np.isnan(line_max) else 0.0,
            trafo_loading_max=trafo_max if not np.isnan(trafo_max) else 0.0,
            converged=converged,
            timestep=global_step,
            config=self.stress_config,
        )
        
        return metrics, curtailed_injections
    
    def run_scenario_with_opf_repair(
        self,
        spec: Dict[str, Any],
    ) -> Tuple[ScenarioStressResult, Dict[str, Any]]:
        """
        Run scenario with OPF-based repair for violations.
        
        First runs normal power flow. If violations occur, runs OPF
        to compute optimal curtailment.
        
        This generates "oracle" targets for ML models to learn from.
        
        Args:
            spec: Scenario specification
        
        Returns:
            (result, repair_info) where:
            - result: ScenarioStressResult with OPF-repaired metrics
            - repair_info: Dict containing curtailment information
        """
        scenario_id = spec.get('scenario_id', 'unknown')
        start_step = spec['start_step']
        horizon = spec['horizon_steps']
        
        # Build EV matrix
        ev_matrix = self._build_ev_matrix(spec, horizon)
        
        # Track repair information
        repair_info = {
            'scenario_id': scenario_id,
            'timesteps_with_violations': 0,
            'timesteps_repaired': 0,
            'total_curtailment_mwh': 0.0,
            'curtailment_by_timestep': [],
        }
        
        hours_per_step = self.time_resolution_minutes / 60.0
        
        # Run timesteps
        timestep_metrics = []
        total_served_mwh = 0.0
        total_requested_mwh = 0.0
        
        for t in range(horizon):
            global_step = start_step + t
            ev_injections = {bus: arr[t] for bus, arr in ev_matrix.items() if arr[t] > 0}
            
            total_requested = sum(ev_injections.values())
            total_requested_mwh += total_requested * hours_per_step
            
            # First run normal power flow
            metrics = self.run_timestep(global_step, ev_injections)
            
            # Check for violations
            if metrics.overall_tier == "violation" or not metrics.converged:
                repair_info['timesteps_with_violations'] += 1
                
                # Run OPF to repair
                opf_metrics, curtailed = self.run_opf_timestep(global_step, ev_injections)
                
                if opf_metrics.converged:
                    repair_info['timesteps_repaired'] += 1
                    metrics = opf_metrics
                    
                    # Track curtailment
                    total_served = sum(curtailed.values())
                    curtailment = total_requested - total_served
                    repair_info['curtailment_by_timestep'].append({
                        'timestep': t,
                        'global_step': global_step,
                        'requested_mw': total_requested,
                        'served_mw': total_served,
                        'curtailed_mw': curtailment,
                    })
                    total_served_mwh += total_served * hours_per_step
                else:
                    # OPF failed too
                    total_served_mwh += total_requested * hours_per_step
            else:
                # No violation, full power served
                total_served_mwh += total_requested * hours_per_step
            
            timestep_metrics.append(metrics)
        
        repair_info['total_curtailment_mwh'] = total_requested_mwh - total_served_mwh
        repair_info['curtailment_fraction'] = (
            repair_info['total_curtailment_mwh'] / total_requested_mwh 
            if total_requested_mwh > 0 else 0.0
        )
        
        # Compute EV energy (requested, not served)
        total_ev_mwh = sum(arr.sum() * hours_per_step for arr in ev_matrix.values())
        peak_ev_mw = max((arr.max() for arr in ev_matrix.values()), default=0.0)
        
        # Aggregate
        result = aggregate_scenario_stress(
            timestep_metrics=timestep_metrics,
            scenario_id=scenario_id,
            ev_energy_mwh=total_ev_mwh,
            peak_ev_mw=peak_ev_mw,
        )
        
        return result, repair_info


# =============================================================================
# OPF REPAIR ORACLE (Phase 1 Architecture Section 3.5)
# =============================================================================

@dataclass
class OPFRepairResult:
    """
    Result of OPF repair operation for a scenario.
    
    This provides the "oracle" ground truth for ML models to learn from.
    """
    scenario_id: str
    
    # Original (unrepaired) stress result
    original_result: ScenarioStressResult
    
    # Repaired stress result (after OPF-based curtailment)
    repaired_result: ScenarioStressResult
    
    # Repair success
    repair_success: bool
    repair_method: str  # "opf", "proportional_curtailment", "none"
    
    # Curtailment summary
    total_requested_mwh: float
    total_served_mwh: float
    total_curtailed_mwh: float
    curtailment_fraction: float
    
    # Per-timestep curtailment
    curtailment_trace: List[Dict[str, float]] = field(default_factory=list)
    
    # Per-bus curtailment (for spatial analysis)
    bus_curtailment_mwh: Dict[int, float] = field(default_factory=dict)
    
    # Timing
    n_timesteps_with_violations: int = 0
    n_timesteps_repaired: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize for storage."""
        return {
            'scenario_id': self.scenario_id,
            'repair_success': self.repair_success,
            'repair_method': self.repair_method,
            'total_requested_mwh': self.total_requested_mwh,
            'total_served_mwh': self.total_served_mwh,
            'total_curtailed_mwh': self.total_curtailed_mwh,
            'curtailment_fraction': self.curtailment_fraction,
            'n_timesteps_with_violations': self.n_timesteps_with_violations,
            'n_timesteps_repaired': self.n_timesteps_repaired,
            'curtailment_trace': self.curtailment_trace,
            'bus_curtailment_mwh': self.bus_curtailment_mwh,
            'original_tier': self.original_result.overall_tier,
            'repaired_tier': self.repaired_result.overall_tier,
            'original_stress': self.original_result.mean_stress,
            'repaired_stress': self.repaired_result.mean_stress,
        }


class OPFRepairOracle:
    """
    OPF-based repair oracle for generating ground truth targets.
    
    Per Phase 1 Architecture Section 3.5:
    
    The oracle provides the "what should have happened" for scenarios
    that experience violations. This is used to:
    1. Generate curtailment targets for ML models
    2. Create "repaired" scenarios for training
    3. Compute optimal coordination signals
    
    The oracle tries multiple repair strategies:
    1. OPF (optimal power flow) - finds minimum curtailment
    2. Proportional curtailment - uniform reduction
    3. Priority-based curtailment - by arrival time or energy remaining
    """
    
    def __init__(
        self,
        physics_runner: PhysicsRunnerV2,
        max_curtailment_fraction: float = 0.5,  # Never curtail more than 50%
        opf_timeout_seconds: float = 30.0,
        fallback_to_proportional: bool = True,
    ):
        self.runner = physics_runner
        self.max_curtailment = max_curtailment_fraction
        self.opf_timeout = opf_timeout_seconds
        self.fallback_to_proportional = fallback_to_proportional
    
    def _proportional_curtailment(
        self,
        ev_injections: Dict[int, float],
        curtailment_factor: float,
    ) -> Dict[int, float]:
        """Apply uniform proportional curtailment to all EVs."""
        return {bus: power * (1 - curtailment_factor) for bus, power in ev_injections.items()}
    
    def _find_safe_curtailment(
        self,
        global_step: int,
        ev_injections: Dict[int, float],
    ) -> Tuple[float, Dict[int, float]]:
        """
        Binary search for minimum curtailment that resolves violations.
        
        Returns (curtailment_factor, curtailed_injections).
        """
        curt_lo = 0.0
        curt_hi = self.max_curtailment
        best_factor = 0.0
        best_injections = ev_injections.copy()
        
        for _ in range(8):  # Binary search iterations
            curt_mid = (curt_lo + curt_hi) / 2
            test_injections = self._proportional_curtailment(ev_injections, curt_mid)
            
            # Run power flow with curtailed injections
            metrics = self.runner.run_timestep(global_step, test_injections)
            
            if metrics.converged and metrics.overall_tier != "violation":
                # Found a working point, try less curtailment
                best_factor = curt_mid
                best_injections = test_injections
                curt_hi = curt_mid
            else:
                # Still violations, need more curtailment
                curt_lo = curt_mid
            
            if curt_hi - curt_lo < 0.02:
                break
        
        return best_factor, best_injections
    
    def repair_scenario(
        self,
        spec: Dict[str, Any],
        try_opf: bool = True,
        verbose: bool = False,
    ) -> OPFRepairResult:
        """
        Repair a scenario by computing optimal curtailment.
        
        Algorithm:
        1. Run scenario without repair to get original stress
        2. Identify timesteps with violations
        3. For each violation timestep:
           a. Try OPF repair (optimal minimum curtailment)
           b. If OPF fails, try proportional curtailment search
        4. Return repaired scenario with curtailment trace
        
        Args:
            spec: Scenario specification
            try_opf: Whether to try OPF first (may be slow)
            verbose: Print progress
        
        Returns:
            OPFRepairResult with original and repaired results
        """
        scenario_id = spec.get('scenario_id', 'unknown')
        start_step = spec['start_step']
        horizon = spec['horizon_steps']
        
        # Build EV matrix
        ev_matrix = self.runner._build_ev_matrix(spec, horizon)
        hours_per_step = self.runner.time_resolution_minutes / 60.0
        
        # Run original scenario
        original_result = self.runner.run_scenario(spec)
        
        # Track metrics
        total_requested_mwh = 0.0
        total_served_mwh = 0.0
        curtailment_trace = []
        bus_curtailment_mwh: Dict[int, float] = {bus: 0.0 for bus in ev_matrix.keys()}
        n_violations = 0
        n_repaired = 0
        
        # Run repair loop
        repaired_timestep_metrics = []
        repair_method = "none"
        
        for t in range(horizon):
            global_step = start_step + t
            ev_injections = {bus: arr[t] for bus, arr in ev_matrix.items() if arr[t] > 0}
            
            total_requested_t = sum(ev_injections.values())
            total_requested_mwh += total_requested_t * hours_per_step
            
            # Run normal power flow
            metrics = self.runner.run_timestep(global_step, ev_injections)
            
            # Check for violations
            if metrics.overall_tier == "violation" or not metrics.converged:
                n_violations += 1
                repaired = False
                curtailed_injections = ev_injections.copy()
                
                # Try OPF repair first
                if try_opf:
                    try:
                        opf_metrics, curtailed = self.runner.run_opf_timestep(global_step, ev_injections)
                        if opf_metrics.converged and opf_metrics.overall_tier != "violation":
                            metrics = opf_metrics
                            curtailed_injections = curtailed
                            repaired = True
                            repair_method = "opf"
                            if verbose:
                                print(f"  t={t}: OPF repair successful")
                    except Exception as e:
                        if verbose:
                            print(f"  t={t}: OPF failed: {e}")
                
                # Fall back to proportional curtailment
                if not repaired and self.fallback_to_proportional:
                    curt_factor, curtailed_injections = self._find_safe_curtailment(
                        global_step, ev_injections
                    )
                    
                    if curt_factor > 0:
                        # Re-run with curtailed injections
                        metrics = self.runner.run_timestep(global_step, curtailed_injections)
                        if metrics.converged and metrics.overall_tier != "violation":
                            repaired = True
                            repair_method = "proportional_curtailment"
                            if verbose:
                                print(f"  t={t}: Proportional curtailment {curt_factor:.2%}")
                
                if repaired:
                    n_repaired += 1
                
                # Track curtailment
                total_served_t = sum(curtailed_injections.values())
                curtailment_t = total_requested_t - total_served_t
                
                curtailment_trace.append({
                    'timestep': t,
                    'global_step': global_step,
                    'requested_mw': total_requested_t,
                    'served_mw': total_served_t,
                    'curtailed_mw': curtailment_t,
                    'repaired': repaired,
                })
                
                # Track per-bus curtailment
                for bus, requested in ev_injections.items():
                    served = curtailed_injections.get(bus, requested)
                    bus_curtailment_mwh[bus] += (requested - served) * hours_per_step
                
                total_served_mwh += total_served_t * hours_per_step
            else:
                # No violation - full power served
                total_served_mwh += total_requested_t * hours_per_step
            
            repaired_timestep_metrics.append(metrics)
        
        # Aggregate repaired result
        total_ev_mwh = sum(arr.sum() * hours_per_step for arr in ev_matrix.values())
        peak_ev_mw = max((arr.max() for arr in ev_matrix.values()), default=0.0)
        
        repaired_result = aggregate_scenario_stress(
            timestep_metrics=repaired_timestep_metrics,
            scenario_id=f"{scenario_id}_repaired",
            ev_energy_mwh=total_ev_mwh,
            peak_ev_mw=peak_ev_mw,
        )
        
        # Build result
        total_curtailed_mwh = total_requested_mwh - total_served_mwh
        curtailment_fraction = total_curtailed_mwh / total_requested_mwh if total_requested_mwh > 0 else 0.0
        
        return OPFRepairResult(
            scenario_id=scenario_id,
            original_result=original_result,
            repaired_result=repaired_result,
            repair_success=(n_violations == 0 or n_repaired == n_violations),
            repair_method=repair_method,
            total_requested_mwh=total_requested_mwh,
            total_served_mwh=total_served_mwh,
            total_curtailed_mwh=total_curtailed_mwh,
            curtailment_fraction=curtailment_fraction,
            curtailment_trace=curtailment_trace,
            bus_curtailment_mwh=bus_curtailment_mwh,
            n_timesteps_with_violations=n_violations,
            n_timesteps_repaired=n_repaired,
        )
    
    def repair_batch(
        self,
        specs: List[Dict[str, Any]],
        try_opf: bool = True,
        verbose: bool = True,
    ) -> List[OPFRepairResult]:
        """
        Repair a batch of scenarios.
        
        Args:
            specs: List of scenario specifications
            try_opf: Whether to try OPF first
            verbose: Print progress
        
        Returns:
            List of OPFRepairResults
        """
        results = []
        
        for i, spec in enumerate(specs):
            if verbose:
                print(f"Repairing scenario {i+1}/{len(specs)}: {spec.get('scenario_id', 'unknown')}")
            
            result = self.repair_scenario(spec, try_opf=try_opf, verbose=verbose)
            results.append(result)
            
            if verbose:
                print(f"  Original tier: {result.original_result.overall_tier}")
                print(f"  Repaired tier: {result.repaired_result.overall_tier}")
                print(f"  Curtailment: {result.curtailment_fraction:.1%}")
        
        return results