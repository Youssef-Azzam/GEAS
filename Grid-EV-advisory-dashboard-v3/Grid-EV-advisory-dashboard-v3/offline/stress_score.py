"""
Stress Score Module - Physics-based, PI-style severity-weighted stress computation.

This module implements the Phase 1 Architecture stress calculation system:

1. **Margins**: Signed distance to violation limits (positive = safe, negative = violation)
2. **Severities**: PI-style normalized severity with configurable exponent:
   - Violation severity: grows when limit is exceeded
   - Near severity: grows as you approach limit (early warning)
3. **Tiers**: Multi-band classification (Safe-1/2/3, Near-1/2/3, Violation-1/2/3)
4. **Aggregation**: Max-based (worst timestep determines scenario label)

The stress score behaves like a thermometer:
- 0 = comfortably safe (large margins)
- small positive = close to limit (near band)
- large positive = bad violation
- scales with configurable exponent (default linear, p=1)

Reference: PI-style severity-weighted scoring is common in power system security assessment.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
import numpy as np


class VoltageTier(Enum):
    """Multi-band voltage classification based on margin."""
    SAFE_1 = "safe-1"            # Large margin: mV >= 0.05
    SAFE_2 = "safe-2"            # Medium margin: 0.03 <= mV < 0.05
    SAFE_3 = "safe-3"            # Small margin: 0 <= mV < 0.03
    NEAR_1 = "near-1"            # Entering near: -0.01 <= mV < 0
    NEAR_2 = "near-2"            # Deep near: -0.03 <= mV < -0.01
    NEAR_3 = "near-3"            # Critical near: -0.05 <= mV < -0.03
    VIOLATION_1 = "violation-1"  # Minor violation: -0.07 <= mV < -0.05
    VIOLATION_2 = "violation-2"  # Moderate violation: -0.10 <= mV < -0.07
    VIOLATION_3 = "violation-3"  # Severe violation: mV < -0.10


class ThermalTier(Enum):
    """Multi-band thermal (line/trafo) classification based on loading %."""
    SAFE_1 = "safe-1"            # Low loading: < 80%
    SAFE_2 = "safe-2"            # Medium loading: 80-90%
    SAFE_3 = "safe-3"            # High loading: 90-100%
    NEAR_1 = "near-1"            # Entering near: 100-105%
    NEAR_2 = "near-2"            # Deep near: 105-110%
    NEAR_3 = "near-3"            # Critical near: 110-115%
    VIOLATION_1 = "violation-1"  # Minor violation: 115-125%
    VIOLATION_2 = "violation-2"  # Moderate violation: 125-140%
    VIOLATION_3 = "violation-3"  # Severe violation: >= 140%


class OverallTier(Enum):
    """Aggregated scenario tier (worst of all components)."""
    SAFE = "safe"
    NEAR = "near"
    VIOLATION = "violation"
    INFEASIBLE = "infeasible"  # nonconvergence


@dataclass
class StressConfig:
    """
    Configuration for PI-style stress calculation.
    
    Key concepts:
    - Limits define the boundary between safe and violation
    - Near bands define the pre-violation warning zone
    - Exponent p controls severity curve shape (p=1 linear, p=2 quadratic)
    - Weights allow prioritizing different constraint types
    """
    # =========================================================================
    # VOLTAGE LIMITS (p.u.)
    # =========================================================================
    v_min_limit: float = 0.95       # Undervoltage violation threshold
    v_max_limit: float = 1.05       # Overvoltage violation threshold
    v_near_low: float = 0.97        # Near-undervoltage warning zone starts
    v_near_high: float = 1.03       # Near-overvoltage warning zone starts
    
    # =========================================================================
    # THERMAL LIMITS (%)
    # =========================================================================
    line_loading_limit: float = 100.0   # Line overload threshold
    trafo_loading_limit: float = 100.0  # Transformer overload threshold
    thermal_near_limit: float = 90.0    # Near-overload warning zone starts
    
    # =========================================================================
    # SEVERITY NORMALIZATION
    # =========================================================================
    # These define "how fast" severity grows per unit violation
    delta_v: float = 0.01           # 1% voltage = 1 severity unit at p=1
    delta_line: float = 5.0         # 5% overload = 1 severity unit
    delta_trafo: float = 5.0        # 5% overload = 1 severity unit
    
    # Severity exponent (PI-style): sev = (violation/delta)^p
    # p=1: linear, p=2: quadratic emphasis on large violations
    severity_exponent: float = 1.0
    
    # =========================================================================
    # SEVERITY WEIGHTS
    # =========================================================================
    # Violation severities (when limit is exceeded)
    w_v_under: float = 1.0          # Undervoltage violation weight
    w_v_over: float = 1.0           # Overvoltage violation weight
    w_line: float = 1.0             # Line overload weight
    w_trafo: float = 1.0            # Transformer overload weight
    
    # Near severities (pre-violation warning)
    w_v_under_near: float = 0.3     # Near-undervoltage weight
    w_v_over_near: float = 0.3      # Near-overvoltage weight  
    w_line_near: float = 0.3        # Near-line-overload weight
    w_trafo_near: float = 0.3       # Near-transformer-overload weight
    
    # Nonconvergence
    w_nonconv: float = 1.0
    nonconv_severity: float = 50.0  # Big penalty for PF failure
    
    # =========================================================================
    # TIER CLASSIFICATION BOUNDARIES (margin-based)
    # =========================================================================
    # Voltage margin thresholds (v_min - v_min_limit or v_max_limit - v_max)
    v_margin_safe_1: float = 0.05   # SAFE-1: margin >= 5%
    v_margin_safe_2: float = 0.03   # SAFE-2: 3% <= margin < 5%
    v_margin_safe_3: float = 0.0    # SAFE-3: 0 <= margin < 3%
    v_margin_near_1: float = -0.01  # NEAR-1: -1% <= margin < 0
    v_margin_near_2: float = -0.03  # NEAR-2: -3% <= margin < -1%
    v_margin_near_3: float = -0.05  # NEAR-3: -5% <= margin < -3%
    v_margin_viol_1: float = -0.07  # VIOL-1: -7% <= margin < -5%
    v_margin_viol_2: float = -0.10  # VIOL-2: -10% <= margin < -7%
    # VIOL-3: margin < -10%
    
    # Thermal margin thresholds (limit - loading)
    thermal_margin_safe_1: float = 20.0   # SAFE-1: margin >= 20%
    thermal_margin_safe_2: float = 10.0   # SAFE-2: 10% <= margin < 20%
    thermal_margin_safe_3: float = 0.0    # SAFE-3: 0 <= margin < 10%
    thermal_margin_near_1: float = -5.0   # NEAR-1: -5% <= margin < 0
    thermal_margin_near_2: float = -10.0  # NEAR-2: -10% <= margin < -5%
    thermal_margin_near_3: float = -15.0  # NEAR-3: -15% <= margin < -10%
    thermal_margin_viol_1: float = -25.0  # VIOL-1: -25% <= margin < -15%
    thermal_margin_viol_2: float = -40.0  # VIOL-2: -40% <= margin < -25%
    # VIOL-3: margin < -40%
    
    # =========================================================================
    # STRESS SCORE TIER BOUNDARIES (for visualization/classification)
    # =========================================================================
    safe_near_boundary: float = 0.5      # stress < 0.5 = safe
    near_violation_boundary: float = 2.0  # stress < 2.0 = near, >= 2.0 = violation


@dataclass
class TimestepMargins:
    """Signed margins for a single timestep. Negative = violation."""
    undervoltage_margin: float  # v_min - V_min_limit (negative if undervoltage)
    overvoltage_margin: float   # V_max_limit - v_max (negative if overvoltage)
    line_margin: float          # L_limit - l_max (negative if overloaded)
    trafo_margin: float         # T_limit - t_max (negative if overloaded)
    
    # Near-band margins (distance to near threshold)
    undervoltage_near_margin: float = 0.0  # v_min - V_near_low
    overvoltage_near_margin: float = 0.0   # V_near_high - v_max
    line_near_margin: float = 0.0          # L_near - l_max
    trafo_near_margin: float = 0.0         # T_near - t_max
    
    @property
    def min_margin(self) -> float:
        """Worst (smallest) margin across all components."""
        return min(self.undervoltage_margin, self.overvoltage_margin,
                   self.line_margin, self.trafo_margin)
    
    @property
    def has_violation(self) -> bool:
        """True if any margin is negative."""
        return self.min_margin < 0
    
    @property
    def has_near(self) -> bool:
        """True if any near-margin is negative (in near zone)."""
        return min(self.undervoltage_near_margin, self.overvoltage_near_margin,
                   self.line_near_margin, self.trafo_near_margin) < 0


@dataclass
class TimestepSeverities:
    """
    PI-style severity values for a single timestep.
    
    Includes both:
    - Violation severities (when limit is exceeded)
    - Near severities (pre-violation warning in near band)
    """
    # Violation severities (0 until limit exceeded)
    s_v_under: float  # Undervoltage severity
    s_v_over: float   # Overvoltage severity
    s_line: float     # Line overload severity
    s_trafo: float    # Transformer overload severity
    
    # Near severities (grows as approaching limit)
    s_v_under_near: float = 0.0  # Near-undervoltage severity
    s_v_over_near: float = 0.0   # Near-overvoltage severity
    s_line_near: float = 0.0     # Near-line-overload severity
    s_trafo_near: float = 0.0    # Near-transformer-overload severity
    
    # Nonconvergence
    s_nonconv: float = 0.0       # Nonconvergence severity
    
    def total(self, config: StressConfig) -> float:
        """
        Weighted sum of all severities (PI-style aggregation).
        
        Violation severities are weighted higher than near severities.
        """
        # Violation component
        viol = (config.w_v_under * self.s_v_under +
                config.w_v_over * self.s_v_over +
                config.w_line * self.s_line +
                config.w_trafo * self.s_trafo +
                config.w_nonconv * self.s_nonconv)
        
        # Near component (early warning)
        near = (config.w_v_under_near * self.s_v_under_near +
                config.w_v_over_near * self.s_v_over_near +
                config.w_line_near * self.s_line_near +
                config.w_trafo_near * self.s_trafo_near)
        
        return viol + near
    
    def violation_only(self, config: StressConfig) -> float:
        """Sum of violation severities only (ignoring near)."""
        return (config.w_v_under * self.s_v_under +
                config.w_v_over * self.s_v_over +
                config.w_line * self.s_line +
                config.w_trafo * self.s_trafo +
                config.w_nonconv * self.s_nonconv)


@dataclass
class TimestepMetrics:
    """Complete metrics for a single timestep."""
    timestep: int
    converged: bool
    
    # Raw values
    v_min: float
    v_max: float
    line_loading_max: float
    trafo_loading_max: float
    
    # Computed metrics
    margins: TimestepMargins
    severities: TimestepSeverities
    stress_score: float
    
    # Tier classifications
    voltage_tier: VoltageTier
    line_tier: ThermalTier
    trafo_tier: ThermalTier
    overall_tier: OverallTier


@dataclass
class ScenarioStressResult:
    """Aggregated stress results for a complete scenario."""
    scenario_id: str
    total_steps: int
    converged_steps: int
    
    # Store all timestep metrics for detailed analysis
    timestep_metrics: List[TimestepMetrics] = field(default_factory=list)
    
    # Per-timestep traces
    v_min_trace: List[float] = field(default_factory=list)
    v_max_trace: List[float] = field(default_factory=list)
    line_loading_trace: List[float] = field(default_factory=list)
    trafo_loading_trace: List[float] = field(default_factory=list)
    stress_trace: List[float] = field(default_factory=list)
    
    # Margin traces
    margin_v_under_trace: List[float] = field(default_factory=list)
    margin_v_over_trace: List[float] = field(default_factory=list)
    margin_line_trace: List[float] = field(default_factory=list)
    margin_trafo_trace: List[float] = field(default_factory=list)
    
    # Summary statistics (conservative aggregation)
    v_min_overall: float = 1.0
    v_max_overall: float = 1.0
    max_line_loading: float = 0.0   # Alias for dataset_writer compatibility
    max_trafo_loading: float = 0.0  # Alias for dataset_writer compatibility
    
    # Stress scores
    stress_max: float = 0.0      # PRIMARY - worst timestep
    stress_mean: float = 0.0     # Secondary - average
    
    # Worst margins (most negative = worst violation)
    worst_margin_v_under: float = 1.0
    worst_margin_v_over: float = 1.0
    worst_margin_line: float = 100.0
    worst_margin_trafo: float = 100.0
    
    # Max severities
    max_severity_v_under: float = 0.0
    max_severity_v_over: float = 0.0
    max_severity_line: float = 0.0
    max_severity_trafo: float = 0.0
    
    # Tier labels
    voltage_tier: str = "safe-high"
    thermal_tier: str = "safe"
    overall_tier: str = "safe"
    
    # EV metrics
    ev_energy_mwh: float = 0.0
    peak_ev_mw: float = 0.0
    
    # =========================================================================
    # DASHBOARD SUPPORT - Per-element worst-case arrays over horizon
    # =========================================================================
    # These track the worst-case value for each element across all timesteps
    bus_vmin_over_horizon: List[float] = field(default_factory=list)  # min V per bus
    line_loading_max_over_horizon: List[float] = field(default_factory=list)  # max loading per line
    trafo_loading_max_over_horizon: List[float] = field(default_factory=list)  # max loading per trafo
    
    # Ordering arrays (element IDs in same order as above arrays)
    bus_order: List[int] = field(default_factory=list)  # bus indices
    line_order: List[int] = field(default_factory=list)  # line indices
    trafo_order: List[int] = field(default_factory=list)  # trafo indices
    
    # Worst element identifiers ("where is the problem")
    worst_bus_id: Optional[int] = None  # bus with min voltage over horizon
    worst_line_id: Optional[int] = None  # line with max loading over horizon
    worst_trafo_id: Optional[int] = None  # trafo with max loading over horizon
    worst_timestep: int = 0  # timestep where stress peaks
    
    # =========================================================================
    # HEALTH PERCENTAGES - For nuanced grid status display
    # =========================================================================
    # Percentage of elements in each tier (0-100)
    buses_safe_pct: float = 100.0
    buses_near_pct: float = 0.0
    buses_violation_pct: float = 0.0
    lines_safe_pct: float = 100.0
    lines_violation_pct: float = 0.0
    trafos_safe_pct: float = 100.0
    trafos_violation_pct: float = 0.0
    
    # Bottleneck counts
    n_buses_violation: int = 0
    n_lines_violation: int = 0
    n_trafos_violation: int = 0


def compute_margins(
    v_min: float,
    v_max: float,
    line_loading_max: float,
    trafo_loading_max: float,
    config: StressConfig
) -> TimestepMargins:
    """
    Compute signed margins for a timestep.
    
    Positive margin = safe (headroom remaining)
    Negative margin = violation (amount exceeded)
    
    Also computes near-band margins for early warning.
    """
    return TimestepMargins(
        # Violation margins
        undervoltage_margin=v_min - config.v_min_limit,
        overvoltage_margin=config.v_max_limit - v_max,
        line_margin=config.line_loading_limit - line_loading_max,
        trafo_margin=config.trafo_loading_limit - trafo_loading_max,
        # Near-band margins
        undervoltage_near_margin=v_min - config.v_near_low,
        overvoltage_near_margin=config.v_near_high - v_max,
        line_near_margin=config.thermal_near_limit - line_loading_max,
        trafo_near_margin=config.thermal_near_limit - trafo_loading_max,
    )


def compute_severities(
    margins: TimestepMargins,
    converged: bool,
    config: StressConfig
) -> TimestepSeverities:
    """
    Convert margins to PI-style normalized severities.
    
    PI-style severity formula:
        sev = (|violation| / delta)^p
    
    where p is the severity exponent (default 1.0 = linear).
    
    Two types of severity:
    1. Violation severity: grows when limit is exceeded
    2. Near severity: grows when in near band (pre-violation warning)
    
    Example with p=1, delta_v=0.01:
        v_min=0.87, limit=0.95 → violation=0.08, sev=(0.08/0.01)^1 = 8.0
        v_min=0.96, near=0.97 → near_viol=0.01, sev_near=(0.01/0.01)^1 = 1.0
    """
    p = config.severity_exponent
    
    # === VIOLATION SEVERITIES ===
    # Only non-zero when limit is exceeded (margin < 0)
    s_v_under = max(0, (-margins.undervoltage_margin / config.delta_v)) ** p
    s_v_over = max(0, (-margins.overvoltage_margin / config.delta_v)) ** p
    s_line = max(0, (-margins.line_margin / config.delta_line)) ** p
    s_trafo = max(0, (-margins.trafo_margin / config.delta_trafo)) ** p
    
    # === NEAR SEVERITIES (pre-violation warning) ===
    # Only non-zero when in near band (near_margin < 0 but violation_margin >= 0)
    # This provides early warning before actual violation
    
    # Near undervoltage: in [v_min_limit, v_near_low] band
    if margins.undervoltage_margin >= 0 and margins.undervoltage_near_margin < 0:
        # Normalize by the width of the near band
        near_band_width = config.v_near_low - config.v_min_limit
        near_violation = -margins.undervoltage_near_margin
        s_v_under_near = (near_violation / near_band_width) ** p if near_band_width > 0 else 0.0
    else:
        s_v_under_near = 0.0
    
    # Near overvoltage: in [v_near_high, v_max_limit] band
    if margins.overvoltage_margin >= 0 and margins.overvoltage_near_margin < 0:
        near_band_width = config.v_max_limit - config.v_near_high
        near_violation = -margins.overvoltage_near_margin
        s_v_over_near = (near_violation / near_band_width) ** p if near_band_width > 0 else 0.0
    else:
        s_v_over_near = 0.0
    
    # Near line overload: in [thermal_near_limit, line_loading_limit] band
    if margins.line_margin >= 0 and margins.line_near_margin < 0:
        near_band_width = config.line_loading_limit - config.thermal_near_limit
        near_violation = -margins.line_near_margin
        s_line_near = (near_violation / near_band_width) ** p if near_band_width > 0 else 0.0
    else:
        s_line_near = 0.0
    
    # Near trafo overload
    if margins.trafo_margin >= 0 and margins.trafo_near_margin < 0:
        near_band_width = config.trafo_loading_limit - config.thermal_near_limit
        near_violation = -margins.trafo_near_margin
        s_trafo_near = (near_violation / near_band_width) ** p if near_band_width > 0 else 0.0
    else:
        s_trafo_near = 0.0
    
    # Nonconvergence
    s_nonconv = 0.0 if converged else config.nonconv_severity
    
    return TimestepSeverities(
        s_v_under=s_v_under,
        s_v_over=s_v_over,
        s_line=s_line,
        s_trafo=s_trafo,
        s_v_under_near=s_v_under_near,
        s_v_over_near=s_v_over_near,
        s_line_near=s_line_near,
        s_trafo_near=s_trafo_near,
        s_nonconv=s_nonconv,
    )


def classify_voltage_tier(v_min: float, v_max: float, config: StressConfig) -> VoltageTier:
    """
    Classify voltage into multi-band tier based on margin.
    
    Uses the WORST margin between undervoltage and overvoltage.
    Margin-based classification is physically interpretable:
    - SAFE-1: Large headroom (margin >= 5%)
    - SAFE-2: Medium headroom (3-5%)
    - SAFE-3: Small headroom (0-3%)
    - NEAR-1/2/3: In near band (pre-violation)
    - VIOL-1/2/3: Limit exceeded (by increasing amounts)
    """
    # Compute both margins
    m_under = v_min - config.v_min_limit  # positive = safe
    m_over = config.v_max_limit - v_max   # positive = safe
    
    # Use worst margin for classification
    margin = min(m_under, m_over)
    
    # Classify by margin
    if margin >= config.v_margin_safe_1:
        return VoltageTier.SAFE_1
    elif margin >= config.v_margin_safe_2:
        return VoltageTier.SAFE_2
    elif margin >= config.v_margin_safe_3:
        return VoltageTier.SAFE_3
    elif margin >= config.v_margin_near_1:
        return VoltageTier.NEAR_1
    elif margin >= config.v_margin_near_2:
        return VoltageTier.NEAR_2
    elif margin >= config.v_margin_near_3:
        return VoltageTier.NEAR_3
    elif margin >= config.v_margin_viol_1:
        return VoltageTier.VIOLATION_1
    elif margin >= config.v_margin_viol_2:
        return VoltageTier.VIOLATION_2
    else:
        return VoltageTier.VIOLATION_3


def classify_thermal_tier(loading_max: float, config: StressConfig) -> ThermalTier:
    """
    Classify thermal loading into multi-band tier based on margin.
    
    Margin = limit - loading (positive = safe)
    """
    margin = config.line_loading_limit - loading_max
    
    if margin >= config.thermal_margin_safe_1:
        return ThermalTier.SAFE_1
    elif margin >= config.thermal_margin_safe_2:
        return ThermalTier.SAFE_2
    elif margin >= config.thermal_margin_safe_3:
        return ThermalTier.SAFE_3
    elif margin >= config.thermal_margin_near_1:
        return ThermalTier.NEAR_1
    elif margin >= config.thermal_margin_near_2:
        return ThermalTier.NEAR_2
    elif margin >= config.thermal_margin_near_3:
        return ThermalTier.NEAR_3
    elif margin >= config.thermal_margin_viol_1:
        return ThermalTier.VIOLATION_1
    elif margin >= config.thermal_margin_viol_2:
        return ThermalTier.VIOLATION_2
    else:
        return ThermalTier.VIOLATION_3


def classify_overall_tier(
    voltage_tier: VoltageTier,
    line_tier: ThermalTier,
    trafo_tier: ThermalTier,
    converged: bool
) -> OverallTier:
    """
    Compute overall tier as WORST of all component tiers.
    
    This ensures a scenario with bad voltage cannot be called "safe"
    just because thermal is okay.
    """
    if not converged:
        return OverallTier.INFEASIBLE
    
    # Check for any violation
    voltage_violation = voltage_tier.value.startswith("violation")
    line_violation = line_tier.value.startswith("violation")
    trafo_violation = trafo_tier.value.startswith("violation")
    
    if voltage_violation or line_violation or trafo_violation:
        return OverallTier.VIOLATION
    
    # Check for any near
    voltage_near = voltage_tier.value.startswith("near")
    line_near = line_tier.value.startswith("near")
    trafo_near = trafo_tier.value.startswith("near")
    
    if voltage_near or line_near or trafo_near:
        return OverallTier.NEAR
    
    return OverallTier.SAFE


def compute_timestep_stress(
    v_min: float,
    v_max: float,
    line_loading_max: float,
    trafo_loading_max: float,
    converged: bool,
    timestep: int,
    config: StressConfig
) -> TimestepMetrics:
    """
    Compute complete stress metrics for a single timestep.
    """
    margins = compute_margins(v_min, v_max, line_loading_max, trafo_loading_max, config)
    severities = compute_severities(margins, converged, config)
    stress_score = severities.total(config)
    
    voltage_tier = classify_voltage_tier(v_min, v_max, config)
    line_tier = classify_thermal_tier(line_loading_max, config)
    trafo_tier = classify_thermal_tier(trafo_loading_max, config)
    overall_tier = classify_overall_tier(voltage_tier, line_tier, trafo_tier, converged)
    
    return TimestepMetrics(
        timestep=timestep,
        converged=converged,
        v_min=v_min,
        v_max=v_max,
        line_loading_max=line_loading_max,
        trafo_loading_max=trafo_loading_max,
        margins=margins,
        severities=severities,
        stress_score=stress_score,
        voltage_tier=voltage_tier,
        line_tier=line_tier,
        trafo_tier=trafo_tier,
        overall_tier=overall_tier,
    )


def aggregate_scenario_stress(
    timestep_metrics: List[TimestepMetrics],
    scenario_id: str,
    ev_energy_mwh: float = 0.0,
    peak_ev_mw: float = 0.0,
    # Dashboard support - optional per-element arrays (computed in PhysicsRunnerV2)
    bus_vmin_over_horizon: Optional[List[float]] = None,
    line_loading_max_over_horizon: Optional[List[float]] = None,
    trafo_loading_max_over_horizon: Optional[List[float]] = None,
    bus_order: Optional[List[int]] = None,
    line_order: Optional[List[int]] = None,
    trafo_order: Optional[List[int]] = None,
) -> ScenarioStressResult:
    """
    Aggregate timestep metrics into scenario-level results.
    
    Uses MAX for primary stress (conservative - worst case matters).
    Uses MEAN only for secondary reporting.
    Uses WORST tier across all timesteps.
    
    Optional dashboard arrays can be passed in for per-element visualization.
    """
    if not timestep_metrics:
        return ScenarioStressResult(
            scenario_id=scenario_id,
            total_steps=0,
            converged_steps=0,
        )
    
    n = len(timestep_metrics)
    converged_count = sum(1 for m in timestep_metrics if m.converged)
    
    # Extract traces
    v_min_trace = [m.v_min for m in timestep_metrics]
    v_max_trace = [m.v_max for m in timestep_metrics]
    line_trace = [m.line_loading_max for m in timestep_metrics]
    trafo_trace = [m.trafo_loading_max for m in timestep_metrics]
    stress_trace = [m.stress_score for m in timestep_metrics]
    
    margin_v_under = [m.margins.undervoltage_margin for m in timestep_metrics]
    margin_v_over = [m.margins.overvoltage_margin for m in timestep_metrics]
    margin_line = [m.margins.line_margin for m in timestep_metrics]
    margin_trafo = [m.margins.trafo_margin for m in timestep_metrics]
    
    # Severity traces
    severity_v_under = [m.severities.s_v_under for m in timestep_metrics]
    severity_v_over = [m.severities.s_v_over for m in timestep_metrics]
    severity_line = [m.severities.s_line for m in timestep_metrics]
    severity_trafo = [m.severities.s_trafo for m in timestep_metrics]
    
    # Aggregate statistics (conservative)
    v_min_overall = min(v_min_trace)
    v_max_overall = max(v_max_trace)
    line_max = max(line_trace)
    trafo_max = max(trafo_trace)
    
    stress_max = max(stress_trace)
    stress_mean = sum(stress_trace) / n
    
    # Find worst timestep (where stress peaks)
    worst_timestep = stress_trace.index(stress_max)
    
    # Worst margins (most negative = worst)
    worst_margin_v_under = min(margin_v_under)
    worst_margin_v_over = min(margin_v_over)
    worst_margin_line = min(margin_line)
    worst_margin_trafo = min(margin_trafo)
    
    # Max severities
    max_severity_v_under = max(severity_v_under)
    max_severity_v_over = max(severity_v_over)
    max_severity_line = max(severity_line)
    max_severity_trafo = max(severity_trafo)
    
    # Find worst tiers (updated for margin-based naming)
    tier_order_voltage = [
        "safe-1", "safe-2", "safe-3",
        "near-1", "near-2", "near-3",
        "violation-1", "violation-2", "violation-3"
    ]
    tier_order_thermal = [
        "safe-1", "safe-2", "safe-3",
        "near-1", "near-2", "near-3",
        "violation-1", "violation-2", "violation-3"
    ]
    tier_order_overall = ["safe", "near", "violation", "infeasible"]
    
    def worst_tier(tiers, order):
        indices = [order.index(t) if t in order else len(order)-1 for t in tiers]
        return order[max(indices)]
    
    voltage_tiers = [m.voltage_tier.value for m in timestep_metrics]
    line_tiers = [m.line_tier.value for m in timestep_metrics]
    trafo_tiers = [m.trafo_tier.value for m in timestep_metrics]
    overall_tiers = [m.overall_tier.value for m in timestep_metrics]
    
    # Combine line and trafo for thermal tier
    thermal_tier = worst_tier(line_tiers + trafo_tiers, tier_order_thermal)
    
    # Compute worst element IDs from per-element arrays if provided
    worst_bus_id = None
    worst_line_id = None
    worst_trafo_id = None
    
    if bus_vmin_over_horizon and bus_order and len(bus_vmin_over_horizon) > 0:
        min_v_idx = int(np.argmin(bus_vmin_over_horizon))
        worst_bus_id = bus_order[min_v_idx] if min_v_idx < len(bus_order) else None
    
    if line_loading_max_over_horizon and line_order and len(line_loading_max_over_horizon) > 0:
        max_l_idx = int(np.argmax(line_loading_max_over_horizon))
        worst_line_id = line_order[max_l_idx] if max_l_idx < len(line_order) else None
    
    if trafo_loading_max_over_horizon and trafo_order and len(trafo_loading_max_over_horizon) > 0:
        max_t_idx = int(np.argmax(trafo_loading_max_over_horizon))
        worst_trafo_id = trafo_order[max_t_idx] if max_t_idx < len(trafo_order) else None
    
    # =========================================================================
    # Compute health percentages from per-element arrays
    # =========================================================================
    # Default values
    buses_safe_pct, buses_near_pct, buses_violation_pct = 100.0, 0.0, 0.0
    lines_safe_pct, lines_violation_pct = 100.0, 0.0
    trafos_safe_pct, trafos_violation_pct = 100.0, 0.0
    n_buses_violation, n_lines_violation, n_trafos_violation = 0, 0, 0
    
    # Bus health: classify by voltage thresholds
    if bus_vmin_over_horizon and len(bus_vmin_over_horizon) > 0:
        n_buses = len(bus_vmin_over_horizon)
        # Thresholds from StressConfig (using defaults)
        v_min_limit = 0.95  # violation threshold
        v_near_low = 0.97   # near threshold
        
        n_violation = sum(1 for v in bus_vmin_over_horizon if v < v_min_limit)
        n_near = sum(1 for v in bus_vmin_over_horizon if v_min_limit <= v < v_near_low)
        n_safe = n_buses - n_violation - n_near
        
        buses_safe_pct = (n_safe / n_buses) * 100 if n_buses > 0 else 100.0
        buses_near_pct = (n_near / n_buses) * 100 if n_buses > 0 else 0.0
        buses_violation_pct = (n_violation / n_buses) * 100 if n_buses > 0 else 0.0
        n_buses_violation = n_violation
    
    # Line health: classify by loading thresholds
    if line_loading_max_over_horizon and len(line_loading_max_over_horizon) > 0:
        n_lines = len(line_loading_max_over_horizon)
        loading_limit = 100.0  # violation threshold
        
        n_violation = sum(1 for l in line_loading_max_over_horizon if l >= loading_limit)
        n_safe = n_lines - n_violation
        
        lines_safe_pct = (n_safe / n_lines) * 100 if n_lines > 0 else 100.0
        lines_violation_pct = (n_violation / n_lines) * 100 if n_lines > 0 else 0.0
        n_lines_violation = n_violation
    
    # Trafo health: classify by loading thresholds
    if trafo_loading_max_over_horizon and len(trafo_loading_max_over_horizon) > 0:
        n_trafos = len(trafo_loading_max_over_horizon)
        loading_limit = 100.0  # violation threshold
        
        n_violation = sum(1 for t in trafo_loading_max_over_horizon if t >= loading_limit)
        n_safe = n_trafos - n_violation
        
        trafos_safe_pct = (n_safe / n_trafos) * 100 if n_trafos > 0 else 100.0
        trafos_violation_pct = (n_violation / n_trafos) * 100 if n_trafos > 0 else 0.0
        n_trafos_violation = n_violation
    
    return ScenarioStressResult(
        scenario_id=scenario_id,
        total_steps=n,
        converged_steps=converged_count,
        timestep_metrics=timestep_metrics,
        v_min_trace=v_min_trace,
        v_max_trace=v_max_trace,
        line_loading_trace=line_trace,
        trafo_loading_trace=trafo_trace,
        stress_trace=stress_trace,
        margin_v_under_trace=margin_v_under,
        margin_v_over_trace=margin_v_over,
        margin_line_trace=margin_line,
        margin_trafo_trace=margin_trafo,
        v_min_overall=v_min_overall,
        v_max_overall=v_max_overall,
        max_line_loading=line_max,
        max_trafo_loading=trafo_max,
        stress_max=stress_max,
        stress_mean=stress_mean,
        worst_margin_v_under=worst_margin_v_under,
        worst_margin_v_over=worst_margin_v_over,
        worst_margin_line=worst_margin_line,
        worst_margin_trafo=worst_margin_trafo,
        max_severity_v_under=max_severity_v_under,
        max_severity_v_over=max_severity_v_over,
        max_severity_line=max_severity_line,
        max_severity_trafo=max_severity_trafo,
        voltage_tier=worst_tier(voltage_tiers, tier_order_voltage),
        thermal_tier=thermal_tier,
        overall_tier=worst_tier(overall_tiers, tier_order_overall),
        ev_energy_mwh=ev_energy_mwh,
        peak_ev_mw=peak_ev_mw,
        # Dashboard arrays
        bus_vmin_over_horizon=bus_vmin_over_horizon or [],
        line_loading_max_over_horizon=line_loading_max_over_horizon or [],
        trafo_loading_max_over_horizon=trafo_loading_max_over_horizon or [],
        bus_order=bus_order or [],
        line_order=line_order or [],
        trafo_order=trafo_order or [],
        worst_bus_id=worst_bus_id,
        worst_line_id=worst_line_id,
        worst_trafo_id=worst_trafo_id,
        worst_timestep=worst_timestep,
        # Health percentages
        buses_safe_pct=buses_safe_pct,
        buses_near_pct=buses_near_pct,
        buses_violation_pct=buses_violation_pct,
        lines_safe_pct=lines_safe_pct,
        lines_violation_pct=lines_violation_pct,
        trafos_safe_pct=trafos_safe_pct,
        trafos_violation_pct=trafos_violation_pct,
        n_buses_violation=n_buses_violation,
        n_lines_violation=n_lines_violation,
        n_trafos_violation=n_trafos_violation,
    )


# Convenience function for quick evaluation
def quick_stress_check(
    v_min: float,
    line_loading: float,
    trafo_loading: float,
    config: Optional[StressConfig] = None
) -> Tuple[float, str]:
    """
    Quick stress evaluation for a single measurement.
    
    Returns (stress_score, tier_label).
    """
    if config is None:
        config = StressConfig()
    
    metrics = compute_timestep_stress(
        v_min=v_min,
        v_max=1.0,  # Assume no overvoltage
        line_loading_max=line_loading,
        trafo_loading_max=trafo_loading,
        converged=True,
        timestep=0,
        config=config,
    )
    
    return metrics.stress_score, metrics.overall_tier.value


if __name__ == "__main__":
    # Demo/test
    config = StressConfig()
    
    print("="*60)
    print("Stress Score System Demo")
    print("="*60)
    
    test_cases = [
        {"name": "Safe", "v_min": 0.98, "line": 80, "trafo": 70},
        {"name": "Near limit", "v_min": 0.96, "line": 95, "trafo": 85},
        {"name": "Small violation", "v_min": 0.94, "line": 105, "trafo": 90},
        {"name": "Moderate violation", "v_min": 0.90, "line": 115, "trafo": 100},
        {"name": "Severe violation", "v_min": 0.85, "line": 140, "trafo": 120},
    ]
    
    print(f"\n{'Case':<20} {'V_min':<8} {'Line%':<8} {'Trafo%':<8} {'Stress':<10} {'Tier':<15}")
    print("-"*70)
    
    for tc in test_cases:
        stress, tier = quick_stress_check(tc['v_min'], tc['line'], tc['trafo'], config)
        print(f"{tc['name']:<20} {tc['v_min']:<8.2f} {tc['line']:<8.0f} {tc['trafo']:<8.0f} {stress:<10.2f} {tier:<15}")
