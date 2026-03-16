"""9-tier stress classification for LV distribution network power flow results.

Ported from Phase 1 EV Grid Advisory stress_score.py / physics_loop.py,
adapted for UKPN London LV (PyLoVo v3 service-enriched) topology.

Tiers:
  Voltage:  safe-1/2/3, near-1/2/3, violation-1/2/3
  Thermal:  safe-1/2/3, near-1/2/3, violation-1/2/3
  Overall:  safe, near, violation, infeasible

UK LV statutory context:
  Nominal 230/400 V, +10% / -6% → 216.2 V – 253 V (0.94 – 1.10 pu)
  Operational training uses stricter 0.95 – 1.05 advisory limits by default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any


class OverallTier(str, Enum):
    SAFE = "safe"
    NEAR = "near"
    VIOLATION = "violation"
    INFEASIBLE = "infeasible"


class VoltageTier(str, Enum):
    SAFE_1 = "safe-1"
    SAFE_2 = "safe-2"
    SAFE_3 = "safe-3"
    NEAR_1 = "near-1"
    NEAR_2 = "near-2"
    NEAR_3 = "near-3"
    VIOLATION_1 = "violation-1"
    VIOLATION_2 = "violation-2"
    VIOLATION_3 = "violation-3"


class ThermalTier(str, Enum):
    SAFE_1 = "safe-1"
    SAFE_2 = "safe-2"
    SAFE_3 = "safe-3"
    NEAR_1 = "near-1"
    NEAR_2 = "near-2"
    NEAR_3 = "near-3"
    VIOLATION_1 = "violation-1"
    VIOLATION_2 = "violation-2"
    VIOLATION_3 = "violation-3"


# Ordered severity ranking (lower index = less severe)
_OVERALL_RANK = {OverallTier.SAFE: 0, OverallTier.NEAR: 1, OverallTier.VIOLATION: 2, OverallTier.INFEASIBLE: 3}
_VOLTAGE_RANK = {t: i for i, t in enumerate(VoltageTier)}
_THERMAL_RANK = {t: i for i, t in enumerate(ThermalTier)}


@dataclass
class StressConfig:
    """Configurable stress thresholds for tier classification.

    Defaults are operational training limits (stricter than UK statutory).
    UK statutory: 0.94 – 1.10 pu (230V -6%/+10%).
    Operational: 0.95 – 1.05 pu advisory.
    """
    # Voltage limits (pu)
    v_min_limit: float = 0.95      # Below this = voltage violation
    v_max_limit: float = 1.05      # Above this = voltage violation
    v_near_low: float = 0.97       # Below this (but above v_min) = voltage near
    v_near_high: float = 1.03      # Above this (but below v_max) = voltage near

    # Thermal limits (percent loading)
    line_loading_limit: float = 100.0    # At or above = thermal violation
    trafo_loading_limit: float = 100.0   # At or above = thermal violation
    thermal_near_limit: float = 90.0     # At or above = thermal near

    # Subtier resolution steps
    delta_v: float = 0.01          # Voltage step for subtier boundaries
    delta_line: float = 5.0        # Line loading step for subtier boundaries
    delta_trafo: float = 5.0       # Trafo loading step for subtier boundaries

    # Severity scoring
    severity_exponent: float = 1.0
    nonconv_severity: float = 50.0  # Score assigned to non-converged PF

    # UK statutory context (metadata only, not used for classification)
    statutory_v_min_pu: float = 0.94
    statutory_v_max_pu: float = 1.10
    statutory_note: str = "UK LV nominal 230/400 V, +10%/-6%. Training uses stricter advisory limits."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Default config singleton
DEFAULT_CONFIG = StressConfig()


def compute_margins(
    v_min: float | None,
    v_max: float | None,
    line_loading_max: float | None,
    trafo_loading_max: float | None,
    config: StressConfig | None = None,
) -> dict[str, float]:
    """Compute operational margins from PF results."""
    c = config or DEFAULT_CONFIG
    _v_min = float(v_min) if v_min is not None and math.isfinite(float(v_min)) else float("nan")
    _v_max = float(v_max) if v_max is not None and math.isfinite(float(v_max)) else float("nan")
    _line = float(line_loading_max) if line_loading_max is not None and math.isfinite(float(line_loading_max)) else float("nan")
    _trafo = float(trafo_loading_max) if trafo_loading_max is not None and math.isfinite(float(trafo_loading_max)) else float("nan")

    return {
        "margin_v_under": _v_min - c.v_min_limit if math.isfinite(_v_min) else float("nan"),
        "margin_v_over": c.v_max_limit - _v_max if math.isfinite(_v_max) else float("nan"),
        "margin_line": c.line_loading_limit - _line if math.isfinite(_line) else float("nan"),
        "margin_trafo": c.trafo_loading_limit - _trafo if math.isfinite(_trafo) else float("nan"),
        "v_min": _v_min,
        "v_max": _v_max,
        "line_loading_max": _line,
        "trafo_loading_max": _trafo,
    }


def classify_voltage_tier(
    v_min: float | None,
    v_max: float | None,
    config: StressConfig | None = None,
) -> VoltageTier:
    """Classify voltage into 9-tier subtier."""
    c = config or DEFAULT_CONFIG
    _v_min = float(v_min) if v_min is not None and math.isfinite(float(v_min)) else float("nan")
    _v_max = float(v_max) if v_max is not None and math.isfinite(float(v_max)) else float("nan")

    if not math.isfinite(_v_min) or not math.isfinite(_v_max):
        return VoltageTier.VIOLATION_3

    # Check overvoltage (symmetric logic)
    over_violation = _v_max > c.v_max_limit
    under_violation = _v_min < c.v_min_limit

    if under_violation or over_violation:
        # Determine severity by worst margin
        under_margin = c.v_min_limit - _v_min if under_violation else 0.0
        over_margin = _v_max - c.v_max_limit if over_violation else 0.0
        worst = max(under_margin, over_margin)
        if worst <= c.delta_v:
            return VoltageTier.VIOLATION_1
        elif worst <= 2 * c.delta_v:
            return VoltageTier.VIOLATION_2
        else:
            return VoltageTier.VIOLATION_3

    # Check near condition
    under_near = _v_min < c.v_near_low
    over_near = _v_max > c.v_near_high

    if under_near or over_near:
        under_margin = c.v_near_low - _v_min if under_near else 0.0
        over_margin = _v_max - c.v_near_high if over_near else 0.0
        worst = max(under_margin, over_margin)
        if worst <= c.delta_v:
            return VoltageTier.NEAR_1
        elif worst <= 2 * c.delta_v:
            return VoltageTier.NEAR_2
        else:
            return VoltageTier.NEAR_3

    # Safe — subtier by remaining margin
    margin_to_near = min(_v_min - c.v_near_low, c.v_near_high - _v_max)
    if margin_to_near >= 2 * c.delta_v:
        return VoltageTier.SAFE_1
    elif margin_to_near >= c.delta_v:
        return VoltageTier.SAFE_2
    else:
        return VoltageTier.SAFE_3


def classify_thermal_tier(
    line_loading_max: float | None,
    trafo_loading_max: float | None,
    config: StressConfig | None = None,
) -> ThermalTier:
    """Classify thermal loading into 9-tier subtier."""
    c = config or DEFAULT_CONFIG
    _line = float(line_loading_max) if line_loading_max is not None and math.isfinite(float(line_loading_max)) else 0.0
    _trafo = float(trafo_loading_max) if trafo_loading_max is not None and math.isfinite(float(trafo_loading_max)) else 0.0
    worst = max(_line, _trafo)

    if worst >= c.line_loading_limit:
        excess = worst - c.line_loading_limit
        if excess <= c.delta_line:
            return ThermalTier.VIOLATION_1
        elif excess <= 2 * c.delta_line:
            return ThermalTier.VIOLATION_2
        else:
            return ThermalTier.VIOLATION_3

    if worst >= c.thermal_near_limit:
        excess = worst - c.thermal_near_limit
        range_to_viol = c.line_loading_limit - c.thermal_near_limit
        if range_to_viol > 0:
            frac = excess / range_to_viol
        else:
            frac = 1.0
        if frac <= 0.33:
            return ThermalTier.NEAR_1
        elif frac <= 0.67:
            return ThermalTier.NEAR_2
        else:
            return ThermalTier.NEAR_3

    margin = c.thermal_near_limit - worst
    if margin >= 2 * c.delta_line:
        return ThermalTier.SAFE_1
    elif margin >= c.delta_line:
        return ThermalTier.SAFE_2
    else:
        return ThermalTier.SAFE_3


def classify_overall_tier(voltage_tier: VoltageTier, thermal_tier: ThermalTier) -> OverallTier:
    """Combine voltage and thermal tiers into overall classification."""
    v_rank = _VOLTAGE_RANK[voltage_tier]
    t_rank = _THERMAL_RANK[thermal_tier]
    worst = max(v_rank, t_rank)
    if worst <= 2:  # safe-1/2/3
        return OverallTier.SAFE
    elif worst <= 5:  # near-1/2/3
        return OverallTier.NEAR
    else:  # violation-1/2/3
        return OverallTier.VIOLATION


def compute_stress_score(margins: dict[str, float], config: StressConfig | None = None) -> float:
    """Compute continuous stress score from margins. Higher = worse."""
    c = config or DEFAULT_CONFIG
    components = []

    mv_under = margins.get("margin_v_under", float("nan"))
    if math.isfinite(mv_under):
        if mv_under < 0:
            components.append((abs(mv_under) / c.delta_v) ** c.severity_exponent * 10.0)
        elif mv_under < (c.v_near_low - c.v_min_limit):
            components.append(max(0.0, 1.0 - mv_under / max(c.v_near_low - c.v_min_limit, 0.001)) * 5.0)

    mv_over = margins.get("margin_v_over", float("nan"))
    if math.isfinite(mv_over):
        if mv_over < 0:
            components.append((abs(mv_over) / c.delta_v) ** c.severity_exponent * 10.0)
        elif mv_over < (c.v_max_limit - c.v_near_high):
            components.append(max(0.0, 1.0 - mv_over / max(c.v_max_limit - c.v_near_high, 0.001)) * 5.0)

    ml = margins.get("margin_line", float("nan"))
    if math.isfinite(ml):
        if ml < 0:
            components.append((abs(ml) / c.delta_line) ** c.severity_exponent * 10.0)
        elif ml < (c.line_loading_limit - c.thermal_near_limit):
            components.append(max(0.0, 1.0 - ml / max(c.line_loading_limit - c.thermal_near_limit, 0.001)) * 5.0)

    mt = margins.get("margin_trafo", float("nan"))
    if math.isfinite(mt):
        if mt < 0:
            components.append((abs(mt) / c.delta_trafo) ** c.severity_exponent * 10.0)
        elif mt < (c.trafo_loading_limit - c.thermal_near_limit):
            components.append(max(0.0, 1.0 - mt / max(c.trafo_loading_limit - c.thermal_near_limit, 0.001)) * 5.0)

    return float(max(components)) if components else 0.0


def compute_timestep_stress(
    v_min: float | None,
    v_max: float | None,
    line_loading_max: float | None,
    trafo_loading_max: float | None,
    converged: bool = True,
    config: StressConfig | None = None,
) -> dict[str, Any]:
    """Full stress computation for a single PF timestep."""
    c = config or DEFAULT_CONFIG

    if not converged:
        return {
            "converged": False,
            "voltage_tier": VoltageTier.VIOLATION_3.value,
            "line_tier": ThermalTier.VIOLATION_3.value,
            "trafo_tier": ThermalTier.VIOLATION_3.value,
            "overall_tier": OverallTier.INFEASIBLE.value,
            "primary_class": "INFEASIBLE",
            "stress_score": c.nonconv_severity,
            "margin_v_under": float("nan"),
            "margin_v_over": float("nan"),
            "margin_line": float("nan"),
            "margin_trafo": float("nan"),
            "v_min": None,
            "v_max": None,
            "line_loading_max": None,
            "trafo_loading_max": None,
        }

    margins = compute_margins(v_min, v_max, line_loading_max, trafo_loading_max, c)
    vt = classify_voltage_tier(v_min, v_max, c)
    lt = classify_thermal_tier(line_loading_max, None, c)
    tt = classify_thermal_tier(None, trafo_loading_max, c)
    # For thermal, use worst of line and trafo
    combined_thermal = lt if _THERMAL_RANK[lt] >= _THERMAL_RANK[tt] else tt
    ot = classify_overall_tier(vt, combined_thermal)
    score = compute_stress_score(margins, c)

    return {
        "converged": True,
        "voltage_tier": vt.value,
        "line_tier": lt.value,
        "trafo_tier": tt.value,
        "overall_tier": ot.value,
        "primary_class": ot.value.upper(),
        "stress_score": round(score, 6),
        **{k: round(v, 6) if math.isfinite(v) else None for k, v in margins.items()},
    }


def aggregate_scenario_stress(timestep_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multiple timestep results into worst-case scenario stress."""
    if not timestep_results:
        return compute_timestep_stress(None, None, None, None, converged=False)

    worst_overall = OverallTier.SAFE
    worst_voltage = VoltageTier.SAFE_1
    worst_thermal_line = ThermalTier.SAFE_1
    worst_thermal_trafo = ThermalTier.SAFE_1
    max_score = 0.0
    worst_margins = {}
    any_nonconv = False

    for ts in timestep_results:
        if not ts.get("converged", False):
            any_nonconv = True
            continue

        ot = OverallTier(ts["overall_tier"])
        if _OVERALL_RANK[ot] > _OVERALL_RANK[worst_overall]:
            worst_overall = ot

        vt = VoltageTier(ts["voltage_tier"])
        if _VOLTAGE_RANK[vt] > _VOLTAGE_RANK[worst_voltage]:
            worst_voltage = vt

        lt = ThermalTier(ts["line_tier"])
        if _THERMAL_RANK[lt] > _THERMAL_RANK[worst_thermal_line]:
            worst_thermal_line = lt

        tt = ThermalTier(ts["trafo_tier"])
        if _THERMAL_RANK[tt] > _THERMAL_RANK[worst_thermal_trafo]:
            worst_thermal_trafo = tt

        score = float(ts.get("stress_score", 0.0))
        if score > max_score:
            max_score = score
            worst_margins = {
                "worst_margin_v_under": ts.get("margin_v_under"),
                "worst_margin_v_over": ts.get("margin_v_over"),
                "worst_margin_line": ts.get("margin_line"),
                "worst_margin_trafo": ts.get("margin_trafo"),
            }

    if any_nonconv and worst_overall == OverallTier.SAFE:
        worst_overall = OverallTier.INFEASIBLE

    return {
        "overall_tier": worst_overall.value,
        "primary_class": worst_overall.value.upper(),
        "voltage_tier": worst_voltage.value,
        "line_tier": worst_thermal_line.value,
        "trafo_tier": worst_thermal_trafo.value,
        "stress_max": round(max_score, 6),
        "any_nonconverged": any_nonconv,
        "timestep_count": len(timestep_results),
        **worst_margins,
    }


def primary_class_from_overall(tier: OverallTier) -> str:
    """Map OverallTier to primary_class string for backward compat."""
    return tier.value.upper()


def subtier_number(tier_value: str) -> int | None:
    """Extract subtier number from tier string like 'safe-2' -> 2."""
    if "-" in tier_value:
        try:
            return int(tier_value.split("-")[1])
        except (IndexError, ValueError):
            pass
    return None


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = StressConfig()
    print(f"Config: v_min_limit={cfg.v_min_limit}, v_near_low={cfg.v_near_low}")

    # Test safe
    r = compute_timestep_stress(1.00, 1.01, 50.0, 40.0, True, cfg)
    assert r["primary_class"] == "SAFE", f"Expected SAFE, got {r['primary_class']}"
    assert r["voltage_tier"] == "safe-1", f"Expected safe-1, got {r['voltage_tier']}"
    print(f"SAFE test: {r['overall_tier']} / {r['voltage_tier']} / score={r['stress_score']}")

    # Test near
    r = compute_timestep_stress(0.962, 1.01, 92.0, 40.0, True, cfg)
    assert r["primary_class"] == "NEAR", f"Expected NEAR, got {r['primary_class']}"
    print(f"NEAR test: {r['overall_tier']} / v={r['voltage_tier']} / line={r['line_tier']} / score={r['stress_score']}")

    # Test violation
    r = compute_timestep_stress(0.943, 1.01, 105.0, 40.0, True, cfg)
    assert r["primary_class"] == "VIOLATION", f"Expected VIOLATION, got {r['primary_class']}"
    print(f"VIOLATION test: {r['overall_tier']} / v={r['voltage_tier']} / line={r['line_tier']} / score={r['stress_score']}")

    # Test infeasible
    r = compute_timestep_stress(None, None, None, None, False, cfg)
    assert r["primary_class"] == "INFEASIBLE", f"Expected INFEASIBLE, got {r['primary_class']}"
    print(f"INFEASIBLE test: {r['overall_tier']} / score={r['stress_score']}")

    # Test aggregate
    ts = [
        compute_timestep_stress(1.00, 1.01, 50.0, 40.0, True, cfg),
        compute_timestep_stress(0.962, 1.01, 92.0, 40.0, True, cfg),
        compute_timestep_stress(0.943, 1.01, 60.0, 40.0, True, cfg),
    ]
    agg = aggregate_scenario_stress(ts)
    assert agg["primary_class"] == "VIOLATION", f"Expected VIOLATION, got {agg['primary_class']}"
    print(f"Aggregate: {agg['overall_tier']} / v={agg['voltage_tier']} / score={agg['stress_max']}")

    print("\nAll self-tests passed OK")
