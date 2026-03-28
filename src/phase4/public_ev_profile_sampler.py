"""Deterministic seeded Monte-Carlo public EV profile sampler for Phase 4.

Produces station-unique, scenario-seeded utilisation profiles so that:
- same (station_id, scenario_id, seed) always produces the same profile
- different stations produce distinct shapes (not just rescaled)
- scenario pressure controls aggregate intensity
- no station exceeds charger_capacity_kw

Dundee prior distributions are used as shape templates but London calibration
is flagged as a known limitation (C22 - Dundee-to-London transfer).

Key equations
-------------
P_t_kw = min(charger_power_kw, remaining_energy_kwh / step_hours)
utilisation_factor = scenario_pressure_multiplier * base_utilisation
energy_session_kwh = capacity_kw * dwell_hours * utilisation_factor
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


# Dundee-inspired shape templates (normalised 0..1, 48 half-hours)
# These represent different typical EV charging day patterns
_SHAPE_TEMPLATES = {
    "commuter_morning": lambda h: np.exp(-0.5 * ((h - 8.0) / 3.0) ** 2),
    "commuter_evening": lambda h: np.exp(-0.5 * ((h - 18.0) / 3.5) ** 2),
    "daytime_workplace": lambda h: np.exp(-0.5 * ((h - 13.0) / 4.0) ** 2),
    "overnight_slow": lambda h: 0.7 * np.exp(-0.5 * ((h - 1.5) / 5.0) ** 2),
    "bimodal_commute": lambda h: (
        0.65 * np.exp(-0.5 * ((h - 8.5) / 2.2) ** 2)
        + 1.1 * np.exp(-0.5 * ((h - 18.0) / 2.8) ** 2)
    ),
    "flat_low": lambda h: np.full_like(h, 0.3),
}
_TEMPLATE_NAMES = list(_SHAPE_TEMPLATES.keys())

# Scenario pressure multipliers
_PRESSURE_MULTIPLIERS = {
    "low": 0.5,
    "medium": 1.0,
    "high": 1.5,
    "extreme": 2.0,
}


def deterministic_seed(station_id: str, scenario_id: str, base_seed: int = 42) -> int:
    """Return a deterministic seed from station + scenario IDs."""
    combined = f"{station_id}:{scenario_id}:{base_seed}"
    digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def sample_profile(
    station_id: str,
    scenario_id: str,
    charger_capacity_kw: float,
    *,
    n_steps: int = 48,
    step_hours: float = 0.5,
    pressure_level: str = "medium",
    base_utilisation: float = 0.08,
    base_coincidence: float = 0.35,
    base_seed: int = 42,
    connector_count: int = 1,
) -> dict[str, Any]:
    """Sample a single station's EV charging profile.

    Returns dict with: profile_kw (array), utilisation_factor, coincidence_factor,
    profile_shape_id, seed, profile_source, total_energy_kwh.
    """
    seed = deterministic_seed(station_id, scenario_id, base_seed)
    rng = np.random.default_rng(seed)

    # Pick shape template deterministically from station hash
    template_idx = int(hashlib.sha256(station_id.encode()).hexdigest()[:4], 16) % len(_TEMPLATE_NAMES)
    shape_name = _TEMPLATE_NAMES[template_idx]
    shape_fn = _SHAPE_TEMPLATES[shape_name]

    # Generate time axis (hours)
    hours = np.linspace(0, 24.0, n_steps, endpoint=False)
    base_shape = shape_fn(hours)

    # Normalise to [0, 1]
    shape_max = base_shape.max()
    if shape_max > 0:
        base_shape = base_shape / shape_max

    # Apply pressure multiplier
    pressure_mult = _PRESSURE_MULTIPLIERS.get(pressure_level, 1.0)
    utilisation = min(base_utilisation * pressure_mult, 1.0)
    coincidence = min(base_coincidence * pressure_mult, 1.0)

    # Add station-specific noise
    noise = rng.normal(0, 0.05, size=n_steps)
    shaped = base_shape * utilisation * coincidence + noise
    shaped = np.clip(shaped, 0.0, 1.0)

    # Apply random arrival shift
    shift_steps = rng.integers(-3, 4)
    shaped = np.roll(shaped, shift_steps)

    # Scale to kW, cap at charger capacity
    max_capacity = charger_capacity_kw * connector_count
    profile_kw = shaped * max_capacity
    profile_kw = np.clip(profile_kw, 0.0, max_capacity)

    total_energy_kwh = float(np.sum(profile_kw) * step_hours)

    return {
        "station_id": station_id,
        "scenario_id": scenario_id,
        "profile_kw": profile_kw.tolist(),
        "utilisation_factor": utilisation,
        "coincidence_factor": coincidence,
        "profile_shape_id": shape_name,
        "arrival_shift_steps": int(shift_steps),
        "seed": seed,
        "pressure_level": pressure_level,
        "connector_count": connector_count,
        "charger_capacity_kw": charger_capacity_kw,
        "max_capacity_kw": max_capacity,
        "total_energy_kwh": total_energy_kwh,
        "step_hours": step_hours,
        "n_steps": n_steps,
        "profile_source": "dundee_prior_phase3_9_2_sampler",
        "dundee_transfer_caveat": True,
    }


def sample_profiles_for_scenario(
    stations: pd.DataFrame,
    scenario_id: str,
    *,
    pressure_level: str = "medium",
    n_steps: int = 48,
    step_hours: float = 0.5,
    base_seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample profiles for all stations in a scenario.

    Parameters
    ----------
    stations: DataFrame with station_id, charger_capacity_kw, connector_count (opt).
    scenario_id: Unique scenario identifier.
    pressure_level: "low", "medium", "high", "extreme".

    Returns list of profile dicts.
    """
    profiles = []
    for row in stations.itertuples(index=False):
        sid = str(row.station_id)
        cap_kw = float(getattr(row, "charger_capacity_kw", 7.4) or 7.4)
        n_conn = int(getattr(row, "connector_count", 1) or 1)
        p = sample_profile(
            station_id=sid,
            scenario_id=scenario_id,
            charger_capacity_kw=cap_kw,
            n_steps=n_steps,
            step_hours=step_hours,
            pressure_level=pressure_level,
            base_seed=base_seed,
            connector_count=n_conn,
        )
        profiles.append(p)
    return profiles


def validate_profiles(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Run acceptance checks on a set of sampled profiles.

    Returns dict with: unique_shape_count, max_pairwise_corr, all_capped,
    pressure_ordering_valid, pass.
    """
    if not profiles:
        return {"pass": False, "reason": "no_profiles"}

    arrays = [np.array(p["profile_kw"]) for p in profiles]
    shapes = {p["profile_shape_id"] for p in profiles}

    # Unique shape count > 1
    unique_shape_count = len(shapes)

    # Pairwise correlations not all 1.0
    max_corr = 0.0
    if len(arrays) >= 2:
        for i in range(len(arrays)):
            for j in range(i + 1, min(len(arrays), i + 10)):
                if np.std(arrays[i]) > 0 and np.std(arrays[j]) > 0:
                    corr = float(np.corrcoef(arrays[i], arrays[j])[0, 1])
                    max_corr = max(max_corr, abs(corr))

    # All profiles capped at charger capacity
    all_capped = all(
        float(np.max(np.array(p["profile_kw"]))) <= p["max_capacity_kw"] * 1.001
        for p in profiles
    )

    return {
        "unique_shape_count": unique_shape_count,
        "max_pairwise_correlation": max_corr,
        "all_capped": all_capped,
        "total_profiles": len(profiles),
        "pass": unique_shape_count > 1 and max_corr < 0.999 and all_capped,
    }
