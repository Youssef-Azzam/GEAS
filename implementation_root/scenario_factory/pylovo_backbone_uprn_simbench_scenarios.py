"""Scenario generation for the PyLoVo/UPRN/SimBench 5-area pilot."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from implementation_root.topology.phase3_9.pylovo_backbone_uprn_simbench_profiles import (
    PROFILE_SOURCE,
    ProfileConfig,
    assert_no_raw_simbench_magnitude_use,
    assign_profiles_to_terminals,
    build_base_load_timeseries,
    build_profile_library,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "topology"
    / "phase3_9"
    / "snapshot=pylovo_backbone_uprn_simbench_5area_001"
)
SCENARIO_ROOT = (
    REPO_ROOT
    / "implementation_root"
    / "scenario_factory"
    / "snapshot=pylovo_backbone_uprn_simbench_scenarios_5area_001"
)

ADMD_MODES = {
    "production_low": 0.45,
    "production_mid": 0.60,
    "production_high": 0.75,
    "stress_high": 1.00,
    "stress_extreme": 1.50,
}

DEFAULT_PRODUCTION_ADMD = ADMD_MODES["production_mid"]

EV_STATION_PROFILE_COLUMNS = [
    "secondary_area_id",
    "electrical_node_id",
    "station_id",
    "time_index",
    "p_kw",
    "q_kvar",
    "ev_profile_source",
    "synthetic_ev_session",
]

SCENARIO_FAMILIES = [
    {
        "scenario_family": "production_base_no_ev_low_admd",
        "admd_mode": "production_low",
        "base_multiplier": ADMD_MODES["production_low"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 0.0,
        "production_proxy": True,
        "stress_training": False,
        "synthetic_stress": False,
        "synthetic_ev_session": False,
        "sensitivity_only": True,
    },
    {
        "scenario_family": "production_base_no_ev",
        "admd_mode": "production_mid",
        "base_multiplier": 1.0,
        "ev_multiplier": 0.0,
        "production_proxy": True,
        "stress_training": False,
        "synthetic_stress": False,
        "synthetic_ev_session": False,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "production_base_no_ev_high_admd",
        "admd_mode": "production_high",
        "base_multiplier": ADMD_MODES["production_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 0.0,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": False,
        "sensitivity_only": True,
    },
    {
        "scenario_family": "production_current_public_ev_proxy",
        "admd_mode": "production_mid",
        "base_multiplier": 1.0,
        "ev_multiplier": 1.0,
        "production_proxy": True,
        "stress_training": False,
        "synthetic_stress": False,
        "synthetic_ev_session": False,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "production_low_public_ev",
        "admd_mode": "production_mid",
        "base_multiplier": 1.0,
        "ev_multiplier": 0.5,
        "production_proxy": True,
        "stress_training": False,
        "synthetic_stress": False,
        "synthetic_ev_session": False,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "production_medium_public_ev",
        "admd_mode": "production_mid",
        "base_multiplier": 1.0,
        "ev_multiplier": 1.5,
        "production_proxy": True,
        "stress_training": False,
        "synthetic_stress": False,
        "synthetic_ev_session": False,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "stress_near_target",
        "admd_mode": "stress_high",
        "base_multiplier": ADMD_MODES["stress_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 2.5,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "stress_violation_target",
        "admd_mode": "stress_high",
        "base_multiplier": ADMD_MODES["stress_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 5.0,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "stress_strong_violation_target",
        "admd_mode": "stress_extreme",
        "base_multiplier": ADMD_MODES["stress_extreme"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 8.0,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
    },
    {
        "scenario_family": "stress_infeasible_probe",
        "admd_mode": "stress_extreme",
        "base_multiplier": ADMD_MODES["stress_extreme"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 12.0,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
    },
]

PF_SURROGATE_V2_EXTRA_FAMILIES = [
    {
        "scenario_family": "boundary_safe_1_probe",
        "admd_mode": "production_mid",
        "base_multiplier": 1.05,
        "ev_multiplier": 0.75,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "safe",
        "target_subtier": "safe-1",
        "stress_ladder_step": 1,
        "synthetic_terminal_fraction": 0.12,
        "max_synthetic_terminals": 8,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "mixed_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": "safe",
    },
    {
        "scenario_family": "boundary_safe_2_probe",
        "admd_mode": "production_mid",
        "base_multiplier": 1.12,
        "ev_multiplier": 1.25,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "safe",
        "target_subtier": "safe-2",
        "stress_ladder_step": 2,
        "synthetic_terminal_fraction": 0.18,
        "max_synthetic_terminals": 10,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "mixed_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": "safe",
    },
    {
        "scenario_family": "boundary_safe_3_probe",
        "admd_mode": "stress_high",
        "base_multiplier": ADMD_MODES["stress_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 1.75,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "safe",
        "target_subtier": "safe-3",
        "stress_ladder_step": 3,
        "synthetic_terminal_fraction": 0.24,
        "max_synthetic_terminals": 12,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "mixed_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": "safe",
    },
    {
        "scenario_family": "boundary_near_1_target",
        "admd_mode": "stress_high",
        "base_multiplier": ADMD_MODES["stress_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 2.25,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "near",
        "target_subtier": "near-1",
        "stress_ladder_step": 4,
        "synthetic_terminal_fraction": 0.32,
        "max_synthetic_terminals": 14,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "mixed_service_terminals",
        "ev_profile_variant": "evening_broad",
        "stop_if_overall_tier_at_least": "near",
    },
    {
        "scenario_family": "boundary_near_2_target",
        "admd_mode": "stress_high",
        "base_multiplier": ADMD_MODES["stress_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 3.25,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "near",
        "target_subtier": "near-2",
        "stress_ladder_step": 5,
        "synthetic_terminal_fraction": 0.42,
        "max_synthetic_terminals": 18,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "mixed_service_terminals",
        "ev_profile_variant": "evening_broad",
        "stop_if_overall_tier_at_least": "near",
    },
    {
        "scenario_family": "boundary_near_3_target",
        "admd_mode": "stress_high",
        "base_multiplier": ADMD_MODES["stress_high"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 4.25,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "near",
        "target_subtier": "near-3",
        "stress_ladder_step": 6,
        "synthetic_terminal_fraction": 0.52,
        "max_synthetic_terminals": 22,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "mixed_service_terminals",
        "ev_profile_variant": "evening_broad",
        "stop_if_overall_tier_at_least": "near",
    },
    {
        "scenario_family": "boundary_violation_1_target",
        "admd_mode": "stress_extreme",
        "base_multiplier": ADMD_MODES["stress_extreme"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 5.50,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "violation",
        "target_subtier": "violation-1",
        "stress_ladder_step": 7,
        "synthetic_terminal_fraction": 0.62,
        "max_synthetic_terminals": 28,
        "synthetic_kw_per_terminal": 11.0,
        "synthetic_ev_selection_policy": "high_customer_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": "violation",
    },
    {
        "scenario_family": "boundary_violation_2_target",
        "admd_mode": "stress_extreme",
        "base_multiplier": ADMD_MODES["stress_extreme"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 7.25,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "violation",
        "target_subtier": "violation-2",
        "stress_ladder_step": 8,
        "synthetic_terminal_fraction": 0.72,
        "max_synthetic_terminals": 34,
        "synthetic_kw_per_terminal": 11.0,
        "synthetic_ev_selection_policy": "high_customer_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": "violation",
    },
    {
        "scenario_family": "boundary_violation_3_target",
        "admd_mode": "stress_extreme",
        "base_multiplier": ADMD_MODES["stress_extreme"] / DEFAULT_PRODUCTION_ADMD,
        "ev_multiplier": 9.50,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": True,
        "target_overall_tier": "violation",
        "target_subtier": "violation-3",
        "stress_ladder_step": 9,
        "synthetic_terminal_fraction": 0.85,
        "max_synthetic_terminals": 42,
        "synthetic_kw_per_terminal": 11.0,
        "synthetic_ev_selection_policy": "high_customer_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": "violation",
    },
    {
        "scenario_family": "stochastic_public_private_evening",
        "admd_mode": "production_mid",
        "base_multiplier": 1.05,
        "ev_multiplier": 2.20,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": False,
        "target_overall_tier": "unpredictable",
        "target_subtier": "stochastic",
        "stress_ladder_step": 0,
        "synthetic_terminal_fraction": 0.35,
        "max_synthetic_terminals": 24,
        "synthetic_kw_per_terminal": 7.4,
        "synthetic_ev_selection_policy": "random_service_terminals",
        "ev_profile_variant": "evening_peak",
        "stop_if_overall_tier_at_least": None,
    },
    {
        "scenario_family": "stochastic_daytime_destination",
        "admd_mode": "production_mid",
        "base_multiplier": 0.95,
        "ev_multiplier": 2.80,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": False,
        "target_overall_tier": "unpredictable",
        "target_subtier": "stochastic",
        "stress_ladder_step": 0,
        "synthetic_terminal_fraction": 0.28,
        "max_synthetic_terminals": 20,
        "synthetic_kw_per_terminal": 11.0,
        "synthetic_ev_selection_policy": "random_service_terminals",
        "ev_profile_variant": "daytime_peak",
        "stop_if_overall_tier_at_least": None,
    },
    {
        "scenario_family": "stochastic_overnight_slow_charge",
        "admd_mode": "production_mid",
        "base_multiplier": 0.85,
        "ev_multiplier": 3.20,
        "production_proxy": False,
        "stress_training": True,
        "synthetic_stress": True,
        "synthetic_ev_session": True,
        "sensitivity_only": False,
        "boundary_target": False,
        "target_overall_tier": "unpredictable",
        "target_subtier": "stochastic",
        "stress_ladder_step": 0,
        "synthetic_terminal_fraction": 0.55,
        "max_synthetic_terminals": 36,
        "synthetic_kw_per_terminal": 3.7,
        "synthetic_ev_selection_policy": "random_service_terminals",
        "ev_profile_variant": "overnight_slow",
        "stop_if_overall_tier_at_least": None,
    },
]

SCENARIO_METADATA_DEFAULTS = {
    "boundary_target": False,
    "target_overall_tier": None,
    "target_subtier": None,
    "stress_ladder_step": 0,
    "synthetic_terminal_fraction": 0.25,
    "max_synthetic_terminals": 6,
    "synthetic_kw_per_terminal": 7.4,
    "synthetic_ev_selection_policy": "first_service_terminals",
    "ev_profile_variant": "evening_peak",
    "stop_if_overall_tier_at_least": None,
}


def _families_by_name() -> dict[str, dict[str, Any]]:
    return {str(item["scenario_family"]): item for item in [*SCENARIO_FAMILIES, *PF_SURROGATE_V2_EXTRA_FAMILIES]}


def _scenario_suite_from_names(names: list[str]) -> list[dict[str, Any]]:
    families = _families_by_name()
    missing = [name for name in names if name not in families]
    if missing:
        raise KeyError(f"Unknown scenario families in suite definition: {missing}")
    return [families[name] for name in names]


PF_SURROGATE_V2_MIN_FAMILY_NAMES = [
    "production_base_no_ev",
    "production_current_public_ev_proxy",
    "production_medium_public_ev",
    "stress_near_target",
    "stress_violation_target",
    "boundary_near_2_target",
    "boundary_violation_1_target",
    "stochastic_public_private_evening",
]

PF_SURROGATE_V2_CORE_FAMILY_NAMES = [
    "production_base_no_ev_low_admd",
    "production_base_no_ev",
    "production_current_public_ev_proxy",
    "production_medium_public_ev",
    "stress_near_target",
    "stress_violation_target",
    "stress_strong_violation_target",
    "boundary_safe_3_probe",
    "boundary_near_1_target",
    "boundary_near_2_target",
    "boundary_violation_1_target",
    "stochastic_public_private_evening",
]

PF_SURROGATE_V2_ADAPTIVE_FAMILY_NAMES = [
    "production_base_no_ev_low_admd",
    "production_base_no_ev",
    "production_current_public_ev_proxy",
    "production_medium_public_ev",
    "stress_near_target",
    "stress_violation_target",
    "stress_strong_violation_target",
    "boundary_safe_2_probe",
    "boundary_safe_3_probe",
    "boundary_near_1_target",
    "boundary_near_2_target",
    "boundary_near_3_target",
    "boundary_violation_1_target",
    "stochastic_public_private_evening",
]

SCENARIO_SUITES = {
    "legacy": SCENARIO_FAMILIES,
    "v1": SCENARIO_FAMILIES,
    "pf_surrogate_v2_min": _scenario_suite_from_names(PF_SURROGATE_V2_MIN_FAMILY_NAMES),
    "pf_surrogate_v2_core": _scenario_suite_from_names(PF_SURROGATE_V2_CORE_FAMILY_NAMES),
    "pf_surrogate_v2_adaptive": _scenario_suite_from_names(PF_SURROGATE_V2_ADAPTIVE_FAMILY_NAMES),
    "pf_surrogate_v2": SCENARIO_FAMILIES + PF_SURROGATE_V2_EXTRA_FAMILIES,
    "pf_surrogate_v2_full": SCENARIO_FAMILIES + PF_SURROGATE_V2_EXTRA_FAMILIES,
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def q_from_pf(p_kw: float, pf: float = 0.95) -> float:
    pf = min(max(float(pf), 0.05), 1.0)
    return float(p_kw * math.tan(math.acos(pf)))


def _scenario_id(area_id: str, family: str) -> str:
    tail = area_id.split(":")[-1].replace("-", "_")
    return f"pylovo_backbone_uprn_simbench__{family}__{tail}"


def _families_for_suite(scenario_suite: str) -> list[dict[str, Any]]:
    suite = str(scenario_suite or "legacy").lower()
    if suite not in SCENARIO_SUITES:
        raise ValueError(f"Unsupported scenario_suite={scenario_suite!r}; expected one of {sorted(SCENARIO_SUITES)}")
    return SCENARIO_SUITES[suite]


def _family_value(family: dict[str, Any], key: str) -> Any:
    return family.get(key, SCENARIO_METADATA_DEFAULTS.get(key))


def _scenario_metadata_for_injection(scenario: pd.Series) -> dict[str, Any]:
    return {
        "scenario_generation_suite": scenario.get("scenario_generation_suite", "legacy"),
        "boundary_target": bool(scenario.get("boundary_target", False)),
        "target_overall_tier": scenario.get("target_overall_tier"),
        "target_subtier": scenario.get("target_subtier"),
        "stress_ladder_step": int(float(scenario.get("stress_ladder_step", 0) or 0)),
        "scenario_seed": int(float(scenario.get("scenario_seed", 0) or 0)),
        "synthetic_terminal_fraction": float(scenario.get("synthetic_terminal_fraction", 0.25) or 0.25),
        "max_synthetic_terminals": int(float(scenario.get("max_synthetic_terminals", 6) or 6)),
        "synthetic_kw_per_terminal": float(scenario.get("synthetic_kw_per_terminal", 7.4) or 7.4),
        "synthetic_ev_selection_policy": scenario.get("synthetic_ev_selection_policy", "first_service_terminals"),
        "ev_profile_variant": scenario.get("ev_profile_variant", "evening_peak"),
        "stop_if_overall_tier_at_least": scenario.get("stop_if_overall_tier_at_least"),
    }


def _ev_profile_shape(timesteps: int, variant: str = "evening_peak") -> np.ndarray:
    """Normalized EV charging shape. Magnitudes stay scenario-controlled."""

    idx = np.arange(timesteps)
    variant = str(variant or "evening_peak").lower()
    if variant == "daytime_peak":
        center = int(timesteps * 0.48)
        width = max(timesteps / 8.0, 1.0)
        shape = np.exp(-0.5 * ((idx - center) / width) ** 2)
    elif variant == "overnight_slow":
        center_a = int(timesteps * 0.08)
        center_b = int(timesteps * 0.92)
        width = max(timesteps / 7.0, 1.0)
        shape = np.exp(-0.5 * ((idx - center_a) / width) ** 2) + np.exp(-0.5 * ((idx - center_b) / width) ** 2)
    elif variant == "evening_broad":
        center = int(timesteps * 0.70)
        width = max(timesteps / 6.0, 1.0)
        shape = np.exp(-0.5 * ((idx - center) / width) ** 2)
    else:
        center = int(timesteps * 0.72)
        width = max(timesteps / 10.0, 1.0)
        shape = np.exp(-0.5 * ((idx - center) / width) ** 2)
    if shape.max() <= 0:
        return np.ones(timesteps)
    return shape / shape.max()


def build_ev_station_profiles(nodes: pd.DataFrame, timesteps: int, output_root: Path = SCENARIO_ROOT) -> pd.DataFrame:
    ev_nodes = nodes[nodes["node_type"].astype(str).eq("public_ev")].copy()
    shape = _ev_profile_shape(timesteps)
    rows = []
    for _, node in ev_nodes.iterrows():
        for time_index, value in enumerate(shape):
            p_kw = float(node.get("p_ev_capacity_kw", 0.0)) * float(value)
            rows.append(
                {
                    "secondary_area_id": node["secondary_area_id"],
                    "electrical_node_id": node["electrical_node_id"],
                    "station_id": node.get("station_id", node["electrical_node_id"]),
                    "time_index": int(time_index),
                    "p_kw": p_kw,
                    "q_kvar": q_from_pf(p_kw),
                    "ev_profile_source": "public_ev_evening_proxy_shape",
                    "synthetic_ev_session": False,
                }
            )
    profiles = pd.DataFrame(rows, columns=EV_STATION_PROFILE_COLUMNS)
    output_root.mkdir(parents=True, exist_ok=True)
    profiles.to_parquet(output_root / "ev_station_profiles.parquet", index=False)
    return profiles


def _build_manifest(area_ids: list[str], timesteps: int, scenario_suite: str = "legacy", seed: int = 7) -> pd.DataFrame:
    rows = []
    families = _families_for_suite(scenario_suite)
    for area_index, area_id in enumerate(area_ids):
        for family_index, family in enumerate(families):
            production_proxy = bool(family["production_proxy"])
            stress_training = bool(family["stress_training"])
            if production_proxy == stress_training:
                raise AssertionError("production_proxy and stress_training must be disjoint")
            scenario_seed = int((int(seed) * 1000003 + area_index * 9176 + family_index * 101) % 2147483647)
            rows.append(
                {
                    "scenario_id": _scenario_id(area_id, family["scenario_family"]),
                    "secondary_area_id": area_id,
                    "scenario_family": family["scenario_family"],
                    "scenario_generation_suite": str(scenario_suite or "legacy"),
                    "scenario_seed": scenario_seed,
                    "admd_mode": family["admd_mode"],
                    "admd_kw_per_customer": ADMD_MODES[family["admd_mode"]],
                    "base_multiplier": family["base_multiplier"],
                    "ev_multiplier": family["ev_multiplier"],
                    "production_proxy": production_proxy,
                    "stress_training": stress_training,
                    "synthetic_stress": bool(family["synthetic_stress"]),
                    "synthetic_ev_session": bool(family["synthetic_ev_session"]),
                    "sensitivity_only": bool(family["sensitivity_only"]),
                    "scenario_category": "production_proxy" if production_proxy else "stress_training",
                    "profile_source": PROFILE_SOURCE,
                    "base_profile_source": PROFILE_SOURCE,
                    "ev_profile_source": f"public_ev_{_family_value(family, 'ev_profile_variant')}_proxy_shape",
                    "timesteps": int(timesteps),
                    "critical_time_index": int(max(timesteps - 1, 0)),
                    **{key: _family_value(family, key) for key in SCENARIO_METADATA_DEFAULTS},
                }
            )
    return pd.DataFrame(rows)


def _select_synthetic_terminals(area_nodes: pd.DataFrame, scenario: pd.Series) -> pd.DataFrame:
    if area_nodes.empty:
        return area_nodes
    fraction = float(scenario.get("synthetic_terminal_fraction", 0.25) or 0.25)
    max_terminals = int(float(scenario.get("max_synthetic_terminals", 6) or 6))
    target_count = int(math.ceil(len(area_nodes) * min(max(fraction, 0.01), 1.0)))
    target_count = max(1, min(max_terminals, len(area_nodes), target_count))
    policy = str(scenario.get("synthetic_ev_selection_policy", "first_service_terminals") or "first_service_terminals")
    area_nodes = area_nodes.copy()
    seed = int(float(scenario.get("scenario_seed", 7) or 7))
    rng = np.random.default_rng(seed)
    if policy == "random_service_terminals":
        positions = rng.choice(np.arange(len(area_nodes)), size=target_count, replace=False)
        return area_nodes.iloc[np.sort(positions)].copy()
    if policy == "high_customer_service_terminals":
        sort_cols = ["electrical_node_id"]
        if "customer_count_proxy" in area_nodes.columns:
            area_nodes["_selection_weight"] = pd.to_numeric(area_nodes["customer_count_proxy"], errors="coerce").fillna(0.0)
            return area_nodes.sort_values(["_selection_weight", "electrical_node_id"], ascending=[False, True]).head(target_count).drop(columns=["_selection_weight"])
        return area_nodes.sort_values(sort_cols).tail(target_count)
    if policy == "mixed_service_terminals":
        high_count = max(1, target_count // 2)
        if "customer_count_proxy" in area_nodes.columns:
            area_nodes["_selection_weight"] = pd.to_numeric(area_nodes["customer_count_proxy"], errors="coerce").fillna(0.0)
            high = area_nodes.sort_values(["_selection_weight", "electrical_node_id"], ascending=[False, True]).head(high_count)
            remaining = area_nodes.drop(index=high.index)
            random_count = max(0, target_count - len(high))
            if random_count and not remaining.empty:
                positions = rng.choice(np.arange(len(remaining)), size=min(random_count, len(remaining)), replace=False)
                random_part = remaining.iloc[np.sort(positions)]
                return pd.concat([high, random_part], ignore_index=False).drop(columns=["_selection_weight"], errors="ignore")
            return high.drop(columns=["_selection_weight"], errors="ignore")
    return area_nodes.sort_values("electrical_node_id").head(target_count)


def _synthetic_ev_rows(
    scenario: pd.Series,
    service_nodes: pd.DataFrame,
    timesteps: int,
    synthetic_kw_per_terminal: float = 7.4,
) -> list[dict[str, Any]]:
    if not bool(scenario["synthetic_ev_session"]):
        return []
    area_nodes = service_nodes[service_nodes["secondary_area_id"].eq(scenario["secondary_area_id"])]
    if area_nodes.empty:
        return []
    variant = str(scenario.get("ev_profile_variant", "evening_peak") or "evening_peak")
    shape = _ev_profile_shape(timesteps, variant=variant)
    synthetic_kw_per_terminal = float(scenario.get("synthetic_kw_per_terminal", synthetic_kw_per_terminal) or synthetic_kw_per_terminal)
    selected = _select_synthetic_terminals(area_nodes, scenario)
    metadata = _scenario_metadata_for_injection(scenario)
    rows = []
    for _, node in selected.iterrows():
        for time_index, value in enumerate(shape):
            p_kw = synthetic_kw_per_terminal * float(value) * float(scenario["ev_multiplier"])
            rows.append(
                {
                    "scenario_id": scenario["scenario_id"],
                    "secondary_area_id": scenario["secondary_area_id"],
                    "electrical_node_id": node["electrical_node_id"],
                    "time_index": int(time_index),
                    "injection_type": "synthetic_ev_session",
                    "p_kw": p_kw,
                    "q_kvar": q_from_pf(p_kw),
                    "production_proxy": bool(scenario["production_proxy"]),
                    "stress_training": bool(scenario["stress_training"]),
                    "synthetic_stress": bool(scenario["synthetic_stress"]),
                    "synthetic_ev_session": True,
                    "admd_mode": scenario.get("admd_mode"),
                    "admd_kw_per_customer": float(scenario.get("admd_kw_per_customer", DEFAULT_PRODUCTION_ADMD)),
                    "sensitivity_only": bool(scenario.get("sensitivity_only", False)),
                    "profile_source": f"synthetic_stress_ev_{variant}_proxy_shape",
                    "base_profile_source": PROFILE_SOURCE,
                    "ev_profile_source": f"synthetic_stress_ev_{variant}_proxy_shape",
                    **metadata,
                }
            )
    return rows


def build_injection_timeseries(
    scenario_manifest: pd.DataFrame,
    base_load_timeseries: pd.DataFrame,
    ev_station_profiles: pd.DataFrame,
    nodes: pd.DataFrame,
    output_root: Path = SCENARIO_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    service_nodes = nodes[nodes["node_type"].astype(str).eq("service_terminal")]
    base = base_load_timeseries.copy()
    if ev_station_profiles.empty:
        ev_station_profiles = pd.DataFrame(columns=EV_STATION_PROFILE_COLUMNS)
    elif "secondary_area_id" not in ev_station_profiles.columns:
        ev_station_profiles = ev_station_profiles.reindex(columns=EV_STATION_PROFILE_COLUMNS)
    rows: list[dict[str, Any]] = []
    ev_rows: list[dict[str, Any]] = []
    for _, scenario in scenario_manifest.iterrows():
        area_base = base[base["secondary_area_id"].eq(scenario["secondary_area_id"])]
        metadata = _scenario_metadata_for_injection(scenario)
        for _, item in area_base.iterrows():
            rows.append(
                {
                    "scenario_id": scenario["scenario_id"],
                    "secondary_area_id": scenario["secondary_area_id"],
                    "electrical_node_id": item["service_terminal_id"],
                    "time_index": int(item["time_index"]),
                    "injection_type": "base_service_terminal",
                    "p_kw": float(item["p_kw"]) * float(scenario["base_multiplier"]),
                    "q_kvar": float(item["q_kvar"]) * float(scenario["base_multiplier"]),
                    "production_proxy": bool(scenario["production_proxy"]),
                    "stress_training": bool(scenario["stress_training"]),
                    "synthetic_stress": bool(scenario["synthetic_stress"]),
                    "synthetic_ev_session": False,
                    "admd_mode": scenario.get("admd_mode"),
                    "admd_kw_per_customer": float(scenario.get("admd_kw_per_customer", DEFAULT_PRODUCTION_ADMD)),
                    "sensitivity_only": bool(scenario.get("sensitivity_only", False)),
                    "profile_source": PROFILE_SOURCE,
                    "base_profile_source": PROFILE_SOURCE,
                    "ev_profile_source": scenario["ev_profile_source"],
                    **metadata,
                }
            )
        area_ev = ev_station_profiles[ev_station_profiles["secondary_area_id"].eq(scenario["secondary_area_id"])]
        for _, item in area_ev.iterrows():
            p_kw = float(item["p_kw"]) * float(scenario["ev_multiplier"])
            row = {
                "scenario_id": scenario["scenario_id"],
                "secondary_area_id": scenario["secondary_area_id"],
                "electrical_node_id": item["electrical_node_id"],
                "time_index": int(item["time_index"]),
                "injection_type": "public_ev_station",
                "p_kw": p_kw,
                "q_kvar": q_from_pf(p_kw),
                "production_proxy": bool(scenario["production_proxy"]),
                "stress_training": bool(scenario["stress_training"]),
                "synthetic_stress": bool(scenario["synthetic_stress"]),
                "synthetic_ev_session": False,
                "admd_mode": scenario.get("admd_mode"),
                "admd_kw_per_customer": float(scenario.get("admd_kw_per_customer", DEFAULT_PRODUCTION_ADMD)),
                "sensitivity_only": bool(scenario.get("sensitivity_only", False)),
                "profile_source": item["ev_profile_source"],
                "base_profile_source": PROFILE_SOURCE,
                "ev_profile_source": item["ev_profile_source"],
                **metadata,
            }
            rows.append(row)
            ev_rows.append(row)
        synthetic_rows = _synthetic_ev_rows(scenario, service_nodes, int(scenario["timesteps"]))
        rows.extend(synthetic_rows)
        ev_rows.extend(synthetic_rows)

    injections = pd.DataFrame(rows)
    ev_injections = pd.DataFrame(ev_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    injections.to_parquet(output_root / "injection_timeseries.parquet", index=False)
    ev_injections.to_parquet(output_root / "ev_bus_injections.parquet", index=False)
    return injections, ev_injections


def _write_base_load_calibration(candidates: pd.DataFrame, output_root: Path = SCENARIO_ROOT) -> dict[str, Any]:
    rows = []
    for _, row in candidates.iterrows():
        rows.append(
            {
                "secondary_area_id": row["secondary_area_id"],
                "raw_estimated_base_kw": float(row.get("area_base_kw", 0.0)),
                "uncapped_estimated_base_kw": float(row.get("uncapped_area_base_kw", row.get("area_base_kw", 0.0))),
                "onan_kva_total": float(row.get("onan_kva_total", 0.0)),
                "base_to_transformer_usable_ratio": float(row.get("base_to_transformer_usable_ratio", 0.0)),
                "uncapped_base_to_transformer_usable_ratio": float(
                    row.get("uncapped_base_to_transformer_usable_ratio", row.get("base_to_transformer_usable_ratio", 0.0))
                ),
                "production_base_no_ev_plausible": bool(float(row.get("base_to_transformer_usable_ratio", 0.0)) <= 0.85),
                "production_invalid_due_base_overload": bool(row.get("production_base_invalid", False)),
                "base_load_capped_to_transformer": bool(row.get("base_load_capped_to_transformer", False)),
                "admd_kw_per_customer": float(row.get("production_admd_kw_per_customer", DEFAULT_PRODUCTION_ADMD)),
                "configured_admd_kw_per_customer": float(
                    row.get(
                        "configured_production_admd_kw_per_customer",
                        row.get("production_admd_kw_per_customer", DEFAULT_PRODUCTION_ADMD),
                    )
                ),
                "base_formula": (
                    "area_base_kw = transformer-aware capped production ADMD; terminal allocation by terminal_weight"
                    if bool(row.get("base_load_capped_to_transformer", False))
                    else f"area_base_kw = {float(row.get('production_admd_kw_per_customer', DEFAULT_PRODUCTION_ADMD)):.2f} kW/customer * customer_count_proxy; terminal allocation by terminal_weight"
                ),
                "caveat": "UK diversified ADMD proxy with transformer-aware production cap; SimBench shape only.",
            }
        )
    report = {
        "artifact": "pylovo_backbone_uprn_simbench_base_load_calibration_report",
        "generated_at_utc": now_utc(),
        "production_proxy_default_admd_mode": "production_mid",
        "admd_modes": ADMD_MODES,
        "areas": rows,
    }
    write_json(output_root / "base_load_calibration_report.json", report)
    lines = [
        "# Base Load Calibration Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "- Default production ADMD: `0.60 kW/customer` (`production_mid`)",
        "- 0.75 kW/customer is retained as `production_high` sensitivity.",
        "- 1.5 kW/customer is reserved for stress/extreme sensitivity, not production_proxy.",
        "",
        "| Area | Base kW | Uncapped kW | Transformer kVA | Ratio | Capped | Production invalid |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in rows:
        lines.append(
            f"| `{item['secondary_area_id']}` | {item['raw_estimated_base_kw']:.2f} | "
            f"{item['uncapped_estimated_base_kw']:.2f} | {item['onan_kva_total']:.1f} | "
            f"{item['base_to_transformer_usable_ratio']:.3f} | "
            f"`{item['base_load_capped_to_transformer']}` | `{item['production_invalid_due_base_overload']}` |"
        )
    (output_root / "base_load_calibration_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def write_scenario_report(
    scenario_manifest: pd.DataFrame,
    injections: pd.DataFrame,
    ev_injections: pd.DataFrame,
    output_root: Path = SCENARIO_ROOT,
) -> dict[str, Any]:
    split_ok = not ((scenario_manifest["production_proxy"] == scenario_manifest["stress_training"]).any())
    report = {
        "artifact": "pylovo_backbone_uprn_simbench_scenario_generation_report",
        "generated_at_utc": now_utc(),
        "scenario_count": int(len(scenario_manifest)),
        "production_proxy_count": int(scenario_manifest["production_proxy"].sum()),
        "stress_training_count": int(scenario_manifest["stress_training"].sum()),
        "production_stress_disjoint": bool(split_ok),
        "injection_rows": int(len(injections)),
        "ev_injection_rows": int(len(ev_injections)),
        "profile_source": PROFILE_SOURCE,
        "base_profile_source": PROFILE_SOURCE,
        "ev_loads_separate_from_base": True,
        "synthetic_ev_sessions": int(ev_injections["synthetic_ev_session"].sum()) if not ev_injections.empty else 0,
        "scenario_generation_suites": scenario_manifest["scenario_generation_suite"].astype(str).value_counts().to_dict()
        if "scenario_generation_suite" in scenario_manifest.columns
        else {"legacy": int(len(scenario_manifest))},
        "boundary_target_count": int(scenario_manifest.get("boundary_target", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        if "boundary_target" in scenario_manifest.columns
        else 0,
        "target_subtier_distribution": scenario_manifest.get("target_subtier", pd.Series(dtype=str)).astype(str).value_counts().to_dict()
        if "target_subtier" in scenario_manifest.columns
        else {},
        "synthetic_ev_selection_policy_distribution": scenario_manifest.get("synthetic_ev_selection_policy", pd.Series(dtype=str)).astype(str).value_counts().to_dict()
        if "synthetic_ev_selection_policy" in scenario_manifest.columns
        else {},
    }
    write_json(output_root / "scenario_generation_report.json", report)
    lines = [
        "# Scenario Generation Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"- Scenarios: `{report['scenario_count']}`",
        f"- Production proxy: `{report['production_proxy_count']}`",
        f"- Stress training: `{report['stress_training_count']}`",
        f"- Production/stress disjoint: `{report['production_stress_disjoint']}`",
        f"- Injection rows: `{report['injection_rows']}`",
        f"- EV injection rows: `{report['ev_injection_rows']}`",
        f"- EV separate from base: `{report['ev_loads_separate_from_base']}`",
        f"- Scenario suites: `{report['scenario_generation_suites']}`",
        f"- Boundary target scenarios: `{report['boundary_target_count']}`",
        f"- Target subtier distribution: `{report['target_subtier_distribution']}`",
    ]
    (output_root / "scenario_generation_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def generate_scenarios(
    topology_root: Path = TOPOLOGY_ROOT,
    output_root: Path = SCENARIO_ROOT,
    use_simbench_profiles: bool = True,
    seed: int = 7,
    solver_resolution_minutes: int = 30,
    scenario_suite: str = "legacy",
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    terminals = pd.read_parquet(topology_root / "service_terminals.parquet")
    candidates = pd.read_parquet(topology_root / "topology_candidates.parquet")

    if not use_simbench_profiles:
        raise ValueError("This pilot requires canonical SimBench normalized profiles")
    profile_library, profile_report = build_profile_library(
        output_root=output_root,
        config=ProfileConfig(solver_resolution_minutes=int(solver_resolution_minutes)),
    )
    profile_assignments = assign_profiles_to_terminals(terminals, profile_library, output_root=output_root, seed=seed)
    base_ts = build_base_load_timeseries(profile_assignments, profile_library, output_root=output_root)
    assert_no_raw_simbench_magnitude_use(base_ts, terminals)
    timesteps = int(profile_library["time_index"].nunique())
    ev_profiles = build_ev_station_profiles(nodes, timesteps, output_root=output_root)
    area_ids = sorted(candidates["secondary_area_id"].astype(str).unique())
    manifest = _build_manifest(area_ids, timesteps, scenario_suite=scenario_suite, seed=seed)
    manifest.to_parquet(output_root / "scenario_manifest.parquet", index=False)
    injections, ev_injections = build_injection_timeseries(manifest, base_ts, ev_profiles, nodes, output_root=output_root)
    calibration_report = _write_base_load_calibration(candidates, output_root=output_root)
    scenario_report = write_scenario_report(manifest, injections, ev_injections, output_root=output_root)
    return {
        "profile_library": profile_library,
        "profile_report": profile_report,
        "profile_assignments": profile_assignments,
        "base_load_timeseries": base_ts,
        "ev_station_profiles": ev_profiles,
        "scenario_manifest": manifest,
        "injection_timeseries": injections,
        "ev_bus_injections": ev_injections,
        "base_load_calibration_report": calibration_report,
        "scenario_generation_report": scenario_report,
    }
