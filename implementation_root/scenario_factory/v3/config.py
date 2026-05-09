from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROJECT_ROOT = Path(
    os.environ.get("GEAS_DIGITAL_TWIN_ROOT") or _REPO_ROOT
).expanduser()
DEFAULT_GRID_EV_ADVISORY_DATA = Path(
    os.environ.get("GEAS_DATA_ROOT") or (_REPO_ROOT / "data")
).expanduser()


@dataclass(frozen=True)
class ClassTargetMix:
    """Target class distribution for the V3 scenario factory."""

    safe: float = 0.33
    near: float = 0.33
    violation: float = 0.33
    infeasible: float = 0.01

    def normalized(self) -> dict[str, float]:
        values = {
            "safe": self.safe,
            "near": self.near,
            "violation": self.violation,
            "infeasible": self.infeasible,
        }
        total = sum(values.values())
        if total <= 0:
            raise ValueError("Class target mix total must be positive")
        return {key: value / total for key, value in values.items()}


@dataclass(frozen=True)
class StandardsConfig:
    """Engineering and operator-facing limits used by V3 QA.

    ESQCR gives the statutory LV declared-voltage framing.  The internal
    0.95/1.05 bands remain conservative PF-surrogate training bands and must
    be reported separately from the statutory limits.
    """

    nominal_lv_voltage_v: float = 230.0
    esqcr_min_pu: float = 0.94
    esqcr_max_pu: float = 1.10
    conservative_min_pu: float = 0.95
    conservative_max_pu: float = 1.05
    thermal_limit_percent: float = 100.0
    thermal_warning_percent: float = 90.0
    hard_training_max_loading_percent: float = 500.0
    hard_training_min_voltage_pu: float = 0.80
    hard_training_max_voltage_pu: float = 1.15
    hard_training_max_raw_stress: float = 5000.0
    p28_step_change_proxy_warn_pu: float = 0.03
    p29_unbalance_proxy_warn_percent: float = 1.0
    p29_unbalance_proxy_hard_percent: float = 2.0


@dataclass(frozen=True)
class ScenarioFactoryV3Config:
    """Top-level V3 configuration.

    Global alpha is deliberately disabled.  If a continuous load parameter is
    ever used, it must be called continuation_lambda and marked diagnostic.
    """

    project_root: Path = DEFAULT_PROJECT_ROOT
    grid_ev_advisory_data: Path = DEFAULT_GRID_EV_ADVISORY_DATA
    campaign_name: str = "pf_surrogate_v3"
    pf_detail_mode: str = "critical"
    solver_resolution_minutes: int = 30
    random_seed: int = 20260516
    class_policy_target_version: str = "class_policy_v1_2026_05_28"
    season_profile: str = "annual_mean"
    enable_global_alpha: bool = False
    continuation_lambda_min: float = 0.95
    continuation_lambda_max: float = 1.05
    class_target_mix: ClassTargetMix = field(default_factory=ClassTargetMix)
    class_balance_mode: str = "standard"
    boundary_search_physical_evaluator_enabled: bool = True
    boundary_pf_evaluator_required: bool = False
    standards: StandardsConfig = field(default_factory=StandardsConfig)
    canary_area_min: int = 5
    canary_area_max: int = 20
    require_ev_in_every_scenario: bool = True
    allow_infeasible_training_targets: bool = False
    production_like_max_single_station_kw: float = 350.0
    depot_like_max_single_station_kw: float = 3000.0
    service_lateral_max_station_kw: float = 22.0
    opf_proxy_enabled: bool = True
    opf_proxy_solver_name: str = "deterministic_ev_curtailment_proxy"

    def validate(self) -> None:
        if self.enable_global_alpha:
            raise ValueError("Global alpha is disabled for Scenario Factory V3")
        if self.pf_detail_mode not in {"critical", "sampled", "all"}:
            raise ValueError(f"Unsupported pf_detail_mode: {self.pf_detail_mode}")
        if self.class_balance_mode not in {"standard", "boundary_heavy_recovery", "empirical_balanced_v2"}:
            raise ValueError(f"Unsupported class_balance_mode: {self.class_balance_mode}")
        if self.season_profile not in {"annual_mean", "winter_peak", "summer_low"}:
            raise ValueError(f"Unsupported season_profile: {self.season_profile}")
        if self.solver_resolution_minutes <= 0:
            raise ValueError("solver_resolution_minutes must be positive")
        if self.continuation_lambda_min <= 0 or self.continuation_lambda_max <= 0:
            raise ValueError("continuation_lambda bounds must be positive")
        if self.continuation_lambda_min > self.continuation_lambda_max:
            raise ValueError("continuation_lambda_min cannot exceed continuation_lambda_max")

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["project_root"] = str(self.project_root)
        data["grid_ev_advisory_data"] = str(self.grid_ev_advisory_data)
        return data


DEFAULT_CONFIG = ScenarioFactoryV3Config()
