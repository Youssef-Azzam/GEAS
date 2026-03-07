from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .boundary_search import bisection_count_search
from .config import ScenarioFactoryV3Config
from .count_growth import generate_count_growth_specs, generate_count_ladder
from .manifest import stable_json_hash
from .rare_event_sampling import cross_entropy_gaussian_update, sample_gaussian_box
from .reports import markdown_table, write_report
from .samplers import build_knob_table, stratified_monte_carlo
from .scenario_reduction import greedy_farthest_reduction


GENERATOR_FAMILIES = (
    "empirical_replay",
    "stratified_monte_carlo",
    "sobol_lhs_design",
    "count_growth",
    "boundary_search",
    "rare_event_sampling",
    "active_learning_hook",
    "scenario_reduction",
)


@dataclass(frozen=True)
class ScenarioFamilySpec:
    scenario_family: str
    scenario_group: str
    target_tier: str
    target_score: float
    count_scale: float
    diagnostic: bool = False
    opf_proxy_candidate: bool = False
    search_count_multiplier: int = 8
    pcc_cap_multiplier: float = 0.95
    force_classification_infeasible: bool = False

    def to_record(self) -> dict[str, object]:
        return asdict(self)


CANARY_FAMILY_SPECS = (
    ScenarioFamilySpec("production_current_public_ev_proxy", "production", "SAFE", 0.35, 0.65),
    ScenarioFamilySpec("production_low_public_private_ev", "production", "SAFE", 0.45, 0.80),
    ScenarioFamilySpec("production_medium_public_private_ev", "production", "NEAR", 0.85, 1.00),
    ScenarioFamilySpec("production_high_adoption_ev", "production", "VIOLATION", 1.25, 1.30),
    ScenarioFamilySpec("production_evening_residential_public_mix", "production", "NEAR", 0.95, 1.10),
    ScenarioFamilySpec("production_daytime_destination", "production", "SAFE", 0.55, 0.90),
    ScenarioFamilySpec("production_overnight_slow_charge", "production", "SAFE", 0.50, 0.75),
    ScenarioFamilySpec("production_fleet_depot", "production", "NEAR", 0.95, 1.15),
    ScenarioFamilySpec("boundary_safe_2", "boundary", "SAFE", 0.55, 0.90),
    ScenarioFamilySpec("boundary_near_2", "boundary", "NEAR", 1.00, 1.20),
    ScenarioFamilySpec("boundary_violation_2", "boundary", "VIOLATION", 1.45, 1.55),
    ScenarioFamilySpec("rare_infeasible_probe", "diagnostic", "INFEASIBLE", 1.90, 1.90, diagnostic=True),
    ScenarioFamilySpec("active_learning_uncertain_case", "diagnostic", "NEAR", 1.05, 1.25, diagnostic=True),
    ScenarioFamilySpec("opf_proxy_control", "diagnostic", "NEAR", 0.95, 1.05, diagnostic=True, opf_proxy_candidate=True),
)


BOUNDARY_HEAVY_RECOVERY_FAMILY_SPECS = (
    ScenarioFamilySpec("production_current_public_ev_proxy", "production", "SAFE", 0.35, 0.65),
    ScenarioFamilySpec("production_daytime_destination", "production", "SAFE", 0.55, 0.90),
    ScenarioFamilySpec("production_evening_residential_public_mix", "production", "NEAR", 0.95, 1.10),
    ScenarioFamilySpec("production_fleet_depot", "production", "NEAR", 0.95, 1.15),
    ScenarioFamilySpec("boundary_near_thermal_1", "boundary", "NEAR", 2.0, 1.35, search_count_multiplier=32, pcc_cap_multiplier=1.02),
    ScenarioFamilySpec("boundary_near_thermal_2", "boundary", "NEAR", 3.0, 1.45, search_count_multiplier=40, pcc_cap_multiplier=1.05),
    ScenarioFamilySpec("boundary_near_voltage_evening", "boundary", "NEAR", 4.0, 1.55, search_count_multiplier=48, pcc_cap_multiplier=1.08),
    ScenarioFamilySpec("boundary_near_fleet_mix", "boundary", "NEAR", 4.5, 1.65, search_count_multiplier=56, pcc_cap_multiplier=1.10),
    ScenarioFamilySpec("boundary_violation_thermal_1", "boundary", "VIOLATION", 6.0, 1.90, search_count_multiplier=64, pcc_cap_multiplier=1.18),
    ScenarioFamilySpec("boundary_violation_thermal_2", "boundary", "VIOLATION", 8.0, 2.10, search_count_multiplier=72, pcc_cap_multiplier=1.25),
    ScenarioFamilySpec("boundary_violation_voltage_evening", "boundary", "VIOLATION", 10.0, 2.30, search_count_multiplier=80, pcc_cap_multiplier=1.30),
    ScenarioFamilySpec("boundary_violation_fleet_depot", "boundary", "VIOLATION", 12.0, 2.50, search_count_multiplier=88, pcc_cap_multiplier=1.35),
    ScenarioFamilySpec("active_learning_boundary_uncertain", "boundary", "NEAR", 3.5, 1.60, search_count_multiplier=64, pcc_cap_multiplier=1.12),
    ScenarioFamilySpec("rare_infeasible_probe", "diagnostic", "INFEASIBLE", 18.0, 3.00, diagnostic=True, search_count_multiplier=96, pcc_cap_multiplier=1.45),
)


EMPIRICAL_BALANCED_V2_FAMILY_SPECS = (
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_01", "boundary", "NEAR", 3.6, 1.50, search_count_multiplier=48, pcc_cap_multiplier=1.04),
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_02", "boundary", "NEAR", 3.8, 1.55, search_count_multiplier=48, pcc_cap_multiplier=1.05),
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_03", "boundary", "NEAR", 4.0, 1.60, search_count_multiplier=56, pcc_cap_multiplier=1.06),
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_04", "boundary", "NEAR", 4.1, 1.62, search_count_multiplier=56, pcc_cap_multiplier=1.07),
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_05", "boundary", "NEAR", 4.2, 1.65, search_count_multiplier=64, pcc_cap_multiplier=1.08),
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_06", "boundary", "NEAR", 4.3, 1.68, search_count_multiplier=64, pcc_cap_multiplier=1.09),
    ScenarioFamilySpec("boundary_near_voltage_evening_eb2_07", "boundary", "NEAR", 4.4, 1.70, search_count_multiplier=72, pcc_cap_multiplier=1.10),
    ScenarioFamilySpec("boundary_near_thermal_2_eb2_01", "boundary", "NEAR", 3.2, 1.45, search_count_multiplier=48, pcc_cap_multiplier=1.06),
    ScenarioFamilySpec("boundary_violation_thermal_2_eb2_01", "boundary", "VIOLATION", 7.0, 2.00, search_count_multiplier=64, pcc_cap_multiplier=1.18),
    ScenarioFamilySpec("boundary_violation_thermal_2_eb2_02", "boundary", "VIOLATION", 8.0, 2.10, search_count_multiplier=72, pcc_cap_multiplier=1.22),
    ScenarioFamilySpec("boundary_violation_thermal_2_eb2_03", "boundary", "VIOLATION", 9.0, 2.20, search_count_multiplier=80, pcc_cap_multiplier=1.26),
    ScenarioFamilySpec("boundary_violation_thermal_2_eb2_04", "boundary", "VIOLATION", 10.0, 2.30, search_count_multiplier=88, pcc_cap_multiplier=1.30),
    ScenarioFamilySpec("active_learning_boundary_uncertain_eb2_01", "boundary", "NEAR", 3.5, 1.60, diagnostic=True, search_count_multiplier=64, pcc_cap_multiplier=1.08),
    ScenarioFamilySpec(
        "rare_infeasible_probe_eb2_01",
        "diagnostic",
        "INFEASIBLE",
        18.0,
        3.00,
        diagnostic=True,
        search_count_multiplier=96,
        pcc_cap_multiplier=1.45,
        force_classification_infeasible=True,
    ),
)


def family_specs_for_mode(class_balance_mode: str | None) -> tuple[ScenarioFamilySpec, ...]:
    mode = str(class_balance_mode or "standard").strip().lower()
    if mode == "boundary_heavy_recovery":
        return BOUNDARY_HEAVY_RECOVERY_FAMILY_SPECS
    if mode == "empirical_balanced_v2":
        return EMPIRICAL_BALANCED_V2_FAMILY_SPECS
    return CANARY_FAMILY_SPECS


def write_pf_surrogate_v3_canary_scenarios(
    report_root: Path | str | None = None,
    output_root: Path | str | None = None,
    config: ScenarioFactoryV3Config | None = None,
    area_count: int = 5,
    area_ids: list[str] | None = None,
    ev_sessions: pd.DataFrame | None = None,
    pcc_assignments: pd.DataFrame | None = None,
    base_loads: pd.DataFrame | None = None,
    pf_evaluator_factory: Any = None,
) -> dict[str, Path]:
    """Build the Scenario Factory V3 canary snapshot.

    This creates EV-active scenario records and algorithm provenance only.  It
    does not launch a full generation campaign and it does not run PF labels.
    """

    cfg = config or ScenarioFactoryV3Config()
    cfg.validate()
    if area_ids is not None:
        area_count = len(area_ids)
    if not cfg.canary_area_min <= area_count <= cfg.canary_area_max:
        raise ValueError(f"area_count must be between {cfg.canary_area_min} and {cfg.canary_area_max}")

    project_root = cfg.project_root
    report_root = Path(report_root) if report_root is not None else project_root / "implementation_root" / "reports" / "scenario_factory_v3"
    output_root = (
        Path(output_root)
        if output_root is not None
        else project_root / "implementation_root" / "scenario_factory" / "snapshot=pf_surrogate_v3_canary"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    ev_sessions = _load_frame(ev_sessions, report_root / "ev_session_library.parquet")
    pcc_assignments = _load_frame(pcc_assignments, report_root / "pcc_assignment.parquet")
    base_loads = _load_frame(base_loads, report_root / "base_load_calibration.parquet")
    _validate_canary_inputs(ev_sessions, pcc_assignments, base_loads)

    area_ids = _select_canary_areas(pcc_assignments, base_loads, area_count, area_ids=area_ids)
    family_specs = family_specs_for_mode(cfg.class_balance_mode)
    knob_count = len(area_ids) * len(family_specs)
    sobol_knobs = build_knob_table(knob_count, seed=cfg.random_seed, method="sobol").reset_index(drop=True)
    lhs_knobs = build_knob_table(knob_count, seed=cfg.random_seed + 17, method="lhs").reset_index(drop=True)
    strata = stratified_monte_carlo(
        {
            "safe": (0.15, 0.55),
            "near": (0.55, 1.05),
            "violation": (1.05, 1.55),
            "rare": (1.55, 2.00),
        },
        n_per_stratum=max(1, int(np.ceil(knob_count / 4))),
        seed=cfg.random_seed + 31,
    )
    rare_iteration = _rare_event_iteration(knob_count, cfg.random_seed + 41)

    rows: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    row_index = 0
    for area_index, area_id in enumerate(area_ids):
        area_pcc = pcc_assignments[
            (pcc_assignments["secondary_area_id"].astype(str) == area_id)
            & (pcc_assignments["status"].astype(str).str.lower() == "assigned")
        ].reset_index(drop=True)
        area_base = base_loads[base_loads["secondary_area_id"].astype(str) == area_id].head(1)
        if area_pcc.empty:
            rejections.append(
                {
                    "secondary_area_id": area_id,
                    "reason": "no_assigned_pcc_for_canary_area",
                    "stage": "area_selection",
                }
            )
            continue
        for spec in family_specs:
            sobol_row = sobol_knobs.iloc[row_index % len(sobol_knobs)]
            lhs_row = lhs_knobs.iloc[row_index % len(lhs_knobs)]
            stratum_row = strata.iloc[row_index % len(strata)]
            scenario = _build_scenario_row(
                area_id=area_id,
                area_index=area_index,
                spec=spec,
                area_pcc=area_pcc,
                area_base=area_base,
                ev_sessions=ev_sessions,
                sobol_row=sobol_row,
                lhs_row=lhs_row,
                stratum_row=stratum_row,
                random_seed=cfg.random_seed + row_index,
                pf_evaluator_factory=pf_evaluator_factory,
                class_balance_mode=cfg.class_balance_mode,
                class_policy_target_version=cfg.class_policy_target_version,
                season_profile=cfg.season_profile,
                boundary_pf_evaluator_required=cfg.boundary_pf_evaluator_required,
            )
            rows.append(scenario)
            row_index += 1

    scenarios = pd.DataFrame(rows)
    if scenarios.empty:
        raise ValueError("No V3 canary scenarios were built")
    if cfg.require_ev_in_every_scenario and not scenarios["ev_activity_present"].all():
        raise ValueError("Every V3 canary scenario must include EV activity")
    scenarios = _apply_scenario_reduction_metadata(scenarios, cfg.random_seed + 71)
    scenarios = scenarios.sort_values(["secondary_area_id", "scenario_family"]).reset_index(drop=True)

    source_manifest = _source_manifest(report_root, output_root, ev_sessions, pcc_assignments, base_loads)
    manifest = _scenario_manifest(cfg, output_root, scenarios, source_manifest, rare_iteration.to_record(), rejections)

    outputs = {
        "scenarios": output_root / "scenarios.parquet",
        "scenario_manifest": output_root / "scenario_manifest.json",
        "source_dataset_manifest": output_root / "source_dataset_manifest.json",
        "scenario_candidate_rejections": output_root / "scenario_candidate_rejections.parquet",
        "scenario_family_balance_report": output_root / "scenario_family_balance_report.md",
    }
    scenarios.to_parquet(outputs["scenarios"], index=False)
    outputs["scenario_manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    outputs["source_dataset_manifest"].write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    pd.DataFrame(rejections).to_parquet(outputs["scenario_candidate_rejections"], index=False)
    write_report(outputs["scenario_family_balance_report"], _render_family_balance_report(scenarios, manifest))
    return outputs


def _load_frame(frame: pd.DataFrame | None, path: Path) -> pd.DataFrame:
    if frame is not None:
        return frame.copy()
    if not path.exists():
        raise FileNotFoundError(f"Required Scenario Factory V3 input is missing: {path}")
    return pd.read_parquet(path)


def _validate_canary_inputs(ev_sessions: pd.DataFrame, pcc_assignments: pd.DataFrame, base_loads: pd.DataFrame) -> None:
    required_session_cols = {"session_id", "source_dataset", "energy_kwh", "peak_kw", "arrival_step", "duration_steps"}
    required_pcc_cols = {"asset_id", "secondary_area_id", "status", "pcc_node_id", "pcc_path_thermal_headroom_kw"}
    required_base_cols = {"secondary_area_id", "base_peak_kw", "base_load_quality"}
    for name, frame, required in (
        ("ev_sessions", ev_sessions, required_session_cols),
        ("pcc_assignments", pcc_assignments, required_pcc_cols),
        ("base_loads", base_loads, required_base_cols),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing required columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} cannot be empty")
    if (pd.to_numeric(ev_sessions["energy_kwh"], errors="coerce").fillna(0.0) <= 0).all():
        raise ValueError("EV session library must contain positive energy sessions")


def _select_canary_areas(
    pcc_assignments: pd.DataFrame,
    base_loads: pd.DataFrame,
    area_count: int,
    area_ids: list[str] | None = None,
) -> list[str]:
    assigned = pcc_assignments[pcc_assignments["status"].astype(str).str.lower() == "assigned"]
    counts = assigned.groupby("secondary_area_id", dropna=True).size().rename("assigned_pcc_count").reset_index()
    with_base = counts.merge(base_loads[["secondary_area_id", "base_peak_kw", "base_load_quality"]], on="secondary_area_id", how="inner")
    if area_ids is not None:
        requested = [str(value) for value in area_ids]
        available = set(with_base["secondary_area_id"].astype(str))
        missing = sorted(set(requested) - available)
        if missing:
            raise ValueError(f"Requested V3 scenario areas lack assigned PCCs or base loads: {missing[:10]}")
        return requested
    if len(with_base) < area_count:
        raise ValueError(f"Need at least {area_count} areas with assigned PCCs and base loads; found {len(with_base)}")
    with_base["base_peak_kw"] = pd.to_numeric(with_base["base_peak_kw"], errors="coerce").fillna(0.0)
    with_base = with_base.sort_values(["assigned_pcc_count", "base_peak_kw", "secondary_area_id"], ascending=[False, False, True])
    return [str(value) for value in with_base.head(area_count)["secondary_area_id"]]


def _build_scenario_row(
    area_id: str,
    area_index: int,
    spec: ScenarioFamilySpec,
    area_pcc: pd.DataFrame,
    area_base: pd.DataFrame,
    ev_sessions: pd.DataFrame,
    sobol_row: pd.Series,
    lhs_row: pd.Series,
    stratum_row: pd.Series,
    random_seed: int,
    pf_evaluator_factory: Any = None,
    class_balance_mode: str = "standard",
    class_policy_target_version: str = "class_policy_v1_2026_05_28",
    season_profile: str = "annual_mean",
    boundary_pf_evaluator_required: bool = False,
) -> dict[str, Any]:
    np.random.default_rng(random_seed)
    station_count = max(1, min(len(area_pcc), int(1 + round(float(sobol_row["public_private_mix"]) * 4))))
    max_count = max(3, station_count * int(max(1, spec.search_count_multiplier)))
    count_ladder = generate_count_ladder(1, max_count, 6)

    used_real_pf_boundary = bool(pf_evaluator_factory is not None and spec.scenario_group == "boundary")
    if boundary_pf_evaluator_required and spec.scenario_group == "boundary" and pf_evaluator_factory is None:
        raise ValueError(f"Boundary family {spec.scenario_family} requires a PF evaluator")
    if used_real_pf_boundary:
        evaluator = pf_evaluator_factory(area_id, spec.scenario_family)
        # Jitter the boundary based on real PF severity
        boundary = bisection_count_search(
            low_count=1,
            high_count=max_count,
            target_score=spec.target_score,
            evaluator=evaluator,
            target_tier=spec.target_tier,
            tolerance=0.08,
            max_iterations=8
        )
        selected_count = boundary.selected_count
    else:
        boundary = bisection_count_search(
            low_count=1,
            high_count=max_count,
            target_score=spec.target_score,
            evaluator=lambda count: _severity_proxy(count, station_count, spec.count_scale),
            target_tier=spec.target_tier,
            tolerance=0.08,
            max_iterations=8
        )
        selected_count = boundary.selected_count

    selected_count = max(1, int(selected_count or count_ladder[min(len(count_ladder) - 1, 1)]))
    count_specs = generate_count_growth_specs(
        area_id=area_id,
        target_tier=spec.target_tier,
        session_counts=count_ladder,
        seed=random_seed,
        scenario_family=spec.scenario_family,
        max_active_stations=station_count,
    )
    sampled_sessions = _sample_ev_sessions(
        ev_sessions,
        selected_count,
        random_seed,
        scenario_family=spec.scenario_family,
    )
    selected_pcc = area_pcc.sample(n=station_count, replace=len(area_pcc) < station_count, random_state=random_seed)

    raw_energy = float(sampled_sessions["energy_kwh"].sum())
    raw_peak = float(sampled_sessions["peak_kw"].sum())
    pcc_headroom = float(pd.to_numeric(selected_pcc["pcc_path_thermal_headroom_kw"], errors="coerce").fillna(0.0).sum())
    pcc_headroom = max(pcc_headroom, 1.0)
    cap_multiplier = float(max(0.1, spec.pcc_cap_multiplier))
    capped_peak = min(raw_peak, pcc_headroom * cap_multiplier)
    peak_scale = 1.0 if raw_peak <= 0 else capped_peak / raw_peak
    total_energy = max(0.001, raw_energy * peak_scale)
    boundary_unreachable_reason = ""
    selected_score = float(boundary.selected_score or 0.0)
    if spec.scenario_group == "boundary" and str(spec.target_tier).upper() in {"NEAR", "VIOLATION"}:
        if boundary.status != "hit" and selected_score < float(spec.target_score) * 0.7:
            boundary_unreachable_reason = "pf_ladder_did_not_reach_target_score"

    scenario_id = f"pf_surrogate_v3_canary::{_safe_id(area_id)}::{spec.scenario_family}"
    base = area_base.iloc[0].to_dict() if not area_base.empty else {}
    source_mix = sampled_sessions["source_dataset"].astype(str).value_counts().to_dict()
    use_case_mix = (
        sampled_sessions.get("session_use_case", pd.Series("unknown", index=sampled_sessions.index))
        .astype(str)
        .value_counts()
        .to_dict()
    )
    current_mix = (
        sampled_sessions.get("charger_current_type", pd.Series("unknown", index=sampled_sessions.index))
        .astype(str)
        .value_counts()
        .to_dict()
    )
    family_stack = ";".join(GENERATOR_FAMILIES)
    active_learning_score = abs(float(boundary.selected_score or 0.0) - spec.target_score)
    target_tier = str(spec.target_tier).upper()
    is_infeasible_probe = target_tier == "INFEASIBLE"
    spec.scenario_family.startswith("active_learning")
    diagnostic_reason = ""
    if spec.diagnostic and is_infeasible_probe:
        diagnostic_reason = "infeasible_classification_probe"
    elif spec.diagnostic:
        diagnostic_reason = "diagnostic_scenario"
    return {
        "scenario_id": scenario_id,
        "graph_id": scenario_id,
        "secondary_area_id": area_id,
        "scenario_suite": "pf_surrogate_v3",
        "pf_detail_mode": "critical",
        "scenario_family": spec.scenario_family,
        "scenario_group": spec.scenario_group,
        "target_tier": target_tier,
        "class_target_tier": target_tier,
        "class_target_subtier": "",
        "class_policy_target_version": class_policy_target_version,
        "class_balance_mode": class_balance_mode,
        "scenario_generation_role": _scenario_generation_role(spec),
        "default_training_candidate": bool(not spec.diagnostic),
        "do_not_use_for_default_training": bool(spec.diagnostic and not is_infeasible_probe),
        "do_not_use_for_regression_training": bool(is_infeasible_probe),
        "diagnostic_flag": bool(spec.diagnostic),
        "diagnostic_only_reason": diagnostic_reason,
        "force_classification_infeasible": bool(spec.force_classification_infeasible),
        "opf_proxy_candidate": bool(spec.opf_proxy_candidate),
        "eligible_for_gnn": bool(not spec.diagnostic or is_infeasible_probe),
        "eligible_for_opf_proxy": bool(spec.opf_proxy_candidate or target_tier in {"NEAR", "VIOLATION", "INFEASIBLE"}),
        "eligible_for_dashboard": True,
        "ev_activity_present": True,
        "ev_unservable_reason": "",
        "season_profile": season_profile,
        "evening_peak_overlap": _evening_peak_overlap(spec.scenario_family),
        "unbalance_proxy": False,
        "unbalance_proxy_factor": 1.0,
        "weak_feeder_targeted": bool("weak" in spec.scenario_family),
        "active_learning_source_run_id": "",
        "target_pcc_capacity_floor_kw": 0.0,
        "session_count": int(selected_count),
        "active_station_count": int(station_count),
        "total_ev_energy_kwh": float(total_energy),
        "total_ev_peak_kw": float(capped_peak),
        "raw_uncapped_ev_peak_kw": float(raw_peak),
        "pcc_headroom_kw": float(pcc_headroom),
        "pcc_utilisation_percent": float(100.0 * capped_peak / pcc_headroom),
        "pcc_cap_multiplier": cap_multiplier,
        "base_peak_kw": float(base.get("base_peak_kw", 0.0) or 0.0),
        "base_load_quality": str(base.get("base_load_quality", "unknown")),
        "base_load_measured_claim": bool(base.get("measured_load_claim", False)),
        "session_ids_json": json.dumps([str(value) for value in sampled_sessions["session_id"].tolist()]),
        "session_source_mix_json": json.dumps(source_mix, sort_keys=True),
        "session_use_case_mix_json": json.dumps(use_case_mix, sort_keys=True),
        "charger_current_mix_json": json.dumps(current_mix, sort_keys=True),
        "session_sampling_policy": _session_sampling_policy_name(spec.scenario_family),
        "active_asset_ids_json": json.dumps([str(value) for value in selected_pcc["asset_id"].tolist()]),
        "active_pcc_node_ids_json": json.dumps([str(value) for value in selected_pcc["pcc_node_id"].tolist()]),
        "empirical_replay_used": True,
        "stratified_sampling_used": True,
        "stratified_sample_u": float(stratum_row["u"]),
        "stratum": str(stratum_row["stratum"]),
        "design_sampler_used": "sobol+lhs",
        "sobol_adoption_level": float(sobol_row["adoption_level"]),
        "lhs_session_count_factor": float(lhs_row["session_count_factor"]),
        "count_growth_used": True,
        "count_growth_ladder_json": json.dumps([spec_row.session_count for spec_row in count_specs]),
        "count_growth_session_count": int(selected_count),
        "boundary_search_used": True,
        "boundary_search_method": "real_pf_guided" if used_real_pf_boundary else "synthetic_proxy",
        "real_pf_boundary_search_used": used_real_pf_boundary,
        "boundary_search_status": boundary.status,
        "boundary_target_hit": bool(boundary.status == "hit"),
        "boundary_selected_count": int(selected_count),
        "boundary_selected_score": selected_score,
        "boundary_unreachable_reason": boundary_unreachable_reason,
        "boundary_evaluated_counts_json": json.dumps(list(boundary.evaluated_counts)),
        "boundary_evaluated_scores_json": json.dumps(list(boundary.evaluated_scores)),
        "rare_event_sampling_used": bool("rare_infeasible_probe" in spec.scenario_family),
        "active_learning_hook_used": bool(spec.scenario_family.startswith("active_learning")),
        "active_learning_score": float(active_learning_score),
        "active_learning_reason": "near_boundary_uncertainty_hook" if spec.scenario_family.startswith("active_learning") else "",
        "scenario_reduction_method": "greedy_farthest_metadata",
        "scenario_reduction_selected": False,
        "representative_weight": 0.0,
        "generator_family_stack": family_stack,
        "global_alpha_used": False,
        "continuation_lambda": 1.0,
        "random_seed": int(random_seed),
        "area_index": int(area_index),
        "do_not_claim_hidden_ukpn_lv_cable_truth": True,
    }


def _scenario_generation_role(spec: ScenarioFamilySpec) -> str:
    if spec.scenario_family.startswith("active_learning"):
        return "active_learning"
    if spec.diagnostic:
        if str(spec.target_tier).upper() == "INFEASIBLE":
            return "infeasible_training"
        return "diagnostic_only"
    if spec.scenario_group == "boundary":
        return "boundary_training"
    return "production_realistic"


def _evening_peak_overlap(scenario_family: str) -> str:
    family = str(scenario_family).lower()
    if "evening" in family or "overnight" in family:
        return "full"
    if "near" in family or "violation" in family or "fleet" in family:
        return "partial"
    return "none"


def _severity_proxy(session_count: int, station_count: int, count_scale: float) -> float:
    return float((session_count / max(1.0, station_count * 3.0)) * count_scale)


def _sample_ev_sessions(
    ev_sessions: pd.DataFrame,
    n: int,
    random_seed: int,
    scenario_family: str = "",
) -> pd.DataFrame:
    positive = ev_sessions[pd.to_numeric(ev_sessions["energy_kwh"], errors="coerce").fillna(0.0) > 0].copy()
    if positive.empty:
        raise ValueError("No positive EV sessions are available")
    weights = _session_sampling_weights(positive, scenario_family)
    return positive.sample(
        n=n,
        replace=len(positive) < n,
        random_state=random_seed,
        weights=weights,
    ).reset_index(drop=True)


def _session_sampling_policy_name(scenario_family: str) -> str:
    family = str(scenario_family).lower()
    if "depot" in family or "fleet" in family:
        return "prefer_optimise_prime_depot_fleet_sessions"
    if "overnight" in family or "residential" in family or "private" in family:
        return "prefer_optimise_prime_residential_private_proxy_sessions"
    if "daytime" in family or "destination" in family or "workplace" in family:
        return "prefer_acn_workplace_destination_sessions"
    if "public" in family:
        return "prefer_dundee_public_sessions"
    return "balanced_empirical_session_mix"


def _session_sampling_weights(ev_sessions: pd.DataFrame, scenario_family: str) -> pd.Series:
    """Prefer source datasets that match the scenario family without excluding fallbacks.

    The weighting keeps every empirical source available, but it nudges the
    selected sessions toward the intended behavioral evidence: Dundee for
    public charging, ACN for workplace/destination charging, and Optimise Prime
    for home/private/depot/fleet-style charging.
    """

    source = ev_sessions.get("source_dataset", pd.Series("", index=ev_sessions.index)).astype(str).str.lower()
    site = ev_sessions.get("site_type", pd.Series("", index=ev_sessions.index)).astype(str).str.lower()
    use_case = ev_sessions.get("session_use_case", pd.Series("", index=ev_sessions.index)).astype(str).str.lower()
    current_type = ev_sessions.get("charger_current_type", pd.Series("", index=ev_sessions.index)).astype(str).str.lower()
    weights = pd.Series(1.0, index=ev_sessions.index, dtype=float)
    family = str(scenario_family).lower()

    if "depot" in family or "fleet" in family:
        weights += source.str.contains("optimise_prime", na=False).astype(float) * 8.0
        weights += site.str.contains("depot|fleet", na=False).astype(float) * 5.0
        weights += use_case.str.contains("depot|fleet", na=False).astype(float) * 5.0
    elif "overnight" in family or "residential" in family or "private" in family:
        weights += source.str.contains("optimise_prime", na=False).astype(float) * 5.0
        weights += site.str.contains("home|residential|fleet", na=False).astype(float) * 3.0
        weights += use_case.str.contains("home|residential", na=False).astype(float) * 8.0
        weights += current_type.eq("ac").astype(float) * 2.0
        weights += source.str.contains("dundee", na=False).astype(float) * 1.0
    elif "daytime" in family or "destination" in family or "workplace" in family:
        weights += source.str.contains("acn", na=False).astype(float) * 7.0
        weights += site.str.contains("workplace|office|destination", na=False).astype(float) * 4.0
        weights += use_case.str.contains("workplace", na=False).astype(float) * 7.0
        weights += current_type.eq("ac").astype(float) * 2.0
        weights += source.str.contains("dundee", na=False).astype(float) * 1.5
    elif "public" in family:
        weights += source.str.contains("dundee", na=False).astype(float) * 8.0
        weights += site.str.contains("public", na=False).astype(float) * 4.0
        weights += use_case.str.contains("public", na=False).astype(float) * 5.0
        weights += current_type.eq("dc").astype(float) * 3.0
        weights += source.str.contains("acn", na=False).astype(float) * 1.0

    if not np.isfinite(weights.to_numpy(dtype=float)).all() or float(weights.sum()) <= 0.0:
        return pd.Series(1.0, index=ev_sessions.index, dtype=float)
    return weights


def _rare_event_iteration(candidate_count: int, seed: int):
    rng = np.random.default_rng(seed)
    old_mean = np.full(3, 0.5)
    old_std = np.full(3, 0.2)
    samples = sample_gaussian_box(old_mean, old_std, max(candidate_count, 8), rng)
    scores = samples[:, 0] * 0.5 + samples[:, 1] * 0.3 + samples[:, 2] * 0.2
    return cross_entropy_gaussian_update(samples, scores, old_mean, old_std, elite_fraction=0.20)


def _apply_scenario_reduction_metadata(scenarios: pd.DataFrame, seed: int) -> pd.DataFrame:
    features = scenarios[
        [
            "total_ev_energy_kwh",
            "total_ev_peak_kw",
            "pcc_utilisation_percent",
            "boundary_selected_score",
            "active_learning_score",
        ]
    ].to_numpy(dtype=float)
    target_k = min(len(scenarios), max(1, len(scenarios) // 2))
    reduction = greedy_farthest_reduction(features, k=target_k, seed=seed)
    selected = list(reduction.selected_indices)
    scenarios = scenarios.copy()
    scenarios["scenario_reduction_selected"] = False
    scenarios["representative_weight"] = 0.0
    for selected_pos, row_index in enumerate(selected):
        scenarios.loc[scenarios.index[row_index], "scenario_reduction_selected"] = True
        scenarios.loc[scenarios.index[row_index], "representative_weight"] = float(reduction.weights[selected_pos])
    scenarios["scenario_reduction_method"] = reduction.method
    scenarios["scenario_reduction_mean_distance"] = float(reduction.mean_distance_to_selected)
    return scenarios


def _source_manifest(
    report_root: Path,
    output_root: Path,
    ev_sessions: pd.DataFrame,
    pcc_assignments: pd.DataFrame,
    base_loads: pd.DataFrame,
) -> dict[str, Any]:
    source_frames = {
        "ev_session_library": {
            "path": str(report_root / "ev_session_library.parquet"),
            "rows": int(len(ev_sessions)),
            "sources": sorted(str(value) for value in ev_sessions["source_dataset"].dropna().unique()),
        },
        "pcc_assignment": {
            "path": str(report_root / "pcc_assignment.parquet"),
            "rows": int(len(pcc_assignments)),
            "assigned_rows": int((pcc_assignments["status"].astype(str).str.lower() == "assigned").sum()),
        },
        "base_load_calibration": {
            "path": str(report_root / "base_load_calibration.parquet"),
            "rows": int(len(base_loads)),
            "quality_counts": {
                str(key): int(value)
                for key, value in base_loads["base_load_quality"].astype(str).value_counts().to_dict().items()
            },
        },
    }
    return {
        "created_for": str(output_root),
        "source_frames": source_frames,
        "caveat": "Representative UKPN/LPN synthetic LV digital twin; do not claim hidden UKPN LV cable truth.",
    }


def _scenario_manifest(
    cfg: ScenarioFactoryV3Config,
    output_root: Path,
    scenarios: pd.DataFrame,
    source_manifest: dict[str, Any],
    rare_event_iteration: dict[str, Any],
    rejections: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "snapshot": "pf_surrogate_v3_canary",
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_root": str(output_root),
        "scenario_suite": "pf_surrogate_v3",
        "pf_detail_mode": cfg.pf_detail_mode,
        "class_policy_target_version": cfg.class_policy_target_version,
        "season_profile": cfg.season_profile,
        "balanced_risk_canary_target": {
            "converged": {"SAFE": [0.20, 0.40], "NEAR": [0.25, 0.45], "VIOLATION": [0.25, 0.45]},
            "all_rows": {"INFEASIBLE": [0.05, 0.15]},
            "required_non_infeasible_subclasses": [
                "SAFE-1",
                "SAFE-2",
                "SAFE-3",
                "NEAR-1",
                "NEAR-2",
                "NEAR-3",
                "VIOLATION-1",
                "VIOLATION-2",
                "VIOLATION-3",
            ],
        },
        "area_count": int(scenarios["secondary_area_id"].nunique()),
        "scenario_count": int(len(scenarios)),
        "ev_active_scenario_count": int(scenarios["ev_activity_present"].sum()),
        "all_scenarios_have_ev_activity": bool(scenarios["ev_activity_present"].all()),
        "default_training_candidate_count": int(scenarios["default_training_candidate"].sum()),
        "diagnostic_scenario_count": int(scenarios["diagnostic_flag"].sum()),
        "generator_families": list(GENERATOR_FAMILIES),
        "generator_family_coverage": {family: True for family in GENERATOR_FAMILIES},
        "global_alpha_used": False,
        "alpha_policy": "global_alpha_disabled;count_growth_and_discrete_boundary_search_only",
        "full_generation_started": False,
        "scenario_reduction_selected_count": int(scenarios["scenario_reduction_selected"].sum()),
        "rare_event_iteration": rare_event_iteration,
        "active_learning_hook_present": bool(scenarios["active_learning_hook_used"].any()),
        "candidate_rejection_count": len(rejections),
        "source_manifest_hash": stable_json_hash(source_manifest),
        "do_not_claim_hidden_ukpn_lv_cable_truth": True,
        "caveat": "Canary scenario records only; PF/OPF labels are written by Agent 06 after this contract is satisfied.",
    }


def _render_family_balance_report(scenarios: pd.DataFrame, manifest: dict[str, Any]) -> str:
    family_counts = scenarios.groupby(["scenario_group", "scenario_family", "target_tier"], dropna=False).size().reset_index(name="count")
    source_mix = (
        scenarios[["scenario_family", "session_source_mix_json"]]
        .head(30)
        .rename(columns={"session_source_mix_json": "session_source_mix"})
    )
    lines = [
        "# Scenario Factory V3 Canary Family Balance",
        "",
        "This canary uses empirical EV session replay, stratified sampling, Sobol/LHS design, count-growth, boundary search, rare-event metadata, an active-learning hook, and scenario-reduction metadata.",
        "Global alpha is not used. Do not claim hidden UKPN LV cable truth.",
        "",
        "## Manifest Summary",
        "",
        f"- Area count: {manifest['area_count']}",
        f"- Scenario count: {manifest['scenario_count']}",
        f"- EV-active scenarios: {manifest['ev_active_scenario_count']}",
        f"- Full generation started: {manifest['full_generation_started']}",
        "",
        "## Family Counts",
        "",
        markdown_table(family_counts, max_rows=100),
        "",
        "## Example Session Source Mix",
        "",
        markdown_table(source_mix, max_rows=30),
    ]
    return "\n".join(lines)


def _safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value))[:120]
