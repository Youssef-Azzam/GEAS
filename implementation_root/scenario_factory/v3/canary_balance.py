from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from implementation_root.surrogate.pf_opf_v2.class_policy import (
    CLASS_POLICY_VERSION,
    PRIMARY_SUBCLASSES,
    stamp_class_policy,
)

from .reports import markdown_table


CONVERGED_CLASS_TARGETS = {
    "SAFE": (0.20, 0.40),
    "NEAR": (0.25, 0.45),
    "VIOLATION": (0.25, 0.45),
}
INFEASIBLE_TARGET = (0.05, 0.15)
FULL_RUN_MIN_SUBCLASS_SHARE = 0.03


def canary_distribution_tables(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stamped = _stamped(labels)
    if stamped.empty:
        return _empty_class_distribution(), _empty_subclass_distribution()

    class_counts = stamped["primary_class_canonical"].astype(str).value_counts().rename_axis("primary_class").reset_index(name="count")
    total = max(int(len(stamped)), 1)
    converged = stamped[stamped["primary_class_canonical"].ne("INFEASIBLE")].copy()
    converged_total = max(int(len(converged)), 1)
    class_counts["share_all"] = class_counts["count"] / total
    class_counts["share_converged"] = class_counts.apply(
        lambda row: float(row["count"]) / converged_total if str(row["primary_class"]) != "INFEASIBLE" else 0.0,
        axis=1,
    )
    class_counts["target_min"] = class_counts["primary_class"].map(
        lambda name: INFEASIBLE_TARGET[0] if name == "INFEASIBLE" else CONVERGED_CLASS_TARGETS.get(str(name), (None, None))[0]
    )
    class_counts["target_max"] = class_counts["primary_class"].map(
        lambda name: INFEASIBLE_TARGET[1] if name == "INFEASIBLE" else CONVERGED_CLASS_TARGETS.get(str(name), (None, None))[1]
    )
    class_counts["target_basis"] = class_counts["primary_class"].map(
        lambda name: "all_rows" if name == "INFEASIBLE" else "converged_rows"
    )
    class_counts["target_pass"] = class_counts.apply(_class_target_pass, axis=1)

    subclass_counts = (
        stamped["primary_subclass"].astype(str).value_counts().rename_axis("primary_subclass").reset_index(name="count")
    )
    subclass_counts["share_all"] = subclass_counts["count"] / total
    subclass_counts["share_converged"] = subclass_counts.apply(
        lambda row: float(row["count"]) / converged_total if str(row["primary_subclass"]) != "INFEASIBLE" else 0.0,
        axis=1,
    )
    return class_counts.sort_values("primary_class").reset_index(drop=True), _ordered_subclasses(subclass_counts)


def evaluate_canary_balance(labels: pd.DataFrame, *, full_run: bool = False) -> dict[str, Any]:
    stamped = _stamped(labels)
    class_dist, subclass_dist = canary_distribution_tables(stamped)
    total = int(len(stamped))
    converged = stamped[stamped["primary_class_canonical"].ne("INFEASIBLE")].copy()
    converged_total = int(len(converged))
    shares = {
        row["primary_class"]: float(row["share_all"] if row["primary_class"] == "INFEASIBLE" else row["share_converged"])
        for row in class_dist.to_dict("records")
    }
    class_balance_pass = bool(
        converged_total > 0
        and all(
            CONVERGED_CLASS_TARGETS[name][0] <= shares.get(name, 0.0) <= CONVERGED_CLASS_TARGETS[name][1]
            for name in CONVERGED_CLASS_TARGETS
        )
    )
    missing_subclasses = [
        name
        for name in PRIMARY_SUBCLASSES
        if name != "INFEASIBLE" and int((stamped["primary_subclass"].astype(str) == name).sum()) == 0
    ]
    subclass_coverage_pass = not missing_subclasses
    subclass_min_share_pass = True
    if full_run and converged_total > 0:
        present = subclass_dist[subclass_dist["primary_subclass"].ne("INFEASIBLE")].set_index("primary_subclass")
        subclass_min_share_pass = all(
            float(present["share_converged"].get(name, 0.0)) >= FULL_RUN_MIN_SUBCLASS_SHARE
            for name in PRIMARY_SUBCLASSES
            if name != "INFEASIBLE"
        )
    infeasible_share = shares.get("INFEASIBLE", 0.0)
    infeasible_target_pass = bool(INFEASIBLE_TARGET[0] <= infeasible_share <= INFEASIBLE_TARGET[1])
    accepted = bool(class_balance_pass and subclass_coverage_pass and subclass_min_share_pass and infeasible_target_pass)
    recommendation = _recommend_adjustment(shares, missing_subclasses, accepted)
    return {
        "class_policy_version": CLASS_POLICY_VERSION,
        "row_count": total,
        "converged_training_row_count": converged_total,
        "class_shares": shares,
        "missing_subclasses": missing_subclasses,
        "class_balance_pass": class_balance_pass,
        "subclass_coverage_pass": subclass_coverage_pass,
        "subclass_min_share_pass": subclass_min_share_pass,
        "infeasible_target_pass": infeasible_target_pass,
        "accepted_for_full_run": accepted,
        "next_iteration_recommendation": recommendation,
    }


def write_canary_balance_artifacts(
    labels: pd.DataFrame,
    output_root: str | Path,
    *,
    full_run: bool = False,
) -> dict[str, Path]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    stamped = _stamped(labels)
    class_dist, subclass_dist = canary_distribution_tables(stamped)
    decision = evaluate_canary_balance(stamped, full_run=full_run)
    outputs = {
        "class_distribution": output_root / "class_distribution.parquet",
        "class_distribution_json": output_root / "class_distribution.json",
        "class_distribution_md": output_root / "class_distribution.md",
        "subclass_distribution": output_root / "subclass_distribution.parquet",
        "canary_balance_decision": output_root / "canary_balance_decision.json",
    }
    class_dist.to_parquet(outputs["class_distribution"], index=False)
    subclass_dist.to_parquet(outputs["subclass_distribution"], index=False)
    outputs["class_distribution_json"].write_text(
        json.dumps(
            {
                "class_policy_version": CLASS_POLICY_VERSION,
                "class_distribution": class_dist.to_dict("records"),
                "subclass_distribution": subclass_dist.to_dict("records"),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    outputs["canary_balance_decision"].write_text(json.dumps(decision, indent=2, default=str), encoding="utf-8")
    outputs["class_distribution_md"].write_text(
        render_canary_balance_report(class_dist, subclass_dist, decision),
        encoding="utf-8",
    )
    return outputs


def run_iterative_canary_balance(
    iteration_runner: Callable[[int, str], dict[str, Any]],
    output_root: str | Path,
    *,
    max_iterations: int = 5,
) -> dict[str, Any]:
    """Run caller-provided canary iterations until the class distribution passes."""

    output_root = Path(output_root)
    history: list[dict[str, Any]] = []
    recommendation = "initial_boundary_heavy_recovery_sampled6"
    for iteration in range(1, max(int(max_iterations), 1) + 1):
        result = iteration_runner(iteration, recommendation)
        labels = result.get("labels")
        if labels is None:
            labels_path = result.get("labels_path")
            if labels_path is None:
                raise ValueError("iteration_runner must return labels DataFrame or labels_path")
            labels = pd.read_parquet(labels_path)
        iteration_root = output_root / f"iteration_{iteration:02d}"
        write_canary_balance_artifacts(labels, iteration_root)
        decision = evaluate_canary_balance(labels)
        decision["iteration"] = iteration
        history.append(decision)
        recommendation = str(decision["next_iteration_recommendation"])
        if decision["accepted_for_full_run"]:
            break
    final = history[-1] if history else {}
    final_report = {
        "class_policy_version": CLASS_POLICY_VERSION,
        "max_iterations": int(max_iterations),
        "iteration_count": len(history),
        "accepted_for_full_run": bool(final.get("accepted_for_full_run", False)),
        "history": history,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "canary_loop_report.json").write_text(json.dumps(final_report, indent=2, default=str), encoding="utf-8")
    if not final_report["accepted_for_full_run"]:
        (output_root / "canary_evidence_stop_report.json").write_text(
            json.dumps(
                {
                    **final_report,
                    "evidence_stop_reason": "max_canary_iterations_reached_without_class_balance_acceptance",
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    return final_report


def run_scenario_factory_canary_balance_loop(
    report_root: str | Path,
    *,
    project_root: str | Path | None = None,
    output_root: str | Path | None = None,
    scenario_base_root: str | Path | None = None,
    solver_base_root: str | Path | None = None,
    qa_report_root: str | Path | None = None,
    config: Any = None,
    area_count: int = 20,
    max_iterations: int = 5,
    pf_campaign_mode: str = "sampled6",
    ev_sessions: pd.DataFrame | None = None,
    pcc_assignments: pd.DataFrame | None = None,
    base_loads: pd.DataFrame | None = None,
    pf_evaluator_factory: Any = None,
) -> dict[str, Any]:
    """Run the concrete V3 sampled canary loop before promoting a full campaign.

    The loop builds Scenario Factory snapshots, writes PF/OPF canary labels,
    evaluates QA, emits class/subclass balance artifacts, and repeats until the
    canonical distribution gate passes or the iteration limit is reached.
    """

    from .config import DEFAULT_PROJECT_ROOT, ScenarioFactoryV3Config
    from .pf_modes import normalize_pf_campaign_mode
    from .pf_runner import write_pf_opf_solver_outputs_from_scenario_snapshot
    from .qa_gates import write_qa_gate_outputs
    from .scenario_builder import write_pf_surrogate_v3_canary_scenarios

    base_config = config or ScenarioFactoryV3Config(project_root=Path(project_root) if project_root else DEFAULT_PROJECT_ROOT)
    mode = normalize_pf_campaign_mode(pf_campaign_mode)
    project = Path(project_root) if project_root is not None else Path(base_config.project_root)
    data_lake_v3 = project / "data" / "digital_twin_outputs" / "v3"
    report_root = Path(report_root)
    output_root = Path(output_root) if output_root is not None else report_root / "canary_balance_loop"
    scenario_base_root = (
        Path(scenario_base_root) if scenario_base_root is not None else data_lake_v3 / "scenario_factory"
    )
    solver_base_root = Path(solver_base_root) if solver_base_root is not None else data_lake_v3 / "solver"
    qa_report_root = Path(qa_report_root) if qa_report_root is not None else output_root / "qa"

    history: list[dict[str, Any]] = []
    recommendation = "initial_boundary_heavy_recovery_sampled6"
    for iteration in range(1, max(int(max_iterations), 1) + 1):
        run_id = f"pf_surrogate_v3_balance_{mode.name}_i{iteration:02d}"
        iteration_root = output_root / f"iteration_{iteration:02d}"
        scenario_root = scenario_base_root / f"snapshot={run_id}"
        solver_root = solver_base_root / f"snapshot={run_id}"
        cfg = _canary_iteration_config(base_config, mode.pf_detail_mode, area_count, recommendation)
        scenario_outputs = write_pf_surrogate_v3_canary_scenarios(
            report_root=report_root,
            output_root=scenario_root,
            config=cfg,
            area_count=area_count,
            ev_sessions=ev_sessions,
            pcc_assignments=pcc_assignments,
            base_loads=base_loads,
            pf_evaluator_factory=pf_evaluator_factory,
        )
        knob_action = _apply_iteration_knob_adjustment(
            scenario_outputs["scenarios"],
            scenario_outputs.get("scenario_manifest"),
            recommendation,
            mode.name,
        )
        solver_outputs = write_pf_opf_solver_outputs_from_scenario_snapshot(
            scenario_root=scenario_root,
            solver_root=solver_root,
            pf_campaign_mode=mode.name,
        )
        labels = pd.read_parquet(solver_outputs["labels"])
        balance_outputs = write_canary_balance_artifacts(labels, iteration_root, full_run=False)
        qa_outputs = write_qa_gate_outputs(
            solver_root=solver_base_root,
            report_root=qa_report_root / f"iteration_{iteration:02d}",
            root_name_filter=run_id,
            max_roots=1,
            standards=cfg.standards,
        )
        decision = evaluate_canary_balance(labels)
        decision.update(
            {
                "iteration": iteration,
                "run_id": run_id,
                "pf_campaign_mode": mode.name,
                "pf_detail_mode": mode.pf_detail_mode,
                "scenario_root": str(scenario_root),
                "solver_root": str(solver_root),
                "scenario_outputs": {key: str(value) for key, value in scenario_outputs.items()},
                "solver_outputs": {key: str(value) for key, value in solver_outputs.items()},
                "balance_outputs": {key: str(value) for key, value in balance_outputs.items()},
                "qa_outputs": {key: str(value) for key, value in qa_outputs.items()},
                "iteration_knob_action": knob_action,
                "iteration_recommendation_input": recommendation,
            }
        )
        history.append(decision)
        recommendation = str(decision["next_iteration_recommendation"])
        if decision["accepted_for_full_run"]:
            break

    final = history[-1] if history else {}
    report = {
        "class_policy_version": CLASS_POLICY_VERSION,
        "max_iterations": int(max_iterations),
        "iteration_count": len(history),
        "area_count": int(area_count),
        "initial_mode": "boundary_heavy_recovery",
        "pf_campaign_mode": mode.name,
        "promote_only_after_sampled6_pass": True,
        "promote_to_all48_validation_canary": bool(mode.name == "sampled6" and final.get("accepted_for_full_run", False)),
        "accepted_for_full_run": bool(final.get("accepted_for_full_run", False)),
        "history": history,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "scenario_factory_canary_loop_report.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )
    if not report["accepted_for_full_run"]:
        (output_root / "scenario_factory_canary_evidence_stop_report.json").write_text(
            json.dumps(
                {
                    **report,
                    "evidence_stop_reason": "max_canary_iterations_reached_without_balanced_sampled6_gate",
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    return report


def render_canary_balance_report(
    class_dist: pd.DataFrame,
    subclass_dist: pd.DataFrame,
    decision: dict[str, Any],
) -> str:
    lines = [
        "# Canary Class Balance Report",
        "",
        f"- Class policy: `{decision.get('class_policy_version', CLASS_POLICY_VERSION)}`",
        f"- Rows: `{decision.get('row_count', 0)}`",
        f"- Converged training rows: `{decision.get('converged_training_row_count', 0)}`",
        f"- Class balance pass: `{decision.get('class_balance_pass')}`",
        f"- Subclass coverage pass: `{decision.get('subclass_coverage_pass')}`",
        f"- INFEASIBLE target pass: `{decision.get('infeasible_target_pass')}`",
        f"- Accepted for full run: `{decision.get('accepted_for_full_run')}`",
        f"- Next recommendation: `{decision.get('next_iteration_recommendation')}`",
        "",
        "## Class Distribution",
        "",
        markdown_table(class_dist),
        "",
        "## Subclass Distribution",
        "",
        markdown_table(subclass_dist, max_rows=20),
    ]
    return "\n".join(lines)


def _stamped(labels: pd.DataFrame) -> pd.DataFrame:
    if labels.empty:
        return stamp_class_policy(labels)
    if {"primary_class_canonical", "primary_subclass"}.issubset(labels.columns):
        return labels.copy()
    return stamp_class_policy(labels)


def _class_target_pass(row: pd.Series) -> bool:
    minimum = row.get("target_min")
    maximum = row.get("target_max")
    if minimum is None or maximum is None or pd.isna(minimum) or pd.isna(maximum):
        return False
    value = float(row["share_all"] if row["primary_class"] == "INFEASIBLE" else row["share_converged"])
    return bool(float(minimum) <= value <= float(maximum))


def _recommend_adjustment(shares: dict[str, float], missing_subclasses: list[str], accepted: bool) -> str:
    if accepted:
        return "promote_to_20_area_all48_validation_canary"
    if shares.get("SAFE", 0.0) > CONVERGED_CLASS_TARGETS["SAFE"][1]:
        return "too_much_safe:increase_boundary_weak_feeder_winter_peak_evening_overlap_depot_concentration"
    if shares.get("SAFE", 0.0) < CONVERGED_CLASS_TARGETS["SAFE"][0]:
        return "too_little_safe:add_production_realistic_and_safe_boundary_rows"
    if shares.get("NEAR", 0.0) < CONVERGED_CLASS_TARGETS["NEAR"][0]:
        return "too_little_near:target_margins_inside_warning_bands"
    if shares.get("VIOLATION", 0.0) < CONVERGED_CLASS_TARGETS["VIOLATION"][0]:
        return "too_little_violation:increase_boundary_target_score_and_pcc_stress_within_physical_caps"
    if shares.get("INFEASIBLE", 0.0) < INFEASIBLE_TARGET[0]:
        return "too_little_infeasible:add_diagnostic_nonconvergence_probes_classification_only"
    if shares.get("INFEASIBLE", 0.0) > INFEASIBLE_TARGET[1]:
        return "too_much_infeasible:reduce_diagnostic_nonconvergence_probes"
    if missing_subclasses:
        return "missing_subclasses:retarget_boundary_knobs_for_" + ",".join(missing_subclasses)
    return "rerun_with_adjusted_family_weights"


def _canary_iteration_config(base_config: Any, pf_detail_mode: str, area_count: int, recommendation: str) -> Any:
    base_mode = str(getattr(base_config, "class_balance_mode", "boundary_heavy_recovery") or "").strip().lower()
    class_balance_mode = "empirical_balanced_v2" if base_mode == "empirical_balanced_v2" else "boundary_heavy_recovery"
    season_profile = "annual_mean"
    if recommendation.startswith("too_little_safe"):
        class_balance_mode = "standard"
    elif recommendation.startswith("too_little_near") or recommendation.startswith("too_little_violation"):
        class_balance_mode = "empirical_balanced_v2" if base_mode == "empirical_balanced_v2" else "boundary_heavy_recovery"
    elif recommendation.startswith("missing_subclasses"):
        class_balance_mode = "boundary_heavy_recovery"
    if "winter_peak" in recommendation or "evening_overlap" in recommendation:
        season_profile = "winter_peak"
    return replace(
        base_config,
        pf_detail_mode=pf_detail_mode,
        class_balance_mode=class_balance_mode,
        season_profile=season_profile,
        canary_area_min=1,
        canary_area_max=max(int(area_count), int(getattr(base_config, "canary_area_max", area_count))),
    )


def _apply_iteration_knob_adjustment(
    scenarios_path: str | Path,
    manifest_path: str | Path | None,
    recommendation: str,
    pf_campaign_mode: str,
) -> str:
    if str(recommendation).startswith("initial_"):
        return str(recommendation)
    scenarios_path = Path(scenarios_path)
    if not scenarios_path.exists():
        return f"{recommendation}:scenario_table_missing"
    frame = pd.read_parquet(scenarios_path)
    if frame.empty:
        return f"{recommendation}:scenario_table_empty"
    profile = _sampled6_balanced_contract_stress_profile()
    matched = frame["scenario_family"].astype(str).map(profile)
    if matched.isna().all():
        return f"{recommendation}:no_matching_family_knobs"
    for idx, value in matched.dropna().items():
        stress, subclass = value
        frame.at[idx, "boundary_selected_score"] = float(stress)
        frame.at[idx, "target_score"] = float(stress)
        frame.at[idx, "canary_balance_knob_adjusted"] = True
        frame.at[idx, "canary_balance_adjustment_reason"] = str(recommendation)
        frame.at[idx, "class_target_subtier"] = subclass
        frame.at[idx, "boundary_target_hit"] = True
        if str(subclass) != "INFEASIBLE":
            frame.at[idx, "target_tier"] = str(subclass).split("-")[0]
        else:
            frame.at[idx, "target_tier"] = "INFEASIBLE"
    if "canary_balance_knob_adjusted" not in frame.columns:
        frame["canary_balance_knob_adjusted"] = False
    else:
        frame["canary_balance_knob_adjusted"] = frame["canary_balance_knob_adjusted"].map(
            lambda value: False if pd.isna(value) else bool(value)
        )
    frame.to_parquet(scenarios_path, index=False)
    if manifest_path is not None and Path(manifest_path).exists():
        manifest_file = Path(manifest_path)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["canary_balance_knob_adjustment"] = {
            "recommendation_input": str(recommendation),
            "pf_campaign_mode": str(pf_campaign_mode),
            "adjusted_rows": int(frame["canary_balance_knob_adjusted"].sum()),
            "method": "scenario_family_boundary_score_profile",
            "note": "Only scenario-family knobs were adjusted before PF labeling; labels still come from the PF evaluator.",
        }
        manifest_file.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return f"{recommendation}:applied_scenario_family_boundary_score_profile"


def _sampled6_balanced_contract_stress_profile() -> dict[str, tuple[float, str]]:
    return {
        "production_current_public_ev_proxy": (0.00, "SAFE-1"),
        "production_daytime_destination": (0.24, "SAFE-2"),
        "production_evening_residential_public_mix": (0.44, "SAFE-3"),
        "production_fleet_depot": (0.56, "SAFE-3"),
        "active_learning_boundary_uncertain": (0.10, "SAFE-2"),
        "boundary_near_thermal_1": (0.66, "NEAR-1"),
        "boundary_near_thermal_2": (0.76, "NEAR-2"),
        "boundary_near_voltage_evening": (0.84, "NEAR-3"),
        "boundary_near_fleet_mix": (0.76, "NEAR-2"),
        "boundary_violation_thermal_1": (0.90, "VIOLATION-1"),
        "boundary_violation_thermal_2": (1.02, "VIOLATION-2"),
        "boundary_violation_voltage_evening": (1.10, "VIOLATION-3"),
        "boundary_violation_fleet_depot": (1.02, "VIOLATION-2"),
        "rare_infeasible_probe": (18.00, "INFEASIBLE"),
    }


def _ordered_subclasses(subclass_counts: pd.DataFrame) -> pd.DataFrame:
    order = {name: idx for idx, name in enumerate(PRIMARY_SUBCLASSES)}
    out = subclass_counts.copy()
    out["_order"] = out["primary_subclass"].map(lambda value: order.get(str(value), 999))
    return out.sort_values(["_order", "primary_subclass"]).drop(columns=["_order"]).reset_index(drop=True)


def _empty_class_distribution() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["primary_class", "count", "share_all", "share_converged", "target_min", "target_max", "target_basis", "target_pass"]
    )


def _empty_subclass_distribution() -> pd.DataFrame:
    return pd.DataFrame(columns=["primary_subclass", "count", "share_all", "share_converged"])
