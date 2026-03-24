from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BATCH_ID = "phase4_phase39_small_label_bank_001"
LABEL_BANK_ROOT = Path("implementation_root/label_bank")
SCENARIO_ROOT = Path("implementation_root/scenario_factory") / f"snapshot={BATCH_ID}"
SOLVER_ROOT = Path("implementation_root/solver") / f"snapshot={BATCH_ID}"
GATE_JSON = LABEL_BANK_ROOT / "phase39_small_expansion_topology_gate.json"
OUTPUT_JSON = LABEL_BANK_ROOT / "phase39_small_label_bank_audit.json"
OUTPUT_MD = LABEL_BANK_ROOT / "phase39_small_label_bank_audit.md"
LINE_FORMULA_TOLERANCE = 1e-5


def main() -> None:
    LABEL_BANK_ROOT.mkdir(parents=True, exist_ok=True)
    gate = json.loads(GATE_JSON.read_text(encoding="utf-8"))

    manifest = pd.read_parquet(SCENARIO_ROOT / "scenario_manifest.parquet")
    injections = pd.read_parquet(SCENARIO_ROOT / "injection_timeseries.parquet")
    nodal = pd.read_parquet(SCENARIO_ROOT / "nodal_injections.parquet")
    steps = pd.read_parquet(SOLVER_ROOT / "solver_step_results.parquet")
    bus = pd.read_parquet(SOLVER_ROOT / "solver_bus_step_results.parquet")
    lines = pd.read_parquet(SOLVER_ROOT / "solver_line_step_results.parquet")
    trafos = pd.read_parquet(SOLVER_ROOT / "solver_trafo_step_results.parquet")
    summary = pd.read_parquet(SOLVER_ROOT / "solver_scenario_summary.parquet")
    convergence = pd.read_parquet(SOLVER_ROOT / "convergence_log.parquet")

    qa_pass_ids = {str(row["topology_candidate_id"]) for row in gate.get("selected_topology_candidates", [])}
    used_ids = set(manifest["topology_candidate_id"].fillna("").astype(str))
    qa_fail_consumed = sorted(used_ids - qa_pass_ids)

    base_purity = _base_no_ev_purity(manifest, injections, nodal)
    ordering = _scenario_ordering(injections)
    diversity = _public_ev_profile_diversity(nodal)
    nonconvergence = _nonconvergence(steps, convergence, summary)
    line_formula = _line_formula(lines)
    critical = _critical_attribution(summary, steps)
    preservation = _preservation(
        {
            "scenario_manifest": manifest,
            "injection_timeseries": injections,
            "nodal_injections": nodal,
            "solver_step_results": steps,
            "solver_bus_step_results": bus,
            "solver_line_step_results": lines,
            "solver_trafo_step_results": trafos,
            "solver_scenario_summary": summary,
            "convergence_log": convergence,
        }
    )
    caveats = _caveats(manifest)

    scenario_counts = summary["scenario_family"].value_counts().sort_index().to_dict()
    clean_label_steps = int((steps["converged"].astype(bool) & steps["label_valid"].astype(bool)).sum())
    invalid_label_steps = int((~steps["label_valid"].astype(bool)).sum())
    violating_scenarios = int(summary["overall_tier"].astype(str).eq("violation").sum())
    violating_steps = int(steps["overall_tier"].astype(str).eq("violation").sum())

    hard_failures = []
    if qa_fail_consumed:
        hard_failures.append("qa_fail_candidate_consumed")
    if not base_purity["pass"]:
        hard_failures.append("base_no_ev_contamination")
    if not ordering["pass"]:
        hard_failures.append("public_ev_scenario_ordering_failed")
    if not nonconvergence["pass"]:
        hard_failures.append("nonconvergence_label_semantics_failed")
    if not line_formula["pass"]:
        hard_failures.append("line_loading_formula_failed")
    if not critical["pass"]:
        hard_failures.append("critical_element_attribution_missing")
    if not preservation["pass"]:
        hard_failures.append("identity_preservation_missing")
    if not caveats["pass"]:
        hard_failures.append("caveats_missing")

    soft_caveats = [
        "Small expansion only; not a full label bank.",
        "High public-EV pressure excluded because no selected high-EV topology passed the gate.",
        "Representative RNM-lite topology is not exact hidden UKPN LV cable truth.",
        "External validation is still pilot-level; full UKPN/Six UK LV/CIGRE/UKGDS validation is not complete.",
        "Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain gated limitations.",
    ]
    if not diversity["pass"]:
        soft_caveats.append("Public-EV profile diversity check did not pass strongly enough for full label-bank use.")

    if hard_failures:
        verdict = "SMALL_LABEL_BANK_FAIL"
    elif soft_caveats:
        verdict = "SMALL_LABEL_BANK_PASS_WITH_CAVEATS"
    else:
        verdict = "SMALL_LABEL_BANK_PASS"

    audit = {
        "artifact": "phase39_small_label_bank_audit",
        "scenario_batch_id": BATCH_ID,
        "phase3_9_snapshot_id": gate.get("phase3_9_snapshot_id"),
        "phase4_snapshot_id": BATCH_ID,
        "verdict": verdict,
        "data_quality_score": _data_quality_score(hard_failures, diversity["pass"]),
        "scenario_count": int(len(summary)),
        "scenario_family_counts": {str(k): int(v) for k, v in scenario_counts.items()},
        "used_topology_candidate_count": int(len(used_ids)),
        "used_secondary_area_count": int(manifest["secondary_area_id"].nunique()),
        "qa_fail_candidates_consumed": qa_fail_consumed,
        "clean_label_steps": clean_label_steps,
        "invalid_label_steps": invalid_label_steps,
        "nonconverged_label_steps": int(nonconvergence["nonconverged_step_count"]),
        "violating_scenarios": violating_scenarios,
        "violating_solver_steps": violating_steps,
        "base_no_ev_purity": base_purity,
        "scenario_ordering": ordering,
        "public_ev_activity_and_diversity": diversity,
        "nonconvergence": nonconvergence,
        "line_loading_formula": line_formula,
        "critical_element_attribution": critical,
        "identity_preservation": preservation,
        "caveats_preservation": caveats,
        "hard_failures": hard_failures,
        "caveats": soft_caveats,
    }

    OUTPUT_JSON.write_text(json.dumps(_clean(audit), indent=2, allow_nan=False), encoding="utf-8")
    OUTPUT_MD.write_text(_markdown(audit), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in [
        "verdict",
        "scenario_count",
        "used_topology_candidate_count",
        "used_secondary_area_count",
        "clean_label_steps",
        "invalid_label_steps",
        "violating_scenarios",
        "violating_solver_steps",
    ]}, indent=2))


def _base_no_ev_purity(manifest: pd.DataFrame, injections: pd.DataFrame, nodal: pd.DataFrame) -> dict[str, Any]:
    base_manifest = manifest[manifest["scenario_family"].astype(str).eq("base_no_ev")]
    base_injections = injections[injections["scenario_family"].astype(str).eq("base_no_ev")]
    base_nodal = nodal[nodal["scenario_family"].astype(str).eq("base_no_ev")]
    public_rows = base_nodal[
        base_nodal.get("source_policy", pd.Series(dtype=str)).fillna("").astype(str).str.contains("public_ev", case=False, na=False)
    ]
    depot_rows = base_nodal[
        base_nodal.get("source_policy", pd.Series(dtype=str)).fillna("").astype(str).str.contains("depot", case=False, na=False)
    ]
    public_kw = float(pd.to_numeric(base_injections.get("public_ev_kw", 0.0), errors="coerce").fillna(0.0).sum())
    depot_kw = float(pd.to_numeric(base_injections.get("depot_ev_kw", 0.0), errors="coerce").fillna(0.0).sum())
    checks = {
        "manifest_public_ev_multiplier_zero": bool((pd.to_numeric(base_manifest["public_ev_multiplier"], errors="coerce").fillna(0.0) == 0.0).all()),
        "manifest_depot_ev_multiplier_zero": bool((pd.to_numeric(base_manifest["depot_ev_multiplier"], errors="coerce").fillna(0.0) == 0.0).all()),
        "public_ev_kw_sum_zero": bool(abs(public_kw) <= 1e-9),
        "depot_ev_kw_sum_zero": bool(abs(depot_kw) <= 1e-9),
        "no_public_ev_ambient_rows": bool(public_rows.empty),
        "no_depot_ev_rows": bool(depot_rows.empty),
    }
    return {
        "pass": bool(all(checks.values())),
        "base_scenario_count": int(len(base_manifest)),
        "public_ev_kw_sum": public_kw,
        "depot_ev_kw_sum": depot_kw,
        "checks": checks,
    }


def _scenario_ordering(injections: pd.DataFrame) -> dict[str, Any]:
    sums = injections.groupby("scenario_family", dropna=False)["public_ev_kw"].sum().to_dict()
    low = float(sums.get("public_ev_pressure_low", 0.0))
    medium = float(sums.get("public_ev_pressure_medium", 0.0))
    base = float(sums.get("base_no_ev", 0.0))
    high_present = "public_ev_pressure_high" in sums
    checks = {
        "base_no_ev_public_ev_kw_zero": bool(abs(base) <= 1e-9),
        "low_public_ev_kw_positive": bool(low > 0.0),
        "medium_public_ev_kw_gt_low": bool(medium > low),
        "high_family_not_run_by_gate": bool(not high_present),
    }
    return {
        "pass": bool(all(checks.values())),
        "aggregate_public_ev_kw_by_family": {str(k): float(v) for k, v in sums.items()},
        "checks": checks,
    }


def _public_ev_profile_diversity(nodal: pd.DataFrame) -> dict[str, Any]:
    source = nodal.get("source_policy", pd.Series(dtype=str)).fillna("").astype(str)
    public = nodal[source.str.contains("public_ev", case=False, na=False)].copy()
    public["active_power_kw"] = pd.to_numeric(public.get("active_power_kw", 0.0), errors="coerce").fillna(0.0)
    active = public[public["active_power_kw"].gt(0.0)].copy()
    result = {
        "active_public_ev_rows": int(len(active)),
        "active_station_count": int(active["asset_id"].nunique()) if "asset_id" in active.columns else 0,
        "unique_profile_shape_id_count": int(active["profile_shape_id"].nunique()) if "profile_shape_id" in active.columns and not active.empty else 0,
        "unique_normalized_profile_count": 0,
        "all_pairwise_correlations_one": False,
        "max_station_capacity_exceedance_kw": 0.0,
        "station_capacity_pass": True,
        "pass": False,
    }
    if active.empty:
        return result

    if "station_capacity_kw" in active.columns:
        exceed = (
            pd.to_numeric(active["active_power_kw"], errors="coerce").fillna(0.0)
            - pd.to_numeric(active["station_capacity_kw"], errors="coerce").fillna(math.inf)
        ).max()
        result["max_station_capacity_exceedance_kw"] = float(max(exceed, 0.0))
        result["station_capacity_pass"] = bool(result["max_station_capacity_exceedance_kw"] <= 1e-6)

    pivot = (
        active.groupby(["scenario_family", "asset_id", "step"], dropna=False)["active_power_kw"]
        .sum()
        .reset_index()
        .pivot_table(index="step", columns=["scenario_family", "asset_id"], values="active_power_kw", fill_value=0.0)
    )
    if not pivot.empty:
        maxes = pivot.max(axis=0).replace(0.0, np.nan)
        normalized = pivot.divide(maxes, axis=1).fillna(0.0)
        profiles = {tuple(np.round(normalized[column].to_numpy(dtype=float), 5)) for column in normalized.columns}
        result["unique_normalized_profile_count"] = int(len(profiles))
        if normalized.shape[1] > 1:
            corr = normalized.corr().to_numpy(dtype=float)
            off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
            off_diag = off_diag[~np.isnan(off_diag)]
            result["all_pairwise_correlations_one"] = bool(len(off_diag) > 0 and np.all(np.abs(off_diag - 1.0) <= 1e-9))

    result["pass"] = bool(
        result["active_public_ev_rows"] > 0
        and result["active_station_count"] > 1
        and result["unique_normalized_profile_count"] > 1
        and not result["all_pairwise_correlations_one"]
        and result["station_capacity_pass"]
    )
    return result


def _nonconvergence(steps: pd.DataFrame, convergence: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    nonconv = steps[~steps["converged"].astype(bool)].copy()
    invalid_nonconv = True
    if not nonconv.empty:
        invalid_nonconv = bool(
            (~nonconv["label_valid"].astype(bool)).all()
            and nonconv["exclude_from_regression_targets"].astype(bool).all()
            and nonconv["feasibility_class"].astype(str).eq("unknown_or_infeasible").all()
        )
    grouped = (
        steps.assign(nonconverged=(~steps["converged"].astype(bool)).astype(int))
        .groupby(["topology_candidate_id", "scenario_family"], dropna=False)
        .agg(step_count=("step", "count"), nonconverged_steps=("nonconverged", "sum"))
        .reset_index()
    )
    grouped["nonconvergence_rate"] = grouped["nonconverged_steps"] / grouped["step_count"].replace(0, np.nan)
    return {
        "pass": bool(invalid_nonconv),
        "nonconverged_step_count": int(len(nonconv)),
        "convergence_log_rows": int(len(convergence)),
        "summary_nonconvergence_rate_max": float(pd.to_numeric(summary.get("nonconvergence_rate", 0.0), errors="coerce").fillna(0.0).max()),
        "nonconvergence_by_candidate_family": _records(grouped),
    }


def _line_formula(lines: pd.DataFrame) -> dict[str, Any]:
    working = lines.copy()
    for column in ["i_from_ka", "i_to_ka", "max_i_ka", "loading_percent"]:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    valid = working["max_i_ka"].gt(0) & working[["i_from_ka", "i_to_ka", "loading_percent"]].notna().all(axis=1)
    recomputed = np.maximum(working.loc[valid, "i_from_ka"].abs(), working.loc[valid, "i_to_ka"].abs()) / working.loc[valid, "max_i_ka"] * 100.0
    diff = (recomputed - working.loc[valid, "loading_percent"]).abs()
    formula_fail_count = int(diff.gt(LINE_FORMULA_TOLERANCE).sum())
    return {
        "pass": bool(formula_fail_count == 0),
        "checked_line_step_rows": int(valid.sum()),
        "formula_fail_count": formula_fail_count,
        "max_abs_difference_percent": float(diff.max()) if len(diff) else 0.0,
        "tolerance_percent": LINE_FORMULA_TOLERANCE,
    }


def _critical_attribution(summary: pd.DataFrame, steps: pd.DataFrame) -> dict[str, Any]:
    required = [
        "critical_element_type",
        "critical_element_id",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
        "critical_step",
    ]
    scenario_violations = summary[summary["overall_tier"].astype(str).eq("violation")]
    step_violations = steps[steps["overall_tier"].astype(str).eq("violation")]
    scenario_missing = _missing_required_count(scenario_violations, required)
    step_missing = _missing_required_count(step_violations, required)
    source_counts = (
        scenario_violations["critical_element_source_class"].fillna("").astype(str).value_counts().to_dict()
        if not scenario_violations.empty
        else {}
    )
    return {
        "pass": bool(scenario_missing == 0 and step_missing == 0),
        "violating_scenario_count": int(len(scenario_violations)),
        "violating_step_count": int(len(step_violations)),
        "scenario_missing_required_count": int(scenario_missing),
        "step_missing_required_count": int(step_missing),
        "critical_element_source_class_counts": {str(k): int(v) for k, v in source_counts.items()},
    }


def _preservation(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    required = ["topology_candidate_id", "candidate_type", "secondary_area_id", "scenario_family"]
    table_checks = {}
    for name, frame in tables.items():
        missing_columns = [column for column in required if column not in frame.columns]
        null_counts = {
            column: int(frame[column].isna().sum() + frame[column].fillna("").astype(str).eq("").sum())
            for column in required
            if column in frame.columns
        }
        table_checks[name] = {
            "missing_columns": missing_columns,
            "blank_or_null_counts": null_counts,
            "pass": bool(not missing_columns and all(count == 0 for count in null_counts.values())),
        }
    return {
        "pass": bool(all(item["pass"] for item in table_checks.values())),
        "table_checks": table_checks,
    }


def _caveats(manifest: pd.DataFrame) -> dict[str, Any]:
    required_strings = [
        "unbalanced_3ph_not_validated",
        "harmonics_not_modelled",
        "transformer_thermal_ageing_not_modelled",
        "protection_fault_n1_not_modelled",
    ]
    caveat_text = " ".join(manifest.get("phase4_limitation_caveats", pd.Series(dtype=str)).fillna("").astype(str).tolist())
    checks = {item: item in caveat_text for item in required_strings}
    checks["topology_truth_status_present"] = bool(manifest.get("topology_truth_status", pd.Series(dtype=str)).fillna("").astype(str).ne("").all())
    checks["route_truth_status_present"] = bool(manifest.get("route_truth_status", pd.Series(dtype=str)).fillna("").astype(str).ne("").all())
    checks["screening_not_approval_caveat_in_data_caveats"] = bool(
        manifest.get("ukpn_data_caveats", pd.Series(dtype=str)).fillna("").astype(str).str.contains("hidden LV feeders are not observed", case=False, na=False).any()
    )
    return {"pass": bool(all(checks.values())), "checks": checks}


def _missing_required_count(frame: pd.DataFrame, columns: list[str]) -> int:
    if frame.empty:
        return 0
    missing = 0
    for column in columns:
        if column not in frame.columns:
            missing += len(frame)
            continue
        series = frame[column]
        missing += int(series.isna().sum() + series.fillna("").astype(str).eq("").sum())
    return missing


def _data_quality_score(hard_failures: list[str], diversity_pass: bool) -> int:
    score = 92
    score -= 20 * len(hard_failures)
    if not diversity_pass:
        score -= 8
    return max(0, min(100, score))


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [_clean(row) for row in frame.to_dict(orient="records")]


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(_clean(key)): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 / Phase 4 Small Label-Bank Audit",
        "",
        f"- Verdict: `{audit['verdict']}`",
        f"- Data Quality Score: {audit['data_quality_score']}/100",
        f"- Phase 3.9 snapshot: `{audit['phase3_9_snapshot_id']}`",
        f"- Phase 4 snapshot: `{audit['phase4_snapshot_id']}`",
        f"- Scenarios: {audit['scenario_count']}",
        f"- Used topology candidates: {audit['used_topology_candidate_count']}",
        f"- Used secondary areas: {audit['used_secondary_area_count']}",
        f"- Clean label steps: {audit['clean_label_steps']}",
        f"- Invalid label steps: {audit['invalid_label_steps']}",
        f"- Violating scenarios: {audit['violating_scenarios']}",
        f"- Violating solver steps: {audit['violating_solver_steps']}",
        "",
        "## Checks",
        "",
        f"- Base no-EV purity: `{audit['base_no_ev_purity']['pass']}`",
        f"- Public-EV scenario ordering: `{audit['scenario_ordering']['pass']}`",
        f"- Public-EV profile diversity: `{audit['public_ev_activity_and_diversity']['pass']}`",
        f"- Nonconvergence semantics: `{audit['nonconvergence']['pass']}`",
        f"- Line loading formula: `{audit['line_loading_formula']['pass']}`",
        f"- Critical element attribution: `{audit['critical_element_attribution']['pass']}`",
        f"- Identity preservation: `{audit['identity_preservation']['pass']}`",
        f"- Caveats preservation: `{audit['caveats_preservation']['pass']}`",
        "",
        "## Scenario Families",
        "",
    ]
    for family, count in audit["scenario_family_counts"].items():
        lines.append(f"- `{family}`: {count}")
    lines.extend(["", "## Public EV Loads", ""])
    for family, kw in audit["scenario_ordering"]["aggregate_public_ev_kw_by_family"].items():
        lines.append(f"- `{family}`: {kw:.3f} kW")
    lines.extend(["", "## Caveats", ""])
    for caveat in audit["caveats"]:
        lines.append(f"- {caveat}")
    if audit["hard_failures"]:
        lines.extend(["", "## Hard Failures", ""])
        for failure in audit["hard_failures"]:
            lines.append(f"- `{failure}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
