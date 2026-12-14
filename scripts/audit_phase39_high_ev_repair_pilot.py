from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd


PHASE39_ID = "phase39_4_high_ev_repair_010"
PHASE4_ID = "phase4_phase39_high_ev_repair_pilot_001"
PHASE39_ROOT = Path("implementation_root/topology/phase3_9") / f"snapshot={PHASE39_ID}"
PHASE4_SCENARIO_ROOT = Path("implementation_root/scenario_factory") / f"snapshot={PHASE4_ID}"
PHASE4_SOLVER_ROOT = Path("implementation_root/solver") / f"snapshot={PHASE4_ID}"
OUTPUT_JSON = Path("implementation_root/topology/phase3_9/high_ev_repair_pilot_report.json")
OUTPUT_MD = Path("implementation_root/topology/phase3_9/high_ev_repair_pilot_report.md")


def main() -> None:
    candidates = pd.read_parquet(PHASE39_ROOT / "topology_candidates.parquet")
    qa = pd.read_parquet(PHASE39_ROOT / "base_powerflow_results.parquet")
    edges = gpd.read_parquet(PHASE39_ROOT / "electrical_edges.parquet")
    manifest = pd.read_parquet(PHASE4_SCENARIO_ROOT / "scenario_manifest.parquet")
    injections = pd.read_parquet(PHASE4_SCENARIO_ROOT / "injection_timeseries.parquet")
    steps = pd.read_parquet(PHASE4_SOLVER_ROOT / "solver_step_results.parquet")
    summary = pd.read_parquet(PHASE4_SOLVER_ROOT / "solver_scenario_summary.parquet")
    lines = pd.read_parquet(PHASE4_SOLVER_ROOT / "solver_line_step_results.parquet")

    qa_pass_ids = set(qa.loc[qa["qa_pass"].astype(bool), "topology_candidate_id"].astype(str))
    used_ids = set(manifest["topology_candidate_id"].astype(str))
    non_qa_pass_used = sorted(used_ids - qa_pass_ids)

    line_like = edges[edges["element_type"].astype(str).isin(["line", "service", "switch"])]
    mixed_voltage_line_count = int((line_like["from_vn_kv"].astype(float) != line_like["to_vn_kv"].astype(float)).sum())
    reinforcement_flags = {
        "all_candidates_reinforcement_study": bool(candidates["reinforcement_study"].fillna(False).astype(bool).all()),
        "all_candidates_non_production": bool((~candidates["production_label_allowed"].fillna(True).astype(bool)).all()),
        "all_phase4_scenarios_non_production": bool((~manifest["production_label_allowed"].fillna(True).astype(bool)).all()),
        "all_phase4_scenarios_stress_allowed": bool(manifest["stress_label_allowed"].fillna(False).astype(bool).all()),
    }

    ev_sums = injections.groupby("scenario_family", dropna=False)["public_ev_kw"].sum().to_dict()
    ordering = {
        "base_no_ev_zero": abs(float(ev_sums.get("base_no_ev", 0.0))) <= 1e-9,
        "low_positive": float(ev_sums.get("public_ev_pressure_low", 0.0)) > 0,
        "medium_gt_low": float(ev_sums.get("public_ev_pressure_medium", 0.0)) > float(ev_sums.get("public_ev_pressure_low", 0.0)),
        "high_gt_medium": float(ev_sums.get("public_ev_pressure_high", 0.0)) > float(ev_sums.get("public_ev_pressure_medium", 0.0)),
    }

    nonconverged_steps = steps[~steps["converged"].astype(bool)]
    nonconvergence_ok = bool(
        nonconverged_steps.empty
        or (
            (~nonconverged_steps["label_valid"].astype(bool)).all()
            and nonconverged_steps["exclude_from_regression_targets"].astype(bool).all()
        )
    )
    violations = summary[summary["overall_tier"].astype(str).eq("violation")].copy()
    violation_label_ok = bool(
        violations.empty
        or (
            violations["reinforcement_study"].astype(bool).all()
            and (~violations["production_label_allowed"].astype(bool)).all()
            and violations["stress_label_allowed"].astype(bool).all()
            and violations["label_usage_scope"].astype(str).eq(
                "engineering_stress_reinforcement_study_not_production_label"
            ).all()
        )
    )

    line_formula = _line_formula(lines)
    pass_checks = {
        "phase3_9_has_qa_pass_candidates": bool(qa["qa_pass"].astype(bool).sum() >= 1),
        "phase3_9_all_repair_candidates_qa_pass": bool(qa["qa_pass"].astype(bool).all()),
        "no_mixed_voltage_line_like_edges": mixed_voltage_line_count == 0,
        "phase4_uses_only_qa_pass_candidates": not non_qa_pass_used,
        "phase4_all_steps_converged": int((~steps["converged"].astype(bool)).sum()) == 0,
        "nonconvergence_label_semantics_ok": nonconvergence_ok,
        "reinforcement_flags_ok": all(reinforcement_flags.values()),
        "public_ev_ordering_ok": all(ordering.values()),
        "stress_violations_labelled_non_production": violation_label_ok,
        "line_loading_formula_ok": line_formula["pass"],
    }
    verdict = "HIGH_EV_REPAIR_PILOT_PASS_WITH_CAVEATS" if all(pass_checks.values()) else "HIGH_EV_REPAIR_PILOT_FAIL"

    report = {
        "artifact": "high_ev_repair_pilot_report",
        "phase3_9_snapshot_id": PHASE39_ID,
        "phase4_snapshot_id": PHASE4_ID,
        "verdict": verdict,
        "phase3_9": {
            "candidate_count": int(len(candidates)),
            "qa_pass_count": int(qa["qa_pass"].astype(bool).sum()),
            "qa_fail_count": int((~qa["qa_pass"].astype(bool)).sum()),
            "selected_area_count": int(candidates["secondary_area_id"].nunique()),
            "candidate_types": sorted(candidates["candidate_type"].dropna().astype(str).unique().tolist()),
            "mixed_voltage_line_like_edge_count": mixed_voltage_line_count,
            "v_min_min": _float(qa["v_min_pu"].min()),
            "line_loading_max_percent": _float(qa["line_loading_max_percent"].max()),
            "trafo_loading_max_percent": _float(qa["trafo_loading_max_percent"].max()),
        },
        "phase4": {
            "scenario_count": int(len(summary)),
            "solver_step_count": int(len(steps)),
            "nonconverged_step_count": int((~steps["converged"].astype(bool)).sum()),
            "clean_stress_label_steps": int((steps["converged"].astype(bool) & steps["label_valid"].astype(bool)).sum()),
            "invalid_label_steps": int((~steps["label_valid"].astype(bool)).sum()),
            "scenario_family_counts": {str(k): int(v) for k, v in summary["scenario_family"].value_counts().sort_index().items()},
            "overall_tier_counts": {str(k): int(v) for k, v in summary["overall_tier"].value_counts().sort_index().items()},
            "public_ev_kw_by_family": {str(k): float(v) for k, v in ev_sums.items()},
            "violating_scenario_count": int(len(violations)),
            "violating_step_count": int(steps["overall_tier"].astype(str).eq("violation").sum()),
            "violations": _records(
                violations[
                    [
                        "scenario_family",
                        "topology_candidate_id",
                        "candidate_type",
                        "critical_element_type",
                        "critical_element_id",
                        "critical_element_source_class",
                        "v_min_pu",
                        "line_loading_max_percent",
                        "trafo_loading_max_percent",
                        "label_usage_scope",
                    ]
                ]
            ),
        },
        "checks": pass_checks,
        "reinforcement_flags": reinforcement_flags,
        "public_ev_ordering": ordering,
        "line_loading_formula": line_formula,
        "non_qa_pass_candidates_used": non_qa_pass_used,
        "caveats": [
            "These are engineering stress/reinforcement candidates, not existing-grid truth.",
            "Do not use this high-EV repair snapshot as production labels.",
            "Violations are reinforcement-need screening labels, not operational approval.",
            "Central dense / meshed LV caveat remains active.",
            "Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 remain out of scope.",
        ],
    }

    OUTPUT_JSON.write_text(json.dumps(_clean(report), indent=2, allow_nan=False), encoding="utf-8")
    OUTPUT_MD.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"verdict": verdict, **report["phase3_9"], **report["phase4"]}, indent=2)[:2000])


def _line_formula(lines: pd.DataFrame) -> dict[str, Any]:
    working = lines.copy()
    for column in ["i_from_ka", "i_to_ka", "max_i_ka", "loading_percent"]:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    valid = working["max_i_ka"].gt(0) & working[["i_from_ka", "i_to_ka", "loading_percent"]].notna().all(axis=1)
    recomputed = np.maximum(working.loc[valid, "i_from_ka"].abs(), working.loc[valid, "i_to_ka"].abs()) / working.loc[valid, "max_i_ka"] * 100.0
    diff = (recomputed - working.loc[valid, "loading_percent"]).abs()
    return {
        "pass": bool(diff.le(1e-5).all()) if len(diff) else True,
        "checked_rows": int(valid.sum()),
        "max_abs_difference_percent": float(diff.max()) if len(diff) else 0.0,
    }


def _float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except Exception:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [_clean(row) for row in frame.to_dict(orient="records")]


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(_clean(k)): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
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


def _markdown(report: dict[str, Any]) -> str:
    p39 = report["phase3_9"]
    p4 = report["phase4"]
    lines = [
        "# High Public-EV Repair Pilot Report",
        "",
        f"- Verdict: `{report['verdict']}`",
        f"- Phase 3.9 snapshot: `{report['phase3_9_snapshot_id']}`",
        f"- Phase 4 snapshot: `{report['phase4_snapshot_id']}`",
        f"- Phase 3.9 candidates: {p39['candidate_count']}",
        f"- Phase 3.9 QA pass: {p39['qa_pass_count']}",
        f"- Phase 3.9 QA fail: {p39['qa_fail_count']}",
        f"- Mixed-voltage line-like edges: {p39['mixed_voltage_line_like_edge_count']}",
        f"- Phase 4 scenarios: {p4['scenario_count']}",
        f"- Phase 4 solver steps: {p4['solver_step_count']}",
        f"- Nonconverged steps: {p4['nonconverged_step_count']}",
        f"- Clean stress label steps: {p4['clean_stress_label_steps']}",
        f"- Invalid label steps: {p4['invalid_label_steps']}",
        f"- Violating scenarios: {p4['violating_scenario_count']}",
        f"- Violating steps: {p4['violating_step_count']}",
        "",
        "## Checks",
        "",
    ]
    for check, passed in report["checks"].items():
        lines.append(f"- `{check}`: {passed}")
    lines.extend(["", "## Public EV Ordering", ""])
    for family, kw in p4["public_ev_kw_by_family"].items():
        lines.append(f"- `{family}`: {kw:.3f} kW")
    lines.extend(["", "## Violations", ""])
    if not p4["violations"]:
        lines.append("No violating scenarios.")
    else:
        lines.extend(
            [
                "| Family | Candidate | Critical type | Critical source | Trafo loading % | Scope |",
                "| --- | --- | --- | --- | ---: | --- |",
            ]
        )
        for row in p4["violations"]:
            lines.append(
                f"| `{row['scenario_family']}` | `{row['candidate_type']}` | "
                f"{row['critical_element_type']} | {row['critical_element_source_class']} | "
                f"{row['trafo_loading_max_percent']:.2f} | `{row['label_usage_scope']}` |"
            )
    lines.extend(["", "## Caveats", ""])
    for caveat in report["caveats"]:
        lines.append(f"- {caveat}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
