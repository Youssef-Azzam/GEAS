"""Audit the Phase 4 rehearsal run on 1,000-area Phase 3.9 canonical candidates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_SNAPSHOT_ID = "phase4_rehearsal_1000_001"
DEFAULT_ROOT = Path("implementation_root")


def main() -> None:
    args = _parse_args()
    implementation_root = Path(args.implementation_root)
    scenario_root = implementation_root / "scenario_factory" / f"snapshot={args.snapshot_id}"
    solver_root = implementation_root / "solver" / f"snapshot={args.snapshot_id}"
    if not scenario_root.exists() or not solver_root.exists():
        raise FileNotFoundError(f"Phase 4 snapshot not found: {args.snapshot_id}")

    tables = _load_tables(scenario_root, solver_root)
    checks = _run_checks(tables)
    verdict = _verdict(checks)
    summary = _summary(tables)
    payload = {
        "snapshot_id": args.snapshot_id,
        "verdict": verdict,
        "summary": summary,
        "checks": checks,
    }
    json_path = solver_root / "phase4_rehearsal_1000_audit.json"
    md_path = solver_root / "phase4_rehearsal_1000_audit.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "json": str(json_path), "md": str(md_path)}, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Phase 4 rehearsal 1000 outputs.")
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    parser.add_argument("--implementation-root", default=str(DEFAULT_ROOT))
    return parser.parse_args()


def _load_tables(scenario_root: Path, solver_root: Path) -> dict[str, pd.DataFrame]:
    return {
        "scenario_manifest": _read_parquet(scenario_root / "scenario_manifest.parquet"),
        "injection_timeseries": _read_parquet(scenario_root / "injection_timeseries.parquet"),
        "nodal_injections": _read_parquet(scenario_root / "nodal_injections.parquet"),
        "solver_step_results": _read_parquet(solver_root / "solver_step_results.parquet"),
        "solver_line_step_results": _read_parquet(solver_root / "solver_line_step_results.parquet"),
        "solver_trafo_step_results": _read_parquet(solver_root / "solver_trafo_step_results.parquet"),
        "solver_scenario_summary": _read_parquet(solver_root / "solver_scenario_summary.parquet"),
        "convergence_log": _read_parquet(solver_root / "convergence_log.parquet"),
    }


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _run_checks(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    manifest = tables["scenario_manifest"]
    injections = tables["injection_timeseries"]
    nodal = tables["nodal_injections"]
    steps = tables["solver_step_results"]
    lines = tables["solver_line_step_results"]
    summary = tables["solver_scenario_summary"]
    convergence = tables["convergence_log"]
    checks = {
        "manifest_nonempty": _check(len(manifest) > 0, len(manifest), "scenario_manifest must be nonempty"),
        "only_production_candidates": _check(
            _only_production(manifest),
            _production_detail(manifest),
            "No qa_fail, stress_only, or reinforcement candidates may be production labels.",
        ),
        "identity_fields_preserved": _check(
            _identity_fields_preserved([manifest, injections, nodal, steps, lines, summary]),
            "topology_candidate_id,candidate_type,secondary_area_id,scenario_family",
            "Identity fields must be present and nonempty in all populated outputs.",
        ),
        "base_no_ev_purity": _check(
            _base_no_ev_pure(manifest, injections, nodal),
            _base_no_ev_detail(manifest, injections, nodal),
            "base_no_ev must have zero public/depot EV load and no EV nodal rows.",
        ),
        "public_ev_low_medium_ordering": _check(
            _public_ev_low_medium_ordering(injections),
            _public_ev_ordering_detail(injections),
            "For EV-bearing areas, public_ev_pressure_medium aggregate EV kW must exceed low and low must be > 0.",
        ),
        "public_ev_profile_diversity": _check(
            _public_ev_profile_diverse(nodal),
            _profile_diversity_detail(nodal),
            "Active public EV station profiles must not all be identical scaled copies.",
        ),
        "nonconvergence_semantics": _check(
            _nonconvergence_semantics(steps, convergence, summary),
            _nonconvergence_detail(steps, convergence, summary),
            "Nonconverged steps must be invalid and excluded from regression targets.",
        ),
        "line_loading_formula": _check(
            _line_loading_formula(lines),
            _line_loading_detail(lines),
            "loading_percent must equal max(abs(i_from_ka), abs(i_to_ka)) / max_i_ka * 100.",
        ),
        "critical_element_attribution": _check(
            _critical_attribution(summary),
            _critical_detail(summary),
            "Every violating scenario must identify critical element type/id/source/voltage/install fields.",
        ),
        "label_valid_semantics": _check(
            _label_valid_semantics(steps, summary),
            _label_valid_detail(steps, summary),
            "Normal regression labels must be label_valid=true and invalid labels excluded.",
        ),
        "caveats_preserved": _check(
            _caveats_preserved(manifest, steps),
            _caveat_detail(manifest, steps),
            "Screening-label and RNM-lite caveats must remain visible.",
        ),
    }
    return checks


def _check(passed: bool, detail: Any, requirement: str) -> dict[str, Any]:
    return {"passed": bool(passed), "detail": _json_safe(detail), "requirement": requirement}


def _only_production(manifest: pd.DataFrame) -> bool:
    if manifest.empty:
        return False
    if "production_label_allowed" in manifest.columns and not manifest["production_label_allowed"].fillna(False).astype(bool).all():
        return False
    for column in ["reinforcement_study", "stress_label_allowed"]:
        if column in manifest.columns and manifest[column].fillna(False).astype(bool).any():
            return False
    if "label_usage_scope" in manifest.columns:
        bad = manifest["label_usage_scope"].astype(str).str.contains("stress|reinforcement", case=False, na=False)
        if bad.any():
            return False
    return True


def _production_detail(manifest: pd.DataFrame) -> dict[str, Any]:
    return {
        "scenario_count": int(len(manifest)),
        "production_label_allowed_false": _false_count(manifest, "production_label_allowed"),
        "reinforcement_study_true": _true_count(manifest, "reinforcement_study"),
        "stress_label_allowed_true": _true_count(manifest, "stress_label_allowed"),
    }


def _identity_fields_preserved(frames: list[pd.DataFrame]) -> bool:
    required = ["topology_candidate_id", "candidate_type", "secondary_area_id", "scenario_family"]
    for frame in frames:
        if frame.empty:
            continue
        if not set(required).issubset(frame.columns):
            return False
        for column in required:
            values = frame[column].astype(str)
            if values.replace({"": np.nan, "nan": np.nan, "None": np.nan}).isna().any():
                return False
    return True


def _base_no_ev_pure(manifest: pd.DataFrame, injections: pd.DataFrame, nodal: pd.DataFrame) -> bool:
    base_ids = _scenario_ids(manifest, "base_no_ev")
    if not base_ids:
        return False
    base_manifest = manifest[manifest["scenario_id"].astype(str).isin(base_ids)]
    multipliers_ok = (
        pd.to_numeric(base_manifest.get("public_ev_multiplier", 0.0), errors="coerce").fillna(0.0).eq(0.0).all()
        and pd.to_numeric(base_manifest.get("depot_ev_multiplier", 0.0), errors="coerce").fillna(0.0).eq(0.0).all()
    )
    base_inj = injections[injections["scenario_id"].astype(str).isin(base_ids)]
    ev_kw_ok = (
        pd.to_numeric(base_inj.get("public_ev_kw", 0.0), errors="coerce").fillna(0.0).sum() == 0.0
        and pd.to_numeric(base_inj.get("depot_ev_kw", 0.0), errors="coerce").fillna(0.0).sum() == 0.0
    )
    if nodal.empty:
        nodal_ok = True
    else:
        base_nodal = nodal[nodal["scenario_id"].astype(str).isin(base_ids)]
        nodal_ok = not base_nodal.get("component", pd.Series(dtype=str)).astype(str).isin(["public_ev_ambient", "depot_ev"]).any()
    return bool(multipliers_ok and ev_kw_ok and nodal_ok)


def _base_no_ev_detail(manifest: pd.DataFrame, injections: pd.DataFrame, nodal: pd.DataFrame) -> dict[str, Any]:
    base_ids = _scenario_ids(manifest, "base_no_ev")
    base_inj = injections[injections["scenario_id"].astype(str).isin(base_ids)]
    base_nodal = nodal[nodal["scenario_id"].astype(str).isin(base_ids)] if not nodal.empty else pd.DataFrame()
    return {
        "base_scenarios": len(base_ids),
        "public_ev_kw_sum": _sum(base_inj, "public_ev_kw"),
        "depot_ev_kw_sum": _sum(base_inj, "depot_ev_kw"),
        "ev_nodal_rows": int(base_nodal.get("component", pd.Series(dtype=str)).astype(str).isin(["public_ev_ambient", "depot_ev"]).sum())
        if not base_nodal.empty
        else 0,
    }


def _public_ev_low_medium_ordering(injections: pd.DataFrame) -> bool:
    detail = _public_ev_ordering_detail(injections)
    return bool(detail["ev_bearing_candidate_count"] > 0 and detail["violating_candidate_count"] == 0)


def _public_ev_ordering_detail(injections: pd.DataFrame) -> dict[str, Any]:
    if injections.empty:
        return {"ev_bearing_candidate_count": 0, "violating_candidate_count": 0}
    grouped = (
        injections.groupby(["topology_candidate_id", "scenario_family"], dropna=False)["public_ev_kw"]
        .sum()
        .unstack(fill_value=0.0)
    )
    low = pd.to_numeric(grouped.get("public_ev_pressure_low", 0.0), errors="coerce").fillna(0.0)
    medium = pd.to_numeric(grouped.get("public_ev_pressure_medium", 0.0), errors="coerce").fillna(0.0)
    ev_bearing = low.gt(0) | medium.gt(0)
    violating = ev_bearing & ~(medium.gt(low) & low.gt(0))
    return {
        "ev_bearing_candidate_count": int(ev_bearing.sum()),
        "violating_candidate_count": int(violating.sum()),
        "low_total_kw": float(low.sum()),
        "medium_total_kw": float(medium.sum()),
    }


def _public_ev_profile_diverse(nodal: pd.DataFrame) -> bool:
    detail = _profile_diversity_detail(nodal)
    active = detail["active_public_ev_rows"]
    if active == 0:
        return True
    return bool(detail["unique_normalized_profile_count"] > 1 and not detail["all_pairwise_correlations_one"])


def _profile_diversity_detail(nodal: pd.DataFrame) -> dict[str, Any]:
    if nodal.empty or "component" not in nodal.columns:
        return {
            "active_public_ev_rows": 0,
            "active_station_count": 0,
            "unique_normalized_profile_count": 0,
            "all_pairwise_correlations_one": False,
        }
    ev = nodal[nodal["component"].astype(str).eq("public_ev_ambient")].copy()
    if ev.empty:
        return {
            "active_public_ev_rows": 0,
            "active_station_count": 0,
            "unique_normalized_profile_count": 0,
            "all_pairwise_correlations_one": False,
        }
    ev["station_key"] = ev["topology_candidate_id"].astype(str) + "|" + ev["asset_id"].astype(str)
    pivot = ev.pivot_table(index="station_key", columns="step", values="active_power_kw", aggfunc="sum", fill_value=0.0)
    normalized = pivot.div(pivot.max(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    rounded_shapes = {tuple(np.round(row, 5)) for row in normalized.to_numpy()}
    all_corr_one = False
    if len(normalized) > 1:
        corr = np.corrcoef(normalized.to_numpy())
        upper = corr[np.triu_indices_from(corr, k=1)]
        finite = upper[np.isfinite(upper)]
        all_corr_one = bool(len(finite) > 0 and np.allclose(finite, 1.0, atol=1e-6))
    return {
        "active_public_ev_rows": int(len(ev)),
        "active_station_count": int(ev["station_key"].nunique()),
        "unique_normalized_profile_count": int(len(rounded_shapes)),
        "all_pairwise_correlations_one": all_corr_one,
    }


def _nonconvergence_semantics(steps: pd.DataFrame, convergence: pd.DataFrame, summary: pd.DataFrame) -> bool:
    bad = []
    for frame in [steps, convergence]:
        if frame.empty or "solver_status" not in frame.columns:
            continue
        nonconv = frame["solver_status"].astype(str).eq("nonconverged")
        if nonconv.any():
            label_valid_ok = ~frame.loc[nonconv, "label_valid"].fillna(True).astype(bool)
            excluded_ok = frame.loc[nonconv, "exclude_from_regression_targets"].fillna(False).astype(bool)
            bad.append(not (label_valid_ok.all() and excluded_ok.all()))
    if summary.empty:
        return False
    if "nonconvergence_rate" in summary.columns:
        invalid_summary = summary[pd.to_numeric(summary["nonconvergence_rate"], errors="coerce").fillna(0.0).gt(0)]
        if not invalid_summary.empty:
            bad.append(not invalid_summary["exclude_from_regression_targets"].fillna(False).astype(bool).all())
    return not any(bad)


def _nonconvergence_detail(steps: pd.DataFrame, convergence: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    return {
        "step_nonconverged": _status_count(steps, "solver_status", "nonconverged"),
        "convergence_log_nonconverged": _status_count(convergence, "solver_status", "nonconverged"),
        "summary_nonconverged_scenarios": int(pd.to_numeric(summary.get("nonconvergence_rate", 0.0), errors="coerce").fillna(0.0).gt(0).sum())
        if not summary.empty
        else 0,
    }


def _line_loading_formula(lines: pd.DataFrame) -> bool:
    if lines.empty:
        return False
    frame = lines.copy()
    max_i = pd.to_numeric(frame.get("max_i_ka"), errors="coerce")
    valid = max_i.gt(0) & pd.to_numeric(frame.get("i_from_ka"), errors="coerce").notna()
    if not valid.any():
        return False
    recomputed = (
        np.maximum(
            pd.to_numeric(frame.loc[valid, "i_from_ka"], errors="coerce").abs(),
            pd.to_numeric(frame.loc[valid, "i_to_ka"], errors="coerce").abs(),
        )
        / max_i.loc[valid]
        * 100.0
    )
    exported = pd.to_numeric(frame.loc[valid, "loading_percent"], errors="coerce")
    return bool(np.allclose(recomputed, exported, rtol=1e-5, atol=1e-5, equal_nan=False))


def _line_loading_detail(lines: pd.DataFrame) -> dict[str, Any]:
    if lines.empty:
        return {"line_rows": 0, "max_abs_error": math.nan}
    max_i = pd.to_numeric(lines.get("max_i_ka"), errors="coerce")
    valid = max_i.gt(0) & pd.to_numeric(lines.get("i_from_ka"), errors="coerce").notna()
    if not valid.any():
        return {"line_rows": int(len(lines)), "valid_formula_rows": 0, "max_abs_error": math.nan}
    recomputed = (
        np.maximum(
            pd.to_numeric(lines.loc[valid, "i_from_ka"], errors="coerce").abs(),
            pd.to_numeric(lines.loc[valid, "i_to_ka"], errors="coerce").abs(),
        )
        / max_i.loc[valid]
        * 100.0
    )
    exported = pd.to_numeric(lines.loc[valid, "loading_percent"], errors="coerce")
    return {
        "line_rows": int(len(lines)),
        "valid_formula_rows": int(valid.sum()),
        "max_abs_error": float((recomputed - exported).abs().max()),
    }


def _critical_attribution(summary: pd.DataFrame) -> bool:
    if summary.empty:
        return False
    violating = summary[summary.get("overall_tier", pd.Series(dtype=str)).astype(str).isin(["violation", "infeasible"])]
    if violating.empty:
        return True
    required = [
        "critical_element_type",
        "critical_element_id",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
        "critical_step",
    ]
    if not set(required).issubset(violating.columns):
        return False
    for column in required:
        values = violating[column].astype(str)
        if values.replace({"": np.nan, "nan": np.nan, "None": np.nan}).isna().any():
            return False
    return True


def _critical_detail(summary: pd.DataFrame) -> dict[str, Any]:
    if summary.empty:
        return {"violating_scenarios": 0}
    violating = summary[summary.get("overall_tier", pd.Series(dtype=str)).astype(str).isin(["violation", "infeasible"])]
    return {
        "violating_scenarios": int(len(violating)),
        "critical_element_types": violating.get("critical_element_type", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
    }


def _label_valid_semantics(steps: pd.DataFrame, summary: pd.DataFrame) -> bool:
    for frame in [steps, summary]:
        if frame.empty:
            return False
        if {"label_valid", "exclude_from_regression_targets"}.difference(frame.columns):
            return False
        invalid = ~frame["label_valid"].fillna(False).astype(bool)
        if invalid.any() and not frame.loc[invalid, "exclude_from_regression_targets"].fillna(False).astype(bool).all():
            return False
        normal = frame.get("label_status", pd.Series("", index=frame.index)).astype(str).eq("normal_regression_label")
        if normal.any() and not frame.loc[normal, "label_valid"].fillna(False).astype(bool).all():
            return False
    return True


def _label_valid_detail(steps: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    return {
        "clean_step_labels": _true_count(steps, "label_valid"),
        "invalid_step_labels": _false_count(steps, "label_valid"),
        "clean_scenario_labels": _true_count(summary, "label_valid"),
        "invalid_scenario_labels": _false_count(summary, "label_valid"),
    }


def _caveats_preserved(manifest: pd.DataFrame, steps: pd.DataFrame) -> bool:
    if manifest.empty:
        return False
    if "screening_label_not_operational_approval" not in manifest.columns:
        return False
    if not manifest["screening_label_not_operational_approval"].fillna(False).astype(bool).all():
        return False
    if "phase4_limitation_caveats" not in manifest.columns:
        return False
    caveats = manifest["phase4_limitation_caveats"].astype(str)
    required_terms = ["unbalanced_3ph_not_validated", "harmonics_not_modelled", "protection_fault_n1_not_modelled"]
    return all(caveats.str.contains(term, regex=False).any() for term in required_terms)


def _caveat_detail(manifest: pd.DataFrame, steps: pd.DataFrame) -> dict[str, Any]:
    return {
        "screening_label_rows": _true_count(manifest, "screening_label_not_operational_approval"),
        "manifest_rows": int(len(manifest)),
        "phase4_limitation_caveat_examples": manifest.get("phase4_limitation_caveats", pd.Series(dtype=str)).astype(str).drop_duplicates().head(5).tolist(),
    }


def _summary(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    manifest = tables["scenario_manifest"]
    steps = tables["solver_step_results"]
    summary = tables["solver_scenario_summary"]
    nodal = tables["nodal_injections"]
    return {
        "scenario_count": int(len(manifest)),
        "candidate_count": int(manifest["topology_candidate_id"].nunique()) if not manifest.empty else 0,
        "scenario_families": sorted(manifest["scenario_family"].astype(str).unique().tolist()) if not manifest.empty else [],
        "solver_step_rows": int(len(steps)),
        "clean_step_labels": _true_count(steps, "label_valid"),
        "invalid_step_labels": _false_count(steps, "label_valid"),
        "clean_scenario_labels": _true_count(summary, "label_valid"),
        "invalid_scenario_labels": _false_count(summary, "label_valid"),
        "active_public_ev_rows": int(nodal.get("component", pd.Series(dtype=str)).astype(str).eq("public_ev_ambient").sum())
        if not nodal.empty
        else 0,
    }


def _verdict(checks: dict[str, Any]) -> str:
    failed = [name for name, check in checks.items() if not check["passed"]]
    if failed:
        return "REHEARSAL_1000_PHASE4_FAIL"
    return "REHEARSAL_1000_PHASE4_PASS_WITH_CAVEATS"


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Phase 4 Rehearsal 1000 Audit",
        "",
        f"- Snapshot: `{payload['snapshot_id']}`",
        f"- Verdict: **{payload['verdict']}**",
        f"- Scenarios: {summary['scenario_count']}",
        f"- Candidates: {summary['candidate_count']}",
        f"- Families: {', '.join(summary['scenario_families'])}",
        f"- Solver step rows: {summary['solver_step_rows']}",
        f"- Clean step labels: {summary['clean_step_labels']}",
        f"- Invalid step labels: {summary['invalid_step_labels']}",
        f"- Active public EV nodal rows: {summary['active_public_ev_rows']}",
        "",
        "## Checks",
        "",
        "| Check | Pass | Detail |",
        "|---|---:|---|",
    ]
    for name, check in payload["checks"].items():
        detail = json.dumps(check["detail"], sort_keys=True)
        if len(detail) > 220:
            detail = detail[:217] + "..."
        lines.append(f"| {name} | {check['passed']} | `{detail}` |")
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Representative Phase 3.9 RNM-lite topology, not exact hidden UKPN LV cable truth.",
            "- Balanced AC screening labels only.",
            "- Unbalanced 3ph, harmonics, transformer ageing, and protection/N-1 remain gated limitations.",
            "- No GNN training is authorised by this audit.",
        ]
    )
    return "\n".join(lines) + "\n"


def _scenario_ids(manifest: pd.DataFrame, family: str) -> set[str]:
    if manifest.empty:
        return set()
    return set(manifest.loc[manifest["scenario_family"].astype(str).eq(family), "scenario_id"].astype(str))


def _sum(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame.columns:
        return 0.0
    return float(pd.to_numeric(frame[column], errors="coerce").fillna(0.0).sum())


def _true_count(frame: pd.DataFrame, column: str) -> int:
    if frame.empty or column not in frame.columns:
        return 0
    return int(frame[column].fillna(False).astype(bool).sum())


def _false_count(frame: pd.DataFrame, column: str) -> int:
    if frame.empty or column not in frame.columns:
        return 0
    return int((~frame[column].fillna(False).astype(bool)).sum())


def _status_count(frame: pd.DataFrame, column: str, value: str) -> int:
    if frame.empty or column not in frame.columns:
        return 0
    return int(frame[column].astype(str).eq(value).sum())


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


if __name__ == "__main__":
    main()
