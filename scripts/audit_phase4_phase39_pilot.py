"""Audit controlled Phase 4 pilots that consume Phase 3.9 QA-passing topologies."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_SNAPSHOT_ID = "phase4_phase39_pilot_001"
PHASE39_SOURCE = "phase3_9_london_rnm_lite"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation-root", default="implementation_root")
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    args = parser.parse_args()

    implementation_root = Path(args.implementation_root)
    snapshot_id = str(args.snapshot_id)
    scenario_root = implementation_root / "scenario_factory" / f"snapshot={snapshot_id}"
    solver_root = implementation_root / "solver" / f"snapshot={snapshot_id}"
    if not scenario_root.exists() or not solver_root.exists():
        raise FileNotFoundError(f"Phase 4 snapshot not found for {snapshot_id}")

    tables = _load_tables(scenario_root, solver_root)
    checks: list[dict[str, Any]] = []

    checks.extend(_audit_topology_gate(tables, implementation_root=implementation_root))
    checks.extend(_audit_base_no_ev(tables))
    checks.extend(_audit_time_contract(tables))
    checks.extend(_audit_line_loading(tables))
    checks.extend(_audit_critical_elements(tables))
    checks.extend(_audit_nonconvergence(tables))
    checks.extend(_audit_public_ev_diversity(tables))
    checks.extend(_audit_family_ordering(tables))

    hard_fail_count = sum(1 for check in checks if check["status"] == "fail" and check["severity"] == "hard")
    caveat_count = sum(1 for check in checks if check["status"] == "caveat")
    verdict = "PHASE4_PILOT_FAIL" if hard_fail_count else (
        "PHASE4_PILOT_PASS_WITH_CAVEATS" if caveat_count else "PHASE4_PILOT_PASS"
    )

    step_results = tables["solver_step_results"]
    scenario_summary = tables["solver_scenario_summary"]
    manifest = tables["scenario_manifest"]
    nonconvergence = _nonconvergence_summary(step_results)
    critical_summary = _critical_summary(scenario_summary, step_results)
    label_counts = _label_counts(step_results)

    report = {
        "audit": "phase4_phase39_pilot",
        "snapshot_id": snapshot_id,
        "scenario_root": str(scenario_root.resolve()),
        "solver_root": str(solver_root.resolve()),
        "topology_source": _unique_value(manifest, "topology_source"),
        "topology_snapshot_id": _unique_value(manifest, "topology_snapshot_id"),
        "scenario_count": int(len(manifest)),
        "solver_step_count": int(len(step_results)),
        "scenario_families": sorted(manifest["scenario_family"].astype(str).unique().tolist()),
        "topology_candidate_ids": sorted(manifest["topology_candidate_id"].astype(str).unique().tolist()),
        "candidate_types": sorted(manifest["candidate_type"].astype(str).unique().tolist()),
        "label_counts": label_counts,
        "nonconvergence_by_candidate_family": nonconvergence,
        "critical_element_summary": critical_summary,
        "checks": checks,
        "hard_fail_count": hard_fail_count,
        "caveat_count": caveat_count,
        "verdict": verdict,
    }

    json_path = solver_root / "phase4_phase39_pilot_audit.json"
    md_path = solver_root / "phase4_phase39_pilot_audit.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Report written to:\n  {json_path.resolve()}\n  {md_path.resolve()}\n\nVerdict: {verdict}")


def _load_tables(scenario_root: Path, solver_root: Path) -> dict[str, pd.DataFrame]:
    return {
        "scenario_manifest": pd.read_parquet(scenario_root / "scenario_manifest.parquet"),
        "time_grid": pd.read_parquet(scenario_root / "time_grid.parquet"),
        "injection_timeseries": pd.read_parquet(scenario_root / "injection_timeseries.parquet"),
        "nodal_injections": pd.read_parquet(scenario_root / "nodal_injections.parquet"),
        "solver_step_results": pd.read_parquet(solver_root / "solver_step_results.parquet"),
        "solver_bus_step_results": pd.read_parquet(solver_root / "solver_bus_step_results.parquet"),
        "solver_line_step_results": pd.read_parquet(solver_root / "solver_line_step_results.parquet"),
        "solver_trafo_step_results": pd.read_parquet(solver_root / "solver_trafo_step_results.parquet"),
        "solver_scenario_summary": pd.read_parquet(solver_root / "solver_scenario_summary.parquet"),
        "convergence_log": pd.read_parquet(solver_root / "convergence_log.parquet"),
    }


def _audit_topology_gate(
    tables: dict[str, pd.DataFrame],
    *,
    implementation_root: Path,
) -> list[dict[str, Any]]:
    manifest = tables["scenario_manifest"]
    checks = [
        _check(
            "phase39_topology_source",
            manifest["topology_source"].astype(str).eq(PHASE39_SOURCE).all(),
            "hard",
            _unique_value(manifest, "topology_source"),
            "Scenario manifest must consume Phase 3.9 London RNM-lite topology.",
        ),
        _check(
            "topology_candidate_id_present",
            manifest["topology_candidate_id"].astype(str).str.len().gt(0).all(),
            "hard",
            manifest["topology_candidate_id"].nunique(),
            "Every scenario must carry topology_candidate_id.",
        ),
        _check(
            "candidate_type_present",
            manifest["candidate_type"].astype(str).str.len().gt(0).all(),
            "hard",
            manifest["candidate_type"].nunique(),
            "Every scenario must carry candidate_type.",
        ),
        _check(
            "no_public_ev_pressure_high",
            not manifest["scenario_family"].astype(str).eq("public_ev_pressure_high").any(),
            "hard",
            ",".join(sorted(manifest["scenario_family"].astype(str).unique())),
            "First controlled pilot must not include public_ev_pressure_high.",
        ),
    ]
    topology_snapshot_id = _unique_value(manifest, "topology_snapshot_id")
    qa_path = implementation_root / "topology" / "phase3_9" / f"snapshot={topology_snapshot_id}" / "base_powerflow_results.parquet"
    if qa_path.exists():
        qa = pd.read_parquet(qa_path)
        pass_ids = set(qa.loc[qa["qa_pass"].astype(bool), "topology_candidate_id"].astype(str))
        used_ids = set(manifest["topology_candidate_id"].astype(str))
        checks.append(
            _check(
                "only_qa_pass_phase39_candidates_used",
                used_ids.issubset(pass_ids) and len(used_ids) > 0,
                "hard",
                {"used_candidate_count": len(used_ids), "qa_pass_candidate_count": len(pass_ids)},
                "Every Phase 3.9 candidate used by Phase 4 must have qa_pass=True.",
            )
        )
    else:
        checks.append(
            _check(
                "only_qa_pass_phase39_candidates_used",
                False,
                "hard",
                str(qa_path),
                "Phase 3.9 QA table must exist so candidate gating can be verified.",
            )
        )
    return checks


def _audit_base_no_ev(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    manifest = tables["scenario_manifest"]
    injections = tables["injection_timeseries"]
    nodal = tables["nodal_injections"]
    base = manifest[manifest["scenario_family"].astype(str).eq("base_no_ev")].copy()
    if base.empty:
        return [_check("base_no_ev_present", False, "hard", 0, "base_no_ev family is required.")]
    base_ids = set(base["scenario_id"].astype(str))
    base_inj = injections[injections["scenario_id"].astype(str).isin(base_ids)].copy()
    base_nodal = nodal[nodal["scenario_id"].astype(str).isin(base_ids)].copy()
    ev_components = {"public_ev_ambient", "depot_ev"}
    return [
        _check(
            "base_no_ev_public_multiplier_zero",
            pd.to_numeric(base["public_ev_multiplier"], errors="coerce").fillna(0.0).eq(0.0).all(),
            "hard",
            float(pd.to_numeric(base["public_ev_multiplier"], errors="coerce").fillna(0.0).max()),
            "base_no_ev public_ev_multiplier must be zero.",
        ),
        _check(
            "base_no_ev_depot_multiplier_zero",
            pd.to_numeric(base["depot_ev_multiplier"], errors="coerce").fillna(0.0).eq(0.0).all(),
            "hard",
            float(pd.to_numeric(base["depot_ev_multiplier"], errors="coerce").fillna(0.0).max()),
            "base_no_ev depot_ev_multiplier must be zero.",
        ),
        _check(
            "base_no_ev_no_ev_injection_kw",
            _all_close_zero(base_inj.get("public_ev_kw", pd.Series(dtype=float)))
            and _all_close_zero(base_inj.get("depot_ev_kw", pd.Series(dtype=float))),
            "hard",
            {
                "public_ev_kw_sum": float(pd.to_numeric(base_inj.get("public_ev_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
                "depot_ev_kw_sum": float(pd.to_numeric(base_inj.get("depot_ev_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()),
            },
            "base_no_ev aggregate EV load must be zero.",
        ),
        _check(
            "base_no_ev_no_ev_nodal_rows",
            base_nodal.empty or not base_nodal["component"].astype(str).isin(ev_components).any(),
            "hard",
            int(base_nodal["component"].astype(str).isin(ev_components).sum()) if not base_nodal.empty else 0,
            "base_no_ev must have no public_ev_ambient or depot_ev nodal rows.",
        ),
    ]


def _audit_time_contract(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    time_grid = tables["time_grid"].copy()
    injections = tables["injection_timeseries"].copy()
    required = {"native_time_resolution_minutes", "solver_time_resolution_minutes", "resampling_method", "step_hours"}
    times = pd.to_datetime(time_grid["time_utc"], errors="coerce", utc=True).sort_values()
    diffs = times.diff().dropna().dt.total_seconds() / 3600.0
    inferred_step_hours = float(diffs.median()) if len(diffs) else float(pd.to_numeric(time_grid["step_hours"], errors="coerce").median())
    step_ok = pd.to_numeric(time_grid["step_hours"], errors="coerce").sub(inferred_step_hours).abs().le(1e-9).all()
    energy_ok = True
    for power_col, energy_col in [
        ("depot_background_kw", "depot_background_energy_kwh"),
        ("depot_ev_kw", "depot_ev_energy_kwh"),
        ("public_ev_kw", "public_ev_energy_kwh"),
        ("total_incremental_kw", "total_incremental_energy_kwh"),
    ]:
        if power_col in injections.columns and energy_col in injections.columns:
            p = pd.to_numeric(injections[power_col], errors="coerce").fillna(0.0)
            e = pd.to_numeric(injections[energy_col], errors="coerce").fillna(0.0)
            h = pd.to_numeric(injections["step_hours"], errors="coerce").fillna(0.0)
            energy_ok = energy_ok and bool((p * h - e).abs().le(1e-6).all())
    return [
        _check("time_grid_metadata_present", required.issubset(time_grid.columns), "hard", sorted(required.intersection(time_grid.columns)), "time_grid must carry native/solver/resampling/step_hours metadata."),
        _check("injection_time_metadata_present", required.issubset(injections.columns), "hard", sorted(required.intersection(injections.columns)), "injection_timeseries must carry native/solver/resampling/step_hours metadata."),
        _check("step_hours_inferred_from_grid", step_ok, "hard", inferred_step_hours, "step_hours must equal median(diff(time_grid))."),
        _check("energy_contract_matches_power_times_step", energy_ok, "hard", "checked", "energy_kwh columns must equal P_kw * step_hours."),
    ]


def _audit_line_loading(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    line = tables["solver_line_step_results"].copy()
    required = {"i_from_ka", "i_to_ka", "i_ka", "max_i_ka", "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "loading_percent"}
    if line.empty:
        return [_check("line_step_results_nonempty", False, "hard", 0, "Line step results must exist.")]
    missing = required.difference(line.columns)
    if missing:
        return [_check("line_exports_required_columns", False, "hard", sorted(missing), "Line exports are missing required columns.")]
    converged = line.get("converged", pd.Series(True, index=line.index)).astype(bool)
    frame = line[converged].copy()
    max_i = pd.to_numeric(frame["max_i_ka"], errors="coerce")
    exported = pd.to_numeric(frame["loading_percent"], errors="coerce")
    recomputed = pd.concat(
        [
            pd.to_numeric(frame["i_from_ka"], errors="coerce").abs(),
            pd.to_numeric(frame["i_to_ka"], errors="coerce").abs(),
        ],
        axis=1,
    ).max(axis=1) / max_i * 100.0
    valid = max_i.gt(0) & exported.notna() & recomputed.notna()
    diff = (exported[valid] - recomputed[valid]).abs()
    return [
        _check("line_exports_required_columns", True, "hard", sorted(required), "Line exports include all requested electrical fields."),
        _check("line_loading_formula_matches", bool(valid.all() and diff.le(1e-6).all()), "hard", float(diff.max()) if len(diff) else 0.0, "loading_percent must match max(abs(i_from_ka), abs(i_to_ka)) / max_i_ka * 100."),
    ]


def _audit_critical_elements(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    steps = tables["solver_step_results"].copy()
    required = {
        "critical_element_type",
        "critical_element_id",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
        "critical_step",
    }
    violating = steps[
        steps["overall_tier"].astype(str).eq("violation")
        | steps["voltage_tier"].astype(str).eq("violation")
        | steps["thermal_tier"].astype(str).eq("violation")
    ].copy()
    if violating.empty:
        return [_check("critical_element_attribution_for_violations", True, "hard", 0, "No violating steps in pilot.")]
    missing = required.difference(violating.columns)
    present = not missing and all(violating[column].astype(str).str.len().gt(0).all() for column in required if column != "critical_step")
    return [_check("critical_element_attribution_for_violations", present, "hard", {"violating_steps": len(violating), "missing": sorted(missing)}, "Every violating step must carry critical element attribution.")]


def _audit_nonconvergence(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    steps = tables["solver_step_results"].copy()
    non = steps[~steps["converged"].astype(bool)].copy()
    if non.empty:
        return [_check("nonconverged_label_semantics", True, "hard", 0, "No nonconverged steps in pilot.")]
    valid = (
        non["label_valid"].astype(str).str.lower().isin({"false", "0"}).all()
        and non["exclude_from_regression_targets"].astype(str).str.lower().isin({"true", "1"}).all()
        and non["feasibility_class"].astype(str).eq("unknown_or_infeasible").all()
    )
    return [_check("nonconverged_label_semantics", valid, "hard", len(non), "Nonconverged steps must be invalid/unknown and excluded from regression targets.")]


def _audit_public_ev_diversity(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    nodal = tables["nodal_injections"].copy()
    public = nodal[nodal.get("component", pd.Series(dtype=str)).astype(str).eq("public_ev_ambient")].copy()
    if public.empty or public["asset_id"].astype(str).nunique() < 2:
        return [
            _check(
                "public_ev_diversity",
                True,
                "caveat",
                {"active_public_ev_rows": int(len(public)), "active_station_count": int(public["asset_id"].astype(str).nunique()) if not public.empty else 0},
                "No multiple active public EV stations in QA-passing pilot candidates; diversity check is not applicable.",
            )
        ]
    pivot = public.pivot_table(index="asset_id", columns="step", values="active_power_kw", aggfunc="sum", fill_value=0.0)
    normalized = pivot.div(pivot.max(axis=1).replace(0.0, pd.NA), axis=0).fillna(0.0).round(6)
    unique_profiles = len(normalized.drop_duplicates())
    correlations = normalized.T.corr().where(lambda frame: ~pd.DataFrame([[i == j for j in frame.columns] for i in frame.index], index=frame.index, columns=frame.columns))
    all_scaled = bool(correlations.stack().dropna().ge(0.999999).all()) if correlations.stack().dropna().size else False
    capacity_ok = (
        pd.to_numeric(public["active_power_kw"], errors="coerce").fillna(0.0)
        <= pd.to_numeric(public["station_capacity_kw"], errors="coerce").fillna(math.inf) + 1e-9
    ).all()
    return [
        _check("public_ev_unique_profiles", unique_profiles > 1 and not all_scaled, "hard", unique_profiles, "Active public EV stations must not all be perfect scaled copies."),
        _check("public_ev_capacity_caps", bool(capacity_ok), "hard", int(len(public)), "No public EV station may exceed charger capacity."),
    ]


def _audit_family_ordering(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    manifest = tables["scenario_manifest"].copy()
    injections = tables["injection_timeseries"].copy()
    joined = injections.merge(manifest[["scenario_id", "scenario_family"]], on="scenario_id", how="left", suffixes=("", "_manifest"))
    base_ev = joined.loc[joined["scenario_family"].eq("base_no_ev"), ["public_ev_kw", "depot_ev_kw"]].sum(numeric_only=True).sum()
    low = float(joined.loc[joined["scenario_family"].eq("public_ev_pressure_low"), "public_ev_kw"].sum())
    medium = float(joined.loc[joined["scenario_family"].eq("public_ev_pressure_medium"), "public_ev_kw"].sum())
    checks = [
        _check("scenario_ordering_base_ev_zero", abs(float(base_ev)) <= 1e-9, "hard", float(base_ev), "base_no_ev aggregate EV load must be zero."),
    ]
    if low == 0.0 and medium == 0.0:
        checks.append(
            _check(
                "scenario_ordering_low_less_than_medium",
                True,
                "caveat",
                {"low_public_ev_kw_sum": low, "medium_public_ev_kw_sum": medium},
                "No public EV demand exists in the QA-passing candidates used by this pilot; low/medium ordering is not observable.",
            )
        )
    else:
        checks.append(
            _check(
                "scenario_ordering_low_less_than_medium",
                low < medium,
                "hard",
                {"low_public_ev_kw_sum": low, "medium_public_ev_kw_sum": medium},
                "public_ev_pressure_low aggregate load must be below medium.",
            )
        )
    return checks


def _check(name: str, passed: bool, severity: str, observed: Any, description: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": "pass" if passed and severity != "caveat" else "caveat" if severity == "caveat" else "fail",
        "severity": severity,
        "observed": observed,
        "description": description,
    }


def _all_close_zero(values: pd.Series, tolerance: float = 1e-9) -> bool:
    return pd.to_numeric(values, errors="coerce").fillna(0.0).abs().le(tolerance).all()


def _unique_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame.columns or frame.empty:
        return ""
    values = sorted(frame[column].dropna().astype(str).unique().tolist())
    return values[0] if len(values) == 1 else ",".join(values)


def _nonconvergence_summary(steps: pd.DataFrame) -> list[dict[str, Any]]:
    if steps.empty:
        return []
    grouped = steps.groupby(["topology_candidate_id", "scenario_family"], dropna=False)
    rows = []
    for (candidate_id, family), frame in grouped:
        converged = frame["converged"].astype(bool)
        rows.append(
            {
                "topology_candidate_id": str(candidate_id),
                "scenario_family": str(family),
                "step_count": int(len(frame)),
                "nonconverged_steps": int((~converged).sum()),
                "nonconvergence_rate": float((~converged).mean()) if len(frame) else 0.0,
            }
        )
    return rows


def _critical_summary(summary: pd.DataFrame, steps: pd.DataFrame) -> list[dict[str, Any]]:
    source = summary if not summary.empty else steps
    if source.empty:
        return []
    grouped = source.groupby(
        [
            "critical_element_type",
            "critical_element_id",
            "critical_element_source_class",
            "critical_element_voltage_layer",
            "critical_element_installation_type",
        ],
        dropna=False,
    )
    rows = []
    for keys, frame in grouped:
        rows.append(
            {
                "critical_element_type": str(keys[0]),
                "critical_element_id": str(keys[1]),
                "critical_element_source_class": str(keys[2]),
                "critical_element_voltage_layer": str(keys[3]),
                "critical_element_installation_type": str(keys[4]),
                "count": int(len(frame)),
            }
        )
    return rows


def _label_counts(steps: pd.DataFrame) -> dict[str, int]:
    if steps.empty or "label_valid" not in steps.columns:
        return {"clean_labels": 0, "invalid_or_nonconverged_labels": 0}
    label_valid = steps["label_valid"].astype(bool)
    return {
        "clean_labels": int(label_valid.sum()),
        "invalid_or_nonconverged_labels": int((~label_valid).sum()),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Phase 3.9 Pilot Audit",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Verdict: `{report['verdict']}`",
        f"- Scenario count: `{report['scenario_count']}`",
        f"- Solver step count: `{report['solver_step_count']}`",
        f"- Topology source: `{report['topology_source']}`",
        f"- Topology snapshot: `{report['topology_snapshot_id']}`",
        f"- Candidate count: `{len(report['topology_candidate_ids'])}`",
        f"- Clean labels: `{report['label_counts']['clean_labels']}`",
        f"- Invalid/nonconverged labels: `{report['label_counts']['invalid_or_nonconverged_labels']}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Severity | Observed |",
        "|---|---:|---:|---|",
    ]
    for check in report["checks"]:
        observed = json.dumps(check["observed"], sort_keys=True) if isinstance(check["observed"], (dict, list)) else str(check["observed"])
        lines.append(f"| `{check['name']}` | `{check['status']}` | `{check['severity']}` | {observed} |")
    lines.extend(
        [
            "",
            "## Nonconvergence",
            "",
            "| Candidate | Family | Steps | Nonconverged | Rate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in report["nonconvergence_by_candidate_family"]:
        lines.append(
            f"| `{row['topology_candidate_id']}` | `{row['scenario_family']}` | {row['step_count']} | {row['nonconverged_steps']} | {row['nonconvergence_rate']:.4f} |"
        )
    lines.extend(["", "## Critical Elements", "", "| Type | Element | Source | Voltage | Installation | Count |", "|---|---|---|---|---|---:|"])
    for row in report["critical_element_summary"][:50]:
        lines.append(
            f"| `{row['critical_element_type']}` | `{row['critical_element_id']}` | `{row['critical_element_source_class']}` | `{row['critical_element_voltage_layer']}` | `{row['critical_element_installation_type']}` | {row['count']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
