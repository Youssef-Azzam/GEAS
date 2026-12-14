"""Audit a controlled Phase 4 public-EV pilot using Phase 3.9 QA-passing topology."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from audit_phase4_phase39_pilot import (
    _audit_base_no_ev,
    _audit_critical_elements,
    _audit_line_loading,
    _audit_nonconvergence,
    _audit_time_contract,
    _audit_topology_gate,
    _check,
    _critical_summary,
    _label_counts,
    _load_tables,
    _nonconvergence_summary,
    _unique_value,
)


DEFAULT_SNAPSHOT_ID = "phase4_phase39_public_ev_pilot_001"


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
        raise FileNotFoundError(f"Phase 4 public-EV pilot snapshot not found for {snapshot_id}")

    tables = _load_tables(scenario_root, solver_root)
    checks: list[dict[str, Any]] = []
    checks.extend(_audit_topology_gate(tables, implementation_root=implementation_root))
    checks.extend(_audit_base_no_ev(tables))
    checks.extend(_audit_public_ev_activity(tables))
    checks.extend(_audit_public_ev_profile_diversity(tables))
    checks.extend(_audit_time_contract(tables))
    checks.extend(_audit_line_loading(tables))
    checks.extend(_audit_critical_elements(tables))
    checks.extend(_audit_nonconvergence(tables))
    checks.extend(_audit_public_ev_caveats(tables))

    hard_fail_count = sum(1 for check in checks if check["status"] == "fail" and check["severity"] == "hard")
    caveat_count = sum(1 for check in checks if check["status"] == "caveat")
    verdict = (
        "PUBLIC_EV_PHASE4_PILOT_FAIL"
        if hard_fail_count
        else "PUBLIC_EV_PHASE4_PILOT_PASS_WITH_CAVEATS"
        if caveat_count
        else "PUBLIC_EV_PHASE4_PILOT_PASS"
    )

    manifest = tables["scenario_manifest"]
    injections = tables["injection_timeseries"]
    nodal = tables["nodal_injections"]
    steps = tables["solver_step_results"]
    scenario_summary = tables["solver_scenario_summary"]
    public_metrics = _public_ev_metrics(manifest, injections, nodal)

    report = {
        "audit": "phase4_phase39_public_ev_pilot",
        "snapshot_id": snapshot_id,
        "scenario_root": str(scenario_root.resolve()),
        "solver_root": str(solver_root.resolve()),
        "topology_source": _unique_value(manifest, "topology_source"),
        "topology_snapshot_id": _unique_value(manifest, "topology_snapshot_id"),
        "scenario_count": int(len(manifest)),
        "solver_step_count": int(len(steps)),
        "scenario_families": sorted(manifest["scenario_family"].astype(str).unique().tolist()),
        "topology_candidate_ids": sorted(manifest["topology_candidate_id"].astype(str).unique().tolist()),
        "secondary_area_ids": sorted(manifest["secondary_area_id"].astype(str).unique().tolist()),
        "candidate_types": sorted(manifest["candidate_type"].astype(str).unique().tolist()),
        "public_ev_metrics": public_metrics,
        "label_counts": _label_counts(steps),
        "nonconvergence_by_candidate_family": _nonconvergence_summary(steps),
        "critical_element_summary": _critical_summary(scenario_summary, steps),
        "checks": checks,
        "hard_fail_count": hard_fail_count,
        "caveat_count": caveat_count,
        "verdict": verdict,
    }

    json_path = solver_root / "phase4_phase39_public_ev_pilot_audit.json"
    md_path = solver_root / "phase4_phase39_public_ev_pilot_audit.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Report written to:\n  {json_path.resolve()}\n  {md_path.resolve()}\n\nVerdict: {verdict}")


def _audit_public_ev_activity(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    manifest = tables["scenario_manifest"].copy()
    injections = tables["injection_timeseries"].copy()
    nodal = tables["nodal_injections"].copy()
    metrics = _public_ev_metrics(manifest, injections, nodal)
    return [
        _check(
            "active_public_ev_rows_present",
            metrics["active_public_ev_rows"] > 0,
            "hard",
            metrics["active_public_ev_rows"],
            "Public-EV pilot must contain active public_ev_ambient nodal rows.",
        ),
        _check(
            "active_public_ev_station_count_positive",
            metrics["active_station_count"] > 0,
            "hard",
            metrics["active_station_count"],
            "Public-EV pilot must contain at least one active public EV station.",
        ),
        _check(
            "public_ev_pressure_low_positive",
            metrics["family_public_ev_kw"].get("public_ev_pressure_low", 0.0) > 0.0,
            "hard",
            metrics["family_public_ev_kw"],
            "public_ev_pressure_low aggregate public EV kW must be positive.",
        ),
        _check(
            "public_ev_pressure_medium_exceeds_low",
            metrics["family_public_ev_kw"].get("public_ev_pressure_medium", 0.0)
            > metrics["family_public_ev_kw"].get("public_ev_pressure_low", 0.0),
            "hard",
            metrics["family_public_ev_kw"],
            "public_ev_pressure_medium aggregate public EV kW must exceed low.",
        ),
        _check(
            "base_no_ev_public_ev_kw_zero",
            abs(metrics["family_public_ev_kw"].get("base_no_ev", 0.0)) <= 1e-9
            and abs(metrics["family_depot_ev_kw"].get("base_no_ev", 0.0)) <= 1e-9,
            "hard",
            {
                "public_ev_kw": metrics["family_public_ev_kw"].get("base_no_ev", 0.0),
                "depot_ev_kw": metrics["family_depot_ev_kw"].get("base_no_ev", 0.0),
            },
            "base_no_ev must contain zero public/depot EV kW.",
        ),
    ]


def _audit_public_ev_profile_diversity(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    nodal = tables["nodal_injections"].copy()
    public = nodal[nodal.get("component", pd.Series(dtype=str)).astype(str).eq("public_ev_ambient")].copy()
    active = public[pd.to_numeric(public.get("active_power_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).gt(0.0)].copy()
    if active.empty:
        return [
            _check(
                "public_ev_profile_diversity",
                False,
                "hard",
                {"active_public_ev_rows": 0, "active_station_count": 0},
                "No active public EV rows exist for diversity audit.",
            )
        ]
    profile_key = "station_profile_id" if "station_profile_id" in active.columns else "asset_id"
    active["_profile_key"] = active[profile_key].fillna(active["asset_id"]).astype(str)
    pivot = active.pivot_table(
        index="_profile_key",
        columns=["scenario_family", "step"] if "scenario_family" in active.columns else "step",
        values="active_power_kw",
        aggfunc="sum",
        fill_value=0.0,
    )
    normalized = pivot.div(pivot.max(axis=1).replace(0.0, pd.NA), axis=0).fillna(0.0).round(6)
    unique_profiles = int(len(normalized.drop_duplicates()))
    correlations = normalized.T.corr()
    if len(correlations) > 1:
        off_diag = correlations.where(
            ~pd.DataFrame(
                [[i == j for j in correlations.columns] for i in correlations.index],
                index=correlations.index,
                columns=correlations.columns,
            )
        ).stack().dropna()
        all_perfect = bool(off_diag.ge(0.999999).all()) if len(off_diag) else False
    else:
        all_perfect = False
    capacity_ok = (
        pd.to_numeric(active["active_power_kw"], errors="coerce").fillna(0.0)
        <= pd.to_numeric(active["station_capacity_kw"], errors="coerce").fillna(math.inf) + 1e-9
    ).all()
    return [
        _check(
            "public_ev_unique_normalized_profiles",
            unique_profiles > 1,
            "hard",
            unique_profiles,
            "unique_normalized_profile_count must be greater than one.",
        ),
        _check(
            "public_ev_profiles_not_all_perfect_scaled_copies",
            not all_perfect,
            "hard",
            {"all_pairwise_correlations_are_one": all_perfect},
            "Public EV station profiles must not all be perfect scaled copies.",
        ),
        _check(
            "public_ev_station_capacity_caps",
            bool(capacity_ok),
            "hard",
            int(len(active)),
            "No station-step public EV load may exceed charger capacity.",
        ),
    ]


def _audit_public_ev_caveats(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    summary = tables["solver_scenario_summary"].copy()
    violation_count = int(summary.get("overall_tier", pd.Series(dtype=str)).astype(str).eq("violation").sum())
    return [
        _check(
            "public_ev_stress_violations_are_screening_labels",
            True,
            "caveat" if violation_count else "hard",
            {"violating_scenarios": violation_count},
            "Stress violations are retained as Phase 4 screening labels, not operational approval.",
        ),
        _check(
            "phase39_limitation_caveats_remain",
            True,
            "caveat",
            [
                "balanced_ac_only",
                "unbalanced_3ph_not_validated",
                "harmonics_not_modelled",
                "transformer_thermal_ageing_not_modelled",
                "protection_fault_n1_not_modelled",
            ],
            "Phase 3.9/4 public-EV pilot remains caveated for engineering limits outside balanced voltage/thermal screening.",
        ),
    ]


def _public_ev_metrics(
    manifest: pd.DataFrame,
    injections: pd.DataFrame,
    nodal: pd.DataFrame,
) -> dict[str, Any]:
    joined = injections.merge(manifest[["scenario_id", "scenario_family"]], on="scenario_id", how="left")
    family_public = (
        joined.groupby("scenario_family")["public_ev_kw"].sum().astype(float).to_dict()
        if "public_ev_kw" in joined.columns
        else {}
    )
    family_depot = (
        joined.groupby("scenario_family")["depot_ev_kw"].sum().astype(float).to_dict()
        if "depot_ev_kw" in joined.columns
        else {}
    )
    public = nodal[nodal.get("component", pd.Series(dtype=str)).astype(str).eq("public_ev_ambient")].copy()
    active = public[pd.to_numeric(public.get("active_power_kw", pd.Series(dtype=float)), errors="coerce").fillna(0.0).gt(0.0)]
    return {
        "active_public_ev_rows": int(len(active)),
        "active_station_count": int(active.get("asset_id", pd.Series(dtype=str)).astype(str).nunique()) if not active.empty else 0,
        "public_ev_ambient_rows": int(len(public)),
        "family_public_ev_kw": {str(key): float(value) for key, value in family_public.items()},
        "family_depot_ev_kw": {str(key): float(value) for key, value in family_depot.items()},
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 4 Phase 3.9 Public-EV Pilot Audit",
        "",
        f"- Snapshot: `{report['snapshot_id']}`",
        f"- Verdict: `{report['verdict']}`",
        f"- Scenario count: `{report['scenario_count']}`",
        f"- Solver step count: `{report['solver_step_count']}`",
        f"- Topology snapshot: `{report['topology_snapshot_id']}`",
        f"- Candidate count: `{len(report['topology_candidate_ids'])}`",
        f"- Secondary area count: `{len(report['secondary_area_ids'])}`",
        f"- Active public EV rows: `{report['public_ev_metrics']['active_public_ev_rows']}`",
        f"- Active public EV stations: `{report['public_ev_metrics']['active_station_count']}`",
        f"- Clean labels: `{report['label_counts']['clean_labels']}`",
        f"- Invalid/nonconverged labels: `{report['label_counts']['invalid_or_nonconverged_labels']}`",
        "",
        "## Public EV Load",
        "",
        "| Family | Public EV kW | Depot EV kW |",
        "|---|---:|---:|",
    ]
    public_kw = report["public_ev_metrics"]["family_public_ev_kw"]
    depot_kw = report["public_ev_metrics"]["family_depot_ev_kw"]
    for family in report["scenario_families"]:
        lines.append(f"| `{family}` | {public_kw.get(family, 0.0):.6f} | {depot_kw.get(family, 0.0):.6f} |")
    lines.extend(["", "## Checks", "", "| Check | Status | Severity | Observed |", "|---|---:|---:|---|"])
    for check in report["checks"]:
        observed = json.dumps(check["observed"], sort_keys=True) if isinstance(check["observed"], (dict, list)) else str(check["observed"])
        lines.append(f"| `{check['name']}` | `{check['status']}` | `{check['severity']}` | {observed} |")
    lines.extend(["", "## Nonconvergence", "", "| Candidate | Family | Steps | Nonconverged | Rate |", "|---|---|---:|---:|---:|"])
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
