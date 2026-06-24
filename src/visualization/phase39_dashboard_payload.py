"""Strict Phase 3.9 / Phase 4 dashboard payload contract.

This exporter is intentionally scoped to already-materialized controlled
Phase 4 pilots. It does not run Phase 4, expand London, or relax QA gates.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


CONTRACT_VERSION = "phase39_phase4_public_ev_dashboard_scope_v1"

PHASE39_DASHBOARD_CAVEATS = [
    "representative RNM-lite topology",
    "not exact hidden UKPN LV cable truth",
    "balanced AC only",
    "unbalanced 3ph not validated",
    "harmonics not modelled",
    "transformer ageing not modelled",
    "protection / fault / N-1 not modelled",
    "Screening label, not operational approval.",
]

DASHBOARD_RULES = [
    "Missing selected asset data renders as unavailable, not active in selected scenario, not applicable, or blocked by scope.",
    "Missing selected asset data must never render as 0 kW, 0 kvar, or 0 headroom unless the model explicitly computed zero.",
    "Scenario-global headroom must not be shown in selected-local panels unless visibly labelled scenario-global or comparison mode is selected.",
    "Selected asset panels must preserve topology_candidate_id, candidate_type, secondary_area_id, and scenario_family.",
    "Public-EV stress labels are screening labels, not operational approvals.",
]


class DashboardContractError(RuntimeError):
    """Raised when a dashboard payload would violate Phase 3.9 gates."""


def export_phase39_public_ev_dashboard_payload(
    *,
    implementation_root: Path,
    phase4_snapshot_id: str = "phase4_phase39_public_ev_pilot_001",
    phase3_9_snapshot_id: str = "phase39_3_public_ev_moderate_010",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Build and write the strict dashboard payload for a Phase 3.9 pilot."""
    implementation_root = Path(implementation_root)
    scenario_root = implementation_root / "scenario_factory" / f"snapshot={phase4_snapshot_id}"
    solver_root = implementation_root / "solver" / f"snapshot={phase4_snapshot_id}"
    topology_root = implementation_root / "topology" / "phase3_9" / f"snapshot={phase3_9_snapshot_id}"
    output_dir = output_dir or implementation_root / "dashboard" / "phase39_public_ev_pilot_payload"
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "manifest": _read_parquet_required(scenario_root / "scenario_manifest.parquet"),
        "injection_timeseries": _read_parquet_required(scenario_root / "injection_timeseries.parquet"),
        "nodal_injections": _read_parquet_required(scenario_root / "nodal_injections.parquet"),
        "solver_steps": _read_parquet_required(solver_root / "solver_step_results.parquet"),
        "bus_steps": _read_parquet_required(solver_root / "solver_bus_step_results.parquet"),
        "line_steps": _read_parquet_required(solver_root / "solver_line_step_results.parquet"),
        "trafo_steps": _read_parquet_required(solver_root / "solver_trafo_step_results.parquet"),
        "solver_summary": _read_parquet_required(solver_root / "solver_scenario_summary.parquet"),
        "topology_qa": _read_parquet_required(topology_root / "base_powerflow_results.parquet"),
    }
    payload = build_phase39_dashboard_payload_contract(
        tables=tables,
        phase4_snapshot_id=phase4_snapshot_id,
        phase3_9_snapshot_id=phase3_9_snapshot_id,
        scenario_root=scenario_root,
        solver_root=solver_root,
        topology_root=topology_root,
    )
    audit = audit_dashboard_payload(payload)
    payload["dashboard_scope_audit"] = audit
    payload["verdict"] = audit["verdict"]

    metadata = {
        "contract_version": CONTRACT_VERSION,
        "phase4_snapshot_id": phase4_snapshot_id,
        "phase3_9_snapshot_id": phase3_9_snapshot_id,
        "scenario_count": len(payload["scenarios"]),
        "topology_candidate_count": len(payload["used_topology_candidates"]),
        "verdict": audit["verdict"],
        "caveats": PHASE39_DASHBOARD_CAVEATS,
        "paths": {
            "scenario_root": str(scenario_root),
            "solver_root": str(solver_root),
            "topology_root": str(topology_root),
            "payload_json": str(output_dir / "payload.json"),
            "metadata_json": str(output_dir / "metadata.json"),
            "dashboard_scope_audit_json": str(output_dir / "dashboard_scope_audit.json"),
            "dashboard_scope_audit_md": str(output_dir / "dashboard_scope_audit.md"),
        },
    }

    _write_json(output_dir / "payload.json", payload)
    _write_json(output_dir / "metadata.json", metadata)
    _write_json(output_dir / "dashboard_scope_audit.json", audit)
    (output_dir / "dashboard_scope_audit.md").write_text(_audit_markdown(audit, metadata), encoding="utf-8")
    return {"payload": payload, "metadata": metadata, "audit": audit}


def build_phase39_dashboard_payload_contract(
    *,
    tables: dict[str, pd.DataFrame],
    phase4_snapshot_id: str,
    phase3_9_snapshot_id: str,
    scenario_root: Path | None = None,
    solver_root: Path | None = None,
    topology_root: Path | None = None,
) -> dict[str, Any]:
    """Return the strict dashboard contract from already-generated pilot tables."""
    manifest = tables["manifest"].copy()
    qa_lookup = assert_qa_pass_only(manifest, tables["topology_qa"])
    reference_assets = _reference_public_ev_assets(tables["nodal_injections"])

    sort_fields = [field for field in ["scenario_index", "scenario_id"] if field in manifest.columns]
    if sort_fields:
        manifest = manifest.sort_values(sort_fields)

    scenarios = []
    for raw in manifest.to_dict(orient="records"):
        scenario = _clean_record(raw)
        scenario_id = str(scenario["scenario_id"])
        scenario_frames = {
            "injections": _scenario_slice(tables["injection_timeseries"], scenario_id),
            "nodal": _scenario_slice(tables["nodal_injections"], scenario_id),
            "steps": _scenario_slice(tables["solver_steps"], scenario_id),
            "bus": _scenario_slice(tables["bus_steps"], scenario_id),
            "line": _scenario_slice(tables["line_steps"], scenario_id),
            "trafo": _scenario_slice(tables["trafo_steps"], scenario_id),
            "summary": _scenario_summary(tables["solver_summary"], scenario_id),
        }
        qa_row = qa_lookup.get(str(scenario.get("topology_candidate_id")), {})
        scenarios.append(_scenario_contract(scenario, scenario_frames, qa_row, reference_assets, phase4_snapshot_id, phase3_9_snapshot_id))

    used_candidates = sorted({
        str(row.get("metadata", {}).get("topology_candidate_id"))
        for row in scenarios
        if row.get("metadata", {}).get("topology_candidate_id")
    })
    return {
        "contract_version": CONTRACT_VERSION,
        "phase4_snapshot_id": phase4_snapshot_id,
        "phase3_9_snapshot_id": phase3_9_snapshot_id,
        "topology_source": "phase3_9_london_rnm_lite",
        "dashboard_rules": DASHBOARD_RULES,
        "caveats": PHASE39_DASHBOARD_CAVEATS,
        "scenario_root": str(scenario_root) if scenario_root else None,
        "solver_root": str(solver_root) if solver_root else None,
        "topology_root": str(topology_root) if topology_root else None,
        "used_topology_candidates": used_candidates,
        "scenarios": scenarios,
    }


def assert_qa_pass_only(manifest: pd.DataFrame, topology_qa: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Fail closed if any manifest candidate is missing from QA or did not pass QA."""
    if "topology_candidate_id" not in manifest.columns:
        raise DashboardContractError("scenario_manifest is missing topology_candidate_id")
    if "topology_candidate_id" not in topology_qa.columns or "qa_pass" not in topology_qa.columns:
        raise DashboardContractError("topology QA table must include topology_candidate_id and qa_pass")

    qa_lookup = {
        str(row["topology_candidate_id"]): _clean_record(row)
        for row in topology_qa.to_dict(orient="records")
        if str(row.get("topology_candidate_id", "")).strip()
    }
    missing: list[str] = []
    failed: list[str] = []
    for candidate_id in sorted(set(manifest["topology_candidate_id"].dropna().astype(str))):
        qa_row = qa_lookup.get(candidate_id)
        if qa_row is None:
            missing.append(candidate_id)
        elif not _safe_bool(qa_row.get("qa_pass")):
            failed.append(candidate_id)
    if missing or failed:
        details = []
        if missing:
            details.append(f"missing QA rows: {missing}")
        if failed:
            details.append(f"qa_fail candidates: {failed}")
        raise DashboardContractError("Dashboard export refused Phase 3.9 candidates that are not qa_pass=True: " + "; ".join(details))
    return qa_lookup


def audit_dashboard_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Audit dashboard scope semantics and return a pass/block verdict."""
    scenarios = payload.get("scenarios", [])
    checks: list[dict[str, Any]] = []

    required_scopes = {"selected_asset", "selected_bus", "selected_local_network", "selected_secondary_area", "scenario_global", "metadata"}
    checks.append(_check(
        "required_scopes_present",
        all(required_scopes.issubset(set(scenario)) for scenario in scenarios),
        "Every scenario contains selected_asset, selected_bus, selected_local_network, selected_secondary_area, scenario_global, and metadata.",
    ))

    inactive_assets = [scenario["selected_asset"] for scenario in scenarios if scenario.get("selected_asset", {}).get("active_in_selected_scenario") is False]
    checks.append(_check(
        "missing_selected_asset_data_not_zero_filled",
        all(
            asset.get("current_p_kw") is None
            and asset.get("peak_p_kw") is None
            and asset.get("mean_p_kw") is None
            and asset.get("current_q_kvar") is None
            and asset.get("p_kw_series") == []
            and asset.get("q_kvar_series") == []
            for asset in inactive_assets
        ),
        "Inactive selected assets use null/empty values with no_data_reason instead of zero-filled kW/kvar/headroom.",
    ))

    checks.append(_check(
        "selected_local_and_global_headroom_are_separate",
        all(
            "global_headroom_series" not in scenario.get("selected_local_network", {})
            and "selected_asset_service_headroom_series" not in scenario.get("scenario_global", {})
            for scenario in scenarios
        ),
        "Selected-local and scenario-global headroom live under separate keys and labels.",
    ))

    metadata_fields = ["topology_candidate_id", "candidate_type", "secondary_area_id", "scenario_family"]
    checks.append(_check(
        "metadata_preserved",
        all(all(scenario.get("metadata", {}).get(field) for field in metadata_fields) for scenario in scenarios),
        "Required topology and scenario identity fields are preserved in every scenario metadata block.",
    ))

    checks.append(_check(
        "qa_pass_only",
        all(scenario.get("metadata", {}).get("qa_pass") is True for scenario in scenarios),
        "Dashboard payload contains only Phase 3.9 qa_pass=True topology candidates.",
    ))

    checks.append(_check(
        "screening_label_caveat_visible",
        all(
            scenario.get("metadata", {}).get("screening_label_not_operational_approval") is True
            and "Screening label, not operational approval." in scenario.get("metadata", {}).get("caveats", [])
            for scenario in scenarios
        ),
        "Every scenario carries the public dashboard screening-label caveat.",
    ))

    base_scenarios = [scenario for scenario in scenarios if scenario.get("metadata", {}).get("scenario_family") == "base_no_ev"]
    checks.append(_check(
        "base_no_ev_public_ev_zero",
        all(
            all((_safe_float(row.get("public_ev_kw")) or 0.0) == 0.0 for row in scenario.get("scenario_global", {}).get("global_total_injection_series", []))
            and scenario.get("selected_asset", {}).get("active_in_selected_scenario") is False
            for scenario in base_scenarios
        ),
        "base_no_ev has zero public EV kW and does not mark selected public EV assets active.",
    ))

    line_formula_checks = []
    for scenario in scenarios:
        for row in scenario.get("line_step_results_sample", []):
            i_from = _safe_float(row.get("i_from_ka"))
            i_to = _safe_float(row.get("i_to_ka"))
            max_i = _safe_float(row.get("max_i_ka"))
            loading = _safe_float(row.get("loading_percent"))
            if i_from is None or i_to is None or max_i is None or max_i <= 0 or loading is None:
                continue
            recomputed = max(abs(i_from), abs(i_to)) / max_i * 100.0
            line_formula_checks.append(abs(recomputed - loading) <= 1e-6 or abs(recomputed - loading) <= 1e-4 * max(1.0, abs(loading)))
    checks.append(_check(
        "line_loading_formula_consistent",
        bool(line_formula_checks) and all(line_formula_checks),
        "Sampled line loading fields satisfy max(abs(i_from_ka), abs(i_to_ka)) / max_i_ka * 100.",
    ))

    passed = all(check["passed"] for check in checks)
    return {
        "audit": "phase39_dashboard_scope_audit",
        "contract_version": CONTRACT_VERSION,
        "verdict": "DASHBOARD_READY_FOR_INTERNAL_REVIEW" if passed else "DASHBOARD_BLOCKED",
        "scenario_count": len(scenarios),
        "checks": checks,
        "caveats": PHASE39_DASHBOARD_CAVEATS,
    }


def _scenario_contract(
    scenario: dict[str, Any],
    frames: dict[str, Any],
    qa_row: dict[str, Any],
    reference_assets: dict[str, dict[str, Any]],
    phase4_snapshot_id: str,
    phase3_9_snapshot_id: str,
) -> dict[str, Any]:
    scenario_id = str(scenario.get("scenario_id"))
    topology_candidate_id = str(scenario.get("topology_candidate_id") or "")
    reference_asset = reference_assets.get(topology_candidate_id)
    selected_asset = _selected_asset_scope(frames["nodal"], reference_asset)
    selected_bus = _selected_bus_scope(frames["bus"], selected_asset.get("synthetic_bus_id"))
    selected_local_network = _selected_local_network_scope(frames["line"], frames["trafo"], selected_asset.get("synthetic_bus_id"))
    selected_secondary_area = _selected_secondary_area_scope(scenario, frames["injections"], frames["steps"])
    scenario_global = _scenario_global_scope(scenario, frames["injections"], frames["steps"], frames["summary"])
    metadata = _metadata_scope(scenario, frames["summary"], qa_row, phase4_snapshot_id, phase3_9_snapshot_id)

    return {
        "scenario_id": scenario_id,
        "selected_asset": selected_asset,
        "selected_bus": selected_bus,
        "selected_local_network": selected_local_network,
        "selected_secondary_area": selected_secondary_area,
        "scenario_global": scenario_global,
        "metadata": metadata,
        "line_step_results_sample": _records(frames["line"].head(50), [
            "step",
            "line_ref",
            "synthetic_cable_id",
            "from_synthetic_bus_id",
            "to_synthetic_bus_id",
            "i_from_ka",
            "i_to_ka",
            "i_ka",
            "max_i_ka",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "loading_percent",
            "critical_element_source_class",
            "critical_element_voltage_layer",
            "critical_element_installation_type",
        ]),
    }


def _selected_asset_scope(nodal: pd.DataFrame, reference_asset: dict[str, Any] | None) -> dict[str, Any]:
    reference_asset = reference_asset or {}
    asset_id = reference_asset.get("asset_id")
    active_rows = pd.DataFrame()
    if asset_id and not nodal.empty and "asset_id" in nodal.columns:
        active_rows = nodal[nodal["asset_id"].astype(str) == str(asset_id)].copy()
    if active_rows.empty:
        return {
            "asset_id": asset_id,
            "asset_type": reference_asset.get("asset_type") or "public_ev_station",
            "synthetic_bus_id": reference_asset.get("synthetic_bus_id"),
            "active_in_selected_scenario": False,
            "no_data_reason": "not active in selected scenario" if asset_id else "unavailable",
            "p_kw_series": [],
            "q_kvar_series": [],
            "current_p_kw": None,
            "current_q_kvar": None,
            "peak_p_kw": None,
            "peak_q_kvar": None,
            "mean_p_kw": None,
            "mean_q_kvar": None,
            "local_profile_source": None,
        }

    active_rows = active_rows.sort_values("step")
    p_series = []
    q_series = []
    for row in active_rows.to_dict(orient="records"):
        p_kw = _safe_float(row.get("active_power_kw"))
        q_kvar = _q_kvar(row)
        p_series.append({"step": _clean_value(row.get("step")), "time_utc": _clean_value(row.get("time_utc")), "p_kw": p_kw})
        q_series.append({"step": _clean_value(row.get("step")), "time_utc": _clean_value(row.get("time_utc")), "q_kvar": q_kvar})
    p_values = [row["p_kw"] for row in p_series if row["p_kw"] is not None]
    q_values = [row["q_kvar"] for row in q_series if row["q_kvar"] is not None]
    first_row = active_rows.iloc[0].to_dict()
    current_p = p_series[0]["p_kw"] if p_series else None
    current_q = q_series[0]["q_kvar"] if q_series else None
    return {
        "asset_id": asset_id or _first_nonempty(first_row, "asset_id"),
        "asset_type": _first_nonempty(first_row, "asset_type") or reference_asset.get("asset_type"),
        "synthetic_bus_id": _first_nonempty(first_row, "synthetic_bus_id") or reference_asset.get("synthetic_bus_id"),
        "active_in_selected_scenario": True,
        "no_data_reason": None,
        "p_kw_series": p_series,
        "q_kvar_series": q_series,
        "current_p_kw": current_p,
        "current_q_kvar": current_q,
        "peak_p_kw": max(p_values) if p_values else None,
        "peak_q_kvar": max(q_values) if q_values else None,
        "mean_p_kw": sum(p_values) / len(p_values) if p_values else None,
        "mean_q_kvar": sum(q_values) / len(q_values) if q_values else None,
        "local_profile_source": _first_nonempty(first_row, "profile_source") or _first_nonempty(first_row, "component") or "phase4_nodal_injections",
    }


def _selected_bus_scope(bus_steps: pd.DataFrame, bus_id: Any) -> dict[str, Any]:
    bus_id = str(bus_id or "")
    if not bus_id or bus_steps.empty:
        return {
            "bus_id": bus_id or None,
            "vm_pu_series": [],
            "current_vm_pu": None,
            "min_vm_pu": None,
            "voltage_tier": "unavailable",
        }
    rows = bus_steps[
        (bus_steps.get("synthetic_bus_id", pd.Series(dtype=str)).astype(str) == bus_id)
        | (bus_steps.get("bus_ref", pd.Series(dtype=str)).astype(str) == bus_id)
    ].sort_values("step")
    vm_series = [
        {"step": _clean_value(row.get("step")), "time_utc": _clean_value(row.get("time_utc")), "vm_pu": _safe_float(row.get("vm_pu"))}
        for row in rows.to_dict(orient="records")
    ]
    values = [row["vm_pu"] for row in vm_series if row["vm_pu"] is not None]
    min_vm = min(values) if values else None
    return {
        "bus_id": bus_id,
        "vm_pu_series": vm_series,
        "current_vm_pu": vm_series[0]["vm_pu"] if vm_series else None,
        "min_vm_pu": min_vm,
        "voltage_tier": _voltage_tier(min_vm),
    }


def _selected_local_network_scope(line_steps: pd.DataFrame, trafo_steps: pd.DataFrame, bus_id: Any) -> dict[str, Any]:
    bus_id = str(bus_id or "")
    if not bus_id:
        incident = pd.DataFrame()
    else:
        incident = line_steps[
            (line_steps.get("from_synthetic_bus_id", pd.Series(dtype=str)).astype(str) == bus_id)
            | (line_steps.get("to_synthetic_bus_id", pd.Series(dtype=str)).astype(str) == bus_id)
        ].copy()
    parent = trafo_steps[
        (trafo_steps.get("hv_synthetic_bus_id", pd.Series(dtype=str)).astype(str) == bus_id)
        | (trafo_steps.get("lv_synthetic_bus_id", pd.Series(dtype=str)).astype(str) == bus_id)
    ].copy()
    if parent.empty and not trafo_steps.empty:
        parent = trafo_steps.copy()

    incident = _sort_by_step(incident)
    parent = _sort_by_step(parent)

    line_series = [
        {
            "step": _clean_value(row.get("step")),
            "line_id": row.get("synthetic_cable_id") or row.get("line_ref"),
            "loading_percent": _safe_float(row.get("loading_percent")),
            "headroom_percent": _headroom_percent(row.get("loading_percent")),
        }
        for row in incident.to_dict(orient="records")
    ]
    trafo_series = [
        {
            "step": _clean_value(row.get("step")),
            "transformer_id": row.get("synthetic_transformer_link_id") or row.get("trafo_ref"),
            "loading_percent": _safe_float(row.get("loading_percent")),
            "headroom_percent": _headroom_percent(row.get("loading_percent")),
        }
        for row in parent.to_dict(orient="records")
    ]
    candidates = [
        {"element_id": row["line_id"], "element_type": "line", "loading_percent": row["loading_percent"], "step": row["step"]}
        for row in line_series
        if row["loading_percent"] is not None
    ] + [
        {"element_id": row["transformer_id"], "element_type": "transformer", "loading_percent": row["loading_percent"], "step": row["step"]}
        for row in trafo_series
        if row["loading_percent"] is not None
    ]
    critical = max(candidates, key=lambda row: row["loading_percent"]) if candidates else {}
    local_headroom = [
        {"step": row["step"], "headroom_percent": row["headroom_percent"]}
        for row in [*line_series, *trafo_series]
    ]
    return {
        "incident_line_loading_series": line_series,
        "parent_transformer_loading_series": trafo_series,
        "selected_asset_service_headroom_series": [{"step": row["step"], "headroom_percent": row["headroom_percent"]} for row in line_series],
        "selected_bus_headroom_series": local_headroom,
        "local_critical_element_id": critical.get("element_id"),
        "local_critical_element_type": critical.get("element_type"),
        "local_critical_element": critical or None,
        "parent_trafo_loading_series": trafo_series,
    }


def _selected_secondary_area_scope(scenario: dict[str, Any], injections: pd.DataFrame, steps: pd.DataFrame) -> dict[str, Any]:
    return {
        "secondary_area_id": scenario.get("secondary_area_id"),
        "topology_candidate_id": scenario.get("topology_candidate_id"),
        "candidate_type": scenario.get("candidate_type"),
        "scenario_family": scenario.get("scenario_family"),
        "total_injection_series": _injection_series(injections),
        "worst_local_loading_series": _step_series(steps, "max_loading_percent", "loading_percent"),
        "local_stress_score_series": _step_series(steps, "stress_score", "stress_score"),
        "local_headroom_series": [
            {"step": row.get("step"), "time_utc": row.get("time_utc"), "headroom_percent": _headroom_percent(row.get("max_loading_percent"))}
            for row in _records(steps, ["step", "time_utc", "max_loading_percent"])
        ],
    }


def _scenario_global_scope(scenario: dict[str, Any], injections: pd.DataFrame, steps: pd.DataFrame, summary: dict[str, Any]) -> dict[str, Any]:
    critical = _critical_from_summary(summary, steps)
    return {
        "scenario_id": scenario.get("scenario_id"),
        "scenario_family": scenario.get("scenario_family"),
        "global_total_injection_series": _injection_series(injections),
        "global_worst_loading_series": _step_series(steps, "max_loading_percent", "loading_percent"),
        "global_stress_score_series": _step_series(steps, "stress_score", "stress_score"),
        "global_headroom_series": [
            {"step": row.get("step"), "time_utc": row.get("time_utc"), "headroom_percent": _headroom_percent(row.get("max_loading_percent"))}
            for row in _records(steps, ["step", "time_utc", "max_loading_percent"])
        ],
        "global_critical_element_id": critical.get("critical_element_id"),
        "global_critical_element_type": critical.get("critical_element_type"),
        "global_critical_element_source_class": critical.get("critical_element_source_class"),
        "global_critical_element_voltage_layer": critical.get("critical_element_voltage_layer"),
        "global_critical_element_installation_type": critical.get("critical_element_installation_type"),
        "critical_step": critical.get("critical_step"),
    }


def _metadata_scope(
    scenario: dict[str, Any],
    summary: dict[str, Any],
    qa_row: dict[str, Any],
    phase4_snapshot_id: str,
    phase3_9_snapshot_id: str,
) -> dict[str, Any]:
    label_valid = _safe_bool(summary.get("label_valid"))
    return {
        "topology_source": scenario.get("topology_source") or "phase3_9_london_rnm_lite",
        "topology_candidate_id": scenario.get("topology_candidate_id"),
        "candidate_type": scenario.get("candidate_type"),
        "secondary_area_id": scenario.get("secondary_area_id"),
        "scenario_family": scenario.get("scenario_family"),
        "phase3_9_snapshot_id": phase3_9_snapshot_id,
        "phase4_snapshot_id": phase4_snapshot_id,
        "qa_pass": _safe_bool(qa_row.get("qa_pass")),
        "label_valid": label_valid,
        "screening_label_not_operational_approval": True,
        "caveats": PHASE39_DASHBOARD_CAVEATS,
        "route_truth_status": scenario.get("route_truth_status"),
        "topology_truth_status": scenario.get("topology_truth_status"),
        "central_dense_caveat": _safe_bool(scenario.get("central_dense_caveat")),
        "radial_assumption_validity": scenario.get("radial_assumption_validity"),
        "native_time_resolution_minutes": _clean_value(scenario.get("native_time_resolution_minutes")),
        "solver_time_resolution_minutes": _clean_value(scenario.get("solver_time_resolution_minutes")),
        "resampling_method": scenario.get("resampling_method"),
        "step_hours": _safe_float(scenario.get("step_hours")),
        "topology_hash": scenario.get("topology_hash") or summary.get("topology_hash"),
        "scenario_hash": scenario.get("scenario_hash") or summary.get("scenario_hash"),
        "config_hash": scenario.get("config_hash") or summary.get("config_hash"),
        "equipment_catalogue_hash": scenario.get("equipment_catalogue_hash") or summary.get("equipment_catalogue_hash"),
    }


def _reference_public_ev_assets(nodal: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if nodal.empty:
        return {}
    public = nodal[
        nodal.get("asset_type", pd.Series(dtype=str)).astype(str).str.contains("public_ev", case=False, na=False)
        | nodal.get("component", pd.Series(dtype=str)).astype(str).str.contains("public_ev", case=False, na=False)
        | nodal.get("demand_point_id", pd.Series(dtype=str)).astype(str).str.contains("public_ev", case=False, na=False)
    ].copy()
    if public.empty:
        return {}
    public["_power_sort"] = pd.to_numeric(public.get("active_power_kw", 0.0), errors="coerce").fillna(0.0)
    public = public.sort_values(["topology_candidate_id", "_power_sort"], ascending=[True, False])
    refs: dict[str, dict[str, Any]] = {}
    for row in public.to_dict(orient="records"):
        candidate_id = str(row.get("topology_candidate_id") or "")
        if candidate_id and candidate_id not in refs:
            refs[candidate_id] = {
                "asset_id": _first_nonempty(row, "asset_id"),
                "asset_type": _first_nonempty(row, "asset_type") or "public_ev_station",
                "synthetic_bus_id": _first_nonempty(row, "synthetic_bus_id"),
            }
    return refs


def _injection_series(injections: pd.DataFrame) -> list[dict[str, Any]]:
    fields = ["step", "time_utc", "public_ev_kw", "depot_ev_kw", "depot_background_kw", "total_incremental_kw", "step_hours"]
    return _records(injections.sort_values("step") if "step" in injections.columns else injections, fields)


def _step_series(steps: pd.DataFrame, source_field: str, target_field: str) -> list[dict[str, Any]]:
    if steps.empty:
        return []
    safe = steps.sort_values("step") if "step" in steps.columns else steps
    return [
        {"step": row.get("step"), "time_utc": row.get("time_utc"), target_field: _safe_float(row.get(source_field))}
        for row in _records(safe, ["step", "time_utc", source_field])
    ]


def _critical_from_summary(summary: dict[str, Any], steps: pd.DataFrame) -> dict[str, Any]:
    if summary.get("critical_element_id"):
        return {
            "critical_element_id": summary.get("critical_element_id"),
            "critical_element_type": summary.get("critical_element_type"),
            "critical_element_source_class": summary.get("critical_element_source_class"),
            "critical_element_voltage_layer": summary.get("critical_element_voltage_layer"),
            "critical_element_installation_type": summary.get("critical_element_installation_type"),
            "critical_step": summary.get("critical_step"),
        }
    if steps.empty or "max_loading_percent" not in steps.columns:
        return {}
    idx = pd.to_numeric(steps["max_loading_percent"], errors="coerce").idxmax()
    if pd.isna(idx):
        return {}
    row = _clean_record(steps.loc[idx].to_dict())
    return {
        "critical_element_id": row.get("critical_element_id"),
        "critical_element_type": row.get("critical_element_type"),
        "critical_element_source_class": row.get("critical_element_source_class"),
        "critical_element_voltage_layer": row.get("critical_element_voltage_layer"),
        "critical_element_installation_type": row.get("critical_element_installation_type"),
        "critical_step": row.get("critical_step") or row.get("step"),
    }


def _scenario_slice(frame: pd.DataFrame, scenario_id: str) -> pd.DataFrame:
    if frame.empty or "scenario_id" not in frame.columns:
        return pd.DataFrame()
    return frame[frame["scenario_id"].astype(str) == str(scenario_id)].copy()


def _sort_by_step(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "step" not in frame.columns:
        return frame
    return frame.sort_values("step")


def _scenario_summary(frame: pd.DataFrame, scenario_id: str) -> dict[str, Any]:
    sliced = _scenario_slice(frame, scenario_id)
    if sliced.empty:
        return {}
    return _clean_record(sliced.iloc[0].to_dict())


def _read_parquet_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DashboardContractError(f"Required dashboard input is missing: {path}")
    return pd.read_parquet(path)


def _records(frame: pd.DataFrame, fields: list[str]) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    safe = frame.copy()
    for field in fields:
        if field not in safe.columns:
            safe[field] = None
    return [_clean_record(row) for row in safe[fields].to_dict(orient="records")]


def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _clean_value(value) for key, value in record.items()}


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _clean_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_value(item) for item in value]
    if isinstance(value, tuple):
        return [_clean_value(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return bool(value)


def _first_nonempty(record: dict[str, Any], field: str) -> Any:
    value = record.get(field)
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return value


def _q_kvar(row: dict[str, Any]) -> float | None:
    direct = _safe_float(row.get("reactive_power_kvar"))
    if direct is not None:
        return direct
    q_mvar = _safe_float(row.get("q_mvar"))
    return None if q_mvar is None else q_mvar * 1000.0


def _headroom_percent(loading: Any) -> float | None:
    parsed = _safe_float(loading)
    return None if parsed is None else max(0.0, 100.0 - parsed)


def _voltage_tier(value: float | None) -> str:
    if value is None:
        return "unavailable"
    if value < 0.94:
        return "violation"
    if value < 0.95:
        return "near"
    return "safe"


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_clean_value(payload), indent=2, allow_nan=False), encoding="utf-8")


def _audit_markdown(audit: dict[str, Any], metadata: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Dashboard Scope Audit",
        "",
        f"- Verdict: **{audit['verdict']}**",
        f"- Contract: `{audit['contract_version']}`",
        f"- Phase 4 snapshot: `{metadata['phase4_snapshot_id']}`",
        f"- Phase 3.9 snapshot: `{metadata['phase3_9_snapshot_id']}`",
        f"- Scenarios: {audit['scenario_count']}",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for check in audit["checks"]:
        result = "PASS" if check["passed"] else "FAIL"
        lines.append(f"| `{check['name']}` | {result} | {check['detail']} |")
    lines.extend([
        "",
        "## Caveats",
        "",
    ])
    for caveat in audit["caveats"]:
        lines.append(f"- {caveat}")
    return "\n".join(lines) + "\n"
