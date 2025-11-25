"""Audit whether Phase 3.9/Phase 4 labels are ready for GNN training.

The default posture is conservative: missing evidence fails the gate, and
Phase 3.8 solver labels remain blocked for serious surrogate training.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PHASE39_TOPOLOGY_SOURCE = "phase3_9_london_rnm_lite"

BLOCK_TRAINING = "BLOCK_TRAINING"
ALLOW_SMOKE_BASELINE_ONLY = "ALLOW_SMOKE_BASELINE_ONLY"
ALLOW_LABEL_BANK_EXPANSION = "ALLOW_LABEL_BANK_EXPANSION"
ALLOW_SERIOUS_GNN_TRAINING = "ALLOW_SERIOUS_GNN_TRAINING"

CRITICAL_GATE_IDS = {
    "topology_source_phase3_9",
    "topology_candidate_id_present",
    "line_endpoints_same_vn_kv",
    "mv_lv_transitions_transformers_only",
    "base_case_converged",
    "base_no_ev_has_no_ev_load",
    "time_grid_step_hours_consistent",
    "line_loading_export_complete",
    "line_loading_recompute_matches",
    "critical_element_attribution_present",
    "nonconverged_steps_masked",
    "dashboard_local_global_separation",
    "public_ev_profile_diversity",
}


@dataclass(frozen=True)
class GateResult:
    gate_id: str
    title: str
    status: str
    observed_value: Any
    required_value: str
    severity: str
    blocker: bool
    details: str


def audit_phase3_9_gnn_readiness(
    implementation_root: Path,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    """Run readiness gates and optionally write JSON/Markdown reports."""
    implementation_root = Path(implementation_root)
    phase4_meta = _load_phase4_meta(implementation_root)
    scenario_root = Path(str(phase4_meta.get("scenario_root", "")))
    solver_root = Path(str(phase4_meta.get("solver_root", "")))
    topology_root = _resolve_topology_root(implementation_root, phase4_meta)

    inputs = {
        "implementation_root": str(implementation_root),
        "phase4_latest_snapshot": str(implementation_root / "solver" / "latest_snapshot.json"),
        "scenario_root": str(scenario_root),
        "solver_root": str(solver_root),
        "topology_root": str(topology_root) if topology_root else "",
    }

    frames = {
        "scenario_manifest": _read_parquet(scenario_root / "scenario_manifest.parquet"),
        "time_grid": _read_parquet(scenario_root / "time_grid.parquet"),
        "nodal_injections": _read_parquet(scenario_root / "nodal_injections.parquet"),
        "public_ev_behaviour_profile": _read_parquet(scenario_root / "public_ev_behaviour_profile.parquet"),
        "solver_summary": _read_parquet(solver_root / "solver_scenario_summary.parquet"),
        "line_steps": _read_parquet(
            solver_root / "solver_line_step_results.parquet",
            columns=[
                "scenario_id",
                "step",
                "line_ref",
                "synthetic_cable_id",
                "from_vn_kv",
                "to_vn_kv",
                "i_from_ka",
                "i_to_ka",
                "i_ka",
                "max_i_ka",
                "p_from_mw",
                "q_from_mvar",
                "p_to_mw",
                "q_to_mvar",
                "loading_percent",
                "converged",
                "topology_candidate_id",
                "critical_element_id",
                "critical_element_type",
            ],
        ),
        "trafo_steps": _read_parquet(
            solver_root / "solver_trafo_step_results.parquet",
            columns=[
                "scenario_id",
                "step",
                "trafo_ref",
                "synthetic_transformer_link_id",
                "loading_percent",
                "converged",
                "topology_candidate_id",
            ],
        ),
        "bus_steps": _read_parquet(
            solver_root / "solver_bus_step_results.parquet",
            columns=["scenario_id", "step", "bus_ref", "synthetic_bus_id", "vn_kv", "nominal_voltage_kv", "converged"],
        ),
        "convergence_log": _read_parquet(solver_root / "convergence_log.parquet"),
        "topology_nodes": _read_parquet((topology_root or Path()) / "electrical_nodes.parquet") if topology_root else pd.DataFrame(),
        "topology_edges": _read_parquet((topology_root or Path()) / "electrical_edges.parquet") if topology_root else pd.DataFrame(),
        "topology_qa": _read_phase39_qa(topology_root) if topology_root else pd.DataFrame(),
    }

    gates = _evaluate_gates(phase4_meta, topology_root, frames, implementation_root)
    verdict = _final_verdict(gates, frames)
    report = {
        "report_schema": "phase3_9_gnn_readiness_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_verdict": verdict,
        "training_allowed": verdict == ALLOW_SERIOUS_GNN_TRAINING,
        "inputs": inputs,
        "counts": _counts(frames),
        "gate_status_counts": _status_counts(gates),
        "blockers": [asdict(gate) for gate in gates if gate.blocker],
        "gates": [asdict(gate) for gate in gates],
        "verdict_explanation": _verdict_explanation(verdict, gates, frames),
    }

    if write_report:
        out_dir = implementation_root / "surrogate" / "readiness"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "phase3_9_gnn_readiness_report.json"
        md_path = out_dir / "phase3_9_gnn_readiness_report.md"
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        md_path.write_text(_markdown_report(report), encoding="utf-8")
        report["paths"] = {"json": str(json_path), "markdown": str(md_path)}
    return report


def _evaluate_gates(
    phase4_meta: dict[str, Any],
    topology_root: Path | None,
    frames: dict[str, pd.DataFrame],
    implementation_root: Path,
) -> list[GateResult]:
    manifest = frames["scenario_manifest"]
    solver_summary = frames["solver_summary"]
    topology_edges = frames["topology_edges"]
    topology_qa = frames["topology_qa"]
    line_steps = frames["line_steps"]

    topology_source = _first_nonempty(phase4_meta.get("topology_source")) or _frame_first(manifest, "topology_source")
    candidate_ids = _nonempty_unique_values(manifest, "topology_candidate_id")
    if not candidate_ids:
        candidate_ids = _nonempty_unique_values(solver_summary, "topology_candidate_id")
    meta_candidate = _first_nonempty(phase4_meta.get("topology_candidate_id"))
    if meta_candidate and meta_candidate not in candidate_ids:
        candidate_ids.append(meta_candidate)

    gates = [
        _gate(
            "topology_source_phase3_9",
            "Topology source is Phase 3.9 RNM-lite",
            topology_source == PHASE39_TOPOLOGY_SOURCE,
            topology_source or "missing",
            PHASE39_TOPOLOGY_SOURCE,
            "critical",
            "Phase 3.8 and older labels remain blocked for GNN training.",
        ),
        _gate(
            "topology_candidate_id_present",
            "Topology candidate ID is present",
            len(candidate_ids) > 0,
            len(candidate_ids),
            ">= 1 candidate id",
            "critical",
            "Phase 4 labels must carry topology_candidate_id as a first-class scenario dimension.",
        ),
        _gate(
            "line_endpoints_same_vn_kv",
            "All line endpoints have the same nominal voltage",
            _line_endpoint_voltage_ok(topology_edges),
            _voltage_mismatch_count(topology_edges),
            "0 line endpoint voltage mismatches",
            "critical",
            "No pandapower line may connect different voltage levels.",
        ),
        _gate(
            "mv_lv_transitions_transformers_only",
            "Voltage transitions are transformer-only",
            _voltage_transitions_are_transformers(topology_edges),
            _bad_voltage_transition_count(topology_edges),
            "0 non-transformer voltage transitions",
            "critical",
            "MV/LV transitions must be transformer elements, not line/service edges.",
        ),
        _gate(
            "base_case_converged",
            "Phase 3.9 base-case QA converged",
            _base_case_converged(topology_qa),
            _base_case_observed(topology_qa),
            "at least one qa_pass/converged Phase 3.9 candidate",
            "critical",
            "Topology candidates are not label-worthy until the base case passes.",
        ),
        _gate(
            "base_no_ev_has_no_ev_load",
            "base_no_ev contains no EV load",
            _base_no_ev_has_no_ev_load(manifest, frames["nodal_injections"]),
            _base_no_ev_observed(manifest, frames["nodal_injections"]),
            "zero EV multipliers and zero public/depot EV rows",
            "critical",
            "Base labels must not contain public_ev_ambient or depot EV rows.",
        ),
        _gate(
            "time_grid_step_hours_consistent",
            "Time grid has consistent step_hours",
            _time_grid_consistent(frames["time_grid"]),
            _time_grid_observed(frames["time_grid"]),
            "positive uniform step_hours inferred from time_grid",
            "critical",
            "Energy and load labels must infer timestep duration instead of assuming 0.5 hours.",
        ),
        _gate(
            "line_loading_export_complete",
            "Line loading export is complete",
            _line_loading_export_complete(line_steps),
            _missing_line_loading_columns(line_steps),
            "i_from_ka, i_to_ka, i_ka, max_i_ka, P/Q from/to, loading_percent",
            "critical",
            "Line labels need enough data to verify exported loading.",
        ),
        _gate(
            "line_loading_recompute_matches",
            "Recomputed line loading matches export",
            _line_loading_recompute_matches(line_steps),
            _line_loading_max_error(line_steps),
            "<= 0.1 percentage points",
            "critical",
            "Exported loading_percent must equal max(abs(i_from_ka), abs(i_to_ka)) / max_i_ka * 100.",
        ),
        _gate(
            "critical_element_attribution_present",
            "Critical element attribution is present",
            _critical_attribution_present(solver_summary),
            _critical_attribution_observed(solver_summary),
            "critical element id/type/source/voltage/installation/step",
            "critical",
            "Labels need traceable critical element attribution.",
        ),
        _gate(
            "nonconverged_steps_masked",
            "Nonconverged steps are masked or explicitly unsafe",
            _nonconverged_steps_masked(frames["convergence_log"], frames.get("solver_step_results", pd.DataFrame())),
            _nonconverged_observed(frames["convergence_log"]),
            "no nonconverged steps, or explicit unsafe/unknown labels",
            "critical",
            "Nonconverged power-flow steps cannot become normal regression labels.",
        ),
        _gate(
            "dashboard_local_global_separation",
            "Dashboard separates selected-local and scenario-global metrics",
            _dashboard_scope_contract_present(implementation_root),
            _dashboard_scope_observed(implementation_root),
            "phase3_9_metric_scopes_v1 or scenario chunk metric_scopes",
            "critical",
            "Dashboard exports must not leak global critical headroom into selected asset drawers.",
        ),
        _gate(
            "public_ev_profile_diversity",
            "Public EV station profiles have normalized diversity",
            _public_ev_diversity_ok(implementation_root, frames["public_ev_behaviour_profile"]),
            _public_ev_diversity_observed(implementation_root, frames["public_ev_behaviour_profile"]),
            "unique_normalized_profile_count > 1",
            "critical",
            "Dundee is a behavioural prior, not one broadcast London station shape.",
        ),
        _gate(
            "scenario_class_balance",
            "Scenario class balance is acceptable",
            _scenario_class_balance_ok(manifest),
            _scenario_class_balance_observed(manifest),
            ">= 4 families and largest family share <= 0.70",
            "capacity",
            "Small or skewed scenario sets are useful for smoke checks but not serious training.",
        ),
        _gate(
            "train_val_test_split_isolates_topology_or_region",
            "Train/val/test split can isolate topology or regions",
            _split_can_isolate(manifest),
            _split_observed(manifest),
            ">= 3 regions or >= 3 topology candidates",
            "capacity",
            "Surrogate evaluation needs holdout regions or topology candidates.",
        ),
    ]
    return gates


def _final_verdict(gates: list[GateResult], frames: dict[str, pd.DataFrame]) -> str:
    if any(gate.blocker for gate in gates if gate.gate_id in CRITICAL_GATE_IDS):
        return BLOCK_TRAINING

    manifest = frames["scenario_manifest"]
    scenario_count = len(manifest)
    capacity_pass = all(gate.status == "pass" for gate in gates if gate.severity == "capacity")
    unique_regions = len(_nonempty_unique_values(manifest, "ukpn_region_id"))
    unique_candidates = len(_nonempty_unique_values(manifest, "topology_candidate_id"))

    if scenario_count < 100 or not capacity_pass:
        return ALLOW_SMOKE_BASELINE_ONLY
    if scenario_count < 500 or unique_regions < 10 or unique_candidates < 3:
        return ALLOW_LABEL_BANK_EXPANSION
    return ALLOW_SERIOUS_GNN_TRAINING


def _gate(
    gate_id: str,
    title: str,
    passed: bool,
    observed_value: Any,
    required_value: str,
    severity: str,
    details: str,
) -> GateResult:
    status = "pass" if passed else "fail"
    return GateResult(
        gate_id=gate_id,
        title=title,
        status=status,
        observed_value=_json_safe(observed_value),
        required_value=required_value,
        severity=severity,
        blocker=(not passed and gate_id in CRITICAL_GATE_IDS),
        details=details,
    )


def _resolve_topology_root(implementation_root: Path, phase4_meta: dict[str, Any]) -> Path | None:
    root = phase4_meta.get("topology_root")
    if root:
        path = Path(str(root))
        if path.exists():
            return path
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    if latest_path.exists():
        latest = _load_json(latest_path)
        root = latest.get("topology_root") or latest.get("snapshot_path")
        if root and Path(str(root)).exists():
            return Path(str(root))
        snapshot_id = latest.get("phase3_9_snapshot_id") or latest.get("snapshot_id")
        if snapshot_id:
            return implementation_root / "topology" / "phase3_9" / f"snapshot={snapshot_id}"
    return None


def _load_phase4_meta(implementation_root: Path) -> dict[str, Any]:
    latest_path = implementation_root / "solver" / "latest_snapshot.json"
    if not latest_path.exists():
        return {}
    latest = _load_json(latest_path)
    reports_root = Path(str(latest.get("reports_root", "")))
    summary_path = reports_root / "phase4_summary.json"
    if summary_path.exists():
        return {**latest, **_load_json(summary_path)}
    return latest


def _read_phase39_qa(topology_root: Path | None) -> pd.DataFrame:
    if topology_root is None:
        return pd.DataFrame()
    base_results = topology_root / "base_powerflow_results.parquet"
    if base_results.exists():
        return _read_parquet(base_results)
    report_path = topology_root / "topology_qa_report.json"
    if not report_path.exists():
        return pd.DataFrame()
    report = _load_json(report_path)
    if isinstance(report.get("candidates"), list):
        return pd.DataFrame(report["candidates"])
    if isinstance(report.get("results"), list):
        return pd.DataFrame(report["results"])
    return pd.DataFrame([report])


def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception:
        return pd.read_parquet(path)


def _line_endpoint_voltage_ok(edges: pd.DataFrame) -> bool:
    if edges.empty:
        return False
    required = {"element_type", "from_vn_kv", "to_vn_kv"}
    if not required.issubset(edges.columns):
        return False
    line_like = edges["element_type"].astype(str).str.lower().isin({"line", "service", "switch"})
    if not line_like.any():
        return True
    diff = (pd.to_numeric(edges.loc[line_like, "from_vn_kv"], errors="coerce") - pd.to_numeric(edges.loc[line_like, "to_vn_kv"], errors="coerce")).abs()
    return bool(diff.fillna(999.0).le(1e-6).all())


def _voltage_mismatch_count(edges: pd.DataFrame) -> int:
    if edges.empty or not {"element_type", "from_vn_kv", "to_vn_kv"}.issubset(edges.columns):
        return -1
    line_like = edges["element_type"].astype(str).str.lower().isin({"line", "service", "switch"})
    diff = (pd.to_numeric(edges.loc[line_like, "from_vn_kv"], errors="coerce") - pd.to_numeric(edges.loc[line_like, "to_vn_kv"], errors="coerce")).abs()
    return int(diff.fillna(999.0).gt(1e-6).sum())


def _voltage_transitions_are_transformers(edges: pd.DataFrame) -> bool:
    if edges.empty:
        return False
    if not {"element_type", "from_vn_kv", "to_vn_kv"}.issubset(edges.columns):
        return False
    diff = (pd.to_numeric(edges["from_vn_kv"], errors="coerce") - pd.to_numeric(edges["to_vn_kv"], errors="coerce")).abs()
    changing = diff.fillna(0.0).gt(1e-6)
    if not changing.any():
        return True
    return bool(edges.loc[changing, "element_type"].astype(str).str.lower().eq("transformer").all())


def _bad_voltage_transition_count(edges: pd.DataFrame) -> int:
    if edges.empty or not {"element_type", "from_vn_kv", "to_vn_kv"}.issubset(edges.columns):
        return -1
    diff = (pd.to_numeric(edges["from_vn_kv"], errors="coerce") - pd.to_numeric(edges["to_vn_kv"], errors="coerce")).abs()
    changing = diff.fillna(0.0).gt(1e-6)
    bad = changing & ~edges["element_type"].astype(str).str.lower().eq("transformer")
    return int(bad.sum())


def _base_case_converged(qa: pd.DataFrame) -> bool:
    if qa.empty:
        return False
    if "qa_pass" in qa.columns:
        return bool(qa["qa_pass"].astype(bool).any())
    if "converged" in qa.columns:
        return bool(qa["converged"].astype(bool).any())
    return False


def _base_case_observed(qa: pd.DataFrame) -> Any:
    if qa.empty:
        return "missing topology QA"
    columns = [column for column in ["topology_candidate_id", "qa_pass", "converged", "failure_reason"] if column in qa.columns]
    return _records_preview(qa, columns)


def _base_no_ev_has_no_ev_load(manifest: pd.DataFrame, nodal: pd.DataFrame) -> bool:
    if manifest.empty or "scenario_family" not in manifest.columns:
        return False
    base = manifest[manifest["scenario_family"].astype(str).eq("base_no_ev")].copy()
    if base.empty:
        return False
    public_zero = pd.to_numeric(base.get("public_ev_multiplier", 0.0), errors="coerce").fillna(0.0).eq(0.0).all()
    depot_zero = pd.to_numeric(base.get("depot_ev_multiplier", 0.0), errors="coerce").fillna(0.0).eq(0.0).all()
    if nodal.empty or "scenario_id" not in nodal.columns:
        return bool(public_zero and depot_zero)
    base_ids = set(base["scenario_id"].astype(str))
    base_nodal = nodal[nodal["scenario_id"].astype(str).isin(base_ids)].copy()
    if base_nodal.empty:
        return bool(public_zero and depot_zero)
    components = base_nodal.get("component", pd.Series(dtype=str)).astype(str)
    has_ev = components.str.contains("public_ev|depot_ev", case=False, regex=True, na=False).any()
    return bool(public_zero and depot_zero and not has_ev)


def _base_no_ev_observed(manifest: pd.DataFrame, nodal: pd.DataFrame) -> dict[str, Any]:
    base = manifest[manifest.get("scenario_family", pd.Series(dtype=str)).astype(str).eq("base_no_ev")].copy() if not manifest.empty else pd.DataFrame()
    ev_rows = 0
    if not base.empty and not nodal.empty and "scenario_id" in nodal.columns:
        components = nodal[nodal["scenario_id"].astype(str).isin(set(base["scenario_id"].astype(str)))].get("component", pd.Series(dtype=str)).astype(str)
        ev_rows = int(components.str.contains("public_ev|depot_ev", case=False, regex=True, na=False).sum())
    return {"base_no_ev_scenarios": int(len(base)), "base_no_ev_ev_rows": ev_rows}


def _time_grid_consistent(time_grid: pd.DataFrame) -> bool:
    if time_grid.empty or "step" not in time_grid.columns:
        return False
    hours = _step_hours_series(time_grid)
    if hours.empty:
        return False
    return bool(hours.gt(0).all() and hours.round(8).nunique() == 1)


def _time_grid_observed(time_grid: pd.DataFrame) -> Any:
    if time_grid.empty:
        return "missing time_grid"
    hours = _step_hours_series(time_grid)
    return {"rows": int(len(time_grid)), "unique_step_hours": sorted(hours.round(8).dropna().unique().tolist())}


def _step_hours_series(time_grid: pd.DataFrame) -> pd.Series:
    if "step_hours" in time_grid.columns:
        hours = pd.to_numeric(time_grid["step_hours"], errors="coerce")
        if hours.notna().any():
            return hours.dropna()
    if "time_resolution_minutes" in time_grid.columns:
        minutes = pd.to_numeric(time_grid["time_resolution_minutes"], errors="coerce")
        if minutes.notna().any():
            return (minutes / 60.0).dropna()
    if "time_utc" in time_grid.columns:
        times = pd.to_datetime(time_grid.sort_values("step")["time_utc"], errors="coerce", utc=True)
        deltas = times.diff().dt.total_seconds().dropna() / 3600.0
        if not deltas.empty:
            return deltas
    return pd.Series(dtype=float)


def _line_loading_export_complete(line_steps: pd.DataFrame) -> bool:
    if line_steps.empty:
        return False
    missing = _missing_line_loading_columns(line_steps)
    if missing:
        return False
    numeric = line_steps[["i_from_ka", "i_to_ka", "max_i_ka", "loading_percent"]].apply(pd.to_numeric, errors="coerce")
    return bool(numeric.notna().all().all() and numeric["max_i_ka"].gt(0).all())


def _missing_line_loading_columns(line_steps: pd.DataFrame) -> list[str]:
    required = ["i_from_ka", "i_to_ka", "i_ka", "max_i_ka", "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "loading_percent"]
    return [column for column in required if column not in line_steps.columns]


def _line_loading_recompute_matches(line_steps: pd.DataFrame, tolerance_percent: float = 0.1) -> bool:
    if not _line_loading_export_complete(line_steps):
        return False
    return _line_loading_max_error(line_steps) <= tolerance_percent


def _line_loading_max_error(line_steps: pd.DataFrame) -> float | str:
    if line_steps.empty:
        return "missing line results"
    if _missing_line_loading_columns(line_steps):
        return "missing columns"
    numeric = line_steps[["i_from_ka", "i_to_ka", "max_i_ka", "loading_percent"]].apply(pd.to_numeric, errors="coerce")
    numeric = numeric[numeric["max_i_ka"].gt(0)].dropna()
    if numeric.empty:
        return "no valid line current rows"
    recomputed = numeric[["i_from_ka", "i_to_ka"]].abs().max(axis=1) / numeric["max_i_ka"] * 100.0
    return float((recomputed - numeric["loading_percent"]).abs().max())


def _critical_attribution_present(summary: pd.DataFrame) -> bool:
    required = [
        "critical_element_id",
        "critical_element_type",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
        "critical_step",
    ]
    if summary.empty or any(column not in summary.columns for column in required):
        return False
    checks = [summary[column].astype(str).str.strip().ne("").all() for column in required]
    return bool(all(checks))


def _critical_attribution_observed(summary: pd.DataFrame) -> Any:
    if summary.empty:
        return "missing solver summary"
    required = [
        "critical_element_id",
        "critical_element_type",
        "critical_element_source_class",
        "critical_element_voltage_layer",
        "critical_element_installation_type",
        "critical_step",
    ]
    return {column: bool(column in summary.columns and summary[column].astype(str).str.strip().ne("").all()) for column in required}


def _nonconverged_steps_masked(convergence: pd.DataFrame, solver_steps: pd.DataFrame) -> bool:
    if convergence.empty or "converged" not in convergence.columns:
        return False
    nonconverged = convergence[~convergence["converged"].astype(bool)].copy()
    if nonconverged.empty:
        return True
    if solver_steps.empty:
        return False
    label_cols = [column for column in ["label_status", "qa_label_status", "label_safety", "is_unsafe_label"] if column in solver_steps.columns]
    if not label_cols:
        return False
    key_cols = [column for column in ["scenario_id", "step"] if column in convergence.columns and column in solver_steps.columns]
    if not key_cols:
        return False
    merged = nonconverged[key_cols].drop_duplicates().merge(solver_steps, on=key_cols, how="left")
    text = merged[label_cols].astype(str).agg(" ".join, axis=1).str.lower()
    return bool(text.str.contains("unsafe|unknown|masked|nonconverged|exclude|true", regex=True, na=False).all())


def _nonconverged_observed(convergence: pd.DataFrame) -> Any:
    if convergence.empty or "converged" not in convergence.columns:
        return "missing convergence log"
    return {"nonconverged_steps": int((~convergence["converged"].astype(bool)).sum()), "total_steps": int(len(convergence))}


def _dashboard_scope_contract_present(implementation_root: Path) -> bool:
    manifest_path = implementation_root.parent / "dashboard" / "public" / "data" / "final-twin" / "manifest.json"
    if manifest_path.exists():
        manifest = _load_json(manifest_path)
        if manifest.get("scenario_load_metric_scope_contract") == "phase3_9_metric_scopes_v1":
            return True
    final_twin = implementation_root.parent / "dashboard" / "public" / "data" / "final-twin"
    for path in final_twin.glob("regions/*/scenario-loads/*.json"):
        payload = _load_json(path)
        scopes = payload.get("metric_scopes", {})
        required = {"selectedAsset", "selectedBus", "selectedLocalNetwork", "selectedRegion", "scenarioGlobal"}
        if required.issubset(set(scopes)):
            return True
    return False


def _dashboard_scope_observed(implementation_root: Path) -> str:
    manifest_path = implementation_root.parent / "dashboard" / "public" / "data" / "final-twin" / "manifest.json"
    if manifest_path.exists():
        manifest = _load_json(manifest_path)
        return str(manifest.get("scenario_load_metric_scope_contract", "manifest lacks metric scope contract"))
    return "dashboard manifest missing"


def _public_ev_diversity_ok(implementation_root: Path, profile: pd.DataFrame) -> bool:
    observed = _public_ev_diversity_metrics(implementation_root, profile)
    return int(observed.get("unique_normalized_profile_count", 0) or 0) > 1


def _public_ev_diversity_observed(implementation_root: Path, profile: pd.DataFrame) -> dict[str, Any]:
    return _public_ev_diversity_metrics(implementation_root, profile)


def _public_ev_diversity_metrics(implementation_root: Path, profile: pd.DataFrame) -> dict[str, Any]:
    audit_path = implementation_root / "solver" / "public_ev_diversity_audit.json"
    if audit_path.exists():
        return _load_json(audit_path)
    if profile.empty or "station_profile_id" not in profile.columns:
        return {"unique_normalized_profile_count": 0, "reason": "missing station-level public EV profile table"}
    value_col = _first_existing_column(profile, ["active_power_kw", "p_kw", "normalized_load", "shape_value", "public_ev_kw"])
    if not value_col or "step" not in profile.columns:
        return {"unique_normalized_profile_count": 0, "reason": "profile table lacks step/value columns"}
    vectors: set[tuple[float, ...]] = set()
    for _, group in profile.sort_values("step").groupby("station_profile_id", dropna=False):
        values = pd.to_numeric(group[value_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        max_abs = max(float(abs(values).max()) if len(values) else 0.0, 1e-9)
        vectors.add(tuple((values / max_abs).round(4).tolist()))
    return {
        "station_profile_count": int(profile["station_profile_id"].nunique(dropna=True)),
        "unique_normalized_profile_count": int(len(vectors)),
        "value_column": value_col,
    }


def _scenario_class_balance_ok(manifest: pd.DataFrame) -> bool:
    observed = _scenario_class_balance_observed(manifest)
    return int(observed.get("family_count", 0)) >= 4 and float(observed.get("largest_family_share", 1.0)) <= 0.70


def _scenario_class_balance_observed(manifest: pd.DataFrame) -> dict[str, Any]:
    if manifest.empty or "scenario_family" not in manifest.columns:
        return {"family_count": 0, "largest_family_share": 1.0}
    counts = manifest["scenario_family"].astype(str).value_counts(dropna=False)
    return {
        "scenario_count": int(len(manifest)),
        "family_count": int(len(counts)),
        "largest_family_share": float(counts.max() / max(len(manifest), 1)),
        "family_counts": {str(key): int(value) for key, value in counts.to_dict().items()},
    }


def _split_can_isolate(manifest: pd.DataFrame) -> bool:
    observed = _split_observed(manifest)
    return int(observed.get("unique_regions", 0)) >= 3 or int(observed.get("unique_topology_candidates", 0)) >= 3


def _split_observed(manifest: pd.DataFrame) -> dict[str, Any]:
    return {
        "unique_regions": len(_nonempty_unique_values(manifest, "ukpn_region_id")),
        "unique_topology_candidates": len(_nonempty_unique_values(manifest, "topology_candidate_id")),
        "scenario_count": int(len(manifest)),
    }


def _counts(frames: dict[str, pd.DataFrame]) -> dict[str, int]:
    return {name: int(len(frame)) for name, frame in frames.items()}


def _status_counts(gates: list[GateResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for gate in gates:
        counts[gate.status] = counts.get(gate.status, 0) + 1
    return counts


def _verdict_explanation(verdict: str, gates: list[GateResult], frames: dict[str, pd.DataFrame]) -> str:
    blockers = [gate for gate in gates if gate.blocker]
    if blockers:
        names = ", ".join(gate.gate_id for gate in blockers[:6])
        return f"Training is blocked because critical gates failed: {names}."
    if verdict == ALLOW_SMOKE_BASELINE_ONLY:
        return "Safety gates passed, but scenario volume/class balance/split isolation are only sufficient for smoke baselines."
    if verdict == ALLOW_LABEL_BANK_EXPANSION:
        return "Safety gates passed and data volume is growing, but serious GNN training still needs >=500 scenarios and stronger holdout diversity."
    return "All safety and capacity gates passed."


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 GNN Readiness Report",
        "",
        f"- final_verdict: `{report['final_verdict']}`",
        f"- training_allowed: `{report['training_allowed']}`",
        f"- created_at_utc: `{report['created_at_utc']}`",
        "",
        "## Blockers",
        "",
    ]
    blockers = report.get("blockers", [])
    if blockers:
        for blocker in blockers:
            lines.append(f"- `{blocker['gate_id']}`: {blocker['details']} Observed: `{blocker['observed_value']}`.")
    else:
        lines.append("- None.")
    lines.extend(["", "## Gates", "", "| Gate | Status | Observed | Required |", "|---|---:|---|---|"])
    for gate in report["gates"]:
        lines.append(
            f"| `{gate['gate_id']}` | `{gate['status']}` | `{gate['observed_value']}` | `{gate['required_value']}` |"
        )
    lines.extend(["", "## Explanation", "", report["verdict_explanation"], ""])
    return "\n".join(lines)


def _frame_first(frame: pd.DataFrame, column: str) -> str:
    if frame.empty or column not in frame.columns:
        return ""
    values = frame[column].dropna().astype(str).str.strip()
    values = values[values.ne("")]
    return values.iloc[0] if not values.empty else ""


def _first_nonempty(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none"} else text


def _nonempty_unique_values(frame: pd.DataFrame, column: str) -> list[str]:
    if frame.empty or column not in frame.columns:
        return []
    values = frame[column].dropna().astype(str).str.strip()
    return sorted(set(values[values.ne("")]))


def _first_existing_column(frame: pd.DataFrame, columns: list[str]) -> str:
    for column in columns:
        if column in frame.columns:
            return column
    return ""


def _records_preview(frame: pd.DataFrame, columns: list[str], limit: int = 5) -> list[dict[str, Any]]:
    if frame.empty or not columns:
        return []
    safe = frame.copy()
    for column in columns:
        if column not in safe.columns:
            safe[column] = None
    return [{key: _json_safe(value) for key, value in row.items()} for row in safe[columns].head(limit).to_dict(orient="records")]


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Phase 3.9 GNN/surrogate readiness gates.")
    parser.add_argument(
        "--implementation-root",
        type=Path,
        default=Path("implementation_root"),
        help="Implementation root containing topology, scenario, solver, and surrogate folders.",
    )
    args = parser.parse_args()
    report = audit_phase3_9_gnn_readiness(args.implementation_root, write_report=True)
    print(json.dumps({"final_verdict": report["final_verdict"], "paths": report.get("paths", {})}, indent=2))


if __name__ == "__main__":
    main()
