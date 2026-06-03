"""Contract and validation utilities for solver-backed AC EV OPF labels.

This contract is separate from ``opf_shift``.  ``opf_shift`` remains a
heuristic PF-validated baseline; ``opf_ac_ev`` is reserved for labels produced
by either pandapower AC OPF or the all48 radial branch-flow SOCP relaxation with
nonlinear AC-PF validation.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from implementation_root.surrogate.pf_opf_v2.class_policy import CLASS_POLICY_VERSION


OPF_AC_EV_CONTRACT_VERSION = "opf_ac_ev_all48_v1_2026_06_11"
OPF_AC_EV_DIR = "opf_ac_ev"
OPF_CONSTRAINT_POLICY_VERSION = "opf_constraint_policy_v1_2026_06_11"

FORMULATION_TYPES = (
    "single_step_ac_opf",
    "all48_radial_branch_flow_socp",
)

ENGINE_NAMES = (
    "pandapower_single_step_ac_opf",
    "cvxpy_radial_branch_flow_socp",
    "validate_only",
)

SOLVER_STATUS_DETAILS = (
    "solved",
    "solver_infeasible",
    "formulation_not_applicable",
    "post_pf_infeasible",
    "relaxation_failed_validation",
    "no_controllable_ev",
    "no_stress_no_action_needed",
    "solver_timeout",
    "solver_exception",
)

EXACTNESS_STATUS = (
    "tight",
    "loose",
    "not_checked",
    "not_applicable",
)

EXPECTED_OPF_AC_EV_FILES = (
    "opf_ac_schedule_labels.parquet",
    "opf_ac_terminal_labels.parquet",
    "opf_ac_constraint_labels.parquet",
    "opf_ac_objective_labels.parquet",
    "opf_ac_solver_status.parquet",
    "opf_ac_post_pf_node_labels.parquet",
    "opf_ac_post_pf_edge_labels.parquet",
)

STATE_FILES = (
    "completed_scenarios.json",
    "failed_scenarios.csv",
    "opf_ac_report.json",
    "opf_ac_validation_report.json",
    "opf_ac_report.md",
    "opf_ac_validation_report.md",
)

COMMON_LABEL_COLUMNS = (
    "scenario_id",
    "secondary_area_id",
    "scenario_family",
    "source_root_id",
    "source_zip_hf_path",
    "opf_ac_ev_contract_version",
    "formulation_type",
    "engine_name",
    "opf_constraint_policy_version",
    "classification_policy_version",
    "solver_status_detail",
    "invalid_reason",
    "availability_mode_requested",
    "availability_model",
    "all48_complete",
    "expected_steps",
    "time_step_hours",
    "timesteps_attempted",
    "timesteps_solved",
    "timesteps_post_pf_converged",
    "socp_max_slack",
    "socp_mean_slack",
    "post_pf_voltage_max_abs_error",
    "post_pf_loading_max_abs_error",
    "post_pf_validation_gap",
    "opf_relaxation_exactness_status",
    "valid_for_regression",
    "valid_for_status_classification",
    "valid_for_policy_training",
)

SCHEDULE_COLUMNS = COMMON_LABEL_COLUMNS + (
    "graph_id",
    "selected_time_index",
    "total_original_ev_kwh",
    "total_optimized_ev_kwh",
    "total_served_ev_kwh",
    "total_unserved_ev_kwh",
    "energy_conservation_error_kwh",
    "pre_control_primary_class_canonical",
    "post_control_primary_class_canonical",
    "pre_control_primary_subclass",
    "post_control_primary_subclass",
    "pre_control_v_min_pu",
    "pre_control_v_max_pu",
    "pre_control_max_line_loading_percent",
    "pre_control_max_trafo_loading_percent",
    "post_control_v_min_pu",
    "post_control_v_max_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
)

TERMINAL_COLUMNS = COMMON_LABEL_COLUMNS + (
    "controllable_terminal_id",
    "time_index",
    "original_ev_p_kw",
    "optimized_ev_p_kw",
    "optimized_ev_q_kvar",
    "ev_cap_kw",
    "served_energy_kwh",
    "unserved_energy_kwh",
    "availability_window_active",
    "session_window_enforced",
    "charger_power_satisfied",
    "energy_conservation_satisfied",
)

CONSTRAINT_COLUMNS = COMMON_LABEL_COLUMNS + (
    "time_index",
    "post_control_pf_converged",
    "post_control_primary_class_canonical",
    "post_control_primary_subclass",
    "post_control_v_min_pu",
    "post_control_v_max_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
    "voltage_constraints_satisfied",
    "thermal_constraints_satisfied",
    "line_constraints_satisfied",
    "trafo_constraints_satisfied",
    "socp_max_step_slack",
    "post_pf_step_validation_gap",
)

OBJECTIVE_COLUMNS = COMMON_LABEL_COLUMNS + (
    "objective_total",
    "objective_method",
    "emergency_slack_norm",
    "transformer_slack_norm",
    "transformer_slack_max_pu",
    "transformer_slack_sum_pu",
    "unserved_ev_kwh_norm",
    "deviation_kwh_norm",
    "smoothness_norm",
    "losses_pu_norm",
    "total_loss_kw",
)

SOLVER_COLUMNS = COMMON_LABEL_COLUMNS + (
    "runtime_seconds",
    "solver_name",
    "solver_termination_status",
    "solver_iterations",
    "pf_runs_used",
    "failure_count_at_write",
    "batch_id",
    "resume_skipped",
    "diagnostic_detail",
)

POST_NODE_COLUMNS = (
    "scenario_id",
    "secondary_area_id",
    "time_index",
    "node_id",
    "vm_pu",
    "va_degree",
    "base_p_kw",
    "ev_p_kw",
    "total_p_kw",
    "formulation_type",
    "engine_name",
    "opf_ac_ev_contract_version",
    "valid_for_regression",
)

POST_EDGE_COLUMNS = (
    "scenario_id",
    "secondary_area_id",
    "time_index",
    "edge_id",
    "from_node_id",
    "to_node_id",
    "loading_percent",
    "p_from_kw",
    "q_from_kvar",
    "loss_p_kw",
    "formulation_type",
    "engine_name",
    "opf_ac_ev_contract_version",
    "valid_for_regression",
)

FAILED_COLUMNS = (
    "scenario_id",
    "secondary_area_id",
    "scenario_family",
    "solver_status_detail",
    "invalid_reason",
    "failed_at_utc",
    "attempted_engine",
)

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "opf_ac_schedule_labels.parquet": SCHEDULE_COLUMNS,
    "opf_ac_terminal_labels.parquet": TERMINAL_COLUMNS,
    "opf_ac_constraint_labels.parquet": CONSTRAINT_COLUMNS,
    "opf_ac_objective_labels.parquet": OBJECTIVE_COLUMNS,
    "opf_ac_solver_status.parquet": SOLVER_COLUMNS,
    "opf_ac_post_pf_node_labels.parquet": POST_NODE_COLUMNS,
    "opf_ac_post_pf_edge_labels.parquet": POST_EDGE_COLUMNS,
    "failed_scenarios.csv": FAILED_COLUMNS,
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def expected_opf_ac_ev_paths(output_root: Path) -> dict[str, Path]:
    root = Path(output_root)
    return {name: root / name for name in EXPECTED_OPF_AC_EV_FILES}


def required_files() -> tuple[str, ...]:
    return EXPECTED_OPF_AC_EV_FILES + STATE_FILES


def required_columns_by_file() -> dict[str, tuple[str, ...]]:
    return dict(REQUIRED_COLUMNS)


def empty_frame(file_name: str) -> pd.DataFrame:
    columns = REQUIRED_COLUMNS.get(file_name)
    if columns is None:
        raise KeyError(f"No OPF AC EV column contract for {file_name!r}")
    return pd.DataFrame(columns=list(columns))


def base_label_record(
    *,
    scenario_id: str,
    secondary_area_id: str,
    scenario_family: str | None,
    source_root_id: str | None,
    source_zip_hf_path: str | None,
    formulation_type: str,
    engine_name: str,
    solver_status_detail: str,
    invalid_reason: str = "",
    availability_mode_requested: str = "session_aware_then_terminal_aggregate",
    availability_model: str = "not_checked",
    expected_steps: int = 48,
    time_step_hours: float = 0.5,
    timesteps_attempted: int = 0,
    timesteps_solved: int = 0,
    timesteps_post_pf_converged: int = 0,
    socp_max_slack: float | None = None,
    socp_mean_slack: float | None = None,
    post_pf_voltage_max_abs_error: float | None = None,
    post_pf_loading_max_abs_error: float | None = None,
    post_pf_validation_gap: float | None = None,
    opf_relaxation_exactness_status: str = "not_applicable",
    valid_for_regression: bool = False,
    valid_for_status_classification: bool = True,
    valid_for_policy_training: bool = False,
) -> dict[str, Any]:
    if formulation_type not in FORMULATION_TYPES:
        raise ValueError(f"Unsupported formulation_type={formulation_type!r}")
    if solver_status_detail not in SOLVER_STATUS_DETAILS:
        raise ValueError(f"Unsupported solver_status_detail={solver_status_detail!r}")
    if opf_relaxation_exactness_status not in EXACTNESS_STATUS:
        raise ValueError(f"Unsupported exactness status={opf_relaxation_exactness_status!r}")
    return {
        "scenario_id": str(scenario_id),
        "secondary_area_id": str(secondary_area_id),
        "scenario_family": scenario_family,
        "source_root_id": source_root_id,
        "source_zip_hf_path": normalize_hf_path(source_zip_hf_path),
        "opf_ac_ev_contract_version": OPF_AC_EV_CONTRACT_VERSION,
        "formulation_type": formulation_type,
        "engine_name": engine_name,
        "opf_constraint_policy_version": OPF_CONSTRAINT_POLICY_VERSION,
        "classification_policy_version": CLASS_POLICY_VERSION,
        "solver_status_detail": solver_status_detail,
        "invalid_reason": invalid_reason,
        "availability_mode_requested": availability_mode_requested,
        "availability_model": availability_model,
        "all48_complete": bool(int(expected_steps) == int(timesteps_attempted) if timesteps_attempted else False),
        "expected_steps": int(expected_steps),
        "time_step_hours": float(time_step_hours),
        "timesteps_attempted": int(timesteps_attempted),
        "timesteps_solved": int(timesteps_solved),
        "timesteps_post_pf_converged": int(timesteps_post_pf_converged),
        "socp_max_slack": _finite_or_none(socp_max_slack),
        "socp_mean_slack": _finite_or_none(socp_mean_slack),
        "post_pf_voltage_max_abs_error": _finite_or_none(post_pf_voltage_max_abs_error),
        "post_pf_loading_max_abs_error": _finite_or_none(post_pf_loading_max_abs_error),
        "post_pf_validation_gap": _finite_or_none(post_pf_validation_gap),
        "opf_relaxation_exactness_status": opf_relaxation_exactness_status,
        "valid_for_regression": bool(valid_for_regression),
        "valid_for_status_classification": bool(valid_for_status_classification),
        "valid_for_policy_training": bool(valid_for_policy_training),
    }


def validate_frame_columns(frame: pd.DataFrame, file_name: str) -> dict[str, Any]:
    required = REQUIRED_COLUMNS.get(file_name)
    if required is None:
        raise KeyError(f"No OPF AC EV column contract for {file_name!r}")
    missing = [column for column in required if column not in frame.columns]
    return {
        "file": file_name,
        "row_count": int(len(frame)),
        "missing_columns": missing,
        "pass": not missing,
    }


def write_empty_contract(output_root: Path, reason: str = "empty_contract") -> dict[str, Any]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for file_name in EXPECTED_OPF_AC_EV_FILES:
        empty_frame(file_name).to_parquet(output_root / file_name, index=False)
    empty_frame("failed_scenarios.csv").to_csv(output_root / "failed_scenarios.csv", index=False)
    (output_root / "completed_scenarios.json").write_text("[]\n", encoding="utf-8")
    report = {
        "artifact": "opf_ac_ev_empty_contract",
        "contract_version": OPF_AC_EV_CONTRACT_VERSION,
        "generated_at_utc": now_utc(),
        "reason": reason,
        "output_root": str(output_root),
    }
    write_report(output_root, report, validation_report={"pass": True, "empty_contract": True})
    return report


def validate_opf_ac_ev_contract(
    output_root: Path,
    *,
    write_report_files: bool = True,
    energy_tolerance_kwh: float = 1e-3,
) -> dict[str, Any]:
    output_root = Path(output_root)
    file_reports: list[dict[str, Any]] = []
    has_error = False
    for file_name in EXPECTED_OPF_AC_EV_FILES:
        path = output_root / file_name
        exists = bool(path.exists() and path.stat().st_size > 0)
        report = {
            "file": file_name,
            "path": str(path),
            "exists": exists,
            "row_count": 0,
            "missing_columns": list(REQUIRED_COLUMNS.get(file_name, ())),
            "pass": False,
        }
        if exists:
            try:
                frame = pd.read_parquet(path)
                report.update(validate_frame_columns(frame, file_name))
                report["exists"] = True
            except Exception as exc:  # pragma: no cover - defensive report path
                report["read_error"] = f"{type(exc).__name__}: {exc}"
        has_error = has_error or not bool(report["pass"])
        file_reports.append(report)

    failed_path = output_root / "failed_scenarios.csv"
    failed_report = {
        "file": "failed_scenarios.csv",
        "exists": bool(failed_path.exists()),
        "row_count": 0,
        "missing_columns": [],
        "pass": bool(failed_path.exists()),
    }
    if failed_path.exists():
        failed_frame = pd.read_csv(failed_path)
        failed_report.update(validate_frame_columns(failed_frame, "failed_scenarios.csv"))
    has_error = has_error or not bool(failed_report["pass"])

    completed_path = output_root / "completed_scenarios.json"
    completed_report = _read_completed_report(completed_path)
    has_error = has_error or not bool(completed_report["pass"])
    energy_report = validate_energy_accounting(output_root, tolerance_kwh=energy_tolerance_kwh)
    has_error = has_error or not bool(energy_report["pass"])
    summary = summarize_contract(output_root)
    report = {
        "artifact": "opf_ac_ev_contract_validation",
        "contract_version": OPF_AC_EV_CONTRACT_VERSION,
        "generated_at_utc": now_utc(),
        "output_root": str(output_root),
        "pass": not has_error,
        "files": file_reports,
        "failed_scenarios": failed_report,
        "completed_scenarios": completed_report,
        "energy": energy_report,
        "summary": summary,
    }
    if write_report_files:
        write_report(output_root, summary, validation_report=report)
    return report


def validate_energy_accounting(output_root: Path, *, tolerance_kwh: float = 1e-3) -> dict[str, Any]:
    schedule_path = Path(output_root) / "opf_ac_schedule_labels.parquet"
    terminal_path = Path(output_root) / "opf_ac_terminal_labels.parquet"
    if not schedule_path.exists() or not terminal_path.exists():
        return {"pass": False, "reason": "missing_schedule_or_terminal_file"}
    schedule = pd.read_parquet(schedule_path)
    terminal = pd.read_parquet(terminal_path)
    if schedule.empty:
        return {"pass": True, "reason": "empty_schedule"}
    errors = pd.to_numeric(schedule.get("energy_conservation_error_kwh"), errors="coerce").fillna(0.0).abs()
    schedule_bad = int((errors > tolerance_kwh).sum())
    terminal_bad = 0
    if not terminal.empty and {"served_energy_kwh", "unserved_energy_kwh"}.issubset(terminal.columns):
        terminal_energy = (
            pd.to_numeric(terminal["served_energy_kwh"], errors="coerce").fillna(0.0)
            + pd.to_numeric(terminal["unserved_energy_kwh"], errors="coerce").fillna(0.0)
        )
        terminal_bad = int((terminal_energy < -tolerance_kwh).sum())
    return {
        "pass": bool(schedule_bad == 0 and terminal_bad == 0),
        "energy_tolerance_kwh": float(tolerance_kwh),
        "schedule_bad_count": schedule_bad,
        "terminal_bad_count": terminal_bad,
        "max_schedule_error_kwh": float(errors.max()) if len(errors) else 0.0,
    }


def summarize_contract(output_root: Path) -> dict[str, Any]:
    output_root = Path(output_root)
    schedule_path = output_root / "opf_ac_schedule_labels.parquet"
    solver_path = output_root / "opf_ac_solver_status.parquet"
    if not schedule_path.exists():
        return {"row_count": 0, "valid_for_regression_count": 0, "status_distribution": {}}
    schedule = pd.read_parquet(schedule_path)
    solver = pd.read_parquet(solver_path) if solver_path.exists() else pd.DataFrame()
    status_source = solver if not solver.empty and "solver_status_detail" in solver.columns else schedule
    return {
        "artifact": "opf_ac_ev_contract_summary",
        "contract_version": OPF_AC_EV_CONTRACT_VERSION,
        "generated_at_utc": now_utc(),
        "row_count": int(len(schedule)),
        "valid_for_regression_count": int(
            schedule.get("valid_for_regression", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        ),
        "valid_for_policy_training_count": int(
            schedule.get("valid_for_policy_training", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        ),
        "status_distribution": status_source.get("solver_status_detail", pd.Series(dtype=str))
        .astype(str)
        .value_counts()
        .to_dict(),
        "post_class_distribution": schedule.get("post_control_primary_class_canonical", pd.Series(dtype=str))
        .astype(str)
        .value_counts()
        .to_dict(),
        "formulation_distribution": schedule.get("formulation_type", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
    }


def write_report(
    output_root: Path,
    report: dict[str, Any],
    *,
    validation_report: dict[str, Any] | None = None,
) -> None:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "opf_ac_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if validation_report is not None:
        (output_root / "opf_ac_validation_report.json").write_text(
            json.dumps(validation_report, indent=2, default=str),
            encoding="utf-8",
        )
    _write_markdown(output_root / "opf_ac_report.md", report, title="AC EV OPF Report")
    if validation_report is not None:
        _write_markdown(output_root / "opf_ac_validation_report.md", validation_report, title="AC EV OPF Validation")


def normalize_hf_path(path: str | None) -> str | None:
    if path is None:
        return None
    text = str(path).strip()
    if not text:
        return None
    return text.replace("\\", "/")


def _read_completed_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "row_count": 0, "pass": False}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"exists": True, "row_count": 0, "pass": False, "read_error": str(exc)}
    if isinstance(payload, list):
        count = len(payload)
    elif isinstance(payload, dict):
        count = len(payload.get("completed_scenarios", []))
    else:
        return {"exists": True, "row_count": 0, "pass": False, "read_error": "unsupported_json_shape"}
    return {"exists": True, "row_count": int(count), "pass": True}


def _write_markdown(path: Path, report: dict[str, Any], *, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        f"- Generated: `{report.get('generated_at_utc', now_utc())}`",
        f"- Contract: `{report.get('contract_version', OPF_AC_EV_CONTRACT_VERSION)}`",
        f"- Pass: `{report.get('pass', 'not_applicable')}`",
        "",
    ]
    summary = report.get("summary", report)
    if isinstance(summary, dict):
        lines.extend(
            [
                "## Summary",
                "",
                f"- Rows: `{summary.get('row_count', 0)}`",
                f"- Valid for regression: `{summary.get('valid_for_regression_count', 0)}`",
                f"- Valid for policy training: `{summary.get('valid_for_policy_training_count', 0)}`",
                f"- Status distribution: `{summary.get('status_distribution', {})}`",
                f"- Post class distribution: `{summary.get('post_class_distribution', {})}`",
                "",
            ]
        )
    if "files" in report:
        lines.extend(["## Files", "", "| File | Exists | Rows | Missing columns |", "| --- | ---: | ---: | --- |"])
        for item in report["files"]:
            missing = ", ".join(item.get("missing_columns") or [])
            lines.append(f"| `{item['file']}` | `{item.get('exists')}` | {item.get('row_count', 0)} | `{missing}` |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None
