"""Versioned final OPF schedule-shift label contract.

The ``opf_shift`` contract is the final OPF training target for EV schedule
advisory. It is separate from ``opf_proxy``: proxy labels scale/curtail EV at a
single time, while shift labels preserve EV energy and move it across time.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


OPF_SHIFT_CONTRACT_VERSION = "opf_shift_v1_2026_06_05"
OPF_SHIFT_DIR = "opf_shift"

EXPECTED_OPF_SHIFT_FILES = (
    "opf_shift_schedule_labels.parquet",
    "opf_shift_terminal_labels.parquet",
    "opf_shift_post_pf_node_labels.parquet",
    "opf_shift_post_pf_edge_labels.parquet",
    "opf_shift_objective_labels.parquet",
    "opf_shift_constraint_labels.parquet",
    "opf_shift_solver_status.parquet",
)

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "opf_shift_schedule_labels.parquet": (
        "scenario_id",
        "secondary_area_id",
        "opf_shift_contract_version",
        "opf_shift_status",
        "expected_steps",
        "time_step_hours",
        "total_original_ev_kwh",
        "total_shifted_ev_kwh",
        "total_served_ev_kwh",
        "total_unserved_ev_kwh",
        "energy_conservation_error_kwh",
        "post_shift_primary_class_canonical",
        "opf_shift_valid_for_training",
    ),
    "opf_shift_terminal_labels.parquet": (
        "scenario_id",
        "secondary_area_id",
        "controllable_terminal_id",
        "original_time_index",
        "candidate_time_index",
        "original_ev_p_kw",
        "optimized_origin_ev_p_kw",
        "optimized_candidate_ev_p_kw",
        "shifted_p_kw",
        "shift_delta_steps",
        "energy_shifted_kwh",
        "energy_conservation_satisfied",
    ),
    "opf_shift_objective_labels.parquet": (
        "scenario_id",
        "objective_total",
        "voltage_penalty",
        "thermal_penalty",
        "unserved_energy_penalty",
        "shift_distance_penalty",
    ),
    "opf_shift_constraint_labels.parquet": (
        "scenario_id",
        "time_index",
        "post_control_pf_converged",
        "post_control_primary_class_canonical",
        "voltage_constraints_satisfied",
        "thermal_constraints_satisfied",
    ),
    "opf_shift_solver_status.parquet": (
        "scenario_id",
        "opf_shift_status",
        "pf_runs_used",
        "candidate_evaluations",
        "opf_shift_valid_for_training",
    ),
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def expected_opf_shift_paths(output_root: Path) -> dict[str, Path]:
    return {name: Path(output_root) / name for name in EXPECTED_OPF_SHIFT_FILES}


def validate_opf_shift_contract(
    output_root: Path,
    *,
    write_report: bool = True,
    energy_tolerance_kwh: float = 1e-6,
) -> dict[str, Any]:
    """Validate the final OPF-shift file set and return a QA report."""

    output_root = Path(output_root)
    file_reports: list[dict[str, Any]] = []
    has_error = False
    for name, path in expected_opf_shift_paths(output_root).items():
        exists = path.exists() and path.stat().st_size > 0
        report = {
            "file": name,
            "path": str(path),
            "exists": bool(exists),
            "row_count": 0,
            "missing_columns": [],
        }
        if not exists:
            has_error = True
            file_reports.append(report)
            continue
        try:
            frame = pd.read_parquet(path)
            report["row_count"] = int(len(frame))
            required = REQUIRED_COLUMNS.get(name, ())
            missing = [column for column in required if column not in frame.columns]
            report["missing_columns"] = missing
            if missing:
                has_error = True
        except Exception as exc:  # pragma: no cover - defensive report path
            report["read_error"] = f"{type(exc).__name__}: {exc}"
            has_error = True
        file_reports.append(report)

    energy_report = _validate_energy(output_root, energy_tolerance_kwh)
    has_error = has_error or not bool(energy_report["pass"])
    schedule_report = _summarize_schedule(output_root)
    report = {
        "artifact": "opf_shift_contract_validation",
        "contract_version": OPF_SHIFT_CONTRACT_VERSION,
        "generated_at_utc": now_utc(),
        "output_root": str(output_root),
        "pass": not has_error,
        "files": file_reports,
        "energy": energy_report,
        "schedule": schedule_report,
    }
    if write_report:
        (output_root / "opf_shift_validation_report.json").write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8",
        )
        _write_validation_markdown(output_root / "opf_shift_validation_report.md", report)
    return report


def _validate_energy(output_root: Path, tolerance: float) -> dict[str, Any]:
    terminal_path = output_root / "opf_shift_terminal_labels.parquet"
    schedule_path = output_root / "opf_shift_schedule_labels.parquet"
    if not terminal_path.exists() or not schedule_path.exists():
        return {"pass": False, "reason": "missing_schedule_or_terminal_file"}
    terminal = pd.read_parquet(terminal_path)
    schedule = pd.read_parquet(schedule_path)
    terminal_bad = 0
    max_terminal_error = 0.0
    if not terminal.empty and {"energy_shifted_kwh", "shifted_p_kw", "time_step_hours"}.issubset(terminal.columns):
        expected = pd.to_numeric(terminal["shifted_p_kw"], errors="coerce").fillna(0.0) * pd.to_numeric(
            terminal["time_step_hours"], errors="coerce"
        ).fillna(0.5)
        observed = pd.to_numeric(terminal["energy_shifted_kwh"], errors="coerce").fillna(0.0)
        errors = (observed - expected).abs()
        terminal_bad = int((errors > tolerance).sum())
        max_terminal_error = float(errors.max()) if len(errors) else 0.0
    schedule_bad = 0
    max_schedule_error = 0.0
    if not schedule.empty and "energy_conservation_error_kwh" in schedule.columns:
        schedule_errors = pd.to_numeric(schedule["energy_conservation_error_kwh"], errors="coerce").fillna(0.0).abs()
        schedule_bad = int((schedule_errors > tolerance).sum())
        max_schedule_error = float(schedule_errors.max()) if len(schedule_errors) else 0.0
    return {
        "pass": bool(terminal_bad == 0 and schedule_bad == 0),
        "terminal_bad_count": terminal_bad,
        "schedule_bad_count": schedule_bad,
        "max_terminal_error_kwh": max_terminal_error,
        "max_schedule_error_kwh": max_schedule_error,
        "energy_tolerance_kwh": float(tolerance),
    }


def _summarize_schedule(output_root: Path) -> dict[str, Any]:
    path = output_root / "opf_shift_schedule_labels.parquet"
    if not path.exists():
        return {"row_count": 0}
    frame = pd.read_parquet(path)
    if frame.empty:
        return {"row_count": 0}
    return {
        "row_count": int(len(frame)),
        "status_distribution": frame.get("opf_shift_status", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "valid_for_training_count": int(
            frame.get("opf_shift_valid_for_training", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        ),
        "post_class_distribution": frame.get("post_shift_primary_class_canonical", pd.Series(dtype=str))
        .astype(str)
        .value_counts()
        .to_dict(),
    }


def _write_validation_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Final OPF Shift Contract Validation",
        "",
        f"- Contract: `{report['contract_version']}`",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Pass: `{report['pass']}`",
        "",
        "## Files",
        "",
        "| File | Exists | Rows | Missing columns |",
        "| --- | ---: | ---: | --- |",
    ]
    for item in report["files"]:
        missing = ", ".join(item.get("missing_columns") or [])
        lines.append(f"| `{item['file']}` | `{item['exists']}` | {item['row_count']} | `{missing}` |")
    lines.extend(
        [
            "",
            "## Energy",
            "",
            f"- Pass: `{report['energy'].get('pass')}`",
            f"- Max terminal error kWh: `{report['energy'].get('max_terminal_error_kwh')}`",
            f"- Max schedule error kWh: `{report['energy'].get('max_schedule_error_kwh')}`",
            "",
            "## Schedule",
            "",
            f"- Rows: `{report['schedule'].get('row_count', 0)}`",
            f"- Status distribution: `{report['schedule'].get('status_distribution', {})}`",
            f"- Valid for training: `{report['schedule'].get('valid_for_training_count', 0)}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
