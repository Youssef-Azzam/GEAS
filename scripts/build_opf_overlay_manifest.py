"""Publish immutable dashboard-safe OPF/AC-PF schedule and constraint overlays."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRIDGE = ROOT / "data/project_intelligence/final_twin_opf_pf_scenario_bridge.json"
DEFAULT_DATASET_ROOT = (
    ROOT
    / "data/digital_twin_outputs/training_datasets/opf_ac_ev_surrogate/full_20260616T031533Z/aggregated"
)
DEFAULT_OUTPUT = ROOT / "data/project_intelligence/final_twin_opf_overlay_manifest.json"
DEFAULT_ARTIFACT_ROOT = ROOT / "outputs/advisory/opf_overlays"
DEFAULT_VALIDATION_OUTPUT = ROOT / "data/project_intelligence/final_twin_opf_fallback_validation.json"

SUMMARY_FIELDS = (
    "solver_status_detail",
    "valid_for_regression",
    "all48_complete",
    "timesteps_solved",
    "timesteps_post_pf_converged",
    "post_control_primary_class_canonical",
    "post_control_v_min_pu",
    "post_control_v_max_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
    "total_original_ev_kwh",
    "total_optimized_ev_kwh",
    "total_served_ev_kwh",
    "total_unserved_ev_kwh",
    "energy_conservation_error_kwh",
    "runtime_seconds",
    "solver_name",
    "solver_termination_status",
    "opf_relaxation_exactness_status",
    "formulation_type",
    "engine_name",
)
TERMINAL_FIELDS = (
    "scenario_id",
    "controllable_terminal_id",
    "time_index",
    "original_ev_p_kw",
    "optimized_ev_p_kw",
    "optimized_ev_q_kvar",
    "ev_cap_kw",
    "served_energy_kwh",
    "unserved_energy_kwh",
)
CONSTRAINT_FIELDS = (
    "scenario_id",
    "time_index",
    "post_control_pf_converged",
    "post_control_primary_class_canonical",
    "post_control_v_min_pu",
    "post_control_v_max_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
    "voltage_constraints_satisfied",
    "thermal_constraints_satisfied",
    "line_constraints_satisfied",
    "trafo_constraints_satisfied",
)


def sha256_bytes(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_value).encode("utf-8")


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _safe_name(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _dataset_frame(
    root: Path,
    name: str,
    scenario_ids: set[str],
    columns: tuple[str, ...],
) -> tuple[pd.DataFrame, list[str]]:
    path = root / name
    if not path.exists():
        return pd.DataFrame(columns=list(columns)), [f"missing_dataset:{name}"]
    dataset = ds.dataset(path, format="parquet")
    available = set(dataset.schema.names)
    selected = [column for column in columns if column in available]
    if "scenario_id" not in selected:
        return pd.DataFrame(columns=list(columns)), [f"missing_scenario_id_column:{name}"]
    expression = ds.field("scenario_id").isin(sorted(scenario_ids))
    frames: list[pd.DataFrame] = []
    read_errors: list[str] = []
    for fragment in dataset.get_fragments():
        try:
            if fragment.metadata is not None and fragment.metadata.num_rows == 0:
                continue
        except Exception:
            pass
        try:
            table = fragment.to_table(
                filter=expression,
                columns=selected,
                use_threads=False,
            )
        except Exception as exc:
            read_errors.append(
                f"fragment_read_failed:{name}:{Path(fragment.path).name}:{type(exc).__name__}"
            )
            continue
        if table.num_rows:
            frames.append(table.to_pandas())
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=selected)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[list(columns)], sorted(set(read_errors))


def _summary_frame(root: Path, scenario_ids: set[str]) -> tuple[pd.DataFrame, list[str]]:
    columns = ("scenario_id", *SUMMARY_FIELDS)
    schedule, schedule_errors = _dataset_frame(
        root,
        "opf_ac_schedule_labels.parquet",
        scenario_ids,
        columns,
    )
    solver, solver_errors = _dataset_frame(
        root,
        "opf_ac_solver_status.parquet",
        scenario_ids,
        ("scenario_id", "runtime_seconds", "solver_name", "solver_termination_status"),
    )
    if schedule.empty or solver.empty:
        return schedule, sorted(set(schedule_errors + solver_errors))
    solver = solver.drop_duplicates()
    merged = schedule.merge(solver, on="scenario_id", how="left", suffixes=("", "_solver"))
    for name in ("runtime_seconds", "solver_name", "solver_termination_status"):
        solver_name = f"{name}_solver"
        if solver_name in merged:
            merged[name] = merged[name].where(merged[name].notna(), merged[solver_name])
            merged = merged.drop(columns=[solver_name])
    return merged, sorted(set(schedule_errors + solver_errors))


def _values_equal(left: Any, right: Any, tolerance: float = 1e-8) -> bool:
    left = _json_value(left)
    right = _json_value(right)
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= tolerance
    return left == right


def _deduplicate_identical(
    frame: pd.DataFrame,
    *,
    keys: list[str],
    values: list[str],
    error_code: str,
) -> tuple[pd.DataFrame, list[str]]:
    if frame.empty:
        return frame, []
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for _key, group in frame.groupby(keys, dropna=False, sort=False):
        first = group.iloc[0]
        conflicting = any(
            not all(_values_equal(first.get(column), row.get(column)) for column in values)
            for _, row in group.iloc[1:].iterrows()
        )
        if conflicting:
            errors.append(error_code)
            continue
        rows.append(first.to_dict())
    return pd.DataFrame(rows, columns=frame.columns), sorted(set(errors))


def _summary_for_scenario(frame: pd.DataFrame) -> tuple[dict[str, Any], list[str]]:
    if frame.empty:
        return {}, ["opf_summary_row_missing"]
    deduped, errors = _deduplicate_identical(
        frame,
        keys=["scenario_id"],
        values=[name for name in SUMMARY_FIELDS if name in frame.columns],
        error_code="conflicting_duplicate_schedule_rows",
    )
    if errors or deduped.empty:
        return {}, errors or ["opf_summary_row_missing"]
    row = deduped.iloc[0]
    return {name: _json_value(row.get(name)) for name in SUMMARY_FIELDS}, []


def _timeline_for_scenario(
    terminal: pd.DataFrame,
    constraints: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    terminal, terminal_errors = _deduplicate_identical(
        terminal,
        keys=["scenario_id", "controllable_terminal_id", "time_index"],
        values=[name for name in TERMINAL_FIELDS if name not in {"scenario_id", "controllable_terminal_id", "time_index"}],
        error_code="conflicting_duplicate_terminal_rows",
    )
    constraints, constraint_errors = _deduplicate_identical(
        constraints,
        keys=["scenario_id", "time_index"],
        values=[name for name in CONSTRAINT_FIELDS if name not in {"scenario_id", "time_index"}],
        error_code="conflicting_duplicate_constraint_rows",
    )
    errors.extend(terminal_errors)
    errors.extend(constraint_errors)
    expected = set(range(48))
    terminal_steps = set(pd.to_numeric(terminal.get("time_index"), errors="coerce").dropna().astype(int))
    constraint_steps = set(pd.to_numeric(constraints.get("time_index"), errors="coerce").dropna().astype(int))
    if terminal_steps != expected:
        errors.append("terminal_schedule_incomplete_horizon")
    if constraint_steps != expected:
        errors.append("constraint_timeline_incomplete_horizon")
    if errors:
        return [], [], sorted(set(errors))

    schedule_rows: list[dict[str, Any]] = []
    for time_index, group in terminal.groupby("time_index", sort=True):
        schedule_rows.append(
            {
                "time_index": int(time_index),
                "terminal_count": int(group["controllable_terminal_id"].astype(str).nunique()),
                "original_ev_p_kw": _sum(group, "original_ev_p_kw"),
                "optimized_ev_p_kw": _sum(group, "optimized_ev_p_kw"),
                "optimized_ev_q_kvar": _sum(group, "optimized_ev_q_kvar"),
                "ev_cap_kw": _sum(group, "ev_cap_kw"),
                "served_energy_kwh": _sum(group, "served_energy_kwh"),
                "unserved_energy_kwh": _sum(group, "unserved_energy_kwh"),
            }
        )
    constraint_rows = [
        {name: _json_value(row.get(name)) for name in CONSTRAINT_FIELDS if name != "scenario_id"}
        for row in constraints.sort_values("time_index").to_dict(orient="records")
    ]
    return schedule_rows, constraint_rows, []


def _sum(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce")
    return None if values.notna().sum() == 0 else float(values.fillna(0.0).sum())


def _validate(
    summary: dict[str, Any],
    schedule_timeline: list[dict[str, Any]],
    constraint_timeline: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    if summary.get("solver_status_detail") != "solved":
        errors.append("solver_not_solved")
    if summary.get("valid_for_regression") is not True:
        errors.append("not_valid_for_regression")
    if summary.get("all48_complete") is not True:
        errors.append("solver_horizon_incomplete")
    if len(schedule_timeline) != 48:
        errors.append("terminal_schedule_incomplete_horizon")
    if len(constraint_timeline) != 48:
        errors.append("constraint_timeline_incomplete_horizon")
    if any(row.get("post_control_pf_converged") is not True for row in constraint_timeline):
        errors.append("ac_pf_nonconvergence")
    for key in (
        "voltage_constraints_satisfied",
        "thermal_constraints_satisfied",
        "line_constraints_satisfied",
        "trafo_constraints_satisfied",
    ):
        values = [row.get(key) for row in constraint_timeline if row.get(key) is not None]
        if values and not all(value is True for value in values):
            errors.append(f"{key}_failed")
    energy_error = summary.get("energy_conservation_error_kwh")
    original_energy = abs(float(summary.get("total_original_ev_kwh") or 0.0))
    energy_tolerance_kwh = max(1e-3, original_energy * 1e-6)
    if energy_error is None or abs(float(energy_error)) > energy_tolerance_kwh:
        errors.append("energy_conservation_failed")
    return sorted(set(errors))


def _write_immutable_artifact(artifact_root: Path, pf_scenario_id: str, payload: dict[str, Any]) -> tuple[Path, str]:
    content = canonical_json_bytes(payload)
    artifact_hash = sha256_bytes(content)
    directory = artifact_root / _safe_name(pf_scenario_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{artifact_hash.removeprefix('sha256:')}.json"
    if path.exists() and path.read_bytes() != content:
        raise RuntimeError(f"immutable artifact collision: {path}")
    if not path.exists():
        path.write_bytes(content)
    return path, artifact_hash


def write_validation_campaign(
    *,
    manifest: dict[str, Any],
    source_manifest_path: Path,
    validation_output: Path,
) -> dict[str, Any]:
    summary = dict(manifest.get("summary") or {})
    records = list(manifest.get("records") or [])
    source_read_errors = list(manifest.get("source_read_errors") or [])
    validation = {
        "schema_version": "final_twin.opf_fallback_validation.v1",
        "generated_at": manifest.get("generated_at") or datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(source_manifest_path),
        "source_manifest_hash": manifest.get("manifest_hash"),
        "case_count": len(records),
        "passed_case_count": int(summary.get("overlay_safe_count") or 0),
        "failed_case_count": int(summary.get("overlay_rejected_count") or 0),
        "source_read_errors": source_read_errors,
        "passed": (
            bool(records)
            and int(summary.get("overlay_safe_count") or 0) > 0
            and not source_read_errors
        ),
        "all_candidates_passed": int(summary.get("overlay_rejected_count") or 0) == 0,
        "approval_effect": "evidence_only_does_not_promote_any_surrogate_model",
        "limitations": [
            "This campaign validates cached scenario/PCC overlays, not every possible station proposal.",
            "Node and edge overlays remain unavailable because detailed post-PF artifacts are absent.",
        ],
    }
    validation["artifact_hash"] = sha256_bytes(canonical_json_bytes(validation))
    validation_output.parent.mkdir(parents=True, exist_ok=True)
    validation_output.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation


def build_manifest(
    *,
    bridge_path: Path = DEFAULT_BRIDGE,
    aggregate_root: Path = DEFAULT_DATASET_ROOT,
    output_path: Path = DEFAULT_OUTPUT,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    validation_output: Path | None = None,
) -> dict[str, Any]:
    bridge = json.loads(Path(bridge_path).read_text(encoding="utf-8"))
    mappings = [
        row
        for row in bridge.get("records", [])
        if row.get("opf_dashboard_usable") is True and row.get("opf_scenario_id")
    ]
    wanted = {str(row["opf_scenario_id"]) for row in mappings}
    summaries, summary_read_errors = _summary_frame(Path(aggregate_root), wanted)
    terminals, terminal_read_errors = _dataset_frame(
        Path(aggregate_root),
        "opf_ac_terminal_labels.parquet",
        wanted,
        TERMINAL_FIELDS,
    )
    constraints, constraint_read_errors = _dataset_frame(
        Path(aggregate_root),
        "opf_ac_constraint_labels.parquet",
        wanted,
        CONSTRAINT_FIELDS,
    )
    source_read_errors = sorted(
        set(summary_read_errors + terminal_read_errors + constraint_read_errors)
    )

    records: list[dict[str, Any]] = []
    for mapping in mappings:
        opf_scenario_id = str(mapping["opf_scenario_id"])
        summary, summary_errors = _summary_for_scenario(
            summaries[summaries["scenario_id"].astype(str).eq(opf_scenario_id)]
        )
        schedule_timeline, constraint_timeline, timeline_errors = _timeline_for_scenario(
            terminals[terminals["scenario_id"].astype(str).eq(opf_scenario_id)],
            constraints[constraints["scenario_id"].astype(str).eq(opf_scenario_id)],
        )
        validation_errors = sorted(
            set(summary_errors + timeline_errors + _validate(summary, schedule_timeline, constraint_timeline))
        )
        safe = not validation_errors
        capabilities = {
            "scenario_summary": bool(summary),
            "terminal_schedule": len(schedule_timeline) == 48,
            "constraint_timeline": len(constraint_timeline) == 48,
            "node_overlay": False,
            "edge_overlay": False,
        }
        record = {
            "pf_scenario_id": mapping.get("pf_scenario_id"),
            "region_key": mapping.get("region_key"),
            "secondary_area_id": mapping.get("secondary_area_id"),
            "scenario_family": mapping.get("scenario_family"),
            "opf_scenario_id": opf_scenario_id,
            "bridge_status": mapping.get("bridge_status"),
            "match_method": mapping.get("match_method"),
            "source_kind": "opf_ac_pf_overlay",
            "safe_for_dashboard_overlay": safe,
            "overlay_scope": "scenario_terminal_schedule_and_constraints",
            "capabilities": capabilities,
            "summary": summary,
            "validation_errors": validation_errors,
            "artifact_uri": None,
            "artifact_hash": None,
            "message": (
                "Validated immutable OPF/AC-PF schedule and constraint overlay."
                if safe
                else "OPF evidence failed overlay validation."
            ),
        }
        if safe:
            artifact_payload = {
                "schema_version": "final_twin.opf_overlay_artifact.v2",
                "source_kind": "opf_ac_pf_overlay",
                "pf_scenario_id": mapping.get("pf_scenario_id"),
                "opf_scenario_id": opf_scenario_id,
                "region_key": mapping.get("region_key"),
                "secondary_area_id": mapping.get("secondary_area_id"),
                "capabilities": capabilities,
                "network_overlay_available": False,
                "summary": summary,
                "schedule_timeline": schedule_timeline,
                "constraint_timeline": constraint_timeline,
                "truth_boundary": (
                    "Schedule and constraint evidence are scenario/PCC level. "
                    "No station-specific or network node/edge overlay is implied."
                ),
            }
            artifact_path, artifact_hash = _write_immutable_artifact(
                Path(artifact_root),
                str(mapping.get("pf_scenario_id")),
                artifact_payload,
            )
            record["artifact_uri"] = Path(
                os.path.relpath(artifact_path, Path(output_path).parent)
            ).as_posix()
            record["artifact_hash"] = artifact_hash
        records.append(record)

    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": "final_twin.opf_overlay_manifest.v2",
        "generated_at": generated_at,
        "source_bridge": str(Path(bridge_path)),
        "source_aggregate_root": str(Path(aggregate_root)),
        "summary": {
            "bridge_usable_count": len(mappings),
            "manifest_record_count": len(records),
            "overlay_safe_count": sum(row["safe_for_dashboard_overlay"] is True for row in records),
            "overlay_rejected_count": sum(row["safe_for_dashboard_overlay"] is not True for row in records),
            "source_read_error_count": len(source_read_errors),
            "network_overlay_count": 0,
            "overlay_scope": "scenario_terminal_schedule_and_constraints",
        },
        "source_read_errors": source_read_errors,
        "records": records,
    }
    manifest["manifest_hash"] = sha256_bytes(canonical_json_bytes(manifest))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(manifest, indent=2, default=_json_value), encoding="utf-8")

    if validation_output is not None:
        write_validation_campaign(
            manifest=manifest,
            source_manifest_path=Path(output_path),
            validation_output=Path(validation_output),
        )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge", type=Path, default=DEFAULT_BRIDGE)
    parser.add_argument("--aggregate-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION_OUTPUT)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Regenerate the validation campaign from an existing manifest without rereading OPF datasets.",
    )
    args = parser.parse_args()
    if args.validation_only:
        manifest = json.loads(args.output.read_text(encoding="utf-8"))
        validation = write_validation_campaign(
            manifest=manifest,
            source_manifest_path=args.output,
            validation_output=args.validation_output,
        )
        print(json.dumps(validation, indent=2))
        return 0
    manifest = build_manifest(
        bridge_path=args.bridge,
        aggregate_root=args.aggregate_root,
        output_path=args.output,
        artifact_root=args.artifact_root,
        validation_output=args.validation_output,
    )
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
