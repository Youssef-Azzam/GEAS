#!/usr/bin/env python3
"""Extract one truthful 48-step feeder-impact case and build poster figures.

Search order:
1. Exact on-demand fallback job artifacts with original PF and post-control AC-PF.
2. Validated scenario-level OPF overlay artifacts.
3. A typed unavailable table plus a regeneration plan.

The script never substitutes model predictions for exact physics and never fills a
missing measurement with a made-up number. Missing numeric fields remain null.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


NORMALIZED_COLUMNS = [
    "step",
    "original_ev_kw",
    "advisory_or_candidate_ev_kw",
    "min_voltage_original_pu",
    "min_voltage_after_pu",
    "max_line_loading_original_pct",
    "max_line_loading_after_pct",
    "max_transformer_loading_original_pct",
    "max_transformer_loading_after_pct",
]

VOLTAGE_MIN_LIMIT_PU = 0.95
LINE_LOADING_LIMIT_PCT = 100.0
TRANSFORMER_LOADING_LIMIT_PCT = 100.0
TIME_STEP_HOURS = 0.5


@dataclass
class ExtractedCase:
    frame: pd.DataFrame
    metadata: dict[str, Any]
    warnings: list[str]
    score: int
    source_kind: str
    source_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract a poster-ready 48-step feeder impact case without inventing data."
    )
    parser.add_argument("--scenario-id", help="Optional exact or substring scenario ID.")
    parser.add_argument("--station-id", help="Optional exact station ID.")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        help="Repository root. Defaults to the parent of this script directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Defaults to the directory containing this script.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Only write normalized data and reports.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    workspace = (args.workspace_root or Path(__file__).resolve().parents[1]).resolve()
    output_dir = (args.output_dir or Path(__file__).resolve().parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    candidates = discover_exact_fallback_cases(
        workspace, scenario_id=args.scenario_id, station_id=args.station_id
    )
    if not candidates:
        candidates = discover_overlay_cases(
            workspace, scenario_id=args.scenario_id, station_id=args.station_id
        )

    if candidates:
        selected = max(candidates, key=lambda item: (item.score, str(item.source_path)))
        warnings.extend(selected.warnings)
    else:
        selected = unavailable_case(workspace, args.scenario_id, args.station_id)
        warnings.extend(selected.warnings)

    frame = normalize_frame(selected.frame)
    metadata = enrich_metadata(selected.metadata, frame, selected, workspace, warnings)

    csv_path = output_dir / "feeder_impact_timeseries.csv"
    metadata_path = output_dir / "feeder_impact_metadata.json"
    frame.to_csv(csv_path, index=False, na_rep="")
    metadata_path.write_text(
        json.dumps(json_ready(metadata), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    generated_figures: list[str] = []
    skipped_figures: dict[str, str] = {}
    if not args.no_figures:
        generated_figures, skipped_figures = generate_figures(
            frame, metadata, workspace, output_dir
        )

    missing = missing_required_fields(frame, metadata)
    write_design_philosophy(output_dir)
    write_missing_fields(output_dir, missing, metadata, skipped_figures)
    write_regeneration_plan(output_dir, workspace, metadata, missing)
    write_readme(
        output_dir,
        metadata,
        generated_figures,
        skipped_figures,
        missing,
        warnings,
    )

    print(f"Selected source: {selected.source_path}")
    print(f"Data state: {metadata['data_state']}")
    print(f"Scenario: {metadata.get('scenario_id')}")
    print(f"Station: {metadata.get('station_id')}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {metadata_path}")
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    return 0


def discover_exact_fallback_cases(
    workspace: Path, scenario_id: str | None, station_id: str | None
) -> list[ExtractedCase]:
    root = workspace / "outputs" / "advisory" / "fallback_jobs"
    if not root.exists():
        return []
    cases: list[ExtractedCase] = []
    for job_path in sorted(root.glob("*/job.json")):
        try:
            job = read_json(job_path)
        except (OSError, json.JSONDecodeError):
            continue
        if not identifier_matches(job.get("scenario_id"), scenario_id):
            continue
        if station_id and str(job.get("station_id") or "") != str(station_id):
            continue
        case = extract_exact_fallback_job(job_path.parent, job, workspace)
        if case is not None:
            cases.append(case)
    return cases


def extract_exact_fallback_job(
    job_root: Path, job: dict[str, Any], workspace: Path
) -> ExtractedCase | None:
    pre_path = job_root / "pf_input" / "per_step_summary.parquet"
    pre_label_path = job_root / "pf_input" / "labels.parquet"
    terminal_path = job_root / "opf_output" / "opf_ac_terminal_labels.parquet"
    constraint_path = job_root / "opf_output" / "opf_ac_constraint_labels.parquet"
    schedule_path = job_root / "opf_output" / "opf_ac_schedule_labels.parquet"
    solver_path = job_root / "opf_output" / "opf_ac_solver_status.parquet"
    result_manifest_path = job_root / "fallback_result_manifest.json"

    required = [pre_path, terminal_path, constraint_path]
    if not all(path.exists() for path in required):
        return None

    warnings: list[str] = []
    try:
        pre = pd.read_parquet(pre_path)
        terminals = pd.read_parquet(terminal_path)
        post = pd.read_parquet(constraint_path)
    except Exception as exc:
        warnings.append(f"Could not read exact fallback parquet set: {type(exc).__name__}: {exc}")
        return None

    pre_step = aggregate_steps(
        pre,
        {
            "v_min_pu": "min",
            "max_line_loading_percent": "max",
            "max_trafo_loading_percent": "max",
        },
    ).rename(
        columns={
            "time_index": "step",
            "v_min_pu": "min_voltage_original_pu",
            "max_line_loading_percent": "max_line_loading_original_pct",
            "max_trafo_loading_percent": "max_transformer_loading_original_pct",
        }
    )
    terminal_step = aggregate_steps(
        terminals,
        {
            "original_ev_p_kw": "sum",
            "optimized_ev_p_kw": "sum",
        },
    ).rename(
        columns={
            "time_index": "step",
            "original_ev_p_kw": "original_ev_kw",
            "optimized_ev_p_kw": "advisory_or_candidate_ev_kw",
        }
    )
    post_step = aggregate_steps(
        post,
        {
            "post_control_v_min_pu": "min",
            "post_control_max_line_loading_percent": "max",
            "post_control_max_trafo_loading_percent": "max",
        },
    ).rename(
        columns={
            "time_index": "step",
            "post_control_v_min_pu": "min_voltage_after_pu",
            "post_control_max_line_loading_percent": "max_line_loading_after_pct",
            "post_control_max_trafo_loading_percent": "max_transformer_loading_after_pct",
        }
    )
    frame = pd.DataFrame({"step": range(48)})
    for part in (terminal_step, pre_step, post_step):
        frame = frame.merge(part, on="step", how="left")

    fallback_result = job.get("fallback_result") or job.get("result") or {}
    raw_summary = fallback_result.get("raw_summary") or {}
    result_manifest = read_json(result_manifest_path) if result_manifest_path.exists() else {}
    schedule_summary = first_record(schedule_path)
    solver_summary = first_record(solver_path)
    pre_label = first_record(pre_label_path)

    secondary_area_id = first_non_null(
        raw_summary.get("secondary_area_id"),
        schedule_summary.get("secondary_area_id"),
        pre_label.get("secondary_area_id"),
        (job.get("request") or {}).get("area_id"),
    )
    pre_verdict = first_non_null(
        pre_label.get("primary_class"),
        schedule_summary.get("pre_control_primary_class_canonical"),
    )
    after_verdict = first_non_null(
        schedule_summary.get("post_control_primary_class_canonical"),
        mode_string(post.get("post_control_primary_class_canonical")),
    )
    exact_match = bool(fallback_result.get("exact_proposal_match"))
    all48 = bool(
        first_non_null(
            fallback_result.get("all48_complete"),
            raw_summary.get("all48_complete"),
            schedule_summary.get("all48_complete"),
        )
    )
    solved = integer_or_none(
        first_non_null(
            raw_summary.get("timesteps_solved"),
            schedule_summary.get("timesteps_solved"),
            solver_summary.get("timesteps_solved"),
        )
    )
    acpf_converged = integer_or_none(
        first_non_null(
            raw_summary.get("timesteps_post_pf_converged"),
            schedule_summary.get("timesteps_post_pf_converged"),
            solver_summary.get("timesteps_post_pf_converged"),
        )
    )
    energy_ok = bool(
        first_non_null(
            fallback_result.get("energy_conservation_passed"),
            schedule_summary.get("energy_conservation_error_kwh") is not None
            and abs(float(schedule_summary["energy_conservation_error_kwh"])) <= 0.001,
        )
    )
    physical_constraints_ok = bool(
        len(post) == 48
        and truthy_column_all(post, "voltage_constraints_satisfied")
        and truthy_column_all(post, "thermal_constraints_satisfied")
        and truthy_column_all(post, "post_control_pf_converged")
    )
    feasible = bool(fallback_result.get("feasible"))
    accepted = (
        feasible
        and exact_match
        and all48
        and solved == 48
        and acpf_converged == 48
        and energy_ok
        and physical_constraints_ok
    )
    final_verdict = "OK" if accepted else "REJECT"
    reason_codes = fallback_result.get("reason_codes") or job.get("reason_codes") or []
    if isinstance(reason_codes, str):
        reason_codes = [reason_codes]
    rejection_reason = None
    if not accepted:
        rejection_reason = "; ".join(
            value
            for value in [
                str(first_non_null(
                    fallback_result.get("solver_status"),
                    raw_summary.get("invalid_reason"),
                    schedule_summary.get("invalid_reason"),
                    job.get("error"),
                ) or ""),
                ", ".join(str(item) for item in reason_codes if item),
            ]
            if value
        )

    source_files = [
        job_root / "job.json",
        pre_path,
        pre_label_path,
        terminal_path,
        constraint_path,
        schedule_path,
        solver_path,
        job_root / "opf_output" / "opf_ac_validation_report.json",
        result_manifest_path,
    ]
    source_files = [relative_or_absolute(path, workspace) for path in source_files if path.exists()]

    runtime = number_or_none(
        first_non_null(
            job.get("duration_seconds"),
            fallback_result.get("runtime_seconds"),
            result_manifest.get("runtime_seconds"),
            solver_summary.get("runtime_seconds"),
        )
    )
    metadata = {
        "scenario_id": job.get("scenario_id")
        or result_manifest.get("baseline_scenario_id")
        or raw_summary.get("scenario_id"),
        "station_id": job.get("station_id"),
        "feeder_id": secondary_area_id,
        "source_files": source_files,
        "original_verdict": pre_verdict,
        "after_verdict": after_verdict,
        "final_verdict": final_verdict,
        "rejection_reason": rejection_reason,
        "SOCP_completion": f"{solved or 0}/48 solved" if solved is not None else None,
        "ACPF_validation_completion": (
            f"{acpf_converged or 0}/48 converged; "
            + ("physical constraints passed" if physical_constraints_ok else "physical constraints failed")
            if acpf_converged is not None
            else None
        ),
        "runtime_seconds": runtime,
        "data_state": "full_48_step_before_after",
        "evidence_kind": fallback_result.get("evidence_kind")
        or "opf_ac_pf_exact_proposal",
        "source_kind": "exact_fallback_job",
        "job_id": job.get("job_id") or job_root.name,
        "proposal_id": job.get("proposal_id"),
        "proposal_hash": job.get("proposal_hash") or result_manifest.get("proposal_hash"),
        "exact_proposal_match": exact_match,
        "all48_complete": all48,
        "socp_steps_solved": solved,
        "acpf_steps_converged": acpf_converged,
        "energy_conservation_passed": energy_ok,
        "physical_constraints_passed": physical_constraints_ok,
        "solver_status": fallback_result.get("solver_status")
        or result_manifest.get("solver_status")
        or schedule_summary.get("solver_status_detail"),
        "solver_name": solver_summary.get("solver_name"),
        "ac_pf_validation_status": fallback_result.get("ac_pf_validation_status"),
        "input_hash": fallback_result.get("input_hash") or result_manifest.get("input_hash"),
        "artifact_hash": fallback_result.get("artifact_hash") or result_manifest.get("artifact_hash"),
        "manifest_hash": fallback_result.get("manifest_hash") or result_manifest.get("manifest_hash"),
        "parent_audit_id": job.get("parent_audit_id"),
        "result_audit_id": job.get("result_audit_id"),
        "candidate_label": "advisory response" if accepted else "candidate repair",
        "truth_boundary": (
            "Exact job-local original PF and nonlinear post-control AC-PF evidence. "
            "The candidate is accepted only when exact matching, all 48 solves, AC-PF, "
            "energy accounting, physical constraints, and policy gates all pass."
        ),
    }

    score = 300
    score += 100 if frame[NORMALIZED_COLUMNS[1:]].notna().all().all() else 0
    score += 25 if len(frame) == 48 and frame["step"].nunique() == 48 else 0
    score += 15 if exact_match else 0
    score += 10 if all48 else 0
    score += 5 if accepted else 0
    if not accepted:
        warnings.append(
            "Selected exact fallback is a rejected candidate repair, not an accepted advisory response."
        )
    if acpf_converged == 48 and not physical_constraints_ok:
        warnings.append(
            "All AC-PF runs converged, but convergence did not imply physical feasibility; "
            "thermal constraints failed."
        )
    return ExtractedCase(frame, metadata, warnings, score, "exact_fallback_job", job_root)


def discover_overlay_cases(
    workspace: Path, scenario_id: str | None, station_id: str | None
) -> list[ExtractedCase]:
    if station_id:
        return []
    root = workspace / "outputs" / "advisory" / "opf_overlays"
    if not root.exists():
        return []
    cases: list[ExtractedCase] = []
    for path in sorted(root.rglob("*.json")):
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        identifiers = [
            payload.get("pf_scenario_id"),
            payload.get("opf_scenario_id"),
        ]
        if scenario_id and not any(identifier_matches(value, scenario_id) for value in identifiers):
            continue
        schedule = pd.DataFrame(payload.get("schedule_timeline") or [])
        constraints = pd.DataFrame(payload.get("constraint_timeline") or [])
        if schedule.empty and constraints.empty:
            continue
        frame = pd.DataFrame({"step": range(48)})
        if not schedule.empty:
            part = aggregate_steps(
                schedule,
                {"original_ev_p_kw": "sum", "optimized_ev_p_kw": "sum"},
            ).rename(
                columns={
                    "time_index": "step",
                    "original_ev_p_kw": "original_ev_kw",
                    "optimized_ev_p_kw": "advisory_or_candidate_ev_kw",
                }
            )
            frame = frame.merge(part, on="step", how="left")
        if not constraints.empty:
            part = aggregate_steps(
                constraints,
                {
                    "post_control_v_min_pu": "min",
                    "post_control_max_line_loading_percent": "max",
                    "post_control_max_trafo_loading_percent": "max",
                },
            ).rename(
                columns={
                    "time_index": "step",
                    "post_control_v_min_pu": "min_voltage_after_pu",
                    "post_control_max_line_loading_percent": "max_line_loading_after_pct",
                    "post_control_max_trafo_loading_percent": "max_transformer_loading_after_pct",
                }
            )
            frame = frame.merge(part, on="step", how="left")
        summary = payload.get("summary") or {}
        after_verdict = summary.get("post_control_primary_class_canonical")
        metadata = {
            "scenario_id": payload.get("pf_scenario_id") or payload.get("opf_scenario_id"),
            "station_id": None,
            "feeder_id": payload.get("secondary_area_id") or payload.get("region_key"),
            "source_files": [relative_or_absolute(path, workspace)],
            "original_verdict": None,
            "after_verdict": after_verdict,
            "final_verdict": "EVIDENCE_ONLY",
            "rejection_reason": (
                "Scenario/PCC overlay is not an exact station proposal and cannot be an accepted advisory."
            ),
            "SOCP_completion": f"{summary.get('timesteps_solved', 0)}/48 solved",
            "ACPF_validation_completion": (
                f"{summary.get('timesteps_post_pf_converged', 0)}/48 converged; "
                "scenario evidence only"
            ),
            "runtime_seconds": number_or_none(summary.get("runtime_seconds")),
            "data_state": "partial_post_control_scenario_overlay",
            "evidence_kind": "opf_ac_pf_scenario_evidence",
            "source_kind": "validated_overlay",
            "exact_proposal_match": False,
            "all48_complete": bool(summary.get("all48_complete")),
            "candidate_label": "candidate repair",
            "truth_boundary": payload.get("truth_boundary")
            or "Scenario/PCC evidence is not a station-specific accepted advisory.",
        }
        warnings = [
            "Only scenario/PCC post-control evidence was found; original PF fields remain null.",
            "Scenario-summary evidence cannot produce a station-level allowed-kW decision.",
        ]
        score = 120
        score += 20 if len(schedule) == 48 else 0
        score += 20 if len(constraints) == 48 else 0
        cases.append(ExtractedCase(frame, metadata, warnings, score, "validated_overlay", path))
    return cases
