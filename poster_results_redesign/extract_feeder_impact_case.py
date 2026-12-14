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


def unavailable_case(
    workspace: Path, scenario_id: str | None, station_id: str | None
) -> ExtractedCase:
    frame = pd.DataFrame({"step": range(48)})
    metadata = {
        "scenario_id": scenario_id,
        "station_id": station_id,
        "feeder_id": None,
        "source_files": [],
        "original_verdict": None,
        "after_verdict": None,
        "final_verdict": "UNAVAILABLE",
        "rejection_reason": "No exact fallback job or validated OPF overlay matched the request.",
        "SOCP_completion": None,
        "ACPF_validation_completion": None,
        "runtime_seconds": None,
        "data_state": "unavailable",
        "evidence_kind": None,
        "source_kind": "none",
        "candidate_label": "candidate repair",
        "truth_boundary": "No values were fabricated.",
    }
    return ExtractedCase(
        frame,
        metadata,
        ["No matching direct artifact was found. See REGENERATION_PLAN.md."],
        0,
        "none",
        workspace,
    )


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "step" not in result:
        result["step"] = range(len(result))
    for column in NORMALIZED_COLUMNS:
        if column not in result:
            result[column] = np.nan
    result = result[NORMALIZED_COLUMNS].copy()
    result["step"] = pd.to_numeric(result["step"], errors="coerce").astype("Int64")
    for column in NORMALIZED_COLUMNS[1:]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.sort_values("step").drop_duplicates("step", keep="first")
    result = pd.DataFrame({"step": pd.Series(range(48), dtype="Int64")}).merge(
        result, on="step", how="left"
    )
    return result[NORMALIZED_COLUMNS]


def enrich_metadata(
    metadata: dict[str, Any],
    frame: pd.DataFrame,
    selected: ExtractedCase,
    workspace: Path,
    warnings: list[str],
) -> dict[str, Any]:
    result = dict(metadata)
    complete_columns = {
        column: bool(frame[column].notna().all()) for column in NORMALIZED_COLUMNS[1:]
    }
    full_data = len(frame) == 48 and all(complete_columns.values())
    if full_data:
        result["data_state"] = "full_48_step_before_after"
    elif frame[NORMALIZED_COLUMNS[1:]].notna().any().any():
        result["data_state"] = result.get("data_state") or "partial"
    else:
        result["data_state"] = "unavailable"
    result["required_field_completeness"] = complete_columns
    result["row_count"] = int(len(frame))
    result["unique_step_count"] = int(frame["step"].nunique())
    result["selected_source"] = relative_or_absolute(selected.source_path, workspace)
    result["selection_score"] = selected.score
    result["warnings"] = list(dict.fromkeys(warnings))

    result["original_energy_kwh"] = energy_from_kw(frame["original_ev_kw"])
    result["candidate_energy_kwh"] = energy_from_kw(frame["advisory_or_candidate_ev_kw"])
    if result["original_energy_kwh"] is not None and result["candidate_energy_kwh"] is not None:
        result["curtailed_or_unserved_energy_kwh"] = max(
            result["original_energy_kwh"] - result["candidate_energy_kwh"], 0.0
        )
    else:
        result["curtailed_or_unserved_energy_kwh"] = None
    result["original_min_voltage_pu"] = series_min(frame["min_voltage_original_pu"])
    result["after_min_voltage_pu"] = series_min(frame["min_voltage_after_pu"])
    result["original_max_line_loading_pct"] = series_max(
        frame["max_line_loading_original_pct"]
    )
    result["after_max_line_loading_pct"] = series_max(frame["max_line_loading_after_pct"])
    result["original_max_transformer_loading_pct"] = series_max(
        frame["max_transformer_loading_original_pct"]
    )
    result["after_max_transformer_loading_pct"] = series_max(
        frame["max_transformer_loading_after_pct"]
    )
    result["limits_used_for_figures"] = {
        "voltage_min_pu": VOLTAGE_MIN_LIMIT_PU,
        "line_loading_pct": LINE_LOADING_LIMIT_PCT,
        "transformer_loading_pct": TRANSFORMER_LOADING_LIMIT_PCT,
        "source": (
            "implementation_root/solver/run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels.py"
        ),
        "scope": "OPF hard operational constraints, not a replacement for statutory reporting.",
    }
    return result


def generate_figures(
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    workspace: Path,
    output_dir: Path,
) -> tuple[list[str], dict[str, str]]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except Exception as exc:
        return [], {"all": f"Matplotlib unavailable: {type(exc).__name__}: {exc}"}

    generated: list[str] = []
    skipped: dict[str, str] = {}
    palette = {
        "bg": "#07131f",
        "panel": "#0d1d2a",
        "grid": "#294253",
        "text": "#f4f8fb",
        "muted": "#9bb1bf",
        "original": "#52d6ff",
        "candidate": "#ff9f43",
        "danger": "#ff5c6c",
        "ok": "#51d88a",
        "warning": "#ffd166",
    }

    def style_axis(ax: Any) -> None:
        ax.set_facecolor(palette["panel"])
        ax.tick_params(colors=palette["muted"], labelsize=10)
        ax.xaxis.label.set_color(palette["muted"])
        ax.yaxis.label.set_color(palette["muted"])
        ax.title.set_color(palette["text"])
        for spine in ax.spines.values():
            spine.set_color(palette["grid"])
        ax.grid(True, color=palette["grid"], linewidth=0.7, alpha=0.55)

    required_figure_1 = NORMALIZED_COLUMNS[1:]
    if frame[required_figure_1].notna().all().all():
        fig, axes = plt.subplots(4, 1, figsize=(13.5, 13.5), sharex=True)
        fig.patch.set_facecolor(palette["bg"])
        x = frame["step"].astype(int)
        candidate_label = metadata.get("candidate_label") or "candidate repair"

        axes[0].plot(
            x,
            frame["original_ev_kw"],
            color=palette["original"],
            linewidth=2.4,
            label="Original EV schedule",
        )
        axes[0].plot(
            x,
            frame["advisory_or_candidate_ev_kw"],
            color=palette["candidate"],
            linewidth=2.4,
            label=candidate_label.title(),
        )
        axes[0].fill_between(
            x,
            frame["advisory_or_candidate_ev_kw"],
            frame["original_ev_kw"],
            color=palette["candidate"],
            alpha=0.13,
        )
        axes[0].set_ylabel("EV power (kW)")
        axes[0].set_title("Schedule")

        axes[1].plot(
            x,
            frame["min_voltage_original_pu"],
            color=palette["original"],
            linewidth=2.2,
            label="Original AC-PF",
        )
        axes[1].plot(
            x,
            frame["min_voltage_after_pu"],
            color=palette["candidate"],
            linewidth=2.2,
            label="Post-control AC-PF",
        )
        axes[1].axhline(
            VOLTAGE_MIN_LIMIT_PU,
            color=palette["danger"],
            linewidth=1.4,
            linestyle="--",
            label="OPF minimum 0.95 p.u.",
        )
        axes[1].set_ylabel("Minimum voltage (p.u.)")
        axes[1].set_title("Feeder voltage")

        axes[2].plot(
            x,
            frame["max_line_loading_original_pct"],
            color=palette["original"],
            linewidth=2.2,
            label="Original AC-PF",
        )
        axes[2].plot(
            x,
            frame["max_line_loading_after_pct"],
            color=palette["candidate"],
            linewidth=2.2,
            label="Post-control AC-PF",
        )
        axes[2].axhline(
            LINE_LOADING_LIMIT_PCT,
            color=palette["danger"],
            linewidth=1.4,
            linestyle="--",
            label="100% thermal limit",
        )
        axes[2].set_ylabel("Maximum line loading (%)")
        axes[2].set_title("Line loading")

        axes[3].plot(
            x,
            frame["max_transformer_loading_original_pct"],
            color=palette["original"],
            linewidth=2.2,
            label="Original AC-PF",
        )
        axes[3].plot(
            x,
            frame["max_transformer_loading_after_pct"],
            color=palette["candidate"],
            linewidth=2.2,
            label="Post-control AC-PF",
        )
        axes[3].axhline(
            TRANSFORMER_LOADING_LIMIT_PCT,
            color=palette["danger"],
            linewidth=1.4,
            linestyle="--",
            label="100% thermal limit",
        )
        axes[3].set_ylabel("Maximum transformer loading (%)")
        axes[3].set_xlabel("Half-hour step")
        axes[3].set_title("Transformer loading")

        for ax in axes:
            style_axis(ax)
            legend = ax.legend(
                loc="upper left",
                ncol=3,
                frameon=False,
                fontsize=9,
            )
            for text in legend.get_texts():
                text.set_color(palette["text"])

        verdict = metadata.get("final_verdict") or "UNKNOWN"
        fig.suptitle(
            "Exact 48-step feeder impact — rejected candidate repair"
            if verdict != "OK"
            else "Exact 48-step feeder impact — accepted advisory response",
            color=palette["text"],
            fontsize=22,
            fontweight="bold",
            y=0.985,
        )
        fig.text(
            0.5,
            0.953,
            (
                f"Station {metadata.get('station_id')} · Feeder {metadata.get('feeder_id')} · "
                f"Final verdict: {verdict}"
            ),
            ha="center",
            color=palette["warning"] if verdict != "OK" else palette["ok"],
            fontsize=11,
        )
        fig.text(
            0.5,
            0.012,
            (
                "SOCP completion is not physical feasibility. Post-control traces are nonlinear "
                "AC-PF evidence; the candidate remains rejected because the acceptance contract failed."
            ),
            ha="center",
            color=palette["muted"],
            fontsize=9,
        )
        fig.tight_layout(rect=(0.03, 0.035, 0.98, 0.94), h_pad=1.25)
        generated.extend(
            save_figure(fig, output_dir, "figure_1_feeder_level_impact", plt)
        )
    else:
        skipped["figure_1_feeder_level_impact"] = (
            "Requires complete original and after schedule, voltage, line-loading, "
            "and transformer-loading fields."
        )

    if metadata.get("SOCP_completion") or metadata.get("ACPF_validation_completion"):
        fig, ax = plt.subplots(figsize=(13.5, 3.8))
        fig.patch.set_facecolor(palette["bg"])
        ax.set_facecolor(palette["bg"])
        ax.axis("off")
        stages = [
            ("1", "Exact proposal", bool(metadata.get("exact_proposal_match")), "hash matched"),
            (
                "2",
                "SOCP schedule",
                metadata.get("socp_steps_solved") == 48,
                metadata.get("SOCP_completion") or "unavailable",
            ),
            (
                "3",
                "Nonlinear AC-PF",
                metadata.get("acpf_steps_converged") == 48,
                f"{metadata.get('acpf_steps_converged') or 0}/48 converged",
            ),
            (
                "4",
                "Physical constraints",
                bool(metadata.get("physical_constraints_passed")),
                "passed" if metadata.get("physical_constraints_passed") else "thermal failure",
            ),
            (
                "5",
                "Policy verdict",
                metadata.get("final_verdict") == "OK",
                str(metadata.get("final_verdict") or "UNKNOWN"),
            ),
        ]
        box_w = 0.17
        gap = 0.025
        start = 0.03
        for index, (number, title, passed, detail) in enumerate(stages):
            x = start + index * (box_w + gap)
            color = palette["ok"] if passed else palette["danger"]
            box = FancyBboxPatch(
                (x, 0.23),
                box_w,
                0.57,
                boxstyle="round,pad=0.012,rounding_size=0.025",
                linewidth=1.5,
                edgecolor=color,
                facecolor=palette["panel"],
                transform=ax.transAxes,
            )
            ax.add_patch(box)
            ax.text(
                x + 0.018,
                0.69,
                number,
                transform=ax.transAxes,
                color=color,
                fontsize=13,
                fontweight="bold",
            )
            ax.text(
                x + box_w / 2,
                0.54,
                title,
                transform=ax.transAxes,
                ha="center",
                color=palette["text"],
                fontsize=11,
                fontweight="bold",
            )
            ax.text(
                x + box_w / 2,
                0.36,
                str(detail),
                transform=ax.transAxes,
                ha="center",
                color=color,
                fontsize=9,
                wrap=True,
            )
            if index < len(stages) - 1:
                ax.annotate(
                    "",
                    xy=(x + box_w + gap - 0.006, 0.515),
                    xytext=(x + box_w + 0.006, 0.515),
                    xycoords=ax.transAxes,
                    arrowprops={"arrowstyle": "->", "color": palette["muted"], "lw": 1.4},
                )
        ax.text(
            0.03,
            0.94,
            "Decision evidence strip",
            transform=ax.transAxes,
            color=palette["text"],
            fontsize=20,
            fontweight="bold",
        )
        ax.text(
            0.03,
            0.08,
            "Convergence and completion are intermediate checks; the final decision follows physical and policy gates.",
            transform=ax.transAxes,
            color=palette["muted"],
            fontsize=10,
        )
        fig.tight_layout()
        generated.extend(save_figure(fig, output_dir, "figure_2_decision_strip", plt))
    else:
        skipped["figure_2_decision_strip"] = "No solver lifecycle metadata was available."

    noop_path = workspace / "model_evidence" / "08_metrics_opf" / "opf_noop_comparison.csv"
    if noop_path.exists() and metadata.get("socp_steps_solved") is not None:
        try:
            noop = pd.read_csv(noop_path)
            required = {
                "run_label",
                "optimized_ev_p_kw_mae",
                "noop_baseline_mae",
            }
            if not required.issubset(noop.columns):
                raise ValueError(f"missing columns: {sorted(required - set(noop.columns))}")
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
            fig.patch.set_facecolor(palette["bg"])
            completion_labels = ["SOCP\nsolved", "AC-PF\nconverged", "Energy\naccounting", "Constraints\npassed"]
            completion = [
                100.0 * float(metadata.get("socp_steps_solved") or 0) / 48.0,
                100.0 * float(metadata.get("acpf_steps_converged") or 0) / 48.0,
                100.0 if metadata.get("energy_conservation_passed") else 0.0,
                100.0 if metadata.get("physical_constraints_passed") else 0.0,
            ]
            colors = [
                palette["ok"] if value >= 100.0 else palette["danger"] for value in completion
            ]
            axes[0].bar(completion_labels, completion, color=colors, width=0.66)
            axes[0].set_ylim(0, 112)
            axes[0].set_ylabel("Completion / pass (%)")
            axes[0].set_title("Exact fallback acceptance contract")
            for idx, value in enumerate(completion):
                axes[0].text(
                    idx,
                    value + 3,
                    f"{value:.0f}%",
                    ha="center",
                    color=palette["text"],
                    fontweight="bold",
                )
            style_axis(axes[0])

            positions = np.arange(len(noop))
            width = 0.34
            axes[1].bar(
                positions - width / 2,
                noop["optimized_ev_p_kw_mae"],
                width,
                color=palette["candidate"],
                label="OPF surrogate MAE",
            )
            axes[1].bar(
                positions + width / 2,
                noop["noop_baseline_mae"],
                width,
                color=palette["original"],
                label="No-op MAE",
            )
            axes[1].set_xticks(positions, [str(value) for value in noop["run_label"]])
            axes[1].set_yscale("log")
            axes[1].set_ylabel("Optimized EV power MAE (log scale)")
            axes[1].set_title("Separate OPF-surrogate baseline evidence")
            style_axis(axes[1])
            legend = axes[1].legend(frameon=False, fontsize=9)
            for text in legend.get_texts():
                text.set_color(palette["text"])
            for idx, row in noop.reset_index(drop=True).iterrows():
                model_value = float(row["optimized_ev_p_kw_mae"])
                noop_value = float(row["noop_baseline_mae"])
                axes[1].text(
                    idx - width / 2,
                    model_value * 1.08,
                    f"{model_value:.3f}",
                    ha="center",
                    color=palette["candidate"],
                    fontsize=8,
                    fontweight="bold",
                )
                axes[1].text(
                    idx + width / 2,
                    noop_value * 1.08,
                    f"{noop_value:.3f}",
                    ha="center",
                    color=palette["original"],
                    fontsize=8,
                    fontweight="bold",
                )
            fig.suptitle(
                "Exact fallback metrics and no-op context",
                color=palette["text"],
                fontsize=20,
                fontweight="bold",
            )
            fig.text(
                0.5,
                0.026,
                "no-op = leave schedule unchanged",
                ha="center",
                color=palette["warning"],
                fontsize=9,
                fontweight="bold",
            )
            fig.text(
                0.5,
                0.008,
                (
                    "The right panel evaluates OPF surrogate checkpoints and is not the exact physics "
                    "result shown on the left."
                ),
                ha="center",
                color=palette["muted"],
                fontsize=9,
            )
            fig.tight_layout(rect=(0.02, 0.075, 0.98, 0.92))
            generated.extend(
                save_figure(fig, output_dir, "figure_3_opf_exact_fallback_metrics", plt)
            )
        except Exception as exc:
            skipped["figure_3_opf_exact_fallback_metrics"] = (
                f"No-op file could not be normalized: {type(exc).__name__}: {exc}"
            )
    else:
        skipped["figure_3_opf_exact_fallback_metrics"] = (
            "Requires exact fallback completion metadata and OPF/no-op comparison evidence."
        )

    kpis = [
        ("Original energy", format_number(metadata.get("original_energy_kwh"), " kWh")),
        ("Candidate served", format_number(metadata.get("candidate_energy_kwh"), " kWh")),
        (
            "Curtailed / unserved",
            format_number(metadata.get("curtailed_or_unserved_energy_kwh"), " kWh"),
        ),
        ("Runtime", format_number(metadata.get("runtime_seconds"), " s", decimals=1)),
        (
            "Original max trafo",
            format_number(metadata.get("original_max_transformer_loading_pct"), "%", decimals=1),
        ),
        (
            "After max trafo",
            format_number(metadata.get("after_max_transformer_loading_pct"), "%", decimals=1),
        ),
    ]
    if any(value != "NA" for _, value in kpis):
        fig, ax = plt.subplots(figsize=(13.5, 5.2))
        fig.patch.set_facecolor(palette["bg"])
        ax.set_facecolor(palette["bg"])
        ax.axis("off")
        for idx, (label, value) in enumerate(kpis):
            row, col = divmod(idx, 3)
            x = 0.025 + col * 0.325
            y = 0.52 - row * 0.41
            box = FancyBboxPatch(
                (x, y),
                0.295,
                0.31,
                boxstyle="round,pad=0.014,rounding_size=0.025",
                linewidth=1.2,
                edgecolor=palette["grid"],
                facecolor=palette["panel"],
                transform=ax.transAxes,
            )
            ax.add_patch(box)
            ax.text(
                x + 0.022,
                y + 0.21,
                label.upper(),
                transform=ax.transAxes,
                color=palette["muted"],
                fontsize=9,
                fontweight="bold",
            )
            color = (
                palette["danger"]
                if label == "After max trafo"
                and number_or_none(metadata.get("after_max_transformer_loading_pct"))
                and float(metadata["after_max_transformer_loading_pct"]) > 100.0
                else palette["text"]
            )
            ax.text(
                x + 0.022,
                y + 0.085,
                value,
                transform=ax.transAxes,
                color=color,
                fontsize=23,
                fontweight="bold",
            )
        ax.text(
            0.025,
            0.92,
            "Fallback case KPI evidence",
            transform=ax.transAxes,
            color=palette["text"],
            fontsize=21,
            fontweight="bold",
        )
        ax.text(
            0.975,
            0.92,
            f"FINAL: {metadata.get('final_verdict')}",
            transform=ax.transAxes,
            ha="right",
            color=(
                palette["ok"]
                if metadata.get("final_verdict") == "OK"
                else palette["danger"]
            ),
            fontsize=15,
            fontweight="bold",
        )
        ax.text(
            0.025,
            0.025,
            "Candidate repair remains rejected; these cards do not claim an accepted operational schedule.",
            transform=ax.transAxes,
            color=palette["muted"],
            fontsize=9,
        )
        fig.tight_layout()
        generated.extend(save_figure(fig, output_dir, "figure_4_kpi_cards", plt))
    else:
        skipped["figure_4_kpi_cards"] = "No numeric KPI evidence was available."

    return generated, skipped
