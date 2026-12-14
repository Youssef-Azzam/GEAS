"""Checkpointed full-scope Phase 3.9 RNM-lite topology runner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import traceback
from typing import Any

import geopandas as gpd
import pandas as pd

from src.phase3_9.config import Phase39Config, load_phase39_config
from src.phase3_9.feeder_clustering import build_feeder_clusters
from src.phase3_9.lv_feeder_generator import build_lv_feeder_topologies
from src.phase3_9.pandapower_builder import build_pandapower_networks
from src.phase3_9.preflight import run_preflight
from src.phase3_9.road_graph_builder import export_road_graph_layers


AREA_ID_COLUMN = "secondary_area_id"
DEFAULT_SOURCE_SNAPSHOT_ID = "phase39_4_high_ev_repair_010"
DEFAULT_FULL_SCOPE_SNAPSHOT_ID = "phase39_full_scope_topology_001"
RUN_MODES = {"full_matrix", "adaptive_fast"}

PRODUCTION_CANDIDATE_FAMILIES = [
    "average_brownfield",
    "efficient_short_route",
    "high_spare_capacity",
    "route_uncertainty_longer_paths",
    "weak_grid_conservative",
]

FALLBACK_CANDIDATE_FAMILIES = [
    "split_feeder_repair",
    "stronger_cable_repair",
    "split_secondary_area_repair",
    "dedicated_ev_transformer_repair",
    "central_dense_review_only",
    "reinforcement_stress_only",
]

STATUS_CLASSES = {
    "production_ready",
    "production_ready_with_caveats",
    "fallback_representative_ready",
    "reinforcement_only",
    "stress_only",
    "review_required",
    "generation_failed",
}


@dataclass(frozen=True)
class FullScopeOptions:
    """Options for the checkpointed full-scope runner."""

    scope: str
    snapshot_id: str
    source_snapshot_id: str
    mode: str
    checkpoint_every_areas: int
    resume: bool
    max_workers: str
    production_candidates: bool
    fallback_candidates: bool
    write_partitions: bool
    exclude_central_dense_first_pass: bool = False
    exclude_high_ev_first_pass: bool = False
    public_ev_only: bool = False
    include_control_sample: int = 0
    area_batch_file: Path | None = None
    confirm_large_run: bool = False
    reuse_compatible_qa_pass: bool = False
    max_areas: int | None = None


def run_full_scope_rnm_lite(
    config: Phase39Config | None = None,
    *,
    config_path: str | Path | None = None,
    scope: str = "public_ev_boundary_plus_controls",
    snapshot_id: str = DEFAULT_FULL_SCOPE_SNAPSHOT_ID,
    source_snapshot_id: str = DEFAULT_SOURCE_SNAPSHOT_ID,
    mode: str = "full_matrix",
    checkpoint_every_areas: int = 25,
    resume: bool = False,
    max_workers: str = "auto",
    production_candidates: bool = True,
    fallback_candidates: bool = True,
    write_partitions: bool = True,
    exclude_central_dense_first_pass: bool = False,
    exclude_high_ev_first_pass: bool = False,
    public_ev_only: bool = False,
    include_control_sample: int = 0,
    area_batch_file: str | Path | None = None,
    confirm_large_run: bool = False,
    reuse_compatible_qa_pass: bool = False,
    max_areas: int | None = None,
) -> dict[str, Any]:
    """Run full-scope topology generation with area-level checkpointing."""

    resolved_config = config or load_phase39_config(config_path)
    options = FullScopeOptions(
        scope=scope,
        snapshot_id=snapshot_id,
        source_snapshot_id=source_snapshot_id,
        mode=str(mode),
        checkpoint_every_areas=max(1, int(checkpoint_every_areas)),
        resume=bool(resume),
        max_workers=str(max_workers),
        production_candidates=bool(production_candidates),
        fallback_candidates=bool(fallback_candidates),
        write_partitions=bool(write_partitions),
        exclude_central_dense_first_pass=bool(exclude_central_dense_first_pass),
        exclude_high_ev_first_pass=bool(exclude_high_ev_first_pass),
        public_ev_only=bool(public_ev_only),
        include_control_sample=max(0, int(include_control_sample or 0)),
        area_batch_file=Path(area_batch_file) if area_batch_file else None,
        confirm_large_run=bool(confirm_large_run),
        reuse_compatible_qa_pass=bool(reuse_compatible_qa_pass),
        max_areas=max_areas,
    )
    if options.mode not in RUN_MODES:
        raise ValueError(f"Unsupported full-scope mode {options.mode!r}; expected one of {sorted(RUN_MODES)}.")
    if not options.production_candidates and not options.fallback_candidates:
        raise ValueError("At least one of production_candidates or fallback_candidates must be enabled.")

    inventory_payload = load_inventory(resolved_config)
    source_snapshot_dir = Path(inventory_payload.get("source_snapshot_dir") or "").resolve()
    if not source_snapshot_dir.exists():
        source_snapshot_dir = resolved_config.snapshot_root / f"snapshot={options.source_snapshot_id}"

    selected_areas = select_scope_areas(inventory_payload["areas"], options.scope)
    selected_areas = apply_area_filters(selected_areas, options)
    if options.max_areas is not None:
        selected_areas = selected_areas[: max(0, int(options.max_areas))]
    if not selected_areas:
        raise RuntimeError(f"No areas selected for scope {options.scope!r}.")

    snapshot_dir = resolved_config.snapshot_root / f"snapshot={options.snapshot_id}"
    current_hashes = build_current_hashes(resolved_config, source_snapshot_dir)
    runtime_estimate = estimate_runtime(options, selected_areas, snapshot_dir)
    print_runtime_estimate(runtime_estimate)
    if len(selected_areas) > 500 and not options.confirm_large_run:
        return {
            "status": "large_run_confirmation_required",
            "message": "--confirm-large-run is required for runs above 500 selected areas.",
            "snapshot_id": options.snapshot_id,
            "scope": options.scope,
            "selected_area_count": len(selected_areas),
            "runtime_estimate": runtime_estimate,
            "phase4_run": False,
            "gnn_training_run": False,
        }

    preflight = run_preflight(resolved_config)
    if not preflight.passed:
        return {
            "status": "preflight_failed",
            "preflight": preflight.to_dict(),
            "snapshot_id": options.snapshot_id,
            "runtime_estimate": runtime_estimate,
        }

    prepare_snapshot_dirs(snapshot_dir, options)
    source_inputs = load_source_inputs(source_snapshot_dir)
    reuse_cache = build_compatible_qa_pass_cache(
        resolved_config,
        current_hashes,
        enabled=options.reuse_compatible_qa_pass,
    )
    write_area_inventory_parquet(snapshot_dir, inventory_payload, selected_areas)
    manifest = load_checkpoint_manifest(snapshot_dir)
    completed_area_ids = completed_area_ids_from_manifest(snapshot_dir, manifest, retry_failed=False)
    if not options.resume and completed_area_ids:
        raise RuntimeError(
            f"Snapshot {snapshot_dir} already contains completed area statuses. Use --resume or a new --snapshot-id."
        )

    metadata = build_metadata(
        resolved_config,
        options,
        snapshot_dir,
        inventory_payload,
        selected_areas,
        preflight.to_dict(),
        current_hashes,
        runtime_estimate,
    )
    write_json(snapshot_dir / "metadata.json", metadata)
    append_run_log(snapshot_dir, {"event": "run_started", "metadata": metadata})

    attempted = 0
    processed = 0
    skipped = 0
    for area_record in selected_areas:
        area_id = str(area_record[AREA_ID_COLUMN])
        if options.resume and area_id in completed_area_ids:
            skipped += 1
            continue
        attempted += 1
        status = process_one_area(
            resolved_config,
            snapshot_dir,
            source_inputs,
            area_record,
            options,
            reuse_cache,
            current_hashes,
        )
        processed += 1
        manifest = update_checkpoint_manifest(snapshot_dir, manifest, status, options, len(selected_areas))
        if processed % options.checkpoint_every_areas == 0:
            write_json(snapshot_dir / f"checkpoint_batch_{processed:06d}.json", manifest)
            write_fast_progress_report(snapshot_dir, selected_areas, runtime_estimate)

    coverage = write_full_scope_coverage_report(resolved_config, snapshot_dir, inventory_payload, selected_areas)
    progress = write_fast_progress_report(snapshot_dir, selected_areas, runtime_estimate)
    append_run_log(
        snapshot_dir,
        {
            "event": "run_completed",
            "attempted_area_count": attempted,
            "processed_area_count": processed,
            "skipped_area_count": skipped,
            "coverage_summary": coverage.get("summary", {}),
        },
    )
    return {
        "status": "completed" if attempted or skipped else "completed_no_work",
        "snapshot_id": options.snapshot_id,
        "snapshot_dir": str(snapshot_dir),
        "scope": options.scope,
        "selected_area_count": len(selected_areas),
        "attempted_area_count": attempted,
        "processed_area_count": processed,
        "skipped_area_count": skipped,
        "coverage_report_json": str(resolved_config.snapshot_root / "full_scope_topology_coverage_report.json"),
        "coverage_summary": coverage.get("summary", {}),
        "progress_report_json": str(snapshot_dir / "full_scope_fast_progress.json"),
        "progress_summary": progress.get("summary", {}),
        "runtime_estimate": runtime_estimate,
        "phase4_run": False,
        "gnn_training_run": False,
    }


def process_one_area(
    config: Phase39Config,
    snapshot_dir: Path,
    source_inputs: dict[str, Any],
    area_record: dict[str, Any],
    options: FullScopeOptions,
    reuse_cache: dict[str, dict[str, Any]],
    current_hashes: dict[str, str],
) -> dict[str, Any]:
    """Generate production and optional fallback candidates for one area."""

    area_id = str(area_record[AREA_ID_COLUMN])
    safe_area_id = safe_filename(area_id)
    started_at = datetime.now(timezone.utc)
    work_dir = snapshot_dir / "area_work" / safe_area_id
    work_dir.mkdir(parents=True, exist_ok=True)
    append_run_log(snapshot_dir, {"event": "area_started", AREA_ID_COLUMN: area_id, "work_dir": str(work_dir)})
    try:
        if options.reuse_compatible_qa_pass and area_id in reuse_cache:
            area_status = build_reused_area_status(area_record, reuse_cache[area_id], started_at, current_hashes)
            write_area_status(snapshot_dir, safe_area_id, area_status)
            append_run_log(snapshot_dir, {"event": "area_reused_compatible_qa_pass", **area_status})
            return area_status

        production = empty_stage_result("production")
        fallback = empty_stage_result("fallback")
        prepared = prepare_area_routing_and_clusters(config, work_dir / "routing", source_inputs, area_id)
        if options.production_candidates:
            if options.mode == "adaptive_fast":
                production = run_adaptive_production_candidates(config, work_dir, source_inputs, area_id, prepared)
            else:
                production = run_generation_stage(
                    config,
                    work_dir / "production",
                    source_inputs,
                    area_id,
                    generation_stage="production",
                    candidate_types=PRODUCTION_CANDIDATE_FAMILIES,
                    include_reinforcement_profiles=False,
                    reinforcement_only=False,
                    prepared=prepared,
                )
        production_qa_pass_count = int(production["qa_results"].get("qa_pass", pd.Series(dtype=bool)).sum())

        if options.fallback_candidates and production_qa_pass_count == 0:
            if options.mode == "adaptive_fast":
                fallback = run_adaptive_fallback_candidates(config, work_dir, source_inputs, area_id, prepared)
            else:
                fallback = run_generation_stage(
                    config,
                    work_dir / "fallback",
                    source_inputs,
                    area_id,
                    generation_stage="fallback",
                    candidate_types=FALLBACK_CANDIDATE_FAMILIES,
                    include_reinforcement_profiles=True,
                    reinforcement_only=True,
                    prepared=prepared,
                )

        candidates = concat_frames([production["candidates"], fallback["candidates"]])
        nodes = concat_frames([production["nodes"], fallback["nodes"]])
        edges = concat_frames([production["edges"], fallback["edges"]])
        qa_results = concat_frames([production["qa_results"], fallback["qa_results"]])
        status_class = classify_status(area_record, candidates, qa_results, production, fallback)
        area_status = build_area_status(
            area_record,
            status_class,
            candidates,
            qa_results,
            production,
            fallback,
            started_at,
            failure=None,
        )
        area_status["adaptive_stop_reason"] = adaptive_stop_reason(production, fallback, options)
        area_status["config_hash"] = current_hashes["config_hash"]
        area_status["data_hash"] = current_hashes["data_hash"]
        if options.write_partitions:
            write_area_partitions(snapshot_dir, safe_area_id, candidates, nodes, edges, qa_results)
        write_area_status(snapshot_dir, safe_area_id, area_status)
        append_run_log(snapshot_dir, {"event": "area_completed", **area_status})
        return area_status
    except Exception as exc:
        failure = {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        }
        failure_path = snapshot_dir / "area_failures" / f"{safe_area_id}.json"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(failure_path, {AREA_ID_COLUMN: area_id, "failure": failure})
        area_status = build_area_status(
            area_record,
            "generation_failed",
            pd.DataFrame(),
            pd.DataFrame(),
            empty_stage_result("production"),
            empty_stage_result("fallback"),
            started_at,
            failure=failure,
        )
        write_area_status(snapshot_dir, safe_area_id, area_status)
        append_run_log(snapshot_dir, {"event": "area_failed", **area_status})
        return area_status


def run_generation_stage(
    config: Phase39Config,
    stage_dir: Path,
    source_inputs: dict[str, Any],
    area_id: str,
    *,
    generation_stage: str,
    candidate_types: list[str],
    include_reinforcement_profiles: bool,
    reinforcement_only: bool,
    prepared: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run road, clustering, topology, and QA for one area and candidate stage."""

    stage_dir.mkdir(parents=True, exist_ok=True)
    containers = source_inputs["containers"]
    demands = source_inputs["demand_points"]
    if prepared is None:
        prepared = prepare_area_routing_and_clusters(config, stage_dir / "routing", source_inputs, area_id)
    feeder_clusters = prepared["feeder_clusters"]
    route_distance_matrix = prepared["route_distance_matrix"]
    road_report = prepared["road_report"]
    candidates, nodes, edges = build_lv_feeder_topologies(
        config,
        containers,
        demands,
        feeder_clusters,
        route_distance_matrix=route_distance_matrix,
        snapshot_dir=stage_dir,
        selected_area_ids=[area_id],
        include_reinforcement_profiles=include_reinforcement_profiles,
        reinforcement_only=reinforcement_only,
        candidate_types=candidate_types,
    )
    qa_results = build_pandapower_networks(
        config,
        nodes,
        edges,
        demands,
        candidates,
        snapshot_dir=stage_dir,
    )
    candidates = annotate_stage(candidates, generation_stage)
    nodes = annotate_stage(nodes, generation_stage)
    edges = annotate_stage(edges, generation_stage)
    qa_results = annotate_stage(qa_results, generation_stage)
    qa_results["road_fallback_route_count"] = int(road_report.get("fallback_route_count", 0))
    qa_results["road_review_route_count"] = int(road_report.get("review_route_count", 0))
    return {
        "stage": generation_stage,
        "candidates": candidates,
        "nodes": nodes,
        "edges": edges,
        "qa_results": qa_results,
    }


def prepare_area_routing_and_clusters(
    config: Phase39Config,
    stage_dir: Path,
    source_inputs: dict[str, Any],
    area_id: str,
) -> dict[str, Any]:
    """Build road-prior route matrix and feeder clusters once for an area."""

    stage_dir.mkdir(parents=True, exist_ok=True)
    containers = source_inputs["containers"]
    demands = source_inputs["demand_points"]
    road_report = export_road_graph_layers(
        config,
        containers,
        demands,
        snapshot_dir=stage_dir,
        max_areas=1,
        selected_area_ids=[area_id],
    )
    route_distance_matrix = pd.read_parquet(stage_dir / "route_distance_matrix.parquet")
    feeder_clusters = build_feeder_clusters(
        config,
        containers,
        demands,
        route_distance_matrix=route_distance_matrix,
        snapshot_dir=stage_dir,
        selected_area_ids=[area_id],
        max_areas=1,
    )
    return {
        "road_report": road_report,
        "route_distance_matrix": route_distance_matrix,
        "feeder_clusters": feeder_clusters,
    }


def run_adaptive_production_candidates(
    config: Phase39Config,
    work_dir: Path,
    source_inputs: dict[str, Any],
    area_id: str,
    prepared: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Try production candidate families sequentially and stop on first QA pass."""

    stage_results: list[dict[str, pd.DataFrame]] = []
    for index, candidate_type in enumerate(PRODUCTION_CANDIDATE_FAMILIES, start=1):
        result = run_generation_stage(
            config,
            work_dir / "production" / f"{index:02d}_{candidate_type}",
            source_inputs,
            area_id,
            generation_stage="production",
            candidate_types=[candidate_type],
            include_reinforcement_profiles=False,
            reinforcement_only=False,
            prepared=prepared,
        )
        result["qa_results"]["adaptive_candidate_order"] = index
        result["candidates"]["adaptive_candidate_order"] = index
        stage_results.append(result)
        if int(result["qa_results"].get("qa_pass", pd.Series(dtype=bool)).fillna(False).sum()) > 0:
            break
    return {
        "stage": "production",
        "candidates": concat_frames([item["candidates"] for item in stage_results]),
        "nodes": concat_frames([item["nodes"] for item in stage_results]),
        "edges": concat_frames([item["edges"] for item in stage_results]),
        "qa_results": concat_frames([item["qa_results"] for item in stage_results]),
    }


def run_adaptive_fallback_candidates(
    config: Phase39Config,
    work_dir: Path,
    source_inputs: dict[str, Any],
    area_id: str,
    prepared: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Try fallback families sequentially and stop on first technical QA pass."""

    stage_results: list[dict[str, pd.DataFrame]] = []
    for index, candidate_type in enumerate(FALLBACK_CANDIDATE_FAMILIES, start=1):
        result = run_generation_stage(
            config,
            work_dir / "fallback" / f"{index:02d}_{candidate_type}",
            source_inputs,
            area_id,
            generation_stage="fallback",
            candidate_types=[candidate_type],
            include_reinforcement_profiles=True,
            reinforcement_only=True,
            prepared=prepared,
        )
        result["qa_results"]["adaptive_fallback_order"] = index
        result["candidates"]["adaptive_fallback_order"] = index
        stage_results.append(result)
        if int(result["qa_results"].get("qa_pass", pd.Series(dtype=bool)).fillna(False).sum()) > 0:
            break
    return {
        "stage": "fallback",
        "candidates": concat_frames([item["candidates"] for item in stage_results]),
        "nodes": concat_frames([item["nodes"] for item in stage_results]),
        "edges": concat_frames([item["edges"] for item in stage_results]),
        "qa_results": concat_frames([item["qa_results"] for item in stage_results]),
    }


def classify_status(
    area_record: dict[str, Any],
    candidates: pd.DataFrame,
    qa_results: pd.DataFrame,
    production: dict[str, pd.DataFrame],
    fallback: dict[str, pd.DataFrame],
) -> str:
    if qa_results.empty and candidates.empty:
        return "generation_failed"
    production_qa = production["qa_results"]
    production_pass = production_qa[production_qa.get("qa_pass", pd.Series(dtype=bool)).fillna(False)]
    if not production_pass.empty:
        if bool(area_record.get("central_dense_flag")) or bool(area_record.get("review_required")):
            return "production_ready_with_caveats"
        return "production_ready"
    fallback_qa = fallback["qa_results"]
    fallback_pass = fallback_qa[fallback_qa.get("qa_pass", pd.Series(dtype=bool)).fillna(False)]
    if fallback_pass.empty:
        return "review_required" if not candidates.empty else "generation_failed"
    fallback_candidates = fallback["candidates"]
    passed = fallback_pass.merge(
        fallback_candidates[["topology_candidate_id", "candidate_type", "reinforcement_strategy"]]
        if not fallback_candidates.empty
        else pd.DataFrame(columns=["topology_candidate_id", "candidate_type", "reinforcement_strategy"]),
        on="topology_candidate_id",
        how="left",
    )
    candidate_types = set(passed.get("candidate_type", pd.Series(dtype=object)).dropna().astype(str).tolist())
    if candidate_types == {"central_dense_review_only"}:
        return "review_required"
    if candidate_types == {"reinforcement_stress_only"}:
        return "stress_only"
    if candidate_types and candidate_types.issubset({"reinforcement_stress_only", "central_dense_review_only"}):
        return "reinforcement_only"
    return "fallback_representative_ready"


def build_area_status(
    area_record: dict[str, Any],
    status_class: str,
    candidates: pd.DataFrame,
    qa_results: pd.DataFrame,
    production: dict[str, pd.DataFrame],
    fallback: dict[str, pd.DataFrame],
    started_at: datetime,
    failure: dict[str, Any] | None,
) -> dict[str, Any]:
    finished_at = datetime.now(timezone.utc)
    qa_pass = int(qa_results.get("qa_pass", pd.Series(dtype=bool)).fillna(False).sum()) if not qa_results.empty else 0
    production_pass = (
        int(production["qa_results"].get("qa_pass", pd.Series(dtype=bool)).fillna(False).sum())
        if not production["qa_results"].empty
        else 0
    )
    fallback_pass = (
        int(fallback["qa_results"].get("qa_pass", pd.Series(dtype=bool)).fillna(False).sum())
        if not fallback["qa_results"].empty
        else 0
    )
    failures = []
    if not qa_results.empty and "failure_reason" in qa_results.columns:
        failures = sorted(
            {
                str(value)
                for value in qa_results["failure_reason"].dropna().astype(str).tolist()
                if value and value != "nan" and value != "none"
            }
        )
    return {
        AREA_ID_COLUMN: str(area_record[AREA_ID_COLUMN]),
        "status_class": status_class,
        "area_completed": True,
        "candidate_count": int(len(candidates)),
        "production_candidate_count": int(len(production["candidates"])),
        "fallback_candidate_count": int(len(fallback["candidates"])),
        "qa_candidate_count": int(len(qa_results)),
        "qa_pass_candidate_count": qa_pass,
        "qa_fail_candidate_count": max(0, int(len(qa_results)) - qa_pass),
        "production_qa_pass_candidate_count": production_pass,
        "fallback_qa_pass_candidate_count": fallback_pass,
        "candidate_types": sorted(candidates.get("candidate_type", pd.Series(dtype=object)).dropna().astype(str).unique().tolist())
        if not candidates.empty
        else [],
        "failure_reasons": failures,
        "public_ev_count": int(area_record.get("public_ev_count", 0) or 0),
        "depot_count": int(area_record.get("depot_count", 0) or 0),
        "central_dense_flag": bool(area_record.get("central_dense_flag", False)),
        "selected_scope_bucket": str(area_record.get("selected_scope_bucket", "")),
        "production_label_allowed": status_class in {"production_ready", "production_ready_with_caveats"},
        "fallback_representative_ready": status_class == "fallback_representative_ready",
        "stress_or_reinforcement_only": status_class in {"reinforcement_only", "stress_only"},
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "runtime_seconds": round((finished_at - started_at).total_seconds(), 3),
        "reused_compatible_qa_pass": False,
        "reuse_source_snapshot_id": "",
        "reuse_source_topology_candidate_id": "",
        "failure": failure,
    }


def build_reused_area_status(
    area_record: dict[str, Any],
    reuse_record: dict[str, Any],
    started_at: datetime,
    current_hashes: dict[str, str],
) -> dict[str, Any]:
    finished_at = datetime.now(timezone.utc)
    status_class = "production_ready_with_caveats" if bool(area_record.get("central_dense_flag")) else "production_ready"
    return {
        AREA_ID_COLUMN: str(area_record[AREA_ID_COLUMN]),
        "status_class": status_class,
        "area_completed": True,
        "candidate_count": 0,
        "production_candidate_count": 0,
        "fallback_candidate_count": 0,
        "qa_candidate_count": 0,
        "qa_pass_candidate_count": 1,
        "qa_fail_candidate_count": 0,
        "production_qa_pass_candidate_count": 1,
        "fallback_qa_pass_candidate_count": 0,
        "candidate_types": [str(reuse_record.get("candidate_type", "reused_compatible_qa_pass"))],
        "failure_reasons": [],
        "public_ev_count": int(area_record.get("public_ev_count", 0) or 0),
        "depot_count": int(area_record.get("depot_count", 0) or 0),
        "central_dense_flag": bool(area_record.get("central_dense_flag", False)),
        "selected_scope_bucket": str(area_record.get("selected_scope_bucket", "")),
        "production_label_allowed": True,
        "fallback_representative_ready": False,
        "stress_or_reinforcement_only": False,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "runtime_seconds": round((finished_at - started_at).total_seconds(), 3),
        "reused_compatible_qa_pass": True,
        "reuse_source_snapshot_id": str(reuse_record.get("source_snapshot_id", "")),
        "reuse_source_topology_candidate_id": str(reuse_record.get("topology_candidate_id", "")),
        "adaptive_stop_reason": "reused_compatible_previous_qa_pass",
        "config_hash": current_hashes["config_hash"],
        "data_hash": current_hashes["data_hash"],
        "failure": None,
    }


def adaptive_stop_reason(
    production: dict[str, pd.DataFrame],
    fallback: dict[str, pd.DataFrame],
    options: FullScopeOptions,
) -> str:
    if options.mode != "adaptive_fast":
        return "full_matrix_mode"
    production_qa = production["qa_results"]
    if not production_qa.empty and int(production_qa.get("qa_pass", pd.Series(dtype=bool)).fillna(False).sum()) > 0:
        passed = production_qa[production_qa["qa_pass"].fillna(False)]
        candidate_id = str(passed.iloc[0].get("topology_candidate_id", ""))
        return f"production_pass:{candidate_id}"
    fallback_qa = fallback["qa_results"]
    if not fallback_qa.empty:
        return "all_production_failed_fallback_attempted"
    return "all_production_failed_no_fallback"


def write_area_partitions(
    snapshot_dir: Path,
    safe_area_id: str,
    candidates: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    qa_results: pd.DataFrame,
) -> None:
    part_map = {
        "candidate_parts": candidates,
        "electrical_nodes_parts": nodes,
        "electrical_edges_parts": edges,
        "qa_parts": qa_results,
    }
    for folder, frame in part_map.items():
        target = snapshot_dir / folder / f"{safe_area_id}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(target)


def write_area_status(snapshot_dir: Path, safe_area_id: str, status: dict[str, Any]) -> None:
    target = snapshot_dir / "area_status_parts" / f"{safe_area_id}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    flat_status = dict(status)
    flat_status["candidate_types_json"] = json.dumps(flat_status.pop("candidate_types", []), sort_keys=True)
    flat_status["failure_reasons_json"] = json.dumps(flat_status.pop("failure_reasons", []), sort_keys=True)
    flat_status["failure_json"] = json.dumps(flat_status.pop("failure", None), sort_keys=True)
    pd.DataFrame([flat_status]).to_parquet(target)


def write_area_inventory_parquet(snapshot_dir: Path, inventory: dict[str, Any], selected_areas: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    selected = {str(area[AREA_ID_COLUMN]) for area in selected_areas}
    for area in inventory["areas"]:
        if str(area[AREA_ID_COLUMN]) not in selected:
            continue
        row = {key: value for key, value in area.items() if not isinstance(value, (dict, list))}
        row["scope_buckets_json"] = json.dumps(area.get("scope_buckets", []), sort_keys=True)
        row["redaction_missing_data_flags_json"] = json.dumps(
            area.get("redaction_missing_data_flags", []), sort_keys=True
        )
        row["previous_qa_history_json"] = json.dumps(area.get("previous_qa_history", {}), sort_keys=True)
        rows.append(row)
    pd.DataFrame(rows).to_parquet(snapshot_dir / "area_inventory.parquet")


def write_full_scope_coverage_report(
    config: Phase39Config,
    snapshot_dir: Path,
    inventory: dict[str, Any],
    selected_areas: list[dict[str, Any]],
) -> dict[str, Any]:
    statuses = read_part_frames(snapshot_dir / "area_status_parts")
    candidates = read_part_frames(snapshot_dir / "candidate_parts")
    qa_results = read_part_frames(snapshot_dir / "qa_parts")
    selected_area_ids = {str(area[AREA_ID_COLUMN]) for area in selected_areas}
    if not statuses.empty and AREA_ID_COLUMN in statuses.columns:
        statuses = statuses[statuses[AREA_ID_COLUMN].astype(str).isin(selected_area_ids)].copy()
    if not candidates.empty and AREA_ID_COLUMN in candidates.columns:
        candidates = candidates[candidates[AREA_ID_COLUMN].astype(str).isin(selected_area_ids)].copy()
    if not qa_results.empty and AREA_ID_COLUMN in qa_results.columns:
        qa_results = qa_results[qa_results[AREA_ID_COLUMN].astype(str).isin(selected_area_ids)].copy()
    status_by_area = {}
    if not statuses.empty and AREA_ID_COLUMN in statuses.columns:
        status_by_area = {str(row[AREA_ID_COLUMN]): row for row in statuses.to_dict(orient="records")}
    missing_status_area_ids = sorted(selected_area_ids.difference(status_by_area))
    qa_with_candidates = qa_results
    if not qa_results.empty and not candidates.empty and "topology_candidate_id" in qa_results.columns:
        candidate_cols = [
            col
            for col in [
                "topology_candidate_id",
                "candidate_type",
                "production_label_allowed",
                "stress_label_allowed",
                "reinforcement_study",
            ]
            if col in candidates.columns
        ]
        qa_with_candidates = qa_results.merge(candidates[candidate_cols], on="topology_candidate_id", how="left")

    public_ev_area_ids = {
        str(area[AREA_ID_COLUMN]) for area in selected_areas if int(area.get("public_ev_count", 0) or 0) > 0
    }
    high_ev_area_ids = {
        str(area[AREA_ID_COLUMN]) for area in selected_areas if "high_ev_reinforcement_areas" in area.get("scope_buckets", [])
    }
    central_area_ids = {
        str(area[AREA_ID_COLUMN]) for area in selected_areas if bool(area.get("central_dense_flag", False))
    }
    qa_pass = qa_with_candidates[
        qa_with_candidates.get("qa_pass", pd.Series(dtype=bool)).fillna(False)
    ] if not qa_with_candidates.empty else pd.DataFrame()
    status_counts = (
        statuses["status_class"].value_counts(dropna=False).to_dict()
        if not statuses.empty and "status_class" in statuses.columns
        else {}
    )
    candidate_total = int(statuses.get("candidate_count", pd.Series(dtype=int)).fillna(0).sum()) if not statuses.empty else 0
    production_candidate_total = (
        int(statuses.get("production_candidate_count", pd.Series(dtype=int)).fillna(0).sum()) if not statuses.empty else 0
    )
    fallback_candidate_total = (
        int(statuses.get("fallback_candidate_count", pd.Series(dtype=int)).fillna(0).sum()) if not statuses.empty else 0
    )
    runtime_seconds_total = (
        float(statuses.get("runtime_seconds", pd.Series(dtype=float)).fillna(0).sum()) if not statuses.empty else 0.0
    )
    top_failure_reasons = failure_reason_counts(statuses, qa_with_candidates)
    summary = {
        "total_areas_selected": len(selected_areas),
        "total_areas_attempted": int(len(statuses)),
        "areas_with_status_record": int(len(status_by_area)),
        "areas_missing_status_record": int(len(missing_status_area_ids)),
        "areas_with_at_least_one_generated_candidate": int((statuses.get("candidate_count", pd.Series(dtype=int)) > 0).sum())
        if not statuses.empty
        else 0,
        "areas_with_at_least_one_production_qa_pass_candidate": int(
            (statuses.get("production_qa_pass_candidate_count", pd.Series(dtype=int)) > 0).sum()
        )
        if not statuses.empty
        else 0,
        "production_ready_area_count": int(status_counts.get("production_ready", 0))
        + int(status_counts.get("production_ready_with_caveats", 0)),
        "areas_with_fallback_representative_candidate": int(status_counts.get("fallback_representative_ready", 0)),
        "areas_with_reinforcement_only_candidate": int(status_counts.get("reinforcement_only", 0)),
        "areas_with_stress_only_candidate": int(status_counts.get("stress_only", 0)),
        "areas_review_required_only": int(status_counts.get("review_required", 0)),
        "areas_failed_due_to_code_or_data": int(status_counts.get("generation_failed", 0)),
        "total_candidates_generated": candidate_total,
        "total_production_candidates_tried": production_candidate_total,
        "total_fallback_candidates_generated": fallback_candidate_total,
        "average_production_candidates_tried_per_area": round(production_candidate_total / len(statuses), 3)
        if len(statuses)
        else 0.0,
        "average_total_candidates_generated_per_area": round(candidate_total / len(statuses), 3) if len(statuses) else 0.0,
        "total_runtime_seconds": round(runtime_seconds_total, 3),
        "total_runtime_hours": round(runtime_seconds_total / 3600, 3),
        "disk_used_gb": round(folder_size_bytes(snapshot_dir) / (1024**3), 3),
        "qa_pass_candidate_count": int(len(qa_pass)),
        "qa_pass_candidate_count_by_candidate_type": qa_pass.get("candidate_type", pd.Series(dtype=object))
        .fillna("unknown")
        .astype(str)
        .value_counts()
        .to_dict()
        if not qa_pass.empty
        else {},
        "public_ev_bearing_qa_pass_area_count": int(
            len(set(qa_pass.get(AREA_ID_COLUMN, pd.Series(dtype=object)).astype(str)).intersection(public_ev_area_ids))
        )
        if not qa_pass.empty
        else 0,
        "high_ev_area_status_counts": status_counts_for_area_set(statuses, high_ev_area_ids),
        "central_dense_area_status_counts": status_counts_for_area_set(statuses, central_area_ids),
        "top_failure_reasons": top_failure_reasons,
        "partial_run": len(status_by_area) < len(selected_areas),
    }
    report = {
        "artifact": "phase39_full_scope_topology_coverage_report",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase3_9_snapshot_id": snapshot_dir.name.removeprefix("snapshot="),
        "snapshot_dir": str(snapshot_dir),
        "truth_statement": (
            "Coverage is a legacy seed/bootstrap stage with explicit QA/caveats; "
            "final topology geometry is the service-enriched PyLoVo-backed Fix1 output, not hidden UKPN LV cable truth."
        ),
        "summary": summary,
        "status_class_counts": status_counts,
        "missing_status_area_ids": missing_status_area_ids[:500],
        "missing_status_area_ids_truncated": len(missing_status_area_ids) > 500,
    }
    json_path = config.snapshot_root / "full_scope_topology_coverage_report.json"
    md_path = config.snapshot_root / "full_scope_topology_coverage_report.md"
    write_json(json_path, report)
    rendered_markdown = render_coverage_markdown(report)
    md_path.write_text(rendered_markdown, encoding="utf-8")
    write_json(snapshot_dir / "coverage_report.json", report)
    (snapshot_dir / "coverage_report.md").write_text(rendered_markdown, encoding="utf-8")
    return report


def render_coverage_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Phase 3.9 Full-Scope Topology Coverage Report",
        "",
        f"Snapshot: `{report['phase3_9_snapshot_id']}`",
        "",
        report["truth_statement"],
        "",
        "## Summary",
        "",
        f"- Areas selected: `{summary['total_areas_selected']}`",
        f"- Areas attempted: `{summary['total_areas_attempted']}`",
        f"- Areas with status record: `{summary['areas_with_status_record']}`",
        f"- Areas missing status record: `{summary['areas_missing_status_record']}`",
        f"- Areas with generated candidates: `{summary['areas_with_at_least_one_generated_candidate']}`",
        f"- Production-ready areas: `{summary['production_ready_area_count']}`",
        f"- Areas with production QA-pass candidate: `{summary['areas_with_at_least_one_production_qa_pass_candidate']}`",
        f"- Areas with fallback representative candidate: `{summary['areas_with_fallback_representative_candidate']}`",
        f"- Areas reinforcement-only: `{summary['areas_with_reinforcement_only_candidate']}`",
        f"- Areas stress-only: `{summary['areas_with_stress_only_candidate']}`",
        f"- Areas review-required only: `{summary['areas_review_required_only']}`",
        f"- Areas failed due to code/data: `{summary['areas_failed_due_to_code_or_data']}`",
        f"- QA-pass candidates: `{summary['qa_pass_candidate_count']}`",
        f"- Average production candidates tried per area: `{summary['average_production_candidates_tried_per_area']}`",
        f"- Average total candidates generated per area: `{summary['average_total_candidates_generated_per_area']}`",
        f"- Total runtime hours: `{summary['total_runtime_hours']}`",
        f"- Disk used GB: `{summary['disk_used_gb']}`",
        f"- Partial run: `{summary['partial_run']}`",
        "",
        "## QA-Pass Candidate Types",
        "",
        "| Candidate type | QA-pass count |",
        "|---|---:|",
    ]
    for candidate_type, count in summary["qa_pass_candidate_count_by_candidate_type"].items():
        lines.append(f"| `{candidate_type}` | {count} |")
    lines.extend(["", "## Top Failure Reasons", "", "| Failure reason | Count |", "|---|---:|"])
    for reason, count in summary["top_failure_reasons"]:
        lines.append(f"| `{reason}` | {count} |")
    lines.append("")
    return "\n".join(lines)


def write_fast_progress_report(
    snapshot_dir: Path,
    selected_areas: list[dict[str, Any]],
    runtime_estimate: dict[str, Any],
) -> dict[str, Any]:
    statuses = read_part_frames(snapshot_dir / "area_status_parts")
    qa_results = read_part_frames(snapshot_dir / "qa_parts")
    selected_area_ids = {str(area[AREA_ID_COLUMN]) for area in selected_areas}
    if not statuses.empty and AREA_ID_COLUMN in statuses.columns:
        statuses = statuses[statuses[AREA_ID_COLUMN].astype(str).isin(selected_area_ids)].copy()
    if not qa_results.empty and AREA_ID_COLUMN in qa_results.columns:
        qa_results = qa_results[qa_results[AREA_ID_COLUMN].astype(str).isin(selected_area_ids)].copy()
    completed = int(len(statuses))
    passing = int((statuses.get("qa_pass_candidate_count", pd.Series(dtype=int)) > 0).sum()) if not statuses.empty else 0
    failing = int((statuses.get("qa_pass_candidate_count", pd.Series(dtype=int)) == 0).sum()) if not statuses.empty else 0
    candidate_total = int(statuses.get("candidate_count", pd.Series(dtype=int)).sum()) if not statuses.empty else 0
    if "production_candidate_count" in statuses.columns:
        production_candidate_total = int(statuses["production_candidate_count"].fillna(0).sum())
    elif not statuses.empty and "candidate_count" in statuses.columns:
        production_candidate_total = int(statuses["candidate_count"].fillna(0).clip(upper=len(PRODUCTION_CANDIDATE_FAMILIES)).sum())
    else:
        production_candidate_total = 0
    fallback_candidate_total = int(statuses.get("fallback_candidate_count", pd.Series(dtype=int)).sum()) if not statuses.empty else 0
    runtime_total = float(statuses.get("runtime_seconds", pd.Series(dtype=float)).sum()) if not statuses.empty else 0.0
    average_candidates = round(production_candidate_total / completed, 3) if completed else 0.0
    average_total_candidates = round(candidate_total / completed, 3) if completed else 0.0
    throughput = completed / runtime_total if runtime_total > 0 else 0.0
    remaining = max(0, len(selected_areas) - completed)
    estimated_remaining_hours = round((remaining / throughput) / 3600, 2) if throughput > 0 else None
    disk_used_gb = round(folder_size_bytes(snapshot_dir) / (1024**3), 3)
    report = {
        "artifact": "phase39_full_scope_fast_progress",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_id": snapshot_dir.name.removeprefix("snapshot="),
        "summary": {
            "selected_area_count": len(selected_areas),
            "completed_areas": completed,
            "remaining_areas": remaining,
            "passing_areas": passing,
            "failing_areas": failing,
            "average_candidates_tried_per_area": average_candidates,
            "average_production_candidates_tried_per_area": average_candidates,
            "average_total_candidates_generated_per_area": average_total_candidates,
            "total_production_candidates_tried": production_candidate_total,
            "total_fallback_candidates_generated": fallback_candidate_total,
            "measured_seconds_per_area": round(runtime_total / completed, 3) if completed else None,
            "estimated_remaining_runtime_hours": estimated_remaining_hours,
            "top_failure_reasons": failure_reason_counts(statuses, qa_results),
            "disk_used_gb": disk_used_gb,
            "runtime_estimate_initial": runtime_estimate,
        },
    }
    write_json(snapshot_dir / "full_scope_fast_progress.json", report)
    (snapshot_dir / "full_scope_fast_progress.md").write_text(render_fast_progress_markdown(report), encoding="utf-8")
    return report


def render_fast_progress_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Phase 3.9 Full-Scope Fast Progress",
        "",
        f"Snapshot: `{report['snapshot_id']}`",
        "",
        f"- Completed areas: `{summary['completed_areas']}` / `{summary['selected_area_count']}`",
        f"- Passing areas: `{summary['passing_areas']}`",
        f"- Failing areas: `{summary['failing_areas']}`",
        f"- Average production candidates tried per area: `{summary['average_production_candidates_tried_per_area']}`",
        f"- Average total candidates generated per area: `{summary['average_total_candidates_generated_per_area']}`",
        f"- Fallback candidates generated: `{summary['total_fallback_candidates_generated']}`",
        f"- Measured seconds per area: `{summary['measured_seconds_per_area']}`",
        f"- Estimated remaining runtime hours: `{summary['estimated_remaining_runtime_hours']}`",
        f"- Disk used so far GB: `{summary['disk_used_gb']}`",
        "",
        "## Top Failure Reasons",
        "",
        "| Failure reason | Count |",
        "|---|---:|",
    ]
    for reason, count in summary["top_failure_reasons"]:
        lines.append(f"| `{reason}` | {count} |")
    lines.append("")
    return "\n".join(lines)


def folder_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def prepare_snapshot_dirs(snapshot_dir: Path, options: FullScopeOptions) -> None:
    if snapshot_dir.exists() and not options.resume:
        status_parts = snapshot_dir / "area_status_parts"
        if status_parts.exists() and any(status_parts.glob("*.parquet")):
            raise RuntimeError(f"Snapshot {snapshot_dir} already has area status parts. Use --resume.")
    for folder in [
        "",
        "candidate_parts",
        "electrical_nodes_parts",
        "electrical_edges_parts",
        "qa_parts",
        "area_status_parts",
        "area_failures",
        "area_work",
        "pandapower_nets",
    ]:
        (snapshot_dir / folder).mkdir(parents=True, exist_ok=True)
