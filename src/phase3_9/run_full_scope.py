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
