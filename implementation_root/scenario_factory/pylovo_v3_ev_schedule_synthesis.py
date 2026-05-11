"""PyLoVo v3 public EV schedule synthesis and expanded PF labels.

The factory uses UKPN secondary feeding polygons as the assignment authority,
Dundee public charging sessions as a behavioural prior, and pandapower runpp as
the AC-PF solver. It does not infer hidden UKPN LV cable truth from PyLoVo
geometry; PyLoVo remains representative synthetic LV topology.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandapower as pp
import pyarrow.parquet as pq
from shapely.geometry import Point


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
SOLVER_ROOT = IMPLEMENTATION_ROOT / "solver"
SCENARIO_FACTORY_ROOT = IMPLEMENTATION_ROOT / "scenario_factory"
V3_SNAPSHOT_ID = "phase39_pylovo_v3_topology_ready_020"
V3_ROOT = PHASE39_ROOT / f"snapshot={V3_SNAPSHOT_ID}"
PROMPT3_OUTPUT_ROOT = SOLVER_ROOT / "snapshot=pylovo_v3_pf_labels_020"
OUTPUT_SNAPSHOT_ID = "pylovo_v3_ev_schedules_020"
OUTPUT_ROOT = SCENARIO_FACTORY_ROOT / f"snapshot={OUTPUT_SNAPSHOT_ID}"
VISUAL_ROOT = OUTPUT_ROOT / "visual_qa"
EXPANDED_LABEL_SNAPSHOT_ID = "pylovo_v3_pf_labels_020_expanded"
EXPANDED_LABEL_ROOT = SOLVER_ROOT / f"snapshot={EXPANDED_LABEL_SNAPSHOT_ID}"
RUN_LOG_ROOT = OUTPUT_ROOT / "run_logs"
CHECKPOINT_ROOT = OUTPUT_ROOT / "checkpoints"
CACHE_ROOT = OUTPUT_ROOT / "cache"
REPORTS_ROOT = IMPLEMENTATION_ROOT / "reports"

VALID_SELECTION_JSON = PHASE39_ROOT / "pylovo_v3_valid_case_selection.json"
VALID_SELECTION_PARQUET = PHASE39_ROOT / "pylovo_v3_valid_case_selection.parquet"
CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v3_violation_classification.json"
POLYGON_PATH = IMPLEMENTATION_ROOT / "dashboard" / "phase39_pylovo_v2_comparison" / "topology_layers" / "ukpn_secondary_feeding_area_polygons.parquet"
PUBLIC_EV_ASSIGNMENT_PATH = V3_ROOT / "corrected_public_ev_assignment.parquet"
DUNDEE_SESSIONS_ROOT = IMPLEMENTATION_ROOT / "canonical" / "dundee" / "dundee.sessions" / "snapshot=20260423T082255Z"

EV_ASSIGNMENT_PARQUET = OUTPUT_ROOT / "ev_assignment_table.parquet"
STATION_PROFILES_PARQUET = OUTPUT_ROOT / "ev_station_profiles.parquet"
BUS_INJECTIONS_PARQUET = OUTPUT_ROOT / "ev_bus_injections.parquet"
SCENARIO_MANIFEST_PARQUET = OUTPUT_ROOT / "scenario_manifest.parquet"
SCENARIO_REPORT_JSON = OUTPUT_ROOT / "scenario_generation_report.json"
SCENARIO_REPORT_MD = OUTPUT_ROOT / "scenario_generation_report.md"

LABELS_PARQUET = EXPANDED_LABEL_ROOT / "labels.parquet"
PER_STEP_PARQUET = EXPANDED_LABEL_ROOT / "per_step_summary.parquet"
CRITICAL_EVENTS_PARQUET = EXPANDED_LABEL_ROOT / "critical_events.parquet"
PF_REPORT_JSON = EXPANDED_LABEL_ROOT / "pf_label_factory_report.json"
PF_REPORT_MD = EXPANDED_LABEL_ROOT / "pf_label_factory_report.md"
VISUAL_GATE_REPORT_JSON = EXPANDED_LABEL_ROOT / "expanded_label_visual_gate_report.json"
VISUAL_GATE_REPORT_MD = EXPANDED_LABEL_ROOT / "expanded_label_visual_gate_report.md"
DEFAULT_LOG_FILE = RUN_LOG_ROOT / "pylovo_v3_ev_synthesis_latest.log"

SCENARIO_MANIFEST_PARTIAL = CHECKPOINT_ROOT / "scenario_manifest_partial.parquet"
STATION_PROFILES_PARTIAL = CHECKPOINT_ROOT / "ev_station_profiles_partial.parquet"
BUS_INJECTIONS_PARTIAL = CHECKPOINT_ROOT / "ev_bus_injections_partial.parquet"
LABELS_PARTIAL = EXPANDED_LABEL_ROOT / "labels_partial.parquet"
PER_STEP_PARTIAL = EXPANDED_LABEL_ROOT / "per_step_partial.parquet"
CRITICAL_EVENTS_PARTIAL = EXPANDED_LABEL_ROOT / "critical_events_partial.parquet"
COMPLETED_SCENARIOS_JSON = EXPANDED_LABEL_ROOT / "completed_scenarios.json"
BOUNDARY_COMPLETED_SCENARIOS_JSON = EXPANDED_LABEL_ROOT / "boundary_completed_scenarios.json"
RUN_STATE_JSON = EXPANDED_LABEL_ROOT / "run_state.json"
TIMING_STATS_JSON = EXPANDED_LABEL_ROOT / "timing_stats.json"
PROGRESS_STATUS_JSON = EXPANDED_LABEL_ROOT / "progress_status.json"
RUNTIME_ESTIMATE_JSON = EXPANDED_LABEL_ROOT / "runtime_estimate.json"
RUNTIME_ESTIMATE_MD = EXPANDED_LABEL_ROOT / "runtime_estimate.md"
RUNTIME_PATCH_REPORT_JSON = REPORTS_ROOT / "pylovo_v3_ev_synthesis_runtime_patch.json"
RUNTIME_PATCH_REPORT_MD = REPORTS_ROOT / "pylovo_v3_ev_synthesis_runtime_patch.md"
DUNDEE_CLEAN_CACHE = CACHE_ROOT / "dundee_clean_sessions.parquet"

TIMESTEPS = 48
DELTA_T_HOURS = 0.5
POWER_FACTOR = 0.95
WARNING_ASSIGNMENT_DISTANCE_M = 250.0
HARD_ASSIGNMENT_DISTANCE_M = 500.0
BOUNDARY_TARGETS = [0.25, 0.50, 0.75, 1.00, 1.25]
BOUNDARY_TOLERANCE_FOR_REPORT = 0.15
RANDOM_SEED = 390020

SCENARIO_FAMILIES = [
    "base_no_ev",
    "current_public_ev_proxy",
    "low_public_ev",
    "medium_public_ev",
    "high_public_ev",
    "evening_peak_cluster",
    "rapid_charger_cluster",
    "boundary_near_limit_search",
]

INITIAL_SCENARIO_FAMILIES = [
    "base_no_ev",
    "current_public_ev_proxy",
    "low_public_ev",
    "medium_public_ev",
    "high_public_ev",
    "evening_peak_cluster",
    "rapid_charger_cluster",
]

BASE_MULTIPLIERS = {
    "base_no_ev": 0.78,
    "current_public_ev_proxy": 1.00,
    "low_public_ev": 0.95,
    "medium_public_ev": 1.00,
    "high_public_ev": 1.05,
    "evening_peak_cluster": 1.16,
    "rapid_charger_cluster": 1.02,
    "boundary_near_limit_search": 1.00,
}

SESSION_COUNT_BY_FAMILY = {
    "base_no_ev": 0,
    "current_public_ev_proxy": 1,
    "low_public_ev": 1,
    "medium_public_ev": 2,
    "high_public_ev": 4,
    "evening_peak_cluster": 3,
    "rapid_charger_cluster": 3,
}

BLOCKED_CLASSES = {
    "quarantined_connector_artifact",
    "topology_only_no_load",
    "no_load_review_only",
    "invalid_unusable",
    "infeasible_or_nonconverged",
    "valid_repaired_connector",
}


@dataclass
class RunConfig:
    resume: bool
    force: bool
    estimate_only: bool
    dry_run: bool
    checkpoint_every: int
    progress_every: int
    skip_existing_visuals: bool
    skip_boundary: bool
    boundary_targets: list[float]
    boundary_iterations: int
    max_boundary_areas: int | None
    max_dundee_sessions: int | None
    max_ev_stations_per_area: int | None
    workers: int
    timeout_minutes: float | None
    log_file: Path
    run_id: str


class RunLogger:
    def __init__(self, log_file: Path) -> None:
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(message, flush=True)
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def main() -> None:
    config = parse_args()
    ensure_runtime_dirs()
    logger = RunLogger(config.log_file)
    logger.log(f"[run] run_id={config.run_id} resume={config.resume} force={config.force}")
    if config.estimate_only:
        estimate = run_estimate_only(config, logger)
        write_runtime_patch_report("estimate-only", config, estimate=estimate)
        return
    if config.dry_run:
        dry_run = run_dry_run(config, logger)
        write_runtime_patch_report("dry-run", config, dry_run=dry_run)
        return
    run_pipeline(config, logger)


def parse_args(argv: list[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(description="PyLoVo v3 public EV schedule synthesis and expanded PF labels.")
    parser.add_argument("--resume", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--force", default=False, action="store_true")
    parser.add_argument("--estimate-only", default=False, action="store_true")
    parser.add_argument("--dry-run", default=False, action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--skip-existing-visuals", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip-boundary", default=False, action="store_true")
    parser.add_argument("--boundary-targets", default="0.25,0.50,0.75,1.00,1.25")
    parser.add_argument("--boundary-iterations", type=int, default=10)
    parser.add_argument("--max-boundary-areas", type=int, default=None)
    parser.add_argument("--max-dundee-sessions", type=int, default=None)
    parser.add_argument("--max-ev-stations-per-area", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-minutes", type=float, default=None)
    parser.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args(argv)
    targets = parse_boundary_targets(args.boundary_targets)
    return RunConfig(
        resume=bool(args.resume),
        force=bool(args.force),
        estimate_only=bool(args.estimate_only),
        dry_run=bool(args.dry_run),
        checkpoint_every=max(1, int(args.checkpoint_every)),
        progress_every=max(1, int(args.progress_every)),
        skip_existing_visuals=bool(args.skip_existing_visuals),
        skip_boundary=bool(args.skip_boundary),
        boundary_targets=targets,
        boundary_iterations=max(1, int(args.boundary_iterations)),
        max_boundary_areas=args.max_boundary_areas,
        max_dundee_sessions=args.max_dundee_sessions,
        max_ev_stations_per_area=args.max_ev_stations_per_area,
        workers=max(1, int(args.workers)),
        timeout_minutes=args.timeout_minutes,
        log_file=Path(args.log_file),
        run_id=str(args.run_id),
    )


def run_pipeline(config: RunConfig, logger: RunLogger) -> None:
    start_time = time.time()
    require_inputs()
    pf3 = import_prompt3_pf_factory()
    thresholds = pf3.load_thresholds()
    prior_visual = validate_prompt3_visual_qa()
    selection, classification, nodes, edges, candidates, demands, polygons, public_ev, prompt3_labels = load_core_inputs()

    ev_assignment = load_or_build_ev_assignment(config, logger, public_ev, selection, nodes, polygons)
    visual_report, visual_audit = load_or_run_visual_qa(config, logger, selection, nodes, edges, polygons, ev_assignment, prompt3_labels)
    eligible = eligible_cases(selection, visual_audit)

    dundee_prior: pd.DataFrame | None = None
    dundee_report: dict[str, Any] = {}
    if scenario_inputs_complete(config):
        scenario_manifest, station_profiles, bus_injections = load_scenario_outputs(config, logger)
        dundee_report = load_dundee_report_from_existing()
    else:
        dundee_prior, dundee_report = load_dundee_prior(config.max_dundee_sessions, config=config, logger=logger)
        if config.max_ev_stations_per_area is not None:
            ev_assignment = cap_ev_stations_per_area(ev_assignment, config.max_ev_stations_per_area, logger)
        scenario_manifest, station_profiles, bus_injections = generate_initial_scenarios(
            eligible=eligible,
            ev_assignment=ev_assignment,
            dundee_prior=dundee_prior,
        )
        checkpoint_scenario_artifacts(scenario_manifest, station_profiles, bus_injections, logger, final=False)

    profiles = pf3.build_time_profiles()
    pf3.configure_v3_environment()
    pandapower_builder = importlib.import_module("src.phase3_9.pylovo_to_pandapower")
    contexts = build_pf_contexts(eligible, candidates, nodes, edges, demands, pandapower_builder, pf3)

    labels, per_step_rows, critical_events, completed = load_label_checkpoints(config, logger)
    scenario_manifest, labels, per_step_rows, critical_events, completed = run_initial_pf_loop(
        config=config,
        logger=logger,
        pf3=pf3,
        contexts=contexts,
        scenario_manifest=scenario_manifest,
        bus_injections=bus_injections,
        profiles=profiles,
        thresholds=thresholds,
        labels=labels,
        per_step_rows=per_step_rows,
        critical_events=critical_events,
        completed=completed,
        start_time=start_time,
    )

    if not config.skip_boundary:
        if dundee_prior is None and not scenario_inputs_complete(config):
            dundee_prior, dundee_report = load_dundee_prior(config.max_dundee_sessions, config=config, logger=logger)
        boundary_result = run_or_resume_boundary(
            config=config,
            logger=logger,
            pf3=pf3,
            eligible=eligible,
            contexts=contexts,
            scenario_manifest=scenario_manifest,
            station_profiles=station_profiles,
            bus_injections=bus_injections,
            profiles=profiles,
            thresholds=thresholds,
            labels=labels,
            per_step_rows=per_step_rows,
            critical_events=critical_events,
            start_time=start_time,
        )
        scenario_manifest, station_profiles, bus_injections, labels, per_step_rows, critical_events = boundary_result
    else:
        logger.log("[boundary] skipped by user flag --skip-boundary")

    label_df = dedupe_by_scenario(pd.DataFrame(labels))
    step_df = dedupe_steps(pd.DataFrame(per_step_rows))
    critical_df = dedupe_by_scenario(pd.DataFrame(critical_events))
    scenario_manifest = update_manifest_with_label_results(scenario_manifest, label_df)
    station_profiles = ensure_profile_schema(station_profiles)
    bus_injections = ensure_bus_injection_schema(bus_injections)
    finalize_outputs(
        scenario_manifest=scenario_manifest,
        station_profiles=station_profiles,
        bus_injections=bus_injections,
        label_df=label_df,
        step_df=step_df,
        critical_df=critical_df,
        logger=logger,
    )

    scenario_report = build_scenario_report(
        selection=selection,
        eligible=eligible,
        ev_assignment=ev_assignment,
        scenario_manifest=scenario_manifest,
        station_profiles=station_profiles,
        bus_injections=bus_injections,
        labels=label_df,
        visual_report=visual_report,
        visual_audit=visual_audit,
        prior_visual=prior_visual,
        dundee_report=dundee_report,
        classification=classification,
        thresholds=thresholds,
    )
    scenario_report["runtime_controls"] = runtime_controls_record(config, start_time)
    scenario_report["quality_tradeoffs"] = quality_tradeoff_record(config)
    write_json(SCENARIO_REPORT_JSON, scenario_report)
    SCENARIO_REPORT_MD.write_text(render_scenario_report_md(scenario_report), encoding="utf-8")
    pf_report = build_pf_report(
        scenario_report=scenario_report,
        labels=label_df,
        per_step=step_df,
        critical_events=critical_df,
        thresholds=thresholds,
    )
    write_json(PF_REPORT_JSON, pf_report)
    PF_REPORT_MD.write_text(render_pf_report_md(pf_report), encoding="utf-8")
    visual_gate_report = build_visual_gate_report(label_df, visual_audit, selection)
    write_json(VISUAL_GATE_REPORT_JSON, visual_gate_report)
    VISUAL_GATE_REPORT_MD.write_text(render_visual_gate_report_md(visual_gate_report), encoding="utf-8")
    update_timing_stats(label_df, step_df, start_time, logger)
    write_runtime_patch_report("full-run", config, scenario_report=scenario_report)
    logger.log(json.dumps({
        "verdict": scenario_report["verdict"],
        "generated_scenarios": scenario_report["summary"]["generated_scenario_count"],
        "label_count": scenario_report["summary"]["expanded_label_count"],
        "label_class_counts": scenario_report["summary"]["expanded_primary_class_counts"],
        "gnn_valid_label_count": scenario_report["summary"]["gnn_valid_expanded_label_count"],
        "output_root": relpath(OUTPUT_ROOT),
        "expanded_label_root": relpath(EXPANDED_LABEL_ROOT),
    }, indent=2))


def ensure_runtime_dirs() -> None:
    for path in [OUTPUT_ROOT, VISUAL_ROOT, EXPANDED_LABEL_ROOT, RUN_LOG_ROOT, CHECKPOINT_ROOT, CACHE_ROOT, REPORTS_ROOT]:
        path.mkdir(parents=True, exist_ok=True)


def parse_boundary_targets(value: str) -> list[float]:
    targets: list[float] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        targets.append(float(part))
    if not targets:
        raise ValueError("--boundary-targets produced no numeric targets")
    return targets


def load_core_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selection = pd.read_parquet(VALID_SELECTION_PARQUET)
    classification_payload = read_json(CLASSIFICATION_JSON)
    classification = pd.DataFrame(classification_payload.get("records", []))
    nodes = pd.read_parquet(V3_ROOT / "electrical_nodes.parquet")
    edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
    candidates = pd.read_parquet(V3_ROOT / "topology_candidates.parquet")
    demands = pd.read_parquet(V3_ROOT / "pylovo_backed_demand_evidence.parquet")
    polygons = pd.read_parquet(POLYGON_PATH) if POLYGON_PATH.exists() else pd.DataFrame()
    public_ev = load_public_ev_inventory()
    prompt3_labels = pd.read_parquet(PROMPT3_OUTPUT_ROOT / "labels.parquet")
    return selection, classification, nodes, edges, candidates, demands, polygons, public_ev, prompt3_labels


def load_or_build_ev_assignment(
    config: RunConfig,
    logger: RunLogger,
    public_ev: pd.DataFrame,
    selection: pd.DataFrame,
    nodes: pd.DataFrame,
    polygons: pd.DataFrame,
) -> pd.DataFrame:
    if config.resume and not config.force and EV_ASSIGNMENT_PARQUET.exists():
        logger.log("[resume] EV assignment table loaded")
        return pd.read_parquet(EV_ASSIGNMENT_PARQUET)
    logger.log("[EV assignment] building polygon-first EV-to-bus assignment table")
    ev_assignment = build_ev_assignment_table(public_ev, selection, nodes, polygons)
    EV_ASSIGNMENT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    ev_assignment.to_parquet(EV_ASSIGNMENT_PARQUET, index=False)
    logger.log(f"[checkpoint] EV assignment written {relpath(EV_ASSIGNMENT_PARQUET)}")
    return ev_assignment


def visual_outputs_complete(selection: pd.DataFrame) -> bool:
    required = [
        VISUAL_ROOT / "ev_assignment_visual_audit.parquet",
        VISUAL_ROOT / "ev_assignment_visual_audit.json",
        VISUAL_ROOT / "ev_assignment_visual_audit.md",
    ]
    if any(not path.exists() for path in required):
        return False
    expected = int(len(selection))
    gis = list((VISUAL_ROOT / "screenshots" / "gis_assignment").glob("*.png"))
    schematic = list((VISUAL_ROOT / "screenshots" / "topology_schematic").glob("*.png"))
    return len(gis) >= expected and len(schematic) >= expected and all(path.stat().st_size > 0 for path in gis + schematic)


def load_or_run_visual_qa(
    config: RunConfig,
    logger: RunLogger,
    selection: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    polygons: pd.DataFrame,
    ev_assignment: pd.DataFrame,
    prompt3_labels: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if config.resume and not config.force and config.skip_existing_visuals and visual_outputs_complete(selection):
        logger.log("[resume] visual QA loaded")
        audit = pd.read_parquet(VISUAL_ROOT / "ev_assignment_visual_audit.parquet")
        report = read_json(VISUAL_ROOT / "ev_assignment_visual_audit.json")
        return report, audit
    logger.log("[visual] running EV/topology visual QA")
    visual_qa = import_visual_qa_module()
    report = visual_qa.run_visual_qa(
        selection=selection,
        nodes=nodes,
        edges=edges,
        polygons=polygons,
        ev_assignment=ev_assignment,
        prompt3_labels=prompt3_labels,
        output_root=VISUAL_ROOT,
    )
    audit = pd.read_parquet(VISUAL_ROOT / "ev_assignment_visual_audit.parquet")
    logger.log(f"[checkpoint] visual QA written {relpath(VISUAL_ROOT)}")
    return report, audit


def scenario_inputs_complete(config: RunConfig) -> bool:
    if config.force:
        return False
    return (
        config.resume
        and SCENARIO_MANIFEST_PARQUET.exists()
        and STATION_PROFILES_PARQUET.exists()
        and BUS_INJECTIONS_PARQUET.exists()
    )


def load_scenario_outputs(config: RunConfig, logger: RunLogger) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.log("[resume] scenario manifest/profiles/injections loaded")
    return (
        pd.read_parquet(SCENARIO_MANIFEST_PARQUET),
        pd.read_parquet(STATION_PROFILES_PARQUET),
        pd.read_parquet(BUS_INJECTIONS_PARQUET),
    )


def checkpoint_scenario_artifacts(
    scenario_manifest: pd.DataFrame,
    station_profiles: pd.DataFrame,
    bus_injections: pd.DataFrame,
    logger: RunLogger,
    *,
    final: bool,
) -> None:
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    if final:
        scenario_manifest.to_parquet(SCENARIO_MANIFEST_PARQUET, index=False)
        station_profiles.to_parquet(STATION_PROFILES_PARQUET, index=False)
        bus_injections.to_parquet(BUS_INJECTIONS_PARQUET, index=False)
        logger.log("[checkpoint] final scenario artifacts written")
    else:
        scenario_manifest.to_parquet(SCENARIO_MANIFEST_PARTIAL, index=False)
        station_profiles.to_parquet(STATION_PROFILES_PARTIAL, index=False)
        bus_injections.to_parquet(BUS_INJECTIONS_PARTIAL, index=False)
        logger.log(f"[checkpoint] partial scenario artifacts written {relpath(CHECKPOINT_ROOT)}")


def load_dundee_report_from_existing() -> dict[str, Any]:
    if SCENARIO_REPORT_JSON.exists():
        try:
            return read_json(SCENARIO_REPORT_JSON).get("dundee_prior", {})
        except Exception:
            pass
    if DUNDEE_CLEAN_CACHE.exists():
        try:
            cache = pd.read_parquet(DUNDEE_CLEAN_CACHE, columns=["charger_class"])
            return {
                "dundee_dataset_present": True,
                "dundee_path": relpath(DUNDEE_SESSIONS_ROOT),
                "dundee_sessions_used": int(len(cache)),
                "dundee_parts_used": None,
                "source_method": "resume_existing_cache_or_outputs",
            }
        except Exception:
            pass
    return {"dundee_dataset_present": DUNDEE_SESSIONS_ROOT.exists(), "source_method": "resume_existing_outputs"}


def cap_ev_stations_per_area(ev_assignment: pd.DataFrame, max_per_area: int, logger: RunLogger) -> pd.DataFrame:
    valid = ev_assignment[ev_assignment["assignment_valid_for_labels"].fillna(False).astype(bool)].copy()
    capped_ids: set[str] = set()
    for _, group in valid.sort_values(["area_functional_location", "station_to_bus_distance_m"]).groupby("area_functional_location"):
        capped_ids.update(group.head(max_per_area)["station_id"].astype(str).tolist())
    result = ev_assignment.copy()
    mask = result["assignment_valid_for_labels"].fillna(False).astype(bool) & ~result["station_id"].astype(str).isin(capped_ids)
    result.loc[mask, "assignment_valid_for_labels"] = False
    result.loc[mask, "reason_if_invalid"] = result.loc[mask, "reason_if_invalid"].astype(str) + ";capped_by_user_max_ev_stations_per_area"
    logger.log(f"[quality-tradeoff] capped valid EV stations to {max_per_area} per area")
    return result


def load_label_checkpoints(config: RunConfig, logger: RunLogger) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    if config.resume and not config.force and LABELS_PARQUET.exists() and PER_STEP_PARQUET.exists() and CRITICAL_EVENTS_PARQUET.exists():
        labels = pd.read_parquet(LABELS_PARQUET).to_dict(orient="records")
        steps = pd.read_parquet(PER_STEP_PARQUET).to_dict(orient="records")
        events = pd.read_parquet(CRITICAL_EVENTS_PARQUET).to_dict(orient="records")
        completed = set(pd.DataFrame(labels)["scenario_id"].astype(str)) if labels else set()
        write_json(COMPLETED_SCENARIOS_JSON, {"completed_scenario_ids": sorted(completed)})
        logger.log(f"[resume] final PF labels loaded ({len(completed)} completed scenarios)")
        return labels, steps, events, completed
    labels = load_records_if_exists(LABELS_PARTIAL)
    steps = load_records_if_exists(PER_STEP_PARTIAL)
    events = load_records_if_exists(CRITICAL_EVENTS_PARTIAL)
    completed = set()
    if COMPLETED_SCENARIOS_JSON.exists():
        completed.update(read_json(COMPLETED_SCENARIOS_JSON).get("completed_scenario_ids", []))
    if labels:
        completed.update(pd.DataFrame(labels)["scenario_id"].astype(str).tolist())
    if completed:
        logger.log(f"[resume] partial PF labels loaded ({len(completed)} completed scenarios)")
    return labels, steps, events, completed


def load_records_if_exists(path: Path) -> list[dict[str, Any]]:
    if path.exists():
        return pd.read_parquet(path).to_dict(orient="records")
    return []


def run_initial_pf_loop(
    *,
    config: RunConfig,
    logger: RunLogger,
    pf3: Any,
    contexts: dict[str, dict[str, Any]],
    scenario_manifest: pd.DataFrame,
    bus_injections: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
    labels: list[dict[str, Any]],
    per_step_rows: list[dict[str, Any]],
    critical_events: list[dict[str, Any]],
    completed: set[str],
    start_time: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    initial = scenario_manifest[scenario_manifest["scenario_family"].astype(str).isin(INITIAL_SCENARIO_FAMILIES)].copy()
    total = int(len(initial))
    remaining = [row for row in initial.to_dict(orient="records") if str(row["scenario_id"]) not in completed]
    if not remaining:
        logger.log("[resume] all initial PF scenarios already completed")
        return scenario_manifest, labels, per_step_rows, critical_events, completed
    if config.workers > 1:
        logger.log(f"[PF] workers={config.workers} requested; using multiprocessing for independent initial scenarios")
        # Multiprocessing is optional and conservative. If it fails, rerun the remaining
        # scenarios sequentially without changing labels or equations.
        try:
            return run_initial_pf_loop_multiprocess(
                config=config,
                logger=logger,
                pf3=pf3,
                contexts=contexts,
                scenario_manifest=scenario_manifest,
                bus_injections=bus_injections,
                profiles=profiles,
                thresholds=thresholds,
                labels=labels,
                per_step_rows=per_step_rows,
                critical_events=critical_events,
                completed=completed,
                start_time=start_time,
                remaining=remaining,
                total=total,
            )
        except Exception as exc:
            logger.log(f"[PF] multiprocessing failed; falling back to workers=1: {type(exc).__name__}:{exc}")
    for row in remaining:
        if timed_out(config, start_time):
            logger.log("[timeout] stopping cleanly before next initial PF scenario")
            break
        label, steps, event = evaluate_one_scenario(pf3, contexts, row, bus_injections, profiles, thresholds)
        labels.append(label)
        per_step_rows.extend(steps)
        critical_events.append(event)
        completed.add(str(row["scenario_id"]))
        completed_count = len(set(pd.DataFrame(labels)["scenario_id"].astype(str))) if labels else 0
        log_scenario_progress(
            logger=logger,
            stage="PF",
            completed=completed_count,
            total=total,
            start_time=start_time,
            scenario=row,
            label=label,
            checkpoint_path=LABELS_PARTIAL,
        )
        if completed_count % config.checkpoint_every == 0:
            write_pf_checkpoints(labels, per_step_rows, critical_events, completed, logger, config, stage="PF", total=total, start_time=start_time, scenario=row)
    write_pf_checkpoints(labels, per_step_rows, critical_events, completed, logger, config, stage="PF", total=total, start_time=start_time, scenario=remaining[-1] if remaining else {})
    scenario_manifest = update_manifest_with_label_results(scenario_manifest, pd.DataFrame(labels))
    return scenario_manifest, labels, per_step_rows, critical_events, completed


def run_initial_pf_loop_multiprocess(
    *,
    config: RunConfig,
    logger: RunLogger,
    pf3: Any,
    contexts: dict[str, dict[str, Any]],
    scenario_manifest: pd.DataFrame,
    bus_injections: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
    labels: list[dict[str, Any]],
    per_step_rows: list[dict[str, Any]],
    critical_events: list[dict[str, Any]],
    completed: set[str],
    start_time: float,
    remaining: list[dict[str, Any]],
    total: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    payloads = []
    for row in remaining:
        context = contexts.get(str(row["topology_candidate_id"]))
        injection = bus_injections[bus_injections["scenario_id"].astype(str).eq(str(row["scenario_id"]))]
        payloads.append((context, row, injection, profiles, thresholds))
    with mp.get_context("spawn").Pool(processes=config.workers) as pool:
        for row, result in zip(remaining, pool.imap(pf_worker_run, payloads)):
            label, steps, event = result
            labels.append(label)
            per_step_rows.extend(steps)
            critical_events.append(event)
            completed.add(str(row["scenario_id"]))
            completed_count = len(set(pd.DataFrame(labels)["scenario_id"].astype(str))) if labels else 0
            log_scenario_progress(logger, "PF", completed_count, total, start_time, row, label, LABELS_PARTIAL)
            if completed_count % config.checkpoint_every == 0:
                write_pf_checkpoints(labels, per_step_rows, critical_events, completed, logger, config, stage="PF", total=total, start_time=start_time, scenario=row)
            if timed_out(config, start_time):
                logger.log("[timeout] stopping cleanly after multiprocessing batch item")
                break
    write_pf_checkpoints(labels, per_step_rows, critical_events, completed, logger, config, stage="PF", total=total, start_time=start_time, scenario=remaining[-1] if remaining else {})
    return scenario_manifest, labels, per_step_rows, critical_events, completed


def pf_worker_run(payload: tuple[Any, dict[str, Any], pd.DataFrame, dict[str, np.ndarray], dict[str, float]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    context, scenario, injection, profiles, thresholds = payload
    pf3 = import_prompt3_pf_factory()
    if context is None:
        return build_missing_context_label(scenario, thresholds)
    return run_pf_scenario(pf3=pf3, context=context, scenario=scenario, bus_injections=injection, profiles=profiles, thresholds=thresholds)


def evaluate_one_scenario(
    pf3: Any,
    contexts: dict[str, dict[str, Any]],
    scenario: dict[str, Any],
    bus_injections: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    context = contexts.get(str(scenario["topology_candidate_id"]))
    if context is None:
        return build_missing_context_label(scenario, thresholds)
    injection = bus_injections[bus_injections["scenario_id"].astype(str).eq(str(scenario["scenario_id"]))]
    return run_pf_scenario(pf3=pf3, context=context, scenario=scenario, bus_injections=injection, profiles=profiles, thresholds=thresholds)


def run_or_resume_boundary(
    *,
    config: RunConfig,
    logger: RunLogger,
    pf3: Any,
    eligible: pd.DataFrame,
    contexts: dict[str, dict[str, Any]],
    scenario_manifest: pd.DataFrame,
    station_profiles: pd.DataFrame,
    bus_injections: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
    labels: list[dict[str, Any]],
    per_step_rows: list[dict[str, Any]],
    critical_events: list[dict[str, Any]],
    start_time: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    completed_boundary = set()
    if BOUNDARY_COMPLETED_SCENARIOS_JSON.exists() and config.resume and not config.force:
        completed_boundary.update(read_json(BOUNDARY_COMPLETED_SCENARIOS_JSON).get("completed_scenario_ids", []))
    if labels:
        label_frame = pd.DataFrame(labels)
        if {"scenario_id", "scenario_family"}.issubset(label_frame.columns):
            completed_boundary.update(
                label_frame.loc[
                    label_frame["scenario_family"].astype(str).eq("boundary_near_limit_search"),
                    "scenario_id",
                ].astype(str).tolist()
            )
    boundary_manifest, boundary_station_profiles, boundary_bus_injections, boundary_labels, boundary_steps, boundary_events = generate_boundary_scenarios(
        pf3=pf3,
        eligible=eligible,
        contexts=contexts,
        base_manifest=scenario_manifest,
        base_station_profiles=station_profiles,
        base_bus_injections=bus_injections,
        profiles=profiles,
        thresholds=thresholds,
        boundary_targets=config.boundary_targets,
        boundary_iterations=config.boundary_iterations,
        max_boundary_areas=config.max_boundary_areas,
        completed_boundary=completed_boundary,
        logger=logger,
        run_config=config,
        start_time=start_time,
        existing_labels=labels,
        existing_steps=per_step_rows,
        existing_events=critical_events,
    )
    if not boundary_manifest.empty:
        scenario_manifest = concat_frames([scenario_manifest, boundary_manifest])
        station_profiles = concat_frames([station_profiles, boundary_station_profiles]) if not boundary_station_profiles.empty else station_profiles
        bus_injections = concat_frames([bus_injections, boundary_bus_injections]) if not boundary_bus_injections.empty else bus_injections
        labels.extend(boundary_labels)
        per_step_rows.extend(boundary_steps)
        critical_events.extend(boundary_events)
    return scenario_manifest, station_profiles, bus_injections, labels, per_step_rows, critical_events


def write_pf_checkpoints(
    labels: list[dict[str, Any]],
    per_step_rows: list[dict[str, Any]],
    critical_events: list[dict[str, Any]],
    completed: set[str],
    logger: RunLogger,
    config: RunConfig,
    *,
    stage: str,
    total: int,
    start_time: float,
    scenario: dict[str, Any],
) -> None:
    EXPANDED_LABEL_ROOT.mkdir(parents=True, exist_ok=True)
    if labels:
        dedupe_by_scenario(pd.DataFrame(labels)).to_parquet(LABELS_PARTIAL, index=False)
    if per_step_rows:
        dedupe_steps(pd.DataFrame(per_step_rows)).to_parquet(PER_STEP_PARTIAL, index=False)
    if critical_events:
        dedupe_by_scenario(pd.DataFrame(critical_events)).to_parquet(CRITICAL_EVENTS_PARTIAL, index=False)
    write_json(COMPLETED_SCENARIOS_JSON, {"completed_scenario_ids": sorted(completed), "updated_at_utc": now_utc()})
    write_json(RUN_STATE_JSON, {"run_id": config.run_id, "stage": stage, "updated_at_utc": now_utc(), "completed_scenarios": len(completed)})
    write_progress_status(config, stage, len(completed), total, 0, 0, start_time, scenario, "PARTIAL")
    logger.log(f"[checkpoint] {stage} partial outputs written {relpath(LABELS_PARTIAL)}")


def write_progress_status(
    config: RunConfig,
    stage: str,
    completed_scenarios: int,
    total_scenarios: int,
    completed_boundary_scenarios: int,
    total_boundary_scenarios: int,
    start_time: float,
    scenario: dict[str, Any],
    verdict_so_far: str,
) -> None:
    elapsed = max(0.0, time.time() - start_time)
    avg = elapsed / completed_scenarios if completed_scenarios else None
    remaining = max(0, total_scenarios - completed_scenarios)
    eta = avg * remaining if avg is not None else None
    payload = {
        "run_id": config.run_id,
        "stage": stage,
        "completed_scenarios": completed_scenarios,
        "total_scenarios": total_scenarios,
        "completed_boundary_scenarios": completed_boundary_scenarios,
        "total_boundary_scenarios": total_boundary_scenarios,
        "elapsed_seconds": elapsed,
        "avg_seconds_per_scenario": avg,
        "eta_seconds": eta,
        "current_scenario_id": scenario.get("scenario_id"),
        "current_area_id": scenario.get("area_functional_location"),
        "last_checkpoint_utc": now_utc(),
        "verdict_so_far": verdict_so_far,
    }
    write_json(PROGRESS_STATUS_JSON, payload)


def log_scenario_progress(
    logger: RunLogger,
    stage: str,
    completed: int,
    total: int,
    start_time: float,
    scenario: dict[str, Any],
    label: dict[str, Any],
    checkpoint_path: Path,
) -> None:
    elapsed = max(0.0, time.time() - start_time)
    percent = (completed / total * 100.0) if total else 100.0
    avg = elapsed / completed if completed else 0.0
    eta = avg * max(0, total - completed)
    failures = 0 if bool(label.get("pf_converged")) else 1
    logger.log(
        f"[{stage}] {completed}/{total} scenarios | {percent:.1f}% | elapsed {format_duration(elapsed)} | "
        f"avg {avg:.1f}s/scenario | ETA {format_duration(eta)} | "
        f"{scenario.get('area_functional_location')} {scenario.get('scenario_family')} | checkpoint {relpath(checkpoint_path)}"
    )
    logger.log(
        f"[{stage}:result] timesteps={TIMESTEPS} | pf_failures={failures} | primary_class={label.get('primary_class')} | "
        f"sigma_max={float(label.get('sigma_max') or 0.0):.6f} | label_valid_for_gnn={label.get('label_valid_for_gnn')}"
    )


def timed_out(config: RunConfig, start_time: float) -> bool:
    if config.timeout_minutes is None:
        return False
    return (time.time() - start_time) >= float(config.timeout_minutes) * 60.0


def finalize_outputs(
    *,
    scenario_manifest: pd.DataFrame,
    station_profiles: pd.DataFrame,
    bus_injections: pd.DataFrame,
    label_df: pd.DataFrame,
    step_df: pd.DataFrame,
    critical_df: pd.DataFrame,
    logger: RunLogger,
) -> None:
    checkpoint_scenario_artifacts(scenario_manifest, station_profiles, bus_injections, logger, final=True)
    label_df.to_parquet(LABELS_PARQUET, index=False)
    step_df.to_parquet(PER_STEP_PARQUET, index=False)
    critical_df.to_parquet(CRITICAL_EVENTS_PARQUET, index=False)
    logger.log("[finalize] final parquet outputs written")


def dedupe_by_scenario(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "scenario_id" not in frame.columns:
        return frame
    return frame.drop_duplicates(subset=["scenario_id"], keep="last").reset_index(drop=True)


def dedupe_steps(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not {"scenario_id", "time_index"}.issubset(frame.columns):
        return frame
    return frame.drop_duplicates(subset=["scenario_id", "time_index"], keep="last").reset_index(drop=True)


def concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [frame for frame in frames if frame is not None and not frame.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=True, sort=False)


def update_timing_stats(label_df: pd.DataFrame, step_df: pd.DataFrame, start_time: float, logger: RunLogger) -> None:
    elapsed = max(0.0, time.time() - start_time)
    scenario_count = int(len(label_df))
    solve_count = int(len(step_df))
    payload = {
        "updated_at_utc": now_utc(),
        "elapsed_seconds_last_run": elapsed,
        "scenario_count_last_run": scenario_count,
        "pf_solve_count_last_run": solve_count,
        "avg_seconds_per_scenario": elapsed / scenario_count if scenario_count else None,
        "avg_seconds_per_pf_solve": elapsed / solve_count if solve_count else None,
    }
    write_json(TIMING_STATS_JSON, payload)
    logger.log(f"[timing] stats written {relpath(TIMING_STATS_JSON)}")


def runtime_controls_record(config: RunConfig, start_time: float) -> dict[str, Any]:
    return {
        "run_id": config.run_id,
        "resume": config.resume,
        "force": config.force,
        "checkpoint_every": config.checkpoint_every,
        "progress_every": config.progress_every,
        "skip_existing_visuals": config.skip_existing_visuals,
        "skip_boundary": config.skip_boundary,
        "boundary_targets": config.boundary_targets,
        "boundary_iterations": config.boundary_iterations,
        "max_boundary_areas": config.max_boundary_areas,
        "max_dundee_sessions": config.max_dundee_sessions,
        "max_ev_stations_per_area": config.max_ev_stations_per_area,
        "workers": config.workers,
        "timeout_minutes": config.timeout_minutes,
        "log_file": relpath(config.log_file),
        "elapsed_seconds": max(0.0, time.time() - start_time),
        "gpu_used": False,
        "gpu_caveat": "GPU is not used because pandapower, Shapely, pandas, and matplotlib stages are CPU workflows.",
    }


def quality_tradeoff_record(config: RunConfig) -> dict[str, Any]:
    return {
        "skip_boundary": "reduced near-boundary diversity" if config.skip_boundary else "full boundary search enabled",
        "max_boundary_areas": "limits boundary topology coverage" if config.max_boundary_areas is not None else "all boundary-eligible areas",
        "boundary_iterations": "lower precision if reduced by user" if config.boundary_iterations < 10 else "default/full precision",
        "max_dundee_sessions": "less empirical diversity" if config.max_dundee_sessions is not None else "all available cleaned sessions or existing cache",
        "max_ev_stations_per_area": "may underrepresent EV spatial diversity" if config.max_ev_stations_per_area is not None else "all valid EV stations",
    }


def run_estimate_only(config: RunConfig, logger: RunLogger) -> dict[str, Any]:
    require_inputs()
    selection = pd.read_parquet(VALID_SELECTION_PARQUET)
    visual_audit = pd.read_parquet(VISUAL_ROOT / "ev_assignment_visual_audit.parquet") if (VISUAL_ROOT / "ev_assignment_visual_audit.parquet").exists() else pd.DataFrame()
    eligible_count = int(selection["label_valid_for_gnn"].fillna(False).astype(bool).sum())
    if not visual_audit.empty:
        eligible_count = int(len(eligible_cases(selection, visual_audit)))
    manifest = pd.read_parquet(SCENARIO_MANIFEST_PARQUET) if SCENARIO_MANIFEST_PARQUET.exists() else pd.DataFrame()
    labels = pd.read_parquet(LABELS_PARQUET) if LABELS_PARQUET.exists() else (pd.read_parquet(LABELS_PARTIAL) if LABELS_PARTIAL.exists() else pd.DataFrame())
    completed_ids = set(labels["scenario_id"].astype(str)) if not labels.empty and "scenario_id" in labels else set()
    if not manifest.empty:
        total_scenarios = int(len(manifest))
        boundary_scenarios = int(manifest["scenario_family"].astype(str).eq("boundary_near_limit_search").sum())
    else:
        total_initial = eligible_count * len(INITIAL_SCENARIO_FAMILIES)
        boundary_area_count = estimate_boundary_area_count()
        if config.max_boundary_areas is not None:
            boundary_area_count = min(boundary_area_count, config.max_boundary_areas)
        boundary_scenarios = 0 if config.skip_boundary else boundary_area_count * len(config.boundary_targets)
        total_scenarios = total_initial + boundary_scenarios
    completed = min(len(completed_ids), total_scenarios)
    remaining = max(0, total_scenarios - completed)
    initial_remaining = 0
    boundary_remaining = 0
    if not manifest.empty and not labels.empty:
        merged = manifest[~manifest["scenario_id"].astype(str).isin(completed_ids)]
        initial_remaining = int(merged["scenario_family"].astype(str).isin(INITIAL_SCENARIO_FAMILIES).sum())
        boundary_remaining = int(merged["scenario_family"].astype(str).eq("boundary_near_limit_search").sum())
    else:
        initial_remaining = max(0, eligible_count * len(INITIAL_SCENARIO_FAMILIES) - completed)
        boundary_remaining = boundary_scenarios
    expected_pf_solve_count_initial = initial_remaining * TIMESTEPS
    expected_boundary_pf_solve_count = 0 if config.skip_boundary else boundary_remaining * TIMESTEPS * (config.boundary_iterations + 3)
    expected_total_pf_solve_count_remaining = expected_pf_solve_count_initial + expected_boundary_pf_solve_count
    timing = read_json(TIMING_STATS_JSON) if TIMING_STATS_JSON.exists() else {}
    observed_solve = numeric_or_none(timing.get("avg_seconds_per_pf_solve"))
    ranges = {}
    for seconds_per_solve in [0.10, 0.25, 0.50, 1.00]:
        ranges[f"{seconds_per_solve:.2f}_sec_per_pf_solve"] = expected_total_pf_solve_count_remaining * seconds_per_solve
    likely_seconds = expected_total_pf_solve_count_remaining * (observed_solve if observed_solve is not None else 0.50)
    estimate = clean(
        {
            "artifact": "pylovo_v3_ev_synthesis_runtime_estimate",
            "generated_at_utc": now_utc(),
            "run_id": config.run_id,
            "scenario_count_total": total_scenarios,
            "scenario_count_completed": completed,
            "scenario_count_remaining": remaining,
            "timestep_count_per_scenario": TIMESTEPS,
            "expected_pf_solve_count_initial": expected_pf_solve_count_initial,
            "boundary_targets": config.boundary_targets,
            "boundary_iterations": config.boundary_iterations,
            "expected_boundary_pf_solve_count": expected_boundary_pf_solve_count,
            "expected_total_pf_solve_count_remaining": expected_total_pf_solve_count_remaining,
            "observed_avg_seconds_per_pf_solve": observed_solve,
            "optimistic_seconds": ranges["0.10_sec_per_pf_solve"],
            "likely_seconds": likely_seconds,
            "conservative_seconds": ranges["1.00_sec_per_pf_solve"],
            "range_estimates_seconds": ranges,
            "boundary_search_dominates_runtime": expected_boundary_pf_solve_count > expected_pf_solve_count_initial,
            "weak_previous_attempt_evidence": "previous attempt reportedly ran more than 3h34m without final completion; treated as weak evidence, not an exact benchmark",
            "manual_commands": manual_commands(),
        }
    )
    write_json(RUNTIME_ESTIMATE_JSON, estimate)
    RUNTIME_ESTIMATE_MD.write_text(render_runtime_estimate_md(estimate), encoding="utf-8")
    write_json(
        PROGRESS_STATUS_JSON,
        {
            "run_id": config.run_id,
            "stage": "estimate-only",
            "completed_scenarios": completed,
            "total_scenarios": total_scenarios,
            "completed_boundary_scenarios": None,
            "total_boundary_scenarios": boundary_scenarios,
            "elapsed_seconds": 0.0,
            "avg_seconds_per_scenario": None,
            "eta_seconds": likely_seconds,
            "current_scenario_id": None,
            "current_area_id": None,
            "last_checkpoint_utc": now_utc(),
            "verdict_so_far": "ESTIMATE_ONLY",
        },
    )
    logger.log(json.dumps(estimate, indent=2))
    return estimate


def run_dry_run(config: RunConfig, logger: RunLogger) -> dict[str, Any]:
    require_inputs()
    selection = pd.read_parquet(VALID_SELECTION_PARQUET)
    public_ev = pd.read_parquet(PUBLIC_EV_ASSIGNMENT_PATH)
    checks = {
        "valid_selection_exists": VALID_SELECTION_PARQUET.exists(),
        "public_ev_assignment_exists": PUBLIC_EV_ASSIGNMENT_PATH.exists(),
        "v3_nodes_exists": (V3_ROOT / "electrical_nodes.parquet").exists(),
        "v3_edges_exists": (V3_ROOT / "electrical_edges.parquet").exists(),
        "prompt3_labels_exist": (PROMPT3_OUTPUT_ROOT / "labels.parquet").exists(),
        "ev_assignment_reusable": config.resume and EV_ASSIGNMENT_PARQUET.exists() and not config.force,
        "visual_qa_reusable": config.resume and config.skip_existing_visuals and visual_outputs_complete(selection),
        "scenario_manifest_reusable": config.resume and SCENARIO_MANIFEST_PARQUET.exists() and not config.force,
        "final_labels_reusable": config.resume and LABELS_PARQUET.exists() and not config.force,
        "checkpoint_labels_reusable": config.resume and LABELS_PARTIAL.exists() and not config.force,
    }
    planned = {
        "ev_assignment": "load existing" if checks["ev_assignment_reusable"] else "rebuild",
        "visual_qa": "load existing" if checks["visual_qa_reusable"] else "rerun",
        "scenario_manifest": "load existing" if checks["scenario_manifest_reusable"] else "generate",
        "pf_labels": "load final existing" if checks["final_labels_reusable"] else ("resume partial" if checks["checkpoint_labels_reusable"] else "run missing scenarios"),
        "boundary": "skip by user" if config.skip_boundary else "enabled/checkpointed",
        "workers": config.workers,
    }
    dry_run = clean(
        {
            "artifact": "pylovo_v3_ev_synthesis_dry_run",
            "generated_at_utc": now_utc(),
            "run_id": config.run_id,
            "checks": checks,
            "planned_actions": planned,
            "counts": {
                "selection_records": int(len(selection)),
                "label_valid_for_gnn_cases": int(selection["label_valid_for_gnn"].fillna(False).astype(bool).sum()),
                "public_ev_rows": int(len(public_ev)),
            },
            "manual_commands": manual_commands(),
            "gpu_used": False,
            "gpu_caveat": "GPU is not used because pandapower, Shapely, pandas, and matplotlib stages are CPU workflows.",
        }
    )
    write_json(RUN_STATE_JSON, {"run_id": config.run_id, "stage": "dry-run", "updated_at_utc": now_utc(), "planned_actions": planned})
    write_json(
        PROGRESS_STATUS_JSON,
        {
            "run_id": config.run_id,
            "stage": "dry-run",
            "completed_scenarios": None,
            "total_scenarios": None,
            "completed_boundary_scenarios": None,
            "total_boundary_scenarios": None,
            "elapsed_seconds": 0.0,
            "avg_seconds_per_scenario": None,
            "eta_seconds": None,
            "current_scenario_id": None,
            "current_area_id": None,
            "last_checkpoint_utc": now_utc(),
            "verdict_so_far": "DRY_RUN",
        },
    )
    logger.log(json.dumps(dry_run, indent=2))
    return dry_run


def estimate_boundary_area_count() -> int:
    if BUS_INJECTIONS_PARQUET.exists():
        injections = pd.read_parquet(BUS_INJECTIONS_PARQUET, columns=["scenario_family", "area_functional_location", "p_ev_kw"])
        medium = injections[injections["scenario_family"].astype(str).eq("medium_public_ev")]
        return int(medium.groupby("area_functional_location")["p_ev_kw"].sum().gt(0).sum()) if not medium.empty else 0
    if EV_ASSIGNMENT_PARQUET.exists():
        ev = pd.read_parquet(EV_ASSIGNMENT_PARQUET, columns=["assignment_valid_for_labels", "area_functional_location"])
        valid = ev[ev["assignment_valid_for_labels"].fillna(False).astype(bool)]
        return int(valid["area_functional_location"].nunique())
    return 0


def render_runtime_estimate_md(estimate: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# PyLoVo v3 EV Synthesis Runtime Estimate",
            "",
            f"- scenario_count_total: `{estimate['scenario_count_total']}`",
            f"- scenario_count_completed: `{estimate['scenario_count_completed']}`",
            f"- scenario_count_remaining: `{estimate['scenario_count_remaining']}`",
            f"- expected_total_pf_solve_count_remaining: `{estimate['expected_total_pf_solve_count_remaining']}`",
            f"- optimistic: `{format_duration(float(estimate['optimistic_seconds']))}`",
            f"- likely: `{format_duration(float(estimate['likely_seconds']))}`",
            f"- conservative: `{format_duration(float(estimate['conservative_seconds']))}`",
            f"- boundary_search_dominates_runtime: `{estimate['boundary_search_dominates_runtime']}`",
            "",
            "## Manual Commands",
            "",
            *[f"- {name}: `{command}`" for name, command in estimate["manual_commands"].items()],
        ]
    )


def write_runtime_patch_report(
    mode: str,
    config: RunConfig,
    *,
    estimate: dict[str, Any] | None = None,
    dry_run: dict[str, Any] | None = None,
    scenario_report: dict[str, Any] | None = None,
) -> None:
    if estimate is None and RUNTIME_ESTIMATE_JSON.exists():
        try:
            estimate = read_json(RUNTIME_ESTIMATE_JSON)
        except Exception:
            estimate = None
    payload = clean(
        {
            "artifact": "pylovo_v3_ev_synthesis_runtime_patch",
            "generated_at_utc": now_utc(),
            "mode": mode,
            "verdict": "EV_SYNTHESIS_RUNTIME_PATCH_READY",
            "what_changed": [
                "Added argparse CLI controls for resume, force, estimate-only, dry-run, checkpoint cadence, progress cadence, visual reuse, boundary controls, caps, workers, timeout, log file, and run id.",
                "Added canonical checkpoint files for scenario artifacts, partial labels, per-step summaries, critical events, completed scenario lists, run state, timing stats, and progress status.",
                "Added resume paths for EV assignment, visual QA/screenshots, scenario manifest, EV profiles/injections, PF labels, and boundary scenarios.",
                "Added progress and ETA logging to console and log file.",
                "Added runtime estimate JSON/Markdown and manual-run notebook.",
                "Added Dundee cleaned-session cache and EV assignment bounding-box prefilter using existing polygon-first columns when available.",
            ],
            "outputs": {
                "scenario_root": relpath(OUTPUT_ROOT),
                "expanded_label_root": relpath(EXPANDED_LABEL_ROOT),
                "run_log_root": relpath(RUN_LOG_ROOT),
                "checkpoint_root": relpath(CHECKPOINT_ROOT),
                "runtime_estimate_json": relpath(RUNTIME_ESTIMATE_JSON),
                "runtime_estimate_md": relpath(RUNTIME_ESTIMATE_MD),
                "notebook": relpath(IMPLEMENTATION_ROOT / "notebooks" / "run_pylovo_v3_ev_expansion_pipeline.ipynb"),
            },
            "what_can_resume": [
                "EV assignment table",
                "visual QA audit and screenshots",
                "scenario manifest",
                "EV station profiles",
                "EV bus injections",
                "initial PF scenario labels",
                "boundary scenario labels and completed scenario list",
            ],
            "what_cannot_resume_from_old_runs": [
                "A killed run that never wrote partial checkpoint files cannot recover scenario work that only lived in memory.",
                "Old final outputs can be reused, but old runs before this patch do not contain per-scenario timing stats unless timing_stats.json exists.",
            ],
            "runtime_estimate": estimate,
            "dry_run": dry_run,
            "scenario_report_summary": scenario_report.get("summary") if scenario_report else None,
            "optimization_list": [
                "Reuse existing final and partial outputs by scenario_id.",
                "Reuse visual screenshots/audit when complete.",
                "Cache cleaned Dundee sessions.",
                "Build pandapower contexts once per candidate and deep-copy for scenario solves.",
                "Use existing polygon-first columns and bbox prefilter for containment checks.",
            ],
            "tradeoffs": quality_tradeoff_record(config),
            "manual_commands": manual_commands(),
            "gpu_warning": "GPU is not used because pandapower/Shapely/matplotlib/pandas are CPU workflows.",
        }
    )
    write_json(RUNTIME_PATCH_REPORT_JSON, payload)
    RUNTIME_PATCH_REPORT_MD.write_text(render_runtime_patch_report_md(payload), encoding="utf-8")


def render_runtime_patch_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 EV Synthesis Runtime Patch",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## What Changed",
        "",
    ]
    lines.extend(f"- {item}" for item in report["what_changed"])
    lines.extend(["", "## Resume Coverage", ""])
    lines.extend(f"- {item}" for item in report["what_can_resume"])
    lines.extend(["", "## Cannot Resume From Old Runs", ""])
    lines.extend(f"- {item}" for item in report["what_cannot_resume_from_old_runs"])
    lines.extend(["", "## Optimizations", ""])
    lines.extend(f"- {item}" for item in report["optimization_list"])
    lines.extend(["", "## Trade-offs", ""])
    for key, value in report["tradeoffs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Manual Commands", ""])
    for name, command in report["manual_commands"].items():
        lines.append(f"- {name}: `{command}`")
    lines.extend(["", "## Outputs", ""])
    for key, value in report["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", f"GPU note: {report['gpu_warning']}"])
    return "\n".join(lines)


def manual_commands() -> dict[str, str]:
    return {
        "estimate_only": r"python -B implementation_root\scenario_factory\pylovo_v3_ev_schedule_synthesis.py --resume --estimate-only",
        "dry_run": r"python -B implementation_root\scenario_factory\pylovo_v3_ev_schedule_synthesis.py --resume --dry-run",
        "full_quality_resume": r"python -B implementation_root\scenario_factory\pylovo_v3_ev_schedule_synthesis.py --resume --workers 1",
        "full_quality_resume_boundary_explicit": r"python -B implementation_root\scenario_factory\pylovo_v3_ev_schedule_synthesis.py --resume --workers 1 --boundary-targets 0.25,0.50,0.75,1.00,1.25",
        "quick_skip_boundary": r"python -B implementation_root\scenario_factory\pylovo_v3_ev_schedule_synthesis.py --resume --skip-boundary --workers 1",
    }


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(float(seconds)):
        return "unknown"
    seconds = max(0, int(round(float(seconds))))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_inputs() -> None:
    required = [
        VALID_SELECTION_JSON,
        VALID_SELECTION_PARQUET,
        CLASSIFICATION_JSON,
        V3_ROOT / "electrical_nodes.parquet",
        V3_ROOT / "electrical_edges.parquet",
        V3_ROOT / "topology_candidates.parquet",
        V3_ROOT / "pylovo_backed_demand_evidence.parquet",
        PROMPT3_OUTPUT_ROOT / "labels.parquet",
        PROMPT3_OUTPUT_ROOT / "per_step_summary.parquet",
        PROMPT3_OUTPUT_ROOT / "critical_events.parquet",
        PROMPT3_OUTPUT_ROOT / "topology_visual_audit.parquet",
        PUBLIC_EV_ASSIGNMENT_PATH,
    ]
    missing = [relpath(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required EV synthesis inputs: " + ", ".join(missing))


def import_prompt3_pf_factory() -> Any:
    solver_root = IMPLEMENTATION_ROOT / "solver"
    if str(solver_root) not in sys.path:
        sys.path.insert(0, str(solver_root))
    return importlib.import_module("pylovo_v3_pf_label_factory")


def import_visual_qa_module() -> Any:
    factory_root = IMPLEMENTATION_ROOT / "scenario_factory"
    if str(factory_root) not in sys.path:
        sys.path.insert(0, str(factory_root))
    return importlib.import_module("pylovo_v3_visual_ev_topology_qa")


def validate_prompt3_visual_qa() -> dict[str, Any]:
    audit_path = PROMPT3_OUTPUT_ROOT / "topology_visual_audit.parquet"
    screenshot_dir = PROMPT3_OUTPUT_ROOT / "topology_screenshots"
    screenshot_count = len(list(screenshot_dir.glob("*.png"))) if screenshot_dir.exists() else 0
    if audit_path.exists():
        audit = pd.read_parquet(audit_path)
        hard = int(audit.get("visual_hard_issue_count", pd.Series(dtype=int)).sum())
        warning = int(audit.get("visual_warning_count", pd.Series(dtype=int)).sum())
        table_screenshots = int(audit.get("screenshot_exists", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        return {
            "prompt3_visual_audit_present": True,
            "topology_screenshot_count": max(screenshot_count, table_screenshots),
            "visual_hard_issue_count": hard,
            "visual_warning_count": warning,
            "prompt3_visual_acceptance": max(screenshot_count, table_screenshots) == 20 and hard == 0 and warning == 0,
            "audit_path": relpath(audit_path),
            "screenshot_dir": relpath(screenshot_dir),
        }
    return {
        "prompt3_visual_audit_present": False,
        "topology_screenshot_count": screenshot_count,
        "visual_hard_issue_count": None,
        "visual_warning_count": None,
        "prompt3_visual_acceptance": screenshot_count == 20,
        "audit_path": relpath(audit_path),
        "screenshot_dir": relpath(screenshot_dir),
        "caveat": "Prompt 3 visual audit table missing; continuing because screenshots exist." if screenshot_count == 20 else "Prompt 3 visual audit missing; EV visual QA will regenerate screenshots.",
    }


def load_public_ev_inventory() -> pd.DataFrame:
    if PUBLIC_EV_ASSIGNMENT_PATH.exists():
        frame = pd.read_parquet(PUBLIC_EV_ASSIGNMENT_PATH)
        frame["inventory_source"] = relpath(PUBLIC_EV_ASSIGNMENT_PATH)
        return frame
    raise FileNotFoundError(f"Public EV station inventory missing: {relpath(PUBLIC_EV_ASSIGNMENT_PATH)}")


def load_dundee_prior(
    max_clean_sessions: int | None = None,
    *,
    config: RunConfig | None = None,
    logger: RunLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if config is not None and config.resume and not config.force and DUNDEE_CLEAN_CACHE.exists():
        prior = pd.read_parquet(DUNDEE_CLEAN_CACHE)
        source_count = int(len(prior))
        if max_clean_sessions is not None and len(prior) > max_clean_sessions:
            prior = prior.sample(n=max_clean_sessions, random_state=RANDOM_SEED).reset_index(drop=True)
        if logger is not None:
            logger.log(f"[resume] Dundee cleaned cache loaded ({len(prior)} sessions)")
        return prior, {
            "dundee_dataset_present": True,
            "dundee_path": relpath(DUNDEE_SESSIONS_ROOT),
            "dundee_sessions_used": int(len(prior)),
            "dundee_cache_source_rows": source_count,
            "dundee_parts_used": None,
            "source_method": "resume_cleaned_dundee_cache",
            "max_dundee_sessions": max_clean_sessions,
            "quality_tradeoff": "capped by user" if max_clean_sessions is not None else "none",
        }
    if not DUNDEE_SESSIONS_ROOT.exists():
        return fallback_dundee_prior(), {
            "dundee_dataset_present": False,
            "missing_dundee_path": relpath(DUNDEE_SESSIONS_ROOT),
            "dundee_sessions_used": 0,
            "dundee_parts_used": 0,
            "source_method": "fallback_default_prior_due_missing_dundee",
        }

    wanted = ["Site", "CP ID", "Connector Type", "Consum(kWh)", "Duration", "Start", "End"]
    frames: list[pd.DataFrame] = []
    parts_used = 0
    for part in sorted(DUNDEE_SESSIONS_ROOT.glob("part-*.parquet")):
        try:
            schema_names = set(pq.read_schema(part).names)
            cols = [col for col in wanted if col in schema_names]
            if not {"Consum(kWh)", "Duration", "Start"}.issubset(cols):
                continue
            frame = pd.read_parquet(part, columns=cols)
        except Exception:
            continue
        if frame.empty:
            continue
        cleaned = clean_dundee_part(frame, part.name)
        if cleaned.empty:
            continue
        frames.append(cleaned)
        parts_used += 1
        if max_clean_sessions is not None and sum(len(item) for item in frames) >= max_clean_sessions:
            break

    if not frames:
        return fallback_dundee_prior(), {
            "dundee_dataset_present": True,
            "dundee_sessions_used": 0,
            "dundee_parts_used": parts_used,
            "source_method": "fallback_default_prior_due_empty_clean_dundee",
        }

    prior = pd.concat(frames, ignore_index=True)
    if max_clean_sessions is not None and len(prior) > max_clean_sessions:
        prior = prior.sample(n=max_clean_sessions, random_state=RANDOM_SEED).reset_index(drop=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    prior.to_parquet(DUNDEE_CLEAN_CACHE, index=False)
    if logger is not None:
        logger.log(f"[checkpoint] Dundee cleaned cache written {relpath(DUNDEE_CLEAN_CACHE)} ({len(prior)} sessions)")
    report = {
        "dundee_dataset_present": True,
        "dundee_path": relpath(DUNDEE_SESSIONS_ROOT),
        "dundee_sessions_used": int(len(prior)),
        "dundee_parts_used": int(parts_used),
        "source_method": "empirical_dundee_session_sample",
        "max_dundee_sessions": max_clean_sessions,
        "quality_tradeoff": "capped by user" if max_clean_sessions is not None else "none",
        "arrival_hour_quantiles": quantiles(prior["arrival_hour"], [0.1, 0.5, 0.9]),
        "duration_h_quantiles": quantiles(prior["duration_h"], [0.1, 0.5, 0.9]),
        "delivered_energy_kwh_quantiles": quantiles(prior["delivered_energy_kwh"], [0.1, 0.5, 0.9]),
        "avg_power_kw_quantiles": quantiles(prior["avg_power_kw"], [0.5, 0.75, 0.9]),
        "charger_class_counts": prior["charger_class"].value_counts().to_dict(),
    }
    return prior.reset_index(drop=True), clean(report)


def clean_dundee_part(frame: pd.DataFrame, part_name: str) -> pd.DataFrame:
    result = pd.DataFrame()
    result["station_site"] = frame.get("Site", pd.Series("", index=frame.index)).astype(str)
    result["charger_class"] = frame.get("Connector Type", pd.Series("", index=frame.index)).astype(str).map(normalise_charger_class)
    result["delivered_energy_kwh"] = pd.to_numeric(frame.get("Consum(kWh)", pd.Series(dtype=float)), errors="coerce")
    result["duration_h"] = pd.to_timedelta(frame.get("Duration", pd.Series(dtype=str)).astype(str), errors="coerce").dt.total_seconds() / 3600.0
    start = pd.to_datetime(frame.get("Start", pd.Series(dtype=str)), errors="coerce", dayfirst=True)
    result["arrival_hour"] = start.dt.hour + start.dt.minute / 60.0 + start.dt.second / 3600.0
    result["is_weekend"] = start.dt.dayofweek.ge(5).fillna(False)
    result["source_part"] = part_name
    result["avg_power_kw"] = result["delivered_energy_kwh"] / result["duration_h"]
    mask = (
        result["delivered_energy_kwh"].between(0.5, 180.0)
        & result["duration_h"].between(0.08, 24.0)
        & result["arrival_hour"].between(0.0, 24.0)
        & result["avg_power_kw"].between(1.0, 350.0)
    )
    return result[mask].copy()


def fallback_dundee_prior() -> pd.DataFrame:
    rows = []
    for charger_class, p50 in [("AC", 7.0), ("Rapid", 45.0), ("Ultra-Rapid", 95.0)]:
        for hour in [8.0, 12.0, 17.5, 19.0]:
            rows.append(
                {
                    "station_site": "fallback",
                    "charger_class": charger_class,
                    "delivered_energy_kwh": p50 * 1.1,
                    "duration_h": 1.1,
                    "arrival_hour": hour,
                    "is_weekend": False,
                    "source_part": "fallback",
                    "avg_power_kw": p50,
                }
            )
    return pd.DataFrame(rows)


def build_ev_assignment_table(
    public_ev: pd.DataFrame,
    selection: pd.DataFrame,
    nodes: pd.DataFrame,
    polygons: pd.DataFrame,
) -> pd.DataFrame:
    visual_qa = import_visual_qa_module()
    polygon_lookup = visual_qa.build_polygon_lookup(polygons)
    selected_secondary_ids = set(selection["secondary_area_id"].astype(str))
    polygon_items = [(key, geom) for key, geom in polygon_lookup.items() if key in selected_secondary_ids]
    selection_by_secondary = selection.set_index("secondary_area_id").to_dict(orient="index")
    selection_by_area = selection.set_index("area_functional_location").to_dict(orient="index")
    load_nodes = nodes[nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq("load_bus")].copy()
    load_nodes["x_num"] = pd.to_numeric(load_nodes.get("x", pd.Series(dtype=float)), errors="coerce")
    load_nodes["y_num"] = pd.to_numeric(load_nodes.get("y", pd.Series(dtype=float)), errors="coerce")

    rows: list[dict[str, Any]] = []
    for row in public_ev.to_dict(orient="records"):
        station_id = str(row.get("source_asset_id") or row.get("demand_point_id") or row.get("id") or "")
        x = numeric_or_none(row.get("x"))
        y = numeric_or_none(row.get("y"))
        point = Point(x, y) if x is not None and y is not None else None
        existing_inside = bool(row.get("inside_authoritative_polygon"))
        existing_overlap_value = numeric_or_none(row.get("polygon_overlap_count"))
        existing_overlap = int(existing_overlap_value) if existing_overlap_value is not None else 0
        existing_secondary = str(row.get("secondary_area_id") or row.get("new_secondary_area_id") or "")
        if point is not None and existing_inside and existing_overlap == 1 and existing_secondary in selected_secondary_ids:
            containing_unique = [existing_secondary]
        elif point is not None and not existing_inside and existing_overlap == 0:
            containing_unique = []
        else:
            containing_unique = unique_list(containing_polygons(point, polygon_items))
            existing_overlap = int(existing_overlap or len(containing_unique))
        if point is None:
            station_inside = False
            assigned_secondary = ""
            assignment_authority = "missing_station_coordinates"
        elif len(containing_unique) == 1:
            station_inside = True
            assigned_secondary = containing_unique[0]
            assignment_authority = "ukpn_secondary_polygon_containment"
        elif len(containing_unique) > 1 or existing_overlap > 1:
            station_inside = True
            assigned_secondary = str(row.get("secondary_area_id") or row.get("new_secondary_area_id") or "")
            assignment_authority = "ambiguous_overlap_review_only"
        else:
            station_inside = False
            assigned_secondary = str(row.get("secondary_area_id") or row.get("new_secondary_area_id") or "")
            assignment_authority = "outside_polygon_review"

        assigned_area = assigned_secondary.split(":")[-1] if assigned_secondary else str(row.get("area_id") or "")
        selection_row = selection_by_secondary.get(assigned_secondary) or selection_by_area.get(assigned_area) or {}
        in_eligible_case = bool(selection_row.get("label_valid_for_gnn")) and str(selection_row.get("candidate_class")) not in BLOCKED_CLASSES

        bus = nearest_same_secondary_load_bus(load_nodes, assigned_secondary, row, x, y)
        distance = bus.get("station_to_bus_distance_m")
        cross_polygon = bool(bus.get("assigned_bus_secondary_area_id")) and assigned_secondary and str(bus.get("assigned_bus_secondary_area_id")) != assigned_secondary
        reasons: list[str] = []
        production_eligible = bool(row.get("production_assignment_eligible"))
        if point is None:
            reasons.append("missing_station_coordinates")
        if not station_inside:
            reasons.append("outside_polygon_review")
        if len(containing_unique) > 1 or existing_overlap > 1:
            reasons.append("ambiguous_overlap")
        if not production_eligible:
            reasons.append("source_not_production_assignment_eligible")
        if not in_eligible_case:
            reasons.append("secondary_area_not_eligible_for_v3_gnn_labels")
        if not bus.get("assigned_bus_id"):
            reasons.append("no_valid_bus_same_secondary")
        if cross_polygon:
            reasons.append("assigned_bus_in_different_secondary_area")
        if distance is not None and distance > HARD_ASSIGNMENT_DISTANCE_M:
            reasons.append("station_to_bus_distance_above_hard_threshold")
        assignment_valid = not reasons
        warning = distance is not None and WARNING_ASSIGNMENT_DISTANCE_M < distance <= HARD_ASSIGNMENT_DISTANCE_M
        if warning:
            reasons_for_caveat = ["station_to_bus_distance_above_warning_threshold"]
        else:
            reasons_for_caveat = []

        rating_kw, rating_source = infer_station_rating_kw(row)
        rows.append(
            clean(
                {
                    "station_id": station_id,
                    "source_asset_id": row.get("source_asset_id"),
                    "demand_point_id": row.get("demand_point_id"),
                    "station_x": x,
                    "station_y": y,
                    "station_inside_polygon": station_inside,
                    "polygon_overlap_count": int(max(existing_overlap, len(containing_unique))),
                    "containing_secondary_area_ids": containing_unique,
                    "assigned_secondary_area_id": assigned_secondary,
                    "area_functional_location": assigned_area,
                    "topology_candidate_id": selection_row.get("topology_candidate_id"),
                    "candidate_class": selection_row.get("candidate_class"),
                    "in_eligible_v3_case": in_eligible_case,
                    "assigned_bus_id": bus.get("assigned_bus_id"),
                    "assigned_bus_x": bus.get("assigned_bus_x"),
                    "assigned_bus_y": bus.get("assigned_bus_y"),
                    "assigned_bus_secondary_area_id": bus.get("assigned_bus_secondary_area_id"),
                    "station_to_bus_distance_m": distance,
                    "station_near_polygon_boundary": bool(row.get("is_boundary_near")) or (
                        numeric_or_none(row.get("distance_to_polygon_boundary_m")) is not None
                        and float(row.get("distance_to_polygon_boundary_m")) <= WARNING_ASSIGNMENT_DISTANCE_M
                    ),
                    "cross_polygon_assignment": cross_polygon,
                    "assignment_method": "polygon_containment_nearest_same_secondary_load_bus" if assignment_valid else assignment_authority,
                    "assignment_valid_for_labels": assignment_valid,
                    "reason_if_invalid": ";".join(reasons),
                    "assignment_caveat": ";".join(reasons_for_caveat),
                    "station_connector_rating_kw": rating_kw,
                    "station_connector_rating_source": rating_source,
                    "existing_public_ev_kw_proxy": numeric_or_none(row.get("p_base_kw")),
                    "source_method": "UKPN polygon-first assignment output",
                    "caveat": "PyLoVo-backed topology is representative synthetic LV topology, not hidden UKPN cable truth.",
                }
            )
        )
    return pd.DataFrame(rows)


def containing_polygons(point: Point | None, polygon_items: list[tuple[str, Any]]) -> list[str]:
    if point is None:
        return []
    containing: list[str] = []
    px = float(point.x)
    py = float(point.y)
    for secondary_area_id, polygon in polygon_items:
        if not str(secondary_area_id).startswith("phase3_9_secondary_area:"):
            continue
        try:
            minx, miny, maxx, maxy = polygon.bounds
            if px < minx or px > maxx or py < miny or py > maxy:
                continue
            if polygon.contains(point) or polygon.touches(point):
                containing.append(str(secondary_area_id))
        except Exception:
            continue
    return containing


def nearest_same_secondary_load_bus(load_nodes: pd.DataFrame, secondary_area_id: str, source_row: dict[str, Any], x: float | None, y: float | None) -> dict[str, Any]:
    if not secondary_area_id or x is None or y is None:
        return {}
    subset = load_nodes[load_nodes["secondary_area_id"].astype(str).eq(str(secondary_area_id))].copy()
    if subset.empty:
        return {}
    demand_id = str(source_row.get("demand_point_id") or "")
    linked = subset[subset.get("linked_demand_point_id", pd.Series(dtype=str)).astype(str).eq(demand_id)]
    if not linked.empty:
        subset = linked.copy()
    subset = subset[subset["x_num"].notna() & subset["y_num"].notna()].copy()
    if subset.empty:
        return {}
    distances = np.hypot(subset["x_num"].astype(float).to_numpy() - float(x), subset["y_num"].astype(float).to_numpy() - float(y))
    best_position = int(np.argmin(distances))
    best = subset.iloc[best_position]
    return {
        "assigned_bus_id": str(best.get("electrical_node_id")),
        "assigned_bus_x": float(best["x_num"]),
        "assigned_bus_y": float(best["y_num"]),
        "assigned_bus_secondary_area_id": str(best.get("secondary_area_id")),
        "station_to_bus_distance_m": float(distances[best_position]),
    }


def infer_station_rating_kw(row: dict[str, Any]) -> tuple[float | None, str]:
    public_capacity = numeric_or_none(row.get("public_ev_capacity_kw"))
    if public_capacity is not None and public_capacity > 0:
        return public_capacity, "public_ev_capacity_kw"
    return None, "missing_connector_rating_infer_from_dundee"


def generate_initial_scenarios(
    *,
    eligible: pd.DataFrame,
    ev_assignment: pd.DataFrame,
    dundee_prior: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    injection_rows: list[dict[str, Any]] = []

    valid_assignments = ev_assignment[ev_assignment["assignment_valid_for_labels"].fillna(False).astype(bool)].copy()
    for row in eligible.sort_values("area_functional_location").to_dict(orient="records"):
        candidate_id = str(row["topology_candidate_id"])
        secondary_area_id = str(row["secondary_area_id"])
        area = area_name(row)
        station_rows = valid_assignments[valid_assignments["assigned_secondary_area_id"].astype(str).eq(secondary_area_id)].copy()
        for family in INITIAL_SCENARIO_FAMILIES:
            scenario_id = scenario_id_for(area, family)
            seed = stable_seed(f"{scenario_id}:{RANDOM_SEED}")
            scenario_profile_rows = generate_station_profile_rows(
                scenario_id=scenario_id,
                scenario_family=family,
                station_rows=station_rows,
                dundee_prior=dundee_prior,
                random_seed=seed,
                alpha=1.0,
                target_sigma=None,
                source_scenario_id="",
            )
            scenario_injections = aggregate_bus_injections(
                scenario_id=scenario_id,
                topology_candidate_id=candidate_id,
                secondary_area_id=secondary_area_id,
                area=area,
                scenario_family=family,
                profiles=pd.DataFrame(scenario_profile_rows),
                station_rows=station_rows,
            )
            profile_rows.extend(scenario_profile_rows)
            injection_rows.extend(scenario_injections)
            total_energy = sum(float(item.get("p_kw") or 0.0) * DELTA_T_HOURS for item in scenario_profile_rows)
            manifest_rows.append(
                clean(
                    {
                        "scenario_id": scenario_id,
                        "scenario_family": family,
                        "topology_candidate_id": candidate_id,
                        "secondary_area_id": secondary_area_id,
                        "area_functional_location": area,
                        "topology_snapshot_id": V3_SNAPSHOT_ID,
                        "station_count": int(len(station_rows)),
                        "valid_station_count": int(len(station_rows)),
                        "total_ev_energy_kwh": total_energy,
                        "alpha": 1.0,
                        "target_sigma": None,
                        "achieved_sigma": None,
                        "binary_search_iterations": None,
                        "source_scenario_id": "",
                        "source_method": "Dundee empirical public EV sessions",
                        "sampled_from_dataset": "Dundee",
                        "caveat": "behavioural prior, not London/UKPN ground truth",
                        "random_seed": seed,
                        "base_multiplier": BASE_MULTIPLIERS[family],
                    }
                )
            )

    return (
        pd.DataFrame(manifest_rows),
        ensure_profile_schema(pd.DataFrame(profile_rows)),
        ensure_bus_injection_schema(pd.DataFrame(injection_rows)),
    )


def generate_station_profile_rows(
    *,
    scenario_id: str,
    scenario_family: str,
    station_rows: pd.DataFrame,
    dundee_prior: pd.DataFrame,
    random_seed: int,
    alpha: float,
    target_sigma: float | None,
    source_scenario_id: str,
) -> list[dict[str, Any]]:
    if scenario_family == "base_no_ev" or station_rows.empty:
        return []
    rng = np.random.default_rng(random_seed)
    rows: list[dict[str, Any]] = []
    for station in station_rows.to_dict(orient="records"):
        rating_kw = numeric_or_none(station.get("station_connector_rating_kw"))
        charger_class = station_charger_class(station)
        session_count = session_count_for_station(scenario_family, station)
        for session_number in range(session_count):
            params = sample_session_params(dundee_prior, rng, charger_class, scenario_family)
            pmax_kw, pmax_source = choose_pmax_kw(
                station=station,
                dundee_prior=dundee_prior,
                charger_class=charger_class,
                scenario_family=scenario_family,
                station_rating_kw=rating_kw,
            )
            session = make_session_profile(
                scenario_id=scenario_id,
                scenario_family=scenario_family,
                station=station,
                session_number=session_number,
                params=params,
                pmax_kw=pmax_kw,
                pmax_source=pmax_source,
                alpha=alpha,
                target_sigma=target_sigma,
                source_scenario_id=source_scenario_id,
            )
            rows.extend(session)
    return rows


def sample_session_params(dundee_prior: pd.DataFrame, rng: np.random.Generator, charger_class: str, scenario_family: str) -> dict[str, Any]:
    subset = dundee_prior[dundee_prior["charger_class"].astype(str).eq(charger_class)]
    if subset.empty:
        subset = dundee_prior
    if scenario_family == "rapid_charger_cluster":
        rapid = dundee_prior[dundee_prior["charger_class"].astype(str).isin(["Rapid", "Ultra-Rapid"])]
        if not rapid.empty:
            subset = rapid
    idx = int(rng.integers(0, len(subset)))
    base = subset.iloc[idx].to_dict()
    if scenario_family == "evening_peak_cluster":
        base["arrival_hour"] = float(np.clip(rng.normal(18.2, 1.1), 15.5, 22.5))
    elif scenario_family == "rapid_charger_cluster":
        base["duration_h"] = float(np.clip(base["duration_h"], 0.25, 2.25))
        base["arrival_hour"] = float(np.clip(rng.normal(16.5, 3.0), 8.0, 23.5))
    elif scenario_family == "low_public_ev":
        base["delivered_energy_kwh"] = float(max(2.0, base["delivered_energy_kwh"] * 0.55))
    elif scenario_family == "high_public_ev":
        base["delivered_energy_kwh"] = float(base["delivered_energy_kwh"] * 1.25)
    return base


def make_session_profile(
    *,
    scenario_id: str,
    scenario_family: str,
    station: dict[str, Any],
    session_number: int,
    params: dict[str, Any],
    pmax_kw: float,
    pmax_source: str,
    alpha: float,
    target_sigma: float | None,
    source_scenario_id: str,
) -> list[dict[str, Any]]:
    station_id = str(station["station_id"])
    arrival = float(params["arrival_hour"]) % 24.0
    duration = float(np.clip(params["duration_h"], DELTA_T_HOURS, 24.0))
    requested_energy = max(0.0, float(params["delivered_energy_kwh"]) * alpha)
    pmax = max(0.1, float(pmax_kw) * alpha)
    profile_kw, delivered, missing, truncated = allocate_session_profile(arrival, duration, requested_energy, pmax)
    departure = arrival + duration
    session_id = f"{scenario_id}__{safe_name(station_id)}__s{session_number:02d}"
    rows: list[dict[str, Any]] = []
    for time_index, p_kw in enumerate(profile_kw):
        rows.append(
            clean(
                {
                    "scenario_id": scenario_id,
                    "scenario_family": scenario_family,
                    "session_id": session_id,
                    "station_id": station_id,
                    "assigned_bus_id": station.get("assigned_bus_id"),
                    "secondary_area_id": station.get("assigned_secondary_area_id"),
                    "area_functional_location": station.get("area_functional_location"),
                    "time_index": int(time_index),
                    "delta_t_hours": DELTA_T_HOURS,
                    "arrival_time_h": arrival,
                    "departure_time_h": departure,
                    "duration_h": duration,
                    "requested_energy_kwh": requested_energy,
                    "delivered_energy_kwh": delivered,
                    "missing_energy_kwh": missing,
                    "max_power_kw": pmax,
                    "p_kw": float(p_kw),
                    "q_kvar": float(p_kw * math.tan(math.acos(POWER_FACTOR))),
                    "energy_truncated": truncated,
                    "connector_power_source": pmax_source,
                    "source_method": "Dundee empirical public EV session synthesis",
                    "sampled_from_dataset": "Dundee",
                    "caveat": "behavioural prior, not London/UKPN ground truth",
                    "random_seed": stable_seed(session_id),
                    "alpha": alpha,
                    "target_sigma": target_sigma,
                    "source_scenario_id": source_scenario_id,
                }
            )
        )
    return rows


def allocate_session_profile(arrival_h: float, duration_h: float, energy_kwh: float, pmax_kw: float) -> tuple[np.ndarray, float, float, bool]:
    profile = np.zeros(TIMESTEPS, dtype=float)
    if energy_kwh <= 0 or pmax_kw <= 0:
        return profile, 0.0, 0.0, False
    overlaps = session_overlaps(arrival_h, duration_h)
    if not overlaps:
        overlaps[int(math.floor(arrival_h / DELTA_T_HOURS)) % TIMESTEPS] = DELTA_T_HOURS
    p_flat = min(pmax_kw, energy_kwh / max(duration_h, 1e-9))
    delivered = 0.0
    for step, hours in overlaps.items():
        step_energy = min(p_flat * hours, pmax_kw * hours)
        profile[step] += step_energy / DELTA_T_HOURS
        delivered += step_energy
    remaining = max(0.0, energy_kwh - delivered)
    if remaining > 1e-9:
        for step, hours in sorted(overlaps.items()):
            headroom = max(0.0, pmax_kw * hours - profile[step] * DELTA_T_HOURS)
            if headroom <= 0:
                continue
            add = min(headroom, remaining)
            profile[step] += add / DELTA_T_HOURS
            remaining -= add
            delivered += add
            if remaining <= 1e-9:
                break
    missing = max(0.0, energy_kwh - delivered)
    return profile, delivered, missing, missing > 1e-6


def session_overlaps(arrival_h: float, duration_h: float) -> dict[int, float]:
    intervals: list[tuple[float, float]] = []
    end = arrival_h + duration_h
    if end <= 24.0:
        intervals.append((arrival_h, end))
    else:
        intervals.append((arrival_h, 24.0))
        intervals.append((0.0, end - 24.0))
    overlaps: dict[int, float] = {}
    for start, end in intervals:
        for step in range(TIMESTEPS):
            step_start = step * DELTA_T_HOURS
            step_end = step_start + DELTA_T_HOURS
            overlap = max(0.0, min(end, step_end) - max(start, step_start))
            if overlap > 1e-9:
                overlaps[step] = overlaps.get(step, 0.0) + overlap
    return overlaps


def aggregate_bus_injections(
    *,
    scenario_id: str,
    topology_candidate_id: str,
    secondary_area_id: str,
    area: str,
    scenario_family: str,
    profiles: pd.DataFrame,
    station_rows: pd.DataFrame,
) -> list[dict[str, Any]]:
    if profiles.empty:
        return []
    grouped = profiles.groupby(["assigned_bus_id", "time_index"], dropna=False).agg(
        p_ev_kw=("p_kw", "sum"),
        q_ev_kvar=("q_kvar", "sum"),
        ev_energy_kwh=("p_kw", lambda s: float(s.sum()) * DELTA_T_HOURS),
        session_count=("session_id", "nunique"),
        station_count=("station_id", "nunique"),
    ).reset_index()
    bus_coords = station_rows.drop_duplicates("assigned_bus_id").set_index("assigned_bus_id").to_dict(orient="index") if not station_rows.empty else {}
    rows: list[dict[str, Any]] = []
    for row in grouped.to_dict(orient="records"):
        bus = bus_coords.get(row["assigned_bus_id"], {})
        rows.append(
            clean(
                {
                    "scenario_id": scenario_id,
                    "scenario_family": scenario_family,
                    "topology_candidate_id": topology_candidate_id,
                    "secondary_area_id": secondary_area_id,
                    "area_functional_location": area,
                    "assigned_bus_id": row["assigned_bus_id"],
                    "assigned_bus_x": bus.get("assigned_bus_x"),
                    "assigned_bus_y": bus.get("assigned_bus_y"),
                    "time_index": int(row["time_index"]),
                    "p_ev_kw": float(row["p_ev_kw"]),
                    "q_ev_kvar": float(row["q_ev_kvar"]),
                    "ev_energy_kwh": float(row["ev_energy_kwh"]),
                    "session_count": int(row["session_count"]),
                    "station_count": int(row["station_count"]),
                    "source_method": "aggregated_synthetic_public_ev_sessions",
                    "sampled_from_dataset": "Dundee",
                    "caveat": "behavioural prior, not London/UKPN ground truth",
                }
            )
        )
    return rows


def generate_boundary_scenarios(
    *,
    pf3: Any,
    eligible: pd.DataFrame,
    contexts: dict[str, dict[str, Any]],
    base_manifest: pd.DataFrame,
    base_station_profiles: pd.DataFrame,
    base_bus_injections: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
    boundary_targets: list[float] | None = None,
    boundary_iterations: int = 10,
    max_boundary_areas: int | None = None,
    completed_boundary: set[str] | None = None,
    logger: RunLogger | None = None,
    run_config: RunConfig | None = None,
    start_time: float | None = None,
    existing_labels: list[dict[str, Any]] | None = None,
    existing_steps: list[dict[str, Any]] | None = None,
    existing_events: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_rows: list[dict[str, Any]] = []
    profile_frames: list[pd.DataFrame] = []
    injection_frames: list[pd.DataFrame] = []
    labels: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    targets = boundary_targets or BOUNDARY_TARGETS
    completed_boundary = completed_boundary or set()
    medium_manifest = base_manifest[base_manifest["scenario_family"].astype(str).eq("medium_public_ev")].copy()
    if max_boundary_areas is not None and len(medium_manifest) > max_boundary_areas:
        medium_manifest["boundary_rank"] = pd.to_numeric(medium_manifest.get("achieved_sigma", pd.Series(dtype=float)), errors="coerce").fillna(-1.0)
        medium_manifest = medium_manifest.sort_values(["boundary_rank", "area_functional_location"], ascending=[False, True]).head(max_boundary_areas)
    total_boundary = int(len(medium_manifest) * len(targets))
    completed_count = 0
    for row in medium_manifest.to_dict(orient="records"):
        source_id = str(row["scenario_id"])
        source_injections = base_bus_injections[base_bus_injections["scenario_id"].astype(str).eq(source_id)].copy()
        if source_injections.empty or float(source_injections["p_ev_kw"].sum()) <= 0:
            continue
        context = contexts.get(str(row["topology_candidate_id"]))
        if context is None:
            continue
        source_profiles = base_station_profiles[base_station_profiles["scenario_id"].astype(str).eq(source_id)].copy()
        base_sigma = numeric_or_none(row.get("achieved_sigma"))
        for target in targets:
            scenario_id = scenario_id_for(row["area_functional_location"], f"boundary_near_limit_search_sigma_{int(target * 100):03d}")
            if scenario_id in completed_boundary:
                if logger is not None:
                    logger.log(f"[resume] boundary scenario already completed {scenario_id}")
                continue
            if run_config is not None and start_time is not None and timed_out(run_config, start_time):
                if logger is not None:
                    logger.log("[timeout] stopping cleanly before next boundary scenario")
                break
            alpha, achieved, iterations, label, step_rows, event = binary_search_boundary_alpha(
                pf3=pf3,
                context=context,
                source_manifest=row,
                source_injections=source_injections,
                target_sigma=target,
                scenario_id=scenario_id,
                profiles=profiles,
                thresholds=thresholds,
                boundary_iterations=boundary_iterations,
            )
            scaled_injections = scale_injection_frame(source_injections, scenario_id, "boundary_near_limit_search", alpha, target, source_id)
            scaled_profiles = scale_profile_frame(source_profiles, scenario_id, "boundary_near_limit_search", alpha, target, source_id)
            manifest_rows.append(
                clean(
                    {
                        "scenario_id": scenario_id,
                        "scenario_family": "boundary_near_limit_search",
                        "topology_candidate_id": row["topology_candidate_id"],
                        "secondary_area_id": row["secondary_area_id"],
                        "area_functional_location": row["area_functional_location"],
                        "topology_snapshot_id": V3_SNAPSHOT_ID,
                        "station_count": row.get("station_count"),
                        "valid_station_count": row.get("valid_station_count"),
                        "total_ev_energy_kwh": float(scaled_injections["ev_energy_kwh"].sum()) if not scaled_injections.empty else 0.0,
                        "alpha": alpha,
                        "target_sigma": target,
                        "achieved_sigma": achieved,
                        "binary_search_iterations": iterations,
                        "source_scenario_id": source_id,
                        "source_method": "binary_search_scaled_ev_load_to_stress_boundary",
                        "sampled_from_dataset": "Dundee",
                        "caveat": "behavioural prior, not London/UKPN ground truth",
                        "random_seed": stable_seed(scenario_id),
                        "base_multiplier": BASE_MULTIPLIERS["boundary_near_limit_search"],
                        "source_sigma": base_sigma,
                    }
                )
            )
            if not scaled_injections.empty:
                injection_frames.append(scaled_injections)
            if not scaled_profiles.empty:
                profile_frames.append(scaled_profiles)
            labels.append(label)
            steps.extend(step_rows)
            events.append(event)
            completed_boundary.add(scenario_id)
            completed_count += 1
            if logger is not None and start_time is not None:
                log_scenario_progress(logger, "boundary", completed_count, total_boundary, start_time, {"scenario_id": scenario_id, "area_functional_location": row["area_functional_location"], "scenario_family": "boundary_near_limit_search"}, label, LABELS_PARTIAL)
            write_json(BOUNDARY_COMPLETED_SCENARIOS_JSON, {"completed_scenario_ids": sorted(completed_boundary), "updated_at_utc": now_utc()})
            if labels and logger is not None and run_config is not None and start_time is not None:
                combined_labels = list(existing_labels or []) + labels
                combined_steps = list(existing_steps or []) + steps
                combined_events = list(existing_events or []) + events
                write_pf_checkpoints(
                    combined_labels,
                    combined_steps,
                    combined_events,
                    set(pd.DataFrame(combined_labels)["scenario_id"].astype(str)) if combined_labels else set(),
                    logger,
                    run_config,
                    stage="boundary",
                    total=total_boundary,
                    start_time=start_time,
                    scenario={"scenario_id": scenario_id, "area_functional_location": row["area_functional_location"]},
                )
                write_progress_status(run_config, "boundary", completed_count, total_boundary, completed_count, total_boundary, start_time, {"scenario_id": scenario_id, "area_functional_location": row["area_functional_location"]}, "PARTIAL")

    return (
        pd.DataFrame(manifest_rows),
        ensure_profile_schema(pd.concat(profile_frames, ignore_index=True) if profile_frames else pd.DataFrame()),
        ensure_bus_injection_schema(pd.concat(injection_frames, ignore_index=True) if injection_frames else pd.DataFrame()),
        labels,
        steps,
        events,
    )


def binary_search_boundary_alpha(
    *,
    pf3: Any,
    context: dict[str, Any],
    source_manifest: dict[str, Any],
    source_injections: pd.DataFrame,
    target_sigma: float,
    scenario_id: str,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
    boundary_iterations: int = 10,
) -> tuple[float, float, int, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    def evaluate(alpha_value: float) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        scaled = scale_injection_frame(source_injections, scenario_id, "boundary_near_limit_search", alpha_value, target_sigma, str(source_manifest["scenario_id"]))
        scenario = dict(source_manifest)
        scenario.update(
            {
                "scenario_id": scenario_id,
                "scenario_family": "boundary_near_limit_search",
                "alpha": alpha_value,
                "target_sigma": target_sigma,
                "source_scenario_id": source_manifest["scenario_id"],
                "base_multiplier": BASE_MULTIPLIERS["boundary_near_limit_search"],
            }
        )
        return run_pf_scenario(
            pf3=pf3,
            context=context,
            scenario=scenario,
            bus_injections=scaled,
            profiles=profiles,
            thresholds=thresholds,
        )

    low = 0.0
    high = 1.0
    low_label, _, _ = evaluate(low)
    low_sigma = float(low_label["sigma_max"])
    high_label, _, _ = evaluate(high)
    high_sigma = float(high_label["sigma_max"])
    grow_iterations = 0
    while high_sigma < target_sigma and high < 8.0:
        high *= 2.0
        high_label, _, _ = evaluate(high)
        high_sigma = float(high_label["sigma_max"])
        grow_iterations += 1

    if low_sigma >= target_sigma:
        final_alpha = 0.0
        iterations = grow_iterations
    else:
        iterations = grow_iterations
        for _ in range(boundary_iterations):
            mid = (low + high) / 2.0
            mid_label, _, _ = evaluate(mid)
            mid_sigma = float(mid_label["sigma_max"])
            if mid_sigma < target_sigma:
                low = mid
            else:
                high = mid
            iterations += 1
        final_alpha = high
    label, steps, event = evaluate(final_alpha)
    achieved = float(label["sigma_max"])
    label["alpha"] = final_alpha
    label["target_sigma"] = target_sigma
    label["achieved_sigma"] = achieved
    label["binary_search_iterations"] = iterations
    label["source_scenario_id"] = source_manifest["scenario_id"]
    event["alpha"] = final_alpha
    event["target_sigma"] = target_sigma
    event["achieved_sigma"] = achieved
    event["binary_search_iterations"] = iterations
    event["source_scenario_id"] = source_manifest["scenario_id"]
    return final_alpha, achieved, iterations, label, steps, event


def scale_injection_frame(source: pd.DataFrame, scenario_id: str, family: str, alpha: float, target_sigma: float | None, source_scenario_id: str) -> pd.DataFrame:
    if source.empty:
        return source.copy()
    frame = source.copy()
    frame["scenario_id"] = scenario_id
    frame["scenario_family"] = family
    for col in ["p_ev_kw", "q_ev_kvar", "ev_energy_kwh"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0) * alpha
    frame["alpha"] = alpha
    frame["target_sigma"] = target_sigma
    frame["source_scenario_id"] = source_scenario_id
    return frame


def scale_profile_frame(source: pd.DataFrame, scenario_id: str, family: str, alpha: float, target_sigma: float | None, source_scenario_id: str) -> pd.DataFrame:
    if source.empty:
        return source.copy()
    frame = source.copy()
    frame["scenario_id"] = scenario_id
    frame["scenario_family"] = family
    frame["session_id"] = frame["session_id"].astype(str).map(lambda value: f"{scenario_id}__{safe_name(value)[-48:]}")
    for col in ["p_kw", "q_kvar", "requested_energy_kwh", "delivered_energy_kwh", "missing_energy_kwh", "max_power_kw"]:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0) * alpha
    frame["alpha"] = alpha
    frame["target_sigma"] = target_sigma
    frame["source_scenario_id"] = source_scenario_id
    return frame


def build_pf_contexts(
    eligible: pd.DataFrame,
    candidates: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
    pandapower_builder: Any,
    pf3: Any,
) -> dict[str, dict[str, Any]]:
    contexts: dict[str, dict[str, Any]] = {}
    for row in eligible.to_dict(orient="records"):
        candidate_id = str(row["topology_candidate_id"])
        candidate = candidates[candidates["topology_candidate_id"].astype(str).eq(candidate_id)]
        if candidate.empty:
            continue
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(str(row["secondary_area_id"]))].copy()
        base_net, build_issues, load_audit = pandapower_builder.build_net(
            candidate.iloc[0].to_dict(),
            candidate_nodes,
            candidate_edges,
            candidate_demands,
        )
        if build_issues:
            contexts[candidate_id] = {"build_issues": build_issues, "selection_row": row}
            continue
        contexts[candidate_id] = {
            "base_net": base_net,
            "load_meta": pf3.build_load_metadata(base_net, candidate_demands),
            "selection_row": row,
            "build_issues": [],
            "load_audit": load_audit,
            "bus_by_node_id": {
                str(bus.get("electrical_node_id", bus.get("name", idx))): int(idx)
                for idx, bus in base_net.bus.iterrows()
            },
        }
    return contexts


def run_pf_scenario(
    *,
    pf3: Any,
    context: dict[str, Any],
    scenario: dict[str, Any],
    bus_injections: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if context.get("build_issues"):
        return build_missing_context_label(scenario, thresholds)
    net = copy.deepcopy(context["base_net"])
    scenario_id = str(scenario["scenario_id"])
    scenario_family = str(scenario["scenario_family"])
    load_meta = context["load_meta"]
    bus_by_node_id = context["bus_by_node_id"]
    ev_load_indices = create_ev_loads(net, bus_by_node_id, bus_injections)
    injection_by_step = build_injection_lookup(bus_injections)

    steps: list[dict[str, Any]] = []
    stress_candidates: list[dict[str, Any]] = []
    nonconverged = False
    first_failure_step: int | None = None
    for time_index in range(TIMESTEPS):
        apply_base_loads_for_ev_scenario(net, load_meta, scenario_family, profiles, time_index)
        apply_ev_injections(net, ev_load_indices, injection_by_step.get(time_index, {}))
        solve = pf3.solve_step(net, thresholds)
        if not solve.pf_converged:
            nonconverged = True
            if first_failure_step is None:
                first_failure_step = time_index
        critical = {"time_index": time_index, **solve.critical}
        stress_candidates.append(critical)
        steps.append(
            clean(
                {
                    "scenario_id": scenario_id,
                    "time_index": time_index,
                    "sigma_t": solve.sigma_t,
                    "v_min_pu": solve.v_min_pu,
                    "v_max_pu": solve.v_max_pu,
                    "max_line_loading_percent": solve.max_line_loading_percent,
                    "max_trafo_loading_percent": solve.max_trafo_loading_percent,
                    "critical_asset_id": solve.critical.get("critical_asset_id"),
                    "critical_asset_type": solve.critical.get("critical_asset_type"),
                    "critical_constraint_family": solve.critical.get("critical_constraint_family"),
                    "pf_converged": solve.pf_converged,
                    "solver_error": solve.error,
                    "topology_candidate_id": scenario["topology_candidate_id"],
                    "secondary_area_id": scenario["secondary_area_id"],
                    "scenario_family": scenario_family,
                    "alpha": scenario.get("alpha"),
                    "target_sigma": scenario.get("target_sigma"),
                }
            )
        )

    if nonconverged:
        critical = {
            "time_index": first_failure_step,
            "critical_constraint_family": "nonconvergence",
            "critical_asset_id": scenario["topology_candidate_id"],
            "critical_asset_type": "network",
            "raw_margin": None,
            "normalized_stress": thresholds["SIGMA_FAIL"],
        }
        sigma_max = thresholds["SIGMA_FAIL"]
        primary_class = "INFEASIBLE"
        subtier = None
        label_valid = False
        reason = "PF did not converge for at least one timestep; stored as INFEASIBLE, not physical VIOLATION."
    else:
        critical = max(stress_candidates, key=lambda item: float(item.get("normalized_stress") or 0.0))
        sigma_max = float(critical.get("normalized_stress") or 0.0)
        primary_class, subtier = pf3.classify_stress(sigma_max, stress_candidates, thresholds)
        label_valid = True
        reason = ""

    step_df = pd.DataFrame(steps)
    label = {
        "scenario_id": scenario_id,
        "topology_candidate_id": scenario["topology_candidate_id"],
        "secondary_area_id": scenario["secondary_area_id"],
        "topology_snapshot_id": V3_SNAPSHOT_ID,
        "pf_converged": not nonconverged,
        "primary_class": primary_class,
        "subtier": subtier,
        "sigma_max": sigma_max,
        "critical_time_index": critical.get("time_index"),
        "critical_constraint_family": critical.get("critical_constraint_family"),
        "critical_asset_id": critical.get("critical_asset_id"),
        "critical_asset_type": critical.get("critical_asset_type"),
        "raw_margin": critical.get("raw_margin"),
        "normalized_stress": critical.get("normalized_stress"),
        "v_min_pu": min_nullable(step_df["v_min_pu"]),
        "v_max_pu": max_nullable(step_df["v_max_pu"]),
        "max_line_loading_percent": max_nullable(step_df["max_line_loading_percent"]),
        "max_trafo_loading_percent": max_nullable(step_df["max_trafo_loading_percent"]),
        "label_valid_for_gnn": label_valid,
        "reason_if_not_valid": reason,
        "scenario_family": scenario_family,
        "area_functional_location": scenario.get("area_functional_location"),
        "candidate_class": scenario.get("candidate_class") or context["selection_row"].get("candidate_class"),
        "alpha": scenario.get("alpha"),
        "target_sigma": scenario.get("target_sigma"),
        "source_scenario_id": scenario.get("source_scenario_id"),
    }
    event = {**label, "critical_event_kind": "scenario_argmax_stress"}
    return clean(label), steps, clean(event)


def create_ev_loads(net: Any, bus_by_node_id: dict[str, int], bus_injections: pd.DataFrame) -> dict[str, int]:
    indices: dict[str, int] = {}
    if bus_injections.empty:
        return indices
    for bus_id in sorted(set(bus_injections["assigned_bus_id"].dropna().astype(str))):
        bus_idx = bus_by_node_id.get(bus_id)
        if bus_idx is None:
            continue
        idx = pp.create_load(net, bus=bus_idx, p_mw=0.0, q_mvar=0.0, name=f"synthetic_ev:{bus_id}")
        net.load.loc[idx, "demand_point_id"] = f"synthetic_public_ev:{bus_id}"
        net.load.loc[idx, "demand_type"] = "synthetic_public_ev"
        net.load.loc[idx, "source_class"] = "pylovo_v3_dundee_style_public_ev_synthesis"
        net.load.loc[idx, "production_eligible"] = True
        indices[bus_id] = int(idx)
    return indices


def build_injection_lookup(bus_injections: pd.DataFrame) -> dict[int, dict[str, tuple[float, float]]]:
    lookup: dict[int, dict[str, tuple[float, float]]] = {}
    if bus_injections.empty:
        return lookup
    for row in bus_injections.to_dict(orient="records"):
        time_index = int(row["time_index"])
        bus_id = str(row["assigned_bus_id"])
        lookup.setdefault(time_index, {})[bus_id] = (
            float(row.get("p_ev_kw") or 0.0) / 1000.0,
            float(row.get("q_ev_kvar") or 0.0) / 1000.0,
        )
    return lookup


def apply_base_loads_for_ev_scenario(net: Any, load_meta: pd.DataFrame, scenario_family: str, profiles: dict[str, np.ndarray], time_index: int) -> None:
    if load_meta.empty:
        return
    base_shape = float(profiles["base"][time_index])
    boost = float(profiles["evening_boost"][time_index])
    base_scale = BASE_MULTIPLIERS.get(scenario_family, 1.0) * base_shape
    if scenario_family == "evening_peak_cluster":
        base_scale *= boost * 1.05
    for item in load_meta.to_dict(orient="records"):
        idx = int(item["load_index"])
        if bool(item.get("is_public_ev")):
            net.load.loc[idx, "p_mw"] = 0.0
            net.load.loc[idx, "q_mvar"] = 0.0
            continue
        net.load.loc[idx, "p_mw"] = float(item["base_p_mw"]) * base_scale
        net.load.loc[idx, "q_mvar"] = float(item["base_q_mvar"]) * base_scale


def apply_ev_injections(net: Any, ev_load_indices: dict[str, int], injections: dict[str, tuple[float, float]]) -> None:
    for bus_id, idx in ev_load_indices.items():
        p_mw, q_mvar = injections.get(bus_id, (0.0, 0.0))
        net.load.loc[idx, "p_mw"] = p_mw
        net.load.loc[idx, "q_mvar"] = q_mvar


def build_missing_context_label(scenario: dict[str, Any], thresholds: dict[str, float]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    label = {
        "scenario_id": scenario["scenario_id"],
        "topology_candidate_id": scenario["topology_candidate_id"],
        "secondary_area_id": scenario["secondary_area_id"],
        "topology_snapshot_id": V3_SNAPSHOT_ID,
        "pf_converged": False,
        "primary_class": "INFEASIBLE",
        "subtier": None,
        "sigma_max": thresholds["SIGMA_FAIL"],
        "critical_time_index": 0,
        "critical_constraint_family": "network_build_issue",
        "critical_asset_id": scenario["topology_candidate_id"],
        "critical_asset_type": "network",
        "raw_margin": None,
        "normalized_stress": thresholds["SIGMA_FAIL"],
        "v_min_pu": None,
        "v_max_pu": None,
        "max_line_loading_percent": None,
        "max_trafo_loading_percent": None,
        "label_valid_for_gnn": False,
        "reason_if_not_valid": "Pandapower network build issue for EV expanded scenario.",
        "scenario_family": scenario["scenario_family"],
        "area_functional_location": scenario.get("area_functional_location"),
        "candidate_class": scenario.get("candidate_class"),
        "alpha": scenario.get("alpha"),
        "target_sigma": scenario.get("target_sigma"),
        "source_scenario_id": scenario.get("source_scenario_id"),
    }
    steps = []
    for time_index in range(TIMESTEPS):
        steps.append(
            {
                "scenario_id": scenario["scenario_id"],
                "time_index": time_index,
                "sigma_t": thresholds["SIGMA_FAIL"],
                "v_min_pu": None,
                "v_max_pu": None,
                "max_line_loading_percent": None,
                "max_trafo_loading_percent": None,
                "critical_asset_id": scenario["topology_candidate_id"],
                "critical_asset_type": "network",
                "critical_constraint_family": "network_build_issue",
                "pf_converged": False,
                "solver_error": "network_build_issue",
                "topology_candidate_id": scenario["topology_candidate_id"],
                "secondary_area_id": scenario["secondary_area_id"],
                "scenario_family": scenario["scenario_family"],
            }
        )
    return clean(label), clean(steps), clean({**label, "critical_event_kind": "scenario_argmax_stress"})


def eligible_cases(selection: pd.DataFrame, visual_audit: pd.DataFrame) -> pd.DataFrame:
    visual_ok_ids = set(
        visual_audit.loc[visual_audit["visual_hard_issue_count"].fillna(0).astype(int).eq(0), "topology_candidate_id"].astype(str)
    )
    eligible = selection[
        selection["label_valid_for_gnn"].fillna(False).astype(bool)
        & ~selection["candidate_class"].astype(str).isin(BLOCKED_CLASSES)
        & selection["topology_candidate_id"].astype(str).isin(visual_ok_ids)
    ].copy()
    return eligible.sort_values("area_functional_location").reset_index(drop=True)


def update_manifest_with_label_results(manifest: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if manifest.empty or labels.empty:
        return manifest
    cols = ["scenario_id", "sigma_max", "primary_class", "subtier", "pf_converged", "label_valid_for_gnn"]
    merged = manifest.drop(columns=[col for col in ["achieved_sigma", "primary_class", "subtier", "pf_converged", "label_valid_for_gnn"] if col in manifest.columns])
    label_subset = labels[cols].rename(columns={"sigma_max": "achieved_sigma"})
    return merged.merge(label_subset, on="scenario_id", how="left")


def build_scenario_report(
    *,
    selection: pd.DataFrame,
    eligible: pd.DataFrame,
    ev_assignment: pd.DataFrame,
    scenario_manifest: pd.DataFrame,
    station_profiles: pd.DataFrame,
    bus_injections: pd.DataFrame,
    labels: pd.DataFrame,
    visual_report: dict[str, Any],
    visual_audit: pd.DataFrame,
    prior_visual: dict[str, Any],
    dundee_report: dict[str, Any],
    classification: pd.DataFrame,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    energy_ok = energy_conservation_ok(station_profiles)
    visual_hard_by_candidate = visual_hard_candidates(visual_audit)
    label_visual_leakage = labels[
        labels["label_valid_for_gnn"].fillna(False).astype(bool)
        & labels["topology_candidate_id"].astype(str).isin(visual_hard_by_candidate)
    ] if not labels.empty else pd.DataFrame()
    no_leakage = no_artifact_no_load_visual_leakage(labels, selection, visual_hard_by_candidate)
    boundary_near = boundary_near_sigma_count(labels)
    screenshot_count = int(visual_report.get("summary", {}).get("screenshot_count", 0))
    expected_initial = int(len(eligible) * len(INITIAL_SCENARIO_FAMILIES))
    acceptance = {
        "ev_schedule_synthesis_script_exists": (SCENARIO_FACTORY_ROOT / "pylovo_v3_ev_schedule_synthesis.py").exists(),
        "visual_ev_topology_qa_script_exists": (SCENARIO_FACTORY_ROOT / "pylovo_v3_visual_ev_topology_qa.py").exists(),
        "every_area_has_gis_and_schematic_screenshots": bool(visual_report.get("acceptance_gates", {}).get("every_area_has_gis_and_schematic_screenshots")),
        "no_visual_hard_issue_enters_gnn_labels": label_visual_leakage.empty,
        "every_ev_production_assignment_polygon_first_or_caveated": polygon_first_assignment_ok(ev_assignment),
        "energy_conservation_passes_within_tolerance": energy_ok,
        "expanded_pf_labels_exist": not labels.empty and LABELS_PARQUET.exists(),
        "boundary_scenarios_exist_near_sigma_1": boundary_near > 0,
        "no_artefact_no_load_visual_hard_issue_leakage": no_leakage,
        "labels_exist_for_every_initial_eligible_case_and_scenario": int(len(scenario_manifest[scenario_manifest["scenario_family"].isin(INITIAL_SCENARIO_FAMILIES)])) == expected_initial and expected_initial > 0,
    }
    blockers = exact_blockers(acceptance, dundee_report)
    if all(acceptance.values()) and dundee_report.get("dundee_dataset_present"):
        verdict = "V3_EV_SYNTHESIS_VISUAL_QA_LABEL_EXPANSION_PASS"
    elif labels.empty or not PUBLIC_EV_ASSIGNMENT_PATH.exists():
        verdict = "V3_EV_SYNTHESIS_VISUAL_QA_LABEL_EXPANSION_BLOCKED"
    else:
        verdict = "V3_EV_SYNTHESIS_VISUAL_QA_LABEL_EXPANSION_PARTIAL"

    class_counts = primary_class_counts(labels)
    subtier_counts = labels["subtier"].astype("Int64").astype(str).value_counts().to_dict() if not labels.empty and "subtier" in labels.columns else {}
    summary = {
        "public_ev_stations_found": int(len(ev_assignment)),
        "assigned_by_polygon_containment": int(
            ev_assignment["station_inside_polygon"].fillna(False).astype(bool).sum()
            - ev_assignment["polygon_overlap_count"].fillna(0).astype(int).gt(1).sum()
        ) if not ev_assignment.empty else 0,
        "outside_polygon_review_only": int((~ev_assignment["station_inside_polygon"].fillna(False).astype(bool)).sum()) if not ev_assignment.empty else 0,
        "ambiguous_polygon_overlap": int(ev_assignment["polygon_overlap_count"].fillna(0).astype(int).gt(1).sum()) if not ev_assignment.empty else 0,
        "assigned_to_valid_buses": int(ev_assignment["assignment_valid_for_labels"].fillna(False).astype(bool).sum()) if not ev_assignment.empty else 0,
        "blocked_by_visual_geospatial_qa": int((~ev_assignment["assignment_valid_for_labels"].fillna(False).astype(bool)).sum()) if not ev_assignment.empty else 0,
        "eligible_case_count": int(len(eligible)),
        "generated_scenario_count": int(len(scenario_manifest)),
        "expanded_label_count": int(len(labels)),
        "expanded_primary_class_counts": class_counts,
        "subtier_distribution": subtier_counts,
        "boundary_scenarios_near_sigma_1_count": int(boundary_near),
        "screenshot_count": screenshot_count,
        "visual_hard_issue_count": int(visual_report.get("summary", {}).get("visual_hard_issue_count", 0)),
        "visual_warning_count": int(visual_report.get("summary", {}).get("visual_warning_count", 0)),
        "gnn_valid_expanded_label_count": int(labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not labels.empty else 0,
        "energy_profile_row_count": int(len(station_profiles)),
        "bus_injection_row_count": int(len(bus_injections)),
    }
    return clean(
        {
            "artifact": "pylovo_v3_ev_schedule_generation_report",
            "snapshot_id": OUTPUT_SNAPSHOT_ID,
            "expanded_label_snapshot_id": EXPANDED_LABEL_SNAPSHOT_ID,
            "topology_snapshot_id": V3_SNAPSHOT_ID,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "verdict": verdict,
            "summary": summary,
            "acceptance_gates": acceptance,
            "blockers": blockers,
            "dundee_prior": dundee_report,
            "prompt3_visual_qa": prior_visual,
            "thresholds": thresholds,
            "scenario_families": SCENARIO_FAMILIES,
            "source_files": {
                "valid_case_selection": relpath(VALID_SELECTION_JSON),
                "violation_classification": relpath(CLASSIFICATION_JSON),
                "public_ev_assignment": relpath(PUBLIC_EV_ASSIGNMENT_PATH),
                "dundee_sessions_root": relpath(DUNDEE_SESSIONS_ROOT),
                "v3_snapshot": relpath(V3_ROOT),
                "prompt3_labels": relpath(PROMPT3_OUTPUT_ROOT / "labels.parquet"),
            },
            "outputs": {
                "ev_station_profiles": relpath(STATION_PROFILES_PARQUET),
                "ev_bus_injections": relpath(BUS_INJECTIONS_PARQUET),
                "scenario_manifest": relpath(SCENARIO_MANIFEST_PARQUET),
                "ev_assignment_table": relpath(EV_ASSIGNMENT_PARQUET),
                "scenario_generation_report_json": relpath(SCENARIO_REPORT_JSON),
                "scenario_generation_report_md": relpath(SCENARIO_REPORT_MD),
                "visual_qa": relpath(VISUAL_ROOT),
                "expanded_labels": relpath(LABELS_PARQUET),
                "expanded_per_step_summary": relpath(PER_STEP_PARQUET),
                "expanded_critical_events": relpath(CRITICAL_EVENTS_PARQUET),
                "expanded_pf_report_json": relpath(PF_REPORT_JSON),
                "expanded_pf_report_md": relpath(PF_REPORT_MD),
                "visual_gate_report_json": relpath(VISUAL_GATE_REPORT_JSON),
                "visual_gate_report_md": relpath(VISUAL_GATE_REPORT_MD),
            },
            "next_prompt_5_scale_100_command": (
                "python implementation_root/scenario_factory/pylovo_v3_ev_schedule_synthesis.py "
                "--scale-cases 100 --input-snapshot phase39_pylovo_v3_topology_ready_020"
            ),
            "classification_context_counts": classification["candidate_class"].value_counts().to_dict() if not classification.empty and "candidate_class" in classification.columns else {},
        }
    )


def build_pf_report(
    *,
    scenario_report: dict[str, Any],
    labels: pd.DataFrame,
    per_step: pd.DataFrame,
    critical_events: pd.DataFrame,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    acceptance = {
        "labels_exist": not labels.empty and LABELS_PARQUET.exists(),
        "per_step_summary_exists": not per_step.empty and PER_STEP_PARQUET.exists(),
        "critical_events_exist": not critical_events.empty and CRITICAL_EVENTS_PARQUET.exists(),
        "stress_index_values_match_class_mapping": stress_class_mapping_ok(labels, thresholds),
        "nonconvergence_is_infeasible": nonconvergence_ok(labels),
        "critical_attribution_present_for_near_violation": critical_attribution_ok(labels),
        "no_visual_or_selection_leakage": scenario_report["acceptance_gates"]["no_artefact_no_load_visual_hard_issue_leakage"],
    }
    verdict = scenario_report["verdict"]
    return clean(
        {
            "artifact": "pylovo_v3_expanded_pf_label_factory_report",
            "snapshot_id": EXPANDED_LABEL_SNAPSHOT_ID,
            "topology_snapshot_id": V3_SNAPSHOT_ID,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "verdict": verdict,
            "thresholds": thresholds,
            "summary": {
                "label_count": int(len(labels)),
                "per_step_row_count": int(len(per_step)),
                "critical_event_count": int(len(critical_events)),
                "primary_class_counts": primary_class_counts(labels),
                "subtier_distribution": labels["subtier"].astype("Int64").astype(str).value_counts().to_dict() if not labels.empty and "subtier" in labels.columns else {},
                "label_valid_for_gnn_count": int(labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not labels.empty else 0,
            },
            "acceptance_gates": acceptance,
            "outputs": scenario_report["outputs"],
        }
    )


def build_visual_gate_report(labels: pd.DataFrame, visual_audit: pd.DataFrame, selection: pd.DataFrame) -> dict[str, Any]:
    hard_candidates = visual_hard_candidates(visual_audit)
    leakage = labels[
        labels["label_valid_for_gnn"].fillna(False).astype(bool)
        & labels["topology_candidate_id"].astype(str).isin(hard_candidates)
    ] if not labels.empty else pd.DataFrame()
    selection_by_id = selection.set_index("topology_candidate_id").to_dict(orient="index")
    blocked_rows = []
    for row in labels.to_dict(orient="records"):
        meta = selection_by_id.get(row["topology_candidate_id"], {})
        if str(meta.get("candidate_class")) in BLOCKED_CLASSES or not bool(meta.get("label_valid_for_gnn")):
            blocked_rows.append(row["scenario_id"])
    acceptance = {
        "no_visual_hard_issue_label_valid_for_gnn": leakage.empty,
        "no_blocked_selection_case_labelled": len(blocked_rows) == 0,
    }
    return clean(
        {
            "artifact": "pylovo_v3_expanded_label_visual_gate_report",
            "snapshot_id": EXPANDED_LABEL_SNAPSHOT_ID,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "verdict": "PASS" if all(acceptance.values()) else "PARTIAL",
            "acceptance_gates": acceptance,
            "summary": {
                "visual_hard_candidate_count": len(hard_candidates),
                "visual_hard_label_leakage_count": int(len(leakage)),
                "blocked_selection_label_count": int(len(blocked_rows)),
                "label_valid_for_gnn_count": int(labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not labels.empty else 0,
            },
            "visual_hard_candidate_ids": sorted(hard_candidates),
            "blocked_selection_scenario_ids": blocked_rows[:50],
        }
    )


def primary_class_counts(labels: pd.DataFrame) -> dict[str, int]:
    counts = labels["primary_class"].value_counts().to_dict() if not labels.empty else {}
    return {klass: int(counts.get(klass, 0)) for klass in ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"]}


def energy_conservation_ok(station_profiles: pd.DataFrame) -> bool:
    if station_profiles.empty:
        return True
    grouped = station_profiles.groupby("session_id").agg(
        requested=("requested_energy_kwh", "first"),
        delivered=("p_kw", lambda s: float(pd.to_numeric(s, errors="coerce").fillna(0.0).sum()) * DELTA_T_HOURS),
        missing=("missing_energy_kwh", "first"),
    )
    residual = (grouped["requested"] - grouped["delivered"] - grouped["missing"]).abs()
    return bool(residual.le(1e-4).all())


def no_artifact_no_load_visual_leakage(labels: pd.DataFrame, selection: pd.DataFrame, visual_hard: set[str]) -> bool:
    if labels.empty:
        return False
    selection_by_id = selection.set_index("topology_candidate_id").to_dict(orient="index")
    for row in labels.to_dict(orient="records"):
        meta = selection_by_id.get(row["topology_candidate_id"], {})
        if str(meta.get("candidate_class")) in BLOCKED_CLASSES:
            return False
        if not bool(meta.get("label_valid_for_gnn")):
            return False
        if row["topology_candidate_id"] in visual_hard and bool(row.get("label_valid_for_gnn")):
            return False
    return True


def visual_hard_candidates(visual_audit: pd.DataFrame) -> set[str]:
    if visual_audit.empty:
        return set()
    return set(visual_audit.loc[visual_audit["visual_hard_issue_count"].fillna(0).astype(int).gt(0), "topology_candidate_id"].astype(str))


def boundary_near_sigma_count(labels: pd.DataFrame) -> int:
    if labels.empty:
        return 0
    subset = labels[labels["scenario_family"].astype(str).eq("boundary_near_limit_search")].copy()
    if subset.empty:
        return 0
    sigma = pd.to_numeric(subset["sigma_max"], errors="coerce")
    return int((sigma - 1.0).abs().le(BOUNDARY_TOLERANCE_FOR_REPORT).sum())


def polygon_first_assignment_ok(ev_assignment: pd.DataFrame) -> bool:
    if ev_assignment.empty:
        return False
    valid = ev_assignment[ev_assignment["assignment_valid_for_labels"].fillna(False).astype(bool)]
    if valid.empty:
        return True
    return bool(
        valid["station_inside_polygon"].fillna(False).astype(bool).all()
        and valid["polygon_overlap_count"].fillna(0).astype(int).eq(1).all()
        and valid["assignment_method"].astype(str).str.contains("polygon_containment", regex=False).all()
        and ~valid["cross_polygon_assignment"].fillna(False).astype(bool).any()
    )


def exact_blockers(acceptance: dict[str, bool], dundee_report: dict[str, Any]) -> list[str]:
    blockers = [key for key, value in acceptance.items() if not value]
    if not dundee_report.get("dundee_dataset_present"):
        blockers.append(f"missing_dundee_path:{dundee_report.get('missing_dundee_path')}")
    return blockers


def stress_class_mapping_ok(labels: pd.DataFrame, thresholds: dict[str, float]) -> bool:
    if labels.empty:
        return False
    for row in labels.to_dict(orient="records"):
        sigma = float(row["sigma_max"])
        klass = str(row["primary_class"])
        converged = bool(row["pf_converged"])
        if not converged and klass != "INFEASIBLE":
            return False
        if klass == "INFEASIBLE" and (converged or abs(sigma - thresholds["SIGMA_FAIL"]) > 1e-9):
            return False
        if converged and sigma <= 1e-12 and klass != "SAFE":
            return False
        if converged and 1e-12 < sigma <= 1.0 and klass != "NEAR":
            return False
        if converged and sigma > 1.0 and klass != "VIOLATION":
            return False
    return True


def nonconvergence_ok(labels: pd.DataFrame) -> bool:
    if labels.empty:
        return False
    bad = labels[(~labels["pf_converged"].fillna(False).astype(bool)) & (labels["primary_class"].astype(str) != "INFEASIBLE")]
    infeasible = labels[labels["primary_class"].astype(str).eq("INFEASIBLE")]
    return bool(bad.empty and not infeasible["label_valid_for_gnn"].fillna(False).astype(bool).any())


def critical_attribution_ok(labels: pd.DataFrame) -> bool:
    subset = labels[labels["primary_class"].astype(str).isin(["NEAR", "VIOLATION"])]
    if subset.empty:
        return True
    return bool(
        subset["critical_asset_id"].notna().all()
        and subset["critical_asset_type"].notna().all()
        and subset["critical_constraint_family"].notna().all()
        and (subset["critical_asset_id"].astype(str) != "").all()
    )


def render_scenario_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 EV Schedule Synthesis Report",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Blockers", ""])
    if report["blockers"]:
        for blocker in report["blockers"]:
            lines.append(f"- {blocker}")
    else:
        lines.append("- none")
    lines.extend(["", "## Next Command", "", f"`{report['next_prompt_5_scale_100_command']}`", "", "## Outputs", ""])
    for key, value in report["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines)


def render_pf_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 Expanded PF Label Factory Report",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Outputs", ""])
    for key in ["expanded_labels", "expanded_per_step_summary", "expanded_critical_events", "visual_gate_report_json"]:
        lines.append(f"- {key}: `{report['outputs'].get(key)}`")
    return "\n".join(lines)


def render_visual_gate_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 Expanded Label Visual Gate Report",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines)


def ensure_profile_schema(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario_id",
        "scenario_family",
        "session_id",
        "station_id",
        "assigned_bus_id",
        "secondary_area_id",
        "area_functional_location",
        "time_index",
        "delta_t_hours",
        "arrival_time_h",
        "departure_time_h",
        "duration_h",
        "requested_energy_kwh",
        "delivered_energy_kwh",
        "missing_energy_kwh",
        "max_power_kw",
        "p_kw",
        "q_kvar",
        "energy_truncated",
        "connector_power_source",
        "source_method",
        "sampled_from_dataset",
        "caveat",
        "random_seed",
        "alpha",
        "target_sigma",
        "source_scenario_id",
    ]
    for col in columns:
        if col not in frame.columns:
            frame[col] = pd.Series(dtype=object)
    return frame[columns]


def ensure_bus_injection_schema(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario_id",
        "scenario_family",
        "topology_candidate_id",
        "secondary_area_id",
        "area_functional_location",
        "assigned_bus_id",
        "assigned_bus_x",
        "assigned_bus_y",
        "time_index",
        "p_ev_kw",
        "q_ev_kvar",
        "ev_energy_kwh",
        "session_count",
        "station_count",
        "source_method",
        "sampled_from_dataset",
        "caveat",
    ]
    for col in columns:
        if col not in frame.columns:
            frame[col] = pd.Series(dtype=object)
    return frame[columns + [col for col in frame.columns if col not in columns]]


def session_count_for_station(scenario_family: str, station: dict[str, Any]) -> int:
    count = SESSION_COUNT_BY_FAMILY.get(scenario_family, 0)
    proxy_kw = numeric_or_none(station.get("existing_public_ev_kw_proxy")) or 0.0
    if proxy_kw >= 43.0 and scenario_family in {"medium_public_ev", "high_public_ev", "rapid_charger_cluster"}:
        count += 1
    if proxy_kw >= 90.0 and scenario_family in {"high_public_ev", "rapid_charger_cluster"}:
        count += 1
    return int(count)


def choose_pmax_kw(
    *,
    station: dict[str, Any],
    dundee_prior: pd.DataFrame,
    charger_class: str,
    scenario_family: str,
    station_rating_kw: float | None,
) -> tuple[float, str]:
    if station_rating_kw is not None and station_rating_kw > 0:
        return station_rating_kw, "station_connector_rating_kw"
    subset = dundee_prior[dundee_prior["charger_class"].astype(str).eq(charger_class)]
    if subset.empty:
        subset = dundee_prior
    q = 0.50
    if scenario_family in {"high_public_ev", "rapid_charger_cluster"}:
        q = 0.75
    inferred = float(pd.to_numeric(subset["avg_power_kw"], errors="coerce").dropna().quantile(q))
    inferred = float(np.clip(inferred, 3.7, 150.0))
    return inferred, f"dundee_avg_power_q{int(q * 100)}"


def station_charger_class(station: dict[str, Any]) -> str:
    proxy = numeric_or_none(station.get("existing_public_ev_kw_proxy")) or 0.0
    if proxy >= 100.0:
        return "Ultra-Rapid"
    if proxy >= 43.0:
        return "Rapid"
    return "AC"


def normalise_charger_class(value: Any) -> str:
    text = str(value or "").lower()
    if "ultra" in text:
        return "Ultra-Rapid"
    if "rapid" in text or "dc" in text:
        return "Rapid"
    return "AC"


def quantiles(values: pd.Series, qs: list[float]) -> dict[str, float]:
    series = pd.to_numeric(values, errors="coerce").dropna()
    if series.empty:
        return {}
    return {str(q): float(series.quantile(q)) for q in qs}


def min_nullable(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.min()) if not values.empty else None


def max_nullable(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.max()) if not values.empty else None


def area_name(row: dict[str, Any]) -> str:
    return str(row.get("area_functional_location") or str(row.get("secondary_area_id", "")).split(":")[-1])


def scenario_id_for(area: str, family: str) -> str:
    return f"pylovo_v3_ev__{family}__{safe_name(area)}"


def stable_seed(value: Any) -> int:
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % (2**32 - 1)


def numeric_or_none(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        number = float(value)
    except Exception:
        return None
    return number if math.isfinite(number) else None


def unique_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def safe_name(value: Any) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")


def relpath(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8")


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(val) for key, val in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, tuple):
        return [clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [clean(item) for item in value.tolist()]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


if __name__ == "__main__":
    main()
