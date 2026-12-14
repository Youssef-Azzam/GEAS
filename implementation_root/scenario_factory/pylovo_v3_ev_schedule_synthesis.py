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
