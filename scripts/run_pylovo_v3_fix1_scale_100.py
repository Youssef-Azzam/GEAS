"""Run the PyLoVo v3 service-enriched Fix1 100-area scale pilot.

This runner is dataset-generation only. It selects a bounded 100-area cohort,
builds a PyLoVo-backed service-enriched topology snapshot, generates EV/PF
labels, exports a GNN dataset candidate, and writes readiness/status reports.
It does not train a GNN, run 100-area model tuning, or run full London.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import 9-tier stress classification (must be after sys.path setup)
try:
    from implementation_root.solver.stress_score import (
        StressConfig,
        compute_timestep_stress,
    )
    STRESS_MODULE_AVAILABLE = True
except ImportError:
    STRESS_MODULE_AVAILABLE = False
    StressConfig = None

IMPL = REPO_ROOT / "implementation_root"
P39 = IMPL / "topology" / "phase3_9"
REPORTS = IMPL / "reports"
SOLVER = IMPL / "solver"
SCENARIO_FACTORY = IMPL / "scenario_factory"
SURROGATE = IMPL / "surrogate"

PILOT_020 = P39 / "snapshot=phase39_pylovo_v3_service_enriched_020_fix1"
SOURCE_SNAPSHOT_ID = "phase39_4_high_ev_repair_010"
SOURCE_ROOT = P39 / f"snapshot={SOURCE_SNAPSHOT_ID}"
RNM_SEED_ID = "phase39_pylovo_v3_service_enriched_100_fix1_rnm_seed"
RNM_SEED_ROOT = P39 / f"snapshot={RNM_SEED_ID}"
TOPOLOGY_ID = "phase39_pylovo_v3_service_enriched_100_fix1"
TOPOLOGY_ROOT = P39 / f"snapshot={TOPOLOGY_ID}"
SCENARIO_ID = "pylovo_v3_ev_schedules_100_fix1"
SCENARIO_ROOT = SCENARIO_FACTORY / f"snapshot={SCENARIO_ID}"
LABEL_ID = "pylovo_v3_pf_labels_100_fix1"
LABEL_ROOT = SOLVER / f"snapshot={LABEL_ID}"
DATASET_ROOT = SURROGATE / "datasets" / "pylovo_v3_100_pf_fix1"
READINESS_ROOT = SURROGATE / "readiness"

AREA_SELECTION_JSON = REPORTS / "pylovo_v3_fix1_scale_100_area_selection.json"
AREA_SELECTION_MD = REPORTS / "pylovo_v3_fix1_scale_100_area_selection.md"
AREA_BATCH_JSON = REPORTS / "pylovo_v3_fix1_scale_100_area_batch.json"
TOPOLOGY_QA_JSON = P39 / "pylovo_v3_service_enriched_100_fix1_topology_qa.json"
TOPOLOGY_QA_MD = P39 / "pylovo_v3_service_enriched_100_fix1_topology_qa.md"
VALID_CASE_JSON = P39 / "pylovo_v3_service_enriched_100_fix1_valid_case_selection.json"
VALID_CASE_PARQUET = P39 / "pylovo_v3_service_enriched_100_fix1_valid_case_selection.parquet"
READINESS_JSON = READINESS_ROOT / "pylovo_v3_100_fix1_gnn_readiness_gate.json"
READINESS_MD = READINESS_ROOT / "pylovo_v3_100_fix1_gnn_readiness_gate.md"
STATUS_JSON = REPORTS / "pylovo_v3_service_enriched_fix1_scale_100_status.json"
STATUS_MD = REPORTS / "pylovo_v3_service_enriched_fix1_scale_100_status.md"

DUNDEE_ROOT = IMPL / "canonical" / "dundee" / "dundee.sessions" / "snapshot=20260423T082255Z"

RUN_PROFILE = "scale_100"
SCENARIO_RUN_PREFIX = "pylovo_v3_100_fix1"
GRAPH_ID_PREFIX = "pylovo_v3_100_fix1"
SPLIT_POLICY_NAME = "deterministic_grouped_by_secondary_area_100_fix1_train_calibration_validation_test"
PYLOVO_REPORT_PREFIX = "pylovo_v3_service_enriched_100_fix1"
PYLOVO_BASE_RESULTS_NAME = "pylovo_v3_service_enriched_100_fix1_base_powerflow_results.parquet"
PYLOVO_BASE_REPORT_MD_NAME = "pylovo_v3_service_enriched_100_fix1_base_powerflow_report.md"
PYLOVO_BASE_REPORT_JSON_NAME = "pylovo_v3_service_enriched_100_fix1_base_powerflow_report.json"

TIMESTEPS = 48
DELTA_T_HOURS = 0.5
RANDOM_SEED = 390100

THRESHOLDS = {
    "V_MIN_PU": 0.94,
    "V_MAX_PU": 1.10,
    "LINE_MAX_LOADING_PU": 1.0,
    "TRAFO_MAX_LOADING_PU": 1.0,
    "TAU_V": 0.02,
    "TAU_LOADING": 0.10,
    "STRESS_EXPONENT_P": 1.0,
    "SIGMA_FAIL": 2.0,
}

# Production scenario families (unchanged from original)
PRODUCTION_FAMILIES = {
    "production_base_no_ev": {"base_multiplier": 0.78, "ev_multiplier": 0.0},
    "production_current_public_ev_proxy": {"base_multiplier": 1.00, "ev_multiplier": 1.0},
    "production_low_public_ev": {"base_multiplier": 0.95, "ev_multiplier": 0.50},
    "production_medium_public_ev": {"base_multiplier": 1.00, "ev_multiplier": 1.00},
}

# Stress-training tier targets — N_sessions is primary knob, ev_multiplier is secondary
STRESS_TIER_TARGETS = [
    {"family": "stress_safe_1", "target_tier": "safe-1", "target_overall": "safe"},
    {"family": "stress_safe_2", "target_tier": "safe-2", "target_overall": "safe"},
    {"family": "stress_safe_3", "target_tier": "safe-3", "target_overall": "safe"},
    {"family": "stress_near_1", "target_tier": "near-1", "target_overall": "near"},
    {"family": "stress_near_2", "target_tier": "near-2", "target_overall": "near"},
    {"family": "stress_near_3", "target_tier": "near-3", "target_overall": "near"},
    {"family": "stress_violation_1", "target_tier": "violation-1", "target_overall": "violation"},
    {"family": "stress_violation_2", "target_tier": "violation-2", "target_overall": "violation"},
    {"family": "stress_violation_3", "target_tier": "violation-3", "target_overall": "violation"},
    {"family": "stress_infeasible_probe", "target_tier": "infeasible", "target_overall": "infeasible"},
]

# Count-growth config
MAX_SYNTHETIC_SESSIONS = 200
MAX_TIER_SEARCH_ITERATIONS = 15
TIER_SEARCH_EV_STEP = 3  # Increment N_sessions by this per iteration

# Backward compat alias (legacy code may reference this)
SCENARIO_FAMILIES = PRODUCTION_FAMILIES
BOUNDARY_TARGETS = [0.0, 0.50, 0.90, 1.05, 1.25]

BLOCKED_CANDIDATE_CLASSES = {
    "no_load_review_only",
    "topology_only_no_load",
    "quarantined_connector_artifact",
    "invalid_unusable",
    "infeasible_or_nonconverged",
}


def configure_run_context(profile: str = "scale_100", snapshot_id: str | None = None) -> dict[str, Any]:
    """Point this runner's reusable stages at a named output context.

    The historical defaults remain the bounded scale-100 roots.  The full-LPN
    wrapper calls this before invoking any stage so full-LPN runs do not write
    into or read from the old 100-area pilot snapshots.
    """

    global RUN_PROFILE, RNM_SEED_ID, RNM_SEED_ROOT, TOPOLOGY_ID, TOPOLOGY_ROOT
    global SCENARIO_ID, SCENARIO_ROOT, LABEL_ID, LABEL_ROOT, DATASET_ROOT
    global AREA_SELECTION_JSON, AREA_SELECTION_MD, AREA_BATCH_JSON
    global TOPOLOGY_QA_JSON, TOPOLOGY_QA_MD, VALID_CASE_JSON, VALID_CASE_PARQUET
    global READINESS_JSON, READINESS_MD, STATUS_JSON, STATUS_MD
    global SCENARIO_RUN_PREFIX, GRAPH_ID_PREFIX, SPLIT_POLICY_NAME
    global PYLOVO_REPORT_PREFIX, PYLOVO_BASE_RESULTS_NAME
    global PYLOVO_BASE_REPORT_MD_NAME, PYLOVO_BASE_REPORT_JSON_NAME

    profile = (profile or "scale_100").strip().lower()
    snapshot_key = (snapshot_id or profile).strip().lower()
    if snapshot_key in {"", "default"}:
        snapshot_key = profile

    if profile in {"full_lpn", "full-lpn"} or snapshot_key in {"full_lpn", "full-lpn"}:
        RUN_PROFILE = "full_lpn"
        RNM_SEED_ID = "phase39_pylovo_v3_service_enriched_fix1_full_lpn_rnm_seed"
        TOPOLOGY_ID = "phase39_pylovo_v3_service_enriched_fix1_full_lpn"
        SCENARIO_ID = "pylovo_v3_ev_schedules_fix1_full_lpn"
        LABEL_ID = "pylovo_v3_pf_labels_fix1_full_lpn"
        DATASET_ROOT = SURROGATE / "datasets" / "pylovo_v3_full_lpn_pf_fix1"
        area_prefix = "pylovo_v3_full_lpn"
        topo_prefix = "pylovo_v3_service_enriched_fix1_full_lpn"
        readiness_prefix = "pylovo_v3_full_lpn_pf_fix1"
        status_prefix = "pylovo_v3_service_enriched_fix1_full_lpn"
        SCENARIO_RUN_PREFIX = "pylovo_v3_full_lpn_fix1"
        GRAPH_ID_PREFIX = "pylovo_v3_full_lpn_fix1"
        SPLIT_POLICY_NAME = "deterministic_grouped_by_secondary_area_full_lpn_fix1_train_calibration_validation_test"
        PYLOVO_REPORT_PREFIX = "pylovo_v3_service_enriched_fix1_full_lpn"
    elif snapshot_key not in {"scale_100", "scale-100"}:
        RUN_PROFILE = snapshot_key
        safe = safe_name(snapshot_key).lower()
        RNM_SEED_ID = f"phase39_pylovo_v3_service_enriched_fix1_{safe}_rnm_seed"
        TOPOLOGY_ID = f"phase39_pylovo_v3_service_enriched_fix1_{safe}"
        SCENARIO_ID = f"pylovo_v3_ev_schedules_fix1_{safe}"
        LABEL_ID = f"pylovo_v3_pf_labels_fix1_{safe}"
        DATASET_ROOT = SURROGATE / "datasets" / f"pylovo_v3_{safe}_pf_fix1"
        area_prefix = f"pylovo_v3_{safe}"
        topo_prefix = f"pylovo_v3_service_enriched_fix1_{safe}"
        readiness_prefix = f"pylovo_v3_{safe}_pf_fix1"
        status_prefix = f"pylovo_v3_service_enriched_fix1_{safe}"
        SCENARIO_RUN_PREFIX = f"pylovo_v3_{safe}_fix1"
        GRAPH_ID_PREFIX = f"pylovo_v3_{safe}_fix1"
        SPLIT_POLICY_NAME = f"deterministic_grouped_by_secondary_area_{safe}_fix1_train_calibration_validation_test"
        PYLOVO_REPORT_PREFIX = f"pylovo_v3_service_enriched_fix1_{safe}"
    else:
        RUN_PROFILE = "scale_100"
        RNM_SEED_ID = "phase39_pylovo_v3_service_enriched_100_fix1_rnm_seed"
        TOPOLOGY_ID = "phase39_pylovo_v3_service_enriched_100_fix1"
        SCENARIO_ID = "pylovo_v3_ev_schedules_100_fix1"
        LABEL_ID = "pylovo_v3_pf_labels_100_fix1"
        DATASET_ROOT = SURROGATE / "datasets" / "pylovo_v3_100_pf_fix1"
        area_prefix = "pylovo_v3_fix1_scale_100"
        topo_prefix = "pylovo_v3_service_enriched_100_fix1"
        readiness_prefix = "pylovo_v3_100_fix1"
        status_prefix = "pylovo_v3_service_enriched_fix1_scale_100"
        SCENARIO_RUN_PREFIX = "pylovo_v3_100_fix1"
        GRAPH_ID_PREFIX = "pylovo_v3_100_fix1"
        SPLIT_POLICY_NAME = "deterministic_grouped_by_secondary_area_100_fix1_train_calibration_validation_test"
        PYLOVO_REPORT_PREFIX = "pylovo_v3_service_enriched_100_fix1"

    RNM_SEED_ROOT = P39 / f"snapshot={RNM_SEED_ID}"
    TOPOLOGY_ROOT = P39 / f"snapshot={TOPOLOGY_ID}"
    SCENARIO_ROOT = SCENARIO_FACTORY / f"snapshot={SCENARIO_ID}"
    LABEL_ROOT = SOLVER / f"snapshot={LABEL_ID}"
    AREA_SELECTION_JSON = REPORTS / f"{area_prefix}_area_selection.json"
    AREA_SELECTION_MD = REPORTS / f"{area_prefix}_area_selection.md"
    AREA_BATCH_JSON = REPORTS / f"{area_prefix}_area_batch.json"
    TOPOLOGY_QA_JSON = P39 / f"{topo_prefix}_topology_qa.json"
    TOPOLOGY_QA_MD = P39 / f"{topo_prefix}_topology_qa.md"
    VALID_CASE_JSON = P39 / f"{topo_prefix}_valid_case_selection.json"
    VALID_CASE_PARQUET = P39 / f"{topo_prefix}_valid_case_selection.parquet"
    READINESS_JSON = READINESS_ROOT / f"{readiness_prefix}_gnn_readiness_gate.json"
    READINESS_MD = READINESS_ROOT / f"{readiness_prefix}_gnn_readiness_gate.md"
    STATUS_JSON = REPORTS / f"{status_prefix}_status.json"
    STATUS_MD = REPORTS / f"{status_prefix}_status.md"
    PYLOVO_BASE_RESULTS_NAME = f"{PYLOVO_REPORT_PREFIX}_base_powerflow_results.parquet"
    PYLOVO_BASE_REPORT_MD_NAME = f"{PYLOVO_REPORT_PREFIX}_base_powerflow_report.md"
    PYLOVO_BASE_REPORT_JSON_NAME = f"{PYLOVO_REPORT_PREFIX}_base_powerflow_report.json"
    return output_manifest()


@dataclass
class StageTimer:
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)

    def start(self, name: str) -> float:
        self.stages.setdefault(name, {})["started_at_utc"] = now_utc()
        self.stages[name]["_start"] = time.perf_counter()
        return self.stages[name]["_start"]

    def end(self, name: str, **extra: Any) -> None:
        stage = self.stages.setdefault(name, {})
        elapsed = time.perf_counter() - float(stage.get("_start", time.perf_counter()))
        stage["finished_at_utc"] = now_utc()
        stage["runtime_seconds"] = round(elapsed, 3)
        stage.update(extra)
        stage.pop("_start", None)

    def to_dict(self) -> dict[str, Any]:
        return {name: dict(value) for name, value in self.stages.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-areas", default="100", help="Integer target area count or 'all'.")
    parser.add_argument("--min-partial-areas", type=int, default=50)
    parser.add_argument("--max-runtime-minutes", type=float, default=180.0)
    parser.add_argument("--force-pylovo", action="store_true")
    parser.add_argument("--skip-rnm", action="store_true")
    parser.add_argument("--skip-pylovo", action="store_true")
    parser.add_argument("--boundary-iterations", type=int, default=7)
    parser.add_argument("--max-dundee-sessions", type=int, default=75000)
    parser.add_argument("--license-area", default="LPN")
    parser.add_argument("--area-batch-file", type=Path, default=None)
    parser.add_argument("--output-profile", default="scale_100", choices=["scale_100", "full_lpn"])
    parser.add_argument("--snapshot-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_run_context(args.output_profile, args.snapshot_id)
    timer = StageTimer()
    started = time.perf_counter()
    REPORTS.mkdir(parents=True, exist_ok=True)
    READINESS_ROOT.mkdir(parents=True, exist_ok=True)

    failures: list[dict[str, Any]] = []
    partial_reason = ""

    timer.start("area_selection")
    target_areas = parse_target_areas(args.target_areas)
    selection = select_areas(target_areas, license_area=args.license_area, area_batch_file=args.area_batch_file)
    write_area_selection(selection)
    timer.end("area_selection", selected_area_count=len(selection["selected_areas"]))

    selected_area_ids = [str(row["secondary_area_id"]) for row in selection["selected_areas"]]
    selected_tails = [area_tail(value) for value in selected_area_ids]

    timer.start("rnm_seed_topology")
    if args.skip_rnm:
        rnm_result = existing_rnm_seed_result()
    else:
        rnm_result = run_rnm_seed(resume=args.resume or RNM_SEED_ROOT.exists(), checkpoint_every_areas=args.batch_size)
    timer.end("rnm_seed_topology", **compact_result(rnm_result))
    if args.skip_rnm and rnm_result.get("measured_runtime_seconds"):
        timer.stages["rnm_seed_topology"]["runtime_seconds"] = float(rnm_result["measured_runtime_seconds"])

    timer.start("pylovo_adapter")
    if args.skip_pylovo:
        pylovo_summary = summarize_existing_pylovo_outputs(selected_tails)
    else:
        pylovo_summary = run_pylovo_adapter(
            selected_tails,
            started_wall=started,
            max_runtime_minutes=args.max_runtime_minutes,
            min_partial_areas=args.min_partial_areas,
            force=args.force_pylovo,
        )
    timer.end("pylovo_adapter", **pylovo_summary.get("summary", {}))
    if pylovo_summary.get("partial_reason"):
        partial_reason = str(pylovo_summary["partial_reason"])

    convertible_tails = pylovo_summary.get("successful_area_tails", [])
    if len(convertible_tails) < args.min_partial_areas:
        partial_reason = partial_reason or f"only_{len(convertible_tails)}_pylovo_convertible_areas"

    timer.start("schema_conversion_and_topology_qa")
    try:
        topology_summary = convert_and_run_topology_qa(convertible_tails)
    except Exception as exc:
        failures.append(error_record("schema_conversion_and_topology_qa", exc))
        topology_summary = {"blocked": True, "error": repr(exc), "qa_pass_count": 0}
    timer.end("schema_conversion_and_topology_qa", **compact_result(topology_summary))

    timer.start("schedule_and_pf_labels")
    try:
        label_summary = generate_schedules_and_pf_labels(args.boundary_iterations, args.max_dundee_sessions)
    except Exception as exc:
        failures.append(error_record("schedule_and_pf_labels", exc))
        label_summary = {"blocked": True, "error": repr(exc), "label_count": 0, "gnn_valid_label_count": 0}
    timer.end("schedule_and_pf_labels", **compact_result(label_summary))

    timer.start("gnn_dataset_export")
    try:
        dataset_summary = export_gnn_dataset()
    except Exception as exc:
        failures.append(error_record("gnn_dataset_export", exc))
        dataset_summary = {"blocked": True, "error": repr(exc), "graph_count": 0, "leakage_pass": False}
    timer.end("gnn_dataset_export", **compact_result(dataset_summary))

    timer.start("readiness_and_status")
    readiness = write_readiness_gate(dataset_summary, label_summary, topology_summary, timer, failures)
    final_status = write_status_report(
        selection=selection,
        topology_summary=topology_summary,
        label_summary=label_summary,
        dataset_summary=dataset_summary,
        readiness=readiness,
        timer=timer,
        failures=failures,
        partial_reason=partial_reason,
    )
    timer.end("readiness_and_status", final_verdict=final_status["final_verdict"])

    print(
        json.dumps(
            {
                "final_verdict": final_status["final_verdict"],
                "selected_area_count": len(selection["selected_areas"]),
                "convertible_area_count": len(convertible_tails),
                "topology_qa_pass_count": topology_summary.get("qa_pass_count"),
                "label_count": label_summary.get("label_count"),
                "gnn_valid_label_count": label_summary.get("gnn_valid_label_count"),
                "dataset_graph_count": dataset_summary.get("graph_count"),
                "runtime_seconds": round(sum(v.get("runtime_seconds", 0.0) for v in timer.to_dict().values()), 3),
                "status_report": str(STATUS_JSON),
            },
            indent=2,
        )
    )


def parse_target_areas(value: Any) -> int | None:
    text = str(value).strip().lower()
    if text == "all":
        return None
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError("--target-areas must be an integer or 'all'.") from exc
    if parsed <= 0:
        raise ValueError("--target-areas must be positive.")
    return parsed


def read_area_batch_ids(path: Path | None) -> list[str]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"Missing area batch file: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("{"):
        payload = json.loads(text)
        if isinstance(payload, list):
            return [str(value) for value in payload]
        if isinstance(payload, dict):
            if isinstance(payload.get("selected_secondary_area_ids"), list):
                return [str(value) for value in payload["selected_secondary_area_ids"]]
            out: list[str] = []
            for key in ("areas", "selected_areas"):
                for item in payload.get(key, []) or []:
                    if isinstance(item, dict):
                        value = item.get("secondary_area_id") or item.get("area_id")
                        if value:
                            out.append(str(value))
                    elif isinstance(item, str):
                        out.append(item)
            return out
        raise ValueError(f"Unsupported JSON area batch format in {path}")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def area_matches_license(row: dict[str, Any], license_area: str) -> bool:
    license_key = str(license_area or "all").strip().upper()
    if license_key in {"", "ALL", "*"}:
        return True
    candidates = [
        str(row.get("secondary_area_id") or ""),
        str(row.get("secondary_site_id") or ""),
        str(row.get("selected_scope_bucket") or ""),
    ]
    return any(area_tail(value).upper().startswith(f"{license_key}-") for value in candidates)


def select_areas(target: int | None, license_area: str = "LPN", area_batch_file: Path | None = None) -> dict[str, Any]:
    inventory = read_json(P39 / "full_scope_area_inventory.json")
    areas = [row for row in inventory["areas"] if area_matches_license(row, license_area)]
    by_id = {str(row["secondary_area_id"]): row for row in areas}
    pilot_df = pd.read_parquet(PILOT_020 / "topology_candidates.parquet")
    pilot_ids = [
        area_id for area_id in sorted(pilot_df["secondary_area_id"].astype(str).unique().tolist())
        if area_id in by_id
    ]
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    strata_counts: Counter[str] = Counter()
    batch_ids = [area_id for area_id in read_area_batch_ids(area_batch_file) if area_id in by_id]
    if target is None:
        candidate_count = sum(1 for row in areas if area_is_generation_candidate(row))
        target = max(candidate_count + len(pilot_ids), len(batch_ids))

    def add(area: dict[str, Any], reason: str) -> None:
        area_id = str(area["secondary_area_id"])
        if area_id in selected_ids or len(selected) >= target:
            return
        row = dict(area)
        row["selection_reason"] = reason
        row["area_tail"] = area_tail(area_id)
        selected.append(row)
        selected_ids.add(area_id)
        strata_counts[reason] += 1

    if batch_ids:
        for area_id in batch_ids:
            add(by_id[area_id], "explicit_area_batch")
        summary = {
            "selected_area_count": len(selected),
            "pilot_area_count": sum(1 for row in selected if row["secondary_area_id"] in pilot_ids),
            "public_ev_bearing_count": sum(1 for row in selected if int(row.get("public_ev_count", 0) or 0) > 0),
            "no_ev_control_count": sum(1 for row in selected if int(row.get("public_ev_count", 0) or 0) == 0),
            "central_dense_count": sum(1 for row in selected if bool(row.get("central_dense_flag"))),
            "review_required_count": sum(1 for row in selected if bool(row.get("review_required"))),
            "selection_strata_counts": dict(strata_counts),
        }
        return {
            "artifact": f"pylovo_v3_fix1_{RUN_PROFILE}_area_selection",
            "generated_at_utc": now_utc(),
            "source_inventory": str(P39 / "full_scope_area_inventory.json"),
            "target_area_count": target,
            "license_area": license_area,
            "summary": summary,
            "hard_assignment_authority": "UKPN secondary feeding polygons",
            "selection_rules": [
                "Use explicit area batch IDs supplied by the caller.",
                "Filter to the requested licence area before batch admission.",
            ],
            "selected_secondary_area_ids": [str(row["secondary_area_id"]) for row in selected],
            "selected_areas": selected,
        }

    for area_id in pilot_ids:
        if area_id in by_id:
            add(by_id[area_id], "include_20_fix1_pilot_area")

    good = [row for row in areas if area_is_generation_candidate(row) and str(row["secondary_area_id"]) not in selected_ids]
    public_ev = [row for row in good if int(row.get("public_ev_count", 0) or 0) > 0]
    no_ev_controls = [row for row in good if int(row.get("public_ev_count", 0) or 0) == 0]

    add_bucket(public_ev, "public_ev_bearing_area", 25, add)
    add_quantile_bucket(good, "customer_count", "customer_count_low", 8, 0.15, add)
    add_quantile_bucket(good, "customer_count", "customer_count_mid", 8, 0.50, add)
    add_quantile_bucket(good, "customer_count", "customer_count_high", 8, 0.85, add)
    add_quantile_bucket(public_ev, "public_ev_count", "ev_count_low", 8, 0.15, add)
    add_quantile_bucket(public_ev, "public_ev_count", "ev_count_mid", 8, 0.50, add)
    add_quantile_bucket(public_ev, "public_ev_count", "ev_count_high", 8, 0.85, add)
    add_bucket([row for row in good if str(row.get("urban_density_class")) == "urban"], "dense_urban_region", 8, add)
    add_bucket([row for row in good if str(row.get("urban_density_class")) != "urban"], "less_dense_region", 8, add)
    add_bucket(
        [row for row in good if "high_ev_reinforcement_areas" in set(row.get("scope_buckets", []))],
        "previously_high_risk_after_polygon_first_correction",
        6,
        add,
    )
    add_bucket(no_ev_controls, "control_low_or_no_public_ev", 10, add)

    fillers = sorted(
        good,
        key=lambda row: (
            -int(row.get("public_ev_count", 0) or 0),
            -safe_float(row.get("data_quality_score"), 0.0),
            safe_float(row.get("customer_count"), 0.0),
            str(row.get("secondary_area_id")),
        ),
    )
    for row in fillers:
        add(row, "deterministic_fill_to_100")
        if len(selected) >= target:
            break

    summary = {
        "selected_area_count": len(selected),
        "pilot_area_count": sum(1 for row in selected if row["selection_reason"] == "include_20_fix1_pilot_area"),
        "public_ev_bearing_count": sum(1 for row in selected if int(row.get("public_ev_count", 0) or 0) > 0),
        "no_ev_control_count": sum(1 for row in selected if int(row.get("public_ev_count", 0) or 0) == 0),
        "central_dense_count": sum(1 for row in selected if bool(row.get("central_dense_flag"))),
        "review_required_count": sum(1 for row in selected if bool(row.get("review_required"))),
        "selection_strata_counts": dict(strata_counts),
    }
    return {
        "artifact": f"pylovo_v3_fix1_{RUN_PROFILE}_area_selection",
        "generated_at_utc": now_utc(),
        "source_inventory": str(P39 / "full_scope_area_inventory.json"),
        "target_area_count": target,
        "license_area": license_area,
        "summary": summary,
        "hard_assignment_authority": "UKPN secondary feeding polygons",
        "selection_rules": [
            "Include all 20 Fix1 pilot areas.",
            "Prefer public-EV-bearing areas and deterministic controls.",
            "Cover low/mid/high customer count and EV count bands.",
            "Include dense and less-dense regions plus high-risk areas where polygon-first evidence is available.",
            "Exclude review-required or missing-transformer-anchor areas unless already part of the bounded Fix1 pilot.",
        ],
        "selected_secondary_area_ids": [str(row["secondary_area_id"]) for row in selected],
        "selected_areas": selected,
    }


def area_is_generation_candidate(row: dict[str, Any]) -> bool:
    if bool(row.get("review_required")):
        return False
    if not str(row.get("primary_feeder_id") or "").strip():
        return False
    if row.get("transformer_rating") is None:
        return False
    if safe_float(row.get("data_quality_score"), 0.0) < 80.0:
        return False
    return True


def add_bucket(rows: list[dict[str, Any]], reason: str, count: int, add_func: Any) -> None:
    for row in sorted(rows, key=lambda item: str(item.get("secondary_area_id")))[:count]:
        add_func(row, reason)


def add_quantile_bucket(rows: list[dict[str, Any]], column: str, reason: str, count: int, q: float, add_func: Any) -> None:
    valued = [row for row in rows if row.get(column) is not None and not pd.isna(row.get(column))]
    if not valued:
        return
    values = np.array([safe_float(row.get(column), 0.0) for row in valued], dtype=float)
    target = float(np.quantile(values, q))
    ranked = sorted(valued, key=lambda row: (abs(safe_float(row.get(column), 0.0) - target), str(row.get("secondary_area_id"))))
    for row in ranked[:count]:
        add_func(row, reason)


def write_area_selection(selection: dict[str, Any]) -> None:
    write_json(AREA_SELECTION_JSON, selection)
    AREA_SELECTION_MD.write_text(render_area_selection_md(selection), encoding="utf-8")
    write_json(
        AREA_BATCH_JSON,
        {
            "selected_secondary_area_ids": selection["selected_secondary_area_ids"],
            "areas": [{"secondary_area_id": area_id} for area_id in selection["selected_secondary_area_ids"]],
        },
    )


def run_rnm_seed(*, resume: bool = True, checkpoint_every_areas: int = 10, max_workers: str = "auto") -> dict[str, Any]:
    from src.phase3_9.run_full_scope import run_full_scope_rnm_lite

    result = run_full_scope_rnm_lite(
        scope="area_batch_file",
        snapshot_id=RNM_SEED_ID,
        source_snapshot_id=SOURCE_SNAPSHOT_ID,
        mode="adaptive_fast",
        checkpoint_every_areas=max(1, int(checkpoint_every_areas or 10)),
        resume=bool(resume),
        max_workers=str(max_workers),
        production_candidates=True,
        fallback_candidates=True,
        write_partitions=True,
        area_batch_file=AREA_BATCH_JSON,
        confirm_large_run=True,
    )
    source_lv = SOURCE_ROOT / "lv_demand_points.parquet"
    target_lv = RNM_SEED_ROOT / "lv_demand_points.parquet"
    if source_lv.exists() and not target_lv.exists():
        shutil.copy2(source_lv, target_lv)
    return result


def existing_rnm_seed_result() -> dict[str, Any]:
    progress_path = RNM_SEED_ROOT / "full_scope_fast_progress.json"
    manifest_path = RNM_SEED_ROOT / "checkpoint_manifest.json"
    progress = read_json(progress_path) if progress_path.exists() else {}
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    summary = progress.get("summary", {})
    completed = int(manifest.get("completed_area_count") or summary.get("completed_areas") or 0)
    measured_seconds_per_area = safe_float(summary.get("measured_seconds_per_area"), math.nan)
    measured_runtime_seconds = measured_seconds_per_area * completed if math.isfinite(measured_seconds_per_area) else None
    return {
        "status": "skipped_by_cli_using_existing_rnm_seed",
        "snapshot_dir": str(RNM_SEED_ROOT),
        "completed_area_count": completed,
        "selected_area_count": int(manifest.get("selected_area_count") or summary.get("selected_area_count") or 0),
        "measured_seconds_per_area": measured_seconds_per_area if math.isfinite(measured_seconds_per_area) else None,
        "measured_runtime_seconds": round(measured_runtime_seconds, 3) if measured_runtime_seconds is not None else None,
        "summary": summary,
    }


def run_pylovo_adapter(
    area_tails: list[str],
    *,
    started_wall: float,
    max_runtime_minutes: float,
    min_partial_areas: int,
    force: bool,
) -> dict[str, Any]:
    module = load_script_module("phase39_original_pylovo_adapter", REPO_ROOT / "scripts" / "run_phase39_original_pylovo_adapter.py")
    module.configure_stdout()
    module.SNAPSHOT_ROOT = RNM_SEED_ROOT.resolve()
    module.AREA_WORK = RNM_SEED_ROOT.resolve() / "area_work"
    clear_src_modules()
    module.ensure_pylovo_import_environment()
    pylovo = module.import_pylovo_runtime()

    run_log_root = SCENARIO_ROOT / "run_logs"
    run_log_root.mkdir(parents=True, exist_ok=True)
    TOPOLOGY_ROOT.mkdir(parents=True, exist_ok=True)

    successes: list[str] = []
    failures: list[dict[str, Any]] = []
    for index, tail in enumerate(area_tails, start=1):
        area_dir = TOPOLOGY_ROOT / "area_work" / f"phase3_9_secondary_area_{tail}"
        if not force and pylovo_area_has_valid_outputs(area_dir):
            successes.append(tail)
            continue
        elapsed_minutes = (time.perf_counter() - started_wall) / 60.0
        if elapsed_minutes > max_runtime_minutes and len(successes) >= min_partial_areas:
            restore_repo_src_imports(module)
            return {
                "successful_area_tails": successes,
                "failures": failures,
                "partial_reason": f"runtime_limit_after_{len(successes)}_pylovo_areas",
                "summary": {
                    "attempted_area_count": index - 1,
                    "successful_area_count": len(successes),
                    "failure_count": len(failures),
                    "runtime_limited": True,
                },
            }
        try:
            result = module.run_area(area_id=tail, output_dir=TOPOLOGY_ROOT.resolve(), pylovo=pylovo, snapshot_layout=True)
            successes.append(tail)
            append_jsonl(run_log_root / "pylovo_adapter.jsonl", {"event": "area_completed", "area_tail": tail, "result": result})
        except Exception as exc:
            record = error_record(f"pylovo_adapter:{tail}", exc)
            failures.append(record)
            append_jsonl(run_log_root / "pylovo_adapter.jsonl", {"event": "area_failed", "area_tail": tail, "failure": record})
            continue

    restore_repo_src_imports(module)
    return {
        "successful_area_tails": successes,
        "failures": failures,
        "summary": {
            "attempted_area_count": len(area_tails),
            "successful_area_count": len(successes),
            "failure_count": len(failures),
            "runtime_limited": False,
        },
    }


def summarize_existing_pylovo_outputs(area_tails: list[str]) -> dict[str, Any]:
    successes = []
    for tail in area_tails:
        area_dir = TOPOLOGY_ROOT / "area_work" / f"phase3_9_secondary_area_{tail}"
        if pylovo_area_has_valid_outputs(area_dir):
            successes.append(tail)
    return {
        "successful_area_tails": successes,
        "failures": [],
        "summary": {"attempted_area_count": 0, "successful_area_count": len(successes), "failure_count": 0, "runtime_limited": False},
    }


def pylovo_area_has_valid_outputs(area_dir: Path) -> bool:
    required_names = [
        "pylovo_nodes.parquet",
        "pylovo_edges.parquet",
        "pylovo_service_connectors.parquet",
        "pylovo_transformer_links.parquet",
        "pylovo_candidate_summary.parquet",
        "pylovo_run_report.json",
    ]
    if not all((area_dir / name).exists() for name in required_names):
        return False
    report = read_json(area_dir / "pylovo_run_report.json")
    error = str(report.get("pylovo_error") or "")
    if "bus_geodata" in error or "missing_bus_geodata_source" in error:
        return False
    return True


def clear_src_modules() -> None:
    for key in list(sys.modules):
        if key == "src" or key.startswith("src."):
            sys.modules.pop(key, None)


def restore_repo_src_imports(pylovo_module: Any) -> None:
    clear_src_modules()
    pylovo_path = str(getattr(pylovo_module, "PYLOVO_ROOT", ""))
    sys.path[:] = [item for item in sys.path if item != pylovo_path]
    repo = str(REPO_ROOT)
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)


def convert_and_run_topology_qa(convertible_tails: list[str]) -> dict[str, Any]:
    configure_pylovo_env()
    schema = import_fresh("src.phase3_9.pylovo_to_phase39_schema")
    generator = import_fresh("src.phase3_9.pylovo_backed_generator")

    completeness = schema.build_schema_completeness_report()
    converted = schema.convert_pilot_snapshot()
    nodes = converted["nodes"]
    edges = converted["edges"]
    candidates = converted["candidates"]
    demands = converted["demand_evidence"]
    edges = apply_fix1_edge_defaults(edges)
    nodes = apply_fix1_node_defaults(nodes)
    candidates = apply_fix1_candidate_defaults(candidates)

    if convertible_tails:
        selected_area_ids = {f"phase3_9_secondary_area:{tail}" for tail in convertible_tails}
        if "secondary_area_id" in candidates.columns:
            candidates = candidates[candidates["secondary_area_id"].astype(str).isin(selected_area_ids)].copy()
        selected_candidate_ids = set(candidates.get("topology_candidate_id", pd.Series(dtype=str)).astype(str))
        if selected_candidate_ids:
            if "topology_candidate_id" in nodes.columns:
                nodes = nodes[nodes["topology_candidate_id"].astype(str).isin(selected_candidate_ids)].copy()
            if "topology_candidate_id" in edges.columns:
                edges = edges[edges["topology_candidate_id"].astype(str).isin(selected_candidate_ids)].copy()
        if "secondary_area_id" in demands.columns:
            demands = demands[demands["secondary_area_id"].astype(str).isin(selected_area_ids)].copy()

    # === SERVICE ENRICHMENT (the missing stage that caused scale failure) ===
    nodes, edges = run_service_enrichment_at_scale(nodes, edges, candidates, demands)

    nodes.to_parquet(TOPOLOGY_ROOT / "electrical_nodes.parquet", index=False)
    edges.to_parquet(TOPOLOGY_ROOT / "electrical_edges.parquet", index=False)
    candidates.to_parquet(TOPOLOGY_ROOT / "topology_candidates.parquet", index=False)
    demands.to_parquet(TOPOLOGY_ROOT / "pylovo_backed_demand_evidence.parquet", index=False)

    generic_qa = generator.run_topology_qa(nodes, edges, demands)
    qa = build_fix1_topology_qa(generic_qa, nodes, edges, demands, candidates, completeness, convertible_tails)
    write_json(TOPOLOGY_QA_JSON, qa)
    TOPOLOGY_QA_MD.write_text(render_topology_qa_md(qa), encoding="utf-8")
    valid = build_valid_case_selection(qa)
    write_json(VALID_CASE_JSON, valid)
    pd.DataFrame(valid["records"]).to_parquet(VALID_CASE_PARQUET, index=False)
    return {
        "area_count": qa["summary"]["area_count"],
        "qa_pass_count": qa["summary"]["qa_pass_count"],
        "density_hard_count": qa["summary"]["density_hard_count"],
        "visual_hard_count": qa["summary"]["visual_hard_count"],
        "convertible_area_count": len(convertible_tails),
    }


def configure_pylovo_env() -> None:
    os.environ["PHASE39_PYLOVO_PILOT_ROOT"] = str(TOPOLOGY_ROOT.resolve())
    os.environ["PHASE39_PYLOVO_SOURCE_ROOT"] = str(RNM_SEED_ROOT.resolve())
    os.environ["PHASE39_PYLOVO_SNAPSHOT_LABEL"] = TOPOLOGY_ID
    os.environ["PHASE39_PYLOVO_CANDIDATE_TYPE"] = "pylovo_v3_topology_ready"
    os.environ["PHASE39_PYLOVO_REPORT_PREFIX"] = PYLOVO_REPORT_PREFIX
    os.environ["PHASE39_PYLOVO_SCHEMA_COMPLETENESS_MD"] = f"{PYLOVO_REPORT_PREFIX}_schema_completeness_report.md"
    os.environ["PHASE39_PYLOVO_SCHEMA_COMPLETENESS_JSON"] = f"{PYLOVO_REPORT_PREFIX}_schema_completeness_report.json"
    os.environ["PHASE39_PYLOVO_BASE_RESULTS_NAME"] = PYLOVO_BASE_RESULTS_NAME
    os.environ["PHASE39_PYLOVO_BASE_REPORT_MD_NAME"] = PYLOVO_BASE_REPORT_MD_NAME
    os.environ["PHASE39_PYLOVO_BASE_REPORT_JSON_NAME"] = PYLOVO_BASE_REPORT_JSON_NAME
    os.environ["PHASE39_PYLOVO_NET_DIR"] = str(TOPOLOGY_ROOT / "pandapower_nets")


def apply_fix1_edge_defaults(edges: pd.DataFrame) -> pd.DataFrame:
    out = edges.copy()
    if "length_m" not in out.columns:
        out["length_m"] = pd.to_numeric(out.get("length_km"), errors="coerce") * 1000.0
    else:
        out["length_m"] = pd.to_numeric(out["length_m"], errors="coerce").fillna(pd.to_numeric(out.get("length_km"), errors="coerce") * 1000.0)
    for col in ["r_ohm_per_km", "x_ohm_per_km", "max_i_ka"]:
        if col not in out.columns:
            out[col] = np.nan
    service = out["element_type"].astype(str).eq("service")
    out.loc[service & pd.to_numeric(out["length_km"], errors="coerce").isna(), "length_km"] = pd.to_numeric(out.loc[service, "length_m"], errors="coerce") / 1000.0
    out.loc[service & pd.to_numeric(out["r_ohm_per_km"], errors="coerce").isna(), "r_ohm_per_km"] = 1.15
    out.loc[service & pd.to_numeric(out["x_ohm_per_km"], errors="coerce").isna(), "x_ohm_per_km"] = 0.09
    out.loc[service & pd.to_numeric(out["max_i_ka"], errors="coerce").isna(), "max_i_ka"] = 0.103
    if "synthetic_service_cable_default" not in out.columns:
        out["synthetic_service_cable_default"] = False
    out.loc[service & out.get("cable_type_id", pd.Series("", index=out.index)).astype(str).str.contains("NYY_4_16|pylovo_adapter_NYY_4_16", na=False), "synthetic_service_cable_default"] = True
    if "service_enriched" not in out.columns:
        out["service_enriched"] = False
    return out


def apply_fix1_node_defaults(nodes: pd.DataFrame) -> pd.DataFrame:
    out = nodes.copy()
    if "service_enriched" not in out.columns:
        out["service_enriched"] = False
    if "node_type" not in out.columns:
        out["node_type"] = out.get("bus_role", "")
    return out


def apply_fix1_candidate_defaults(candidates: pd.DataFrame) -> pd.DataFrame:
    out = candidates.copy()
    for col, default in {
        "label_valid_for_pf": True,
        "label_valid_for_gnn": True,
        "label_valid_for_training": True,
        "candidate_class": "candidate_pending_pf_label",
        "caveat": "Representative PyLoVo-backed service-enriched topology, not hidden UKPN LV cable truth.",
    }.items():
        if col not in out.columns:
            out[col] = default
    out["snapshot"] = TOPOLOGY_ID
    return out


def run_service_enrichment_at_scale(nodes: pd.DataFrame, edges: pd.DataFrame,
                                     candidates: pd.DataFrame, demands: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create service terminals for every area, populate electrical params, recluster long connectors.

    This was the missing step that caused the scale-100 failure (0 enriched nodes/edges).
    """
    TARGET_PER_TERMINAL = 30
    HARD_CAP = 75
    MIN_IF_GE_100 = 3
    R_DEF, X_DEF, MAXI_DEF = 1.15, 0.09, 0.103
    P95_LIMIT = 250.0
    PF = 0.95
    ADMD_KW = 1.0

    all_new_nodes = []
    all_new_edges = []
    enriched_count = 0

    for cand_row in candidates.to_dict(orient="records"):
        cid = str(cand_row["topology_candidate_id"])
        sid = str(cand_row.get("secondary_area_id", ""))
        cn = nodes[nodes["topology_candidate_id"].astype(str).eq(cid)]
        edges[edges["topology_candidate_id"].astype(str).eq(cid)]
        cd = demands[demands["secondary_area_id"].astype(str).eq(sid)] if sid else pd.DataFrame()

        # Already enriched? Skip
        if cn.get("service_enriched", pd.Series(False)).fillna(False).astype(bool).any():
            continue

        # Determine evidence count — use ALL demands (residential + EV + review)
        # The original Fix1 used customer_count/UPRN from density audit.
        # Most demands in this dataset have review_required=True (1670/1686),
        # so filtering them would give N=0 and skip all areas.
        N = 0
        ev_src = "none"
        if not cd.empty:
            N = len(cd)
            ev_src = "demand_evidence"
        if N <= 0:
            continue  # No evidence to terminalize

        # Terminal count
        n_term = max(1, N // TARGET_PER_TERMINAL)
        n_term = max(n_term, math.ceil(N / HARD_CAP))
        if N >= 100:
            n_term = max(n_term, MIN_IF_GE_100)

        # Get feeder nodes for connection
        feeder_roles = {"lv_feeder_bus", "lv_transformer_bus"}
        feeders = cn[cn.get("bus_role", pd.Series(dtype=str)).astype(str).isin(feeder_roles)]
        if feeders.empty:
            continue

        # Cluster positions from evidence/existing load buses
        pts = cd if not cd.empty else cn[cn["bus_role"].astype(str).eq("load_bus")]
        xs = pd.to_numeric(pts.get("x", pd.Series(dtype=float)), errors="coerce")
        ys = pd.to_numeric(pts.get("y", pd.Series(dtype=float)), errors="coerce")
        valid_pts = pts[xs.notna() & ys.notna()].copy()
        if valid_pts.empty:
            continue
        valid_pts = valid_pts.copy()
        valid_pts["_x"] = pd.to_numeric(valid_pts["x"], errors="coerce")
        valid_pts["_y"] = pd.to_numeric(valid_pts["y"], errors="coerce")
        valid_pts = valid_pts.sort_values(["_x", "_y"]).reset_index(drop=True)
        chunk = max(1, len(valid_pts) // n_term)
        positions = []
        for i in range(n_term):
            s = i * chunk
            e = min(s + chunk, len(valid_pts)) if i < n_term - 1 else len(valid_pts)
            if s >= len(valid_pts):
                s, e = len(valid_pts) - 1, len(valid_pts)
            positions.append((float(valid_pts["_x"].iloc[s:e].mean()), float(valid_pts["_y"].iloc[s:e].mean())))

        P_area = N * ADMD_KW
        Q_area = P_area * math.tan(math.acos(PF))

        for i in range(n_term):
            w = N // n_term if i < n_term - 1 else N - (N // n_term) * (n_term - 1)
            P_i = P_area * max(1, w) / max(1, N)
            Q_i = Q_area * max(1, w) / max(1, N)
            nid = f"{cid}:svc_term:{i:04d}"
            x, y = positions[min(i, len(positions) - 1)]
            x += (i - n_term / 2) * 2.0
            y += (i % 3 - 1) * 2.0

            # Find nearest feeder
            best_d, best_fid = float("inf"), None
            for _, fn in feeders.iterrows():
                fx = float(pd.to_numeric(fn.get("x", 0), errors="coerce") or 0)
                fy = float(pd.to_numeric(fn.get("y", 0), errors="coerce") or 0)
                d = math.hypot(x - fx, y - fy)
                if d < best_d:
                    best_d, best_fid = d, str(fn.get("electrical_node_id", ""))

            # Recluster if too far
            if best_d > P95_LIMIT and best_fid:
                fx = float(pd.to_numeric(feeders[feeders["electrical_node_id"].astype(str).eq(best_fid)].iloc[0].get("x", 0), errors="coerce") or 0)
                fy = float(pd.to_numeric(feeders[feeders["electrical_node_id"].astype(str).eq(best_fid)].iloc[0].get("y", 0), errors="coerce") or 0)
                frac = min(P95_LIMIT * 0.6 / max(best_d, 1), 0.8)
                x = fx + (x - fx) * frac
                y = fy + (y - fy) * frac
                best_d = math.hypot(x - fx, y - fy)

            length_m = max(best_d, 1.0)
            all_new_nodes.append({
                "electrical_node_id": nid, "topology_candidate_id": cid,
                "secondary_area_id": sid, "bus_role": "load_bus",
                "node_type": "service_terminal", "synthetic_flag": True,
                "caveat": "aggregated service terminal, not observed cable truth",
                "x": x, "y": y, "vn_kv": 0.4,
                "base_p_kw": round(P_i, 4), "base_q_kvar": round(Q_i, 4),
                "service_enriched": True, "evidence_source": ev_src,
                "assigned_customer_count_proxy": w,
            })
            if best_fid:
                eid = f"{cid}:edge:svc_conn:{i:04d}"
                all_new_edges.append({
                    "electrical_edge_id": eid, "topology_candidate_id": cid,
                    "secondary_area_id": sid, "from_node_id": best_fid,
                    "to_node_id": nid, "element_type": "service",
                    "edge_type": "service_terminal_connector", "synthetic_flag": True,
                    "caveat": "representative aggregated service connector",
                    "length_m": round(length_m, 2), "length_km": round(length_m / 1000, 6),
                    "service_connector_length_m": round(length_m, 2),
                    "from_vn_kv": 0.4, "to_vn_kv": 0.4,
                    "service_enriched": True, "synthetic_service_cable_default": True,
                    "r_ohm_per_km": R_DEF, "x_ohm_per_km": X_DEF, "max_i_ka": MAXI_DEF,
                })
        enriched_count += 1

    if all_new_nodes:
        new_n = pd.DataFrame(all_new_nodes)
        for col in nodes.columns:
            if col not in new_n.columns:
                new_n[col] = pd.NA
        nodes = pd.concat([nodes, new_n[nodes.columns]], ignore_index=True)
    if all_new_edges:
        new_e = pd.DataFrame(all_new_edges)
        for col in edges.columns:
            if col not in new_e.columns:
                new_e[col] = pd.NA
        edges = pd.concat([edges, new_e[edges.columns]], ignore_index=True)

    enr_n = nodes.get("service_enriched", pd.Series(False)).fillna(False).astype(bool).sum()
    enr_e = edges.get("service_enriched", pd.Series(False)).fillna(False).astype(bool).sum()
    print(f"  Service enrichment: {enriched_count} areas, {enr_n} nodes, {enr_e} edges added")
    return nodes, edges
