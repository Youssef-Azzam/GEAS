"""Rebuilt Phase 4 scenario and solver implementation.

This module consumes the graph-first Phase 3 bridge snapshot and produces the
scenario/injection/solver artefacts required by ``latex/main.tex``.  It keeps
the solver layer downstream of explicit bridge tables instead of relying on the
older repo-level v2/v3 presentation shortcuts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # pragma: no cover - exercised in integration runs when pandapower exists.
    import pandapower as pp
except Exception:  # pragma: no cover
    pp = None


DEFAULT_POWER_FACTOR = 0.95
DEFAULT_TIME_GRID_START_UTC = "2026-01-15T00:00:00Z"
DEFAULT_TIME_RESOLUTION_MINUTES = 30
DEFAULT_HORIZON_STEPS = 48
DEFAULT_TARGET_SCENARIOS = 50
FINAL_PHASE1_TARGET_SCENARIOS = 500
DEFAULT_TOPOLOGY_SOURCE = "auto"
PHASE39_TOPOLOGY_SOURCE = "phase3_9_london_rnm_lite"
PHASE39_TOPOLOGY_ALIASES = {
    "phase3_9",
    "phase3_9_london_rnm_lite",
    "phase3_9_ukpn_anchored_london_rnm_lite",
}
PHASE38_TOPOLOGY_SOURCE = "phase3_8_electrical_node_topology"
DEPRECATED_PHASE38_DIAGNOSTIC_FLAG = "--allow-deprecated-phase3-8-diagnostic"

SIMBENCH_TABLES = {
    "node": "simbench.1_complete_data_mixed_all_0_sw.node",
    "line": "simbench.1_complete_data_mixed_all_0_sw.line",
    "linetype": "simbench.1_complete_data_mixed_all_0_sw.linetype",
    "load": "simbench.1_complete_data_mixed_all_0_sw.load",
    "transformer": "simbench.1_complete_data_mixed_all_0_sw.transformer",
    "transformertype": "simbench.1_complete_data_mixed_all_0_sw.transformertype",
    "loadprofile": "simbench.1_complete_data_mixed_all_0_sw.loadprofile",
}

OPTIMISE_PRIME_TABLES = {
    "load_profiles": "optimise_prime.ws2.load_profile_data_table",
}

PHASE4_TABLE_ORDER = [
    "source_time_policy",
    "time_grid",
    "public_ev_behaviour_profile",
    "scenario_manifest",
    "injection_timeseries",
    "nodal_injections",
    "solver_step_results",
    "solver_bus_step_results",
    "solver_line_step_results",
    "solver_trafo_step_results",
    "solver_scenario_summary",
    "repair_actions",
    "stress_metrics",
    "convergence_log",
]

PUBLIC_EV_STATION_PROFILE_COLUMNS = [
    "station_profile_id",
    "public_ev_profile_class",
    "profile_seed",
    "local_multiplier",
    "arrival_shift_steps",
    "utilization_factor",
    "active_probability",
    "coincidence_factor",
    "public_ev_shape_source",
    "profile_source",
    "profile_shape_id",
    "dwell_session_duration_class",
    "dwell_steps",
    "energy_session_class",
    "session_energy_kwh",
    "weekday_weekend_factor",
    "public_pressure_multiplier",
    "local_coincidence_factor",
    "station_capacity_kw",
    "connector_class",
]

SCENARIO_FAMILY_CONFIG: dict[str, dict[str, Any]] = {
    "base_no_ev": {
        "depot_ev_multiplier": 0.0,
        "public_ev_multiplier": 0.0,
        "depot_policy": "none",
        "flexibility_policy": "none",
        "baseline_multiplier": 0.78,
        "depot_background_multiplier": 0.70,
        "repair_enabled": False,
    },
    "current_known_ev": {
        "depot_ev_multiplier": 0.0,
        "public_ev_multiplier": 0.0,
        "depot_policy": "none",
        "flexibility_policy": "observed_existing_ev",
        "baseline_multiplier": 1.0,
        "depot_background_multiplier": 1.0,
        "repair_enabled": False,
    },
    "depot_historical_replay": {
        "depot_ev_multiplier": 0.82,
        "public_ev_multiplier": 0.0,
        "depot_policy": "historical_replay",
        "flexibility_policy": "observed",
        "baseline_multiplier": 0.92,
        "depot_background_multiplier": 0.92,
        "repair_enabled": False,
    },
    "depot_unmanaged": {
        "depot_ev_multiplier": 1.18,
        "public_ev_multiplier": 0.0,
        "depot_policy": "unmanaged",
        "flexibility_policy": "off",
        "baseline_multiplier": 1.00,
        "depot_background_multiplier": 1.00,
        "repair_enabled": False,
    },
    "depot_smart": {
        "depot_ev_multiplier": 0.76,
        "public_ev_multiplier": 0.0,
        "depot_policy": "smart",
        "flexibility_policy": "smart_charging",
        "baseline_multiplier": 0.96,
        "depot_background_multiplier": 0.94,
        "repair_enabled": False,
    },
    "public_ev_pressure_medium": {
        "depot_ev_multiplier": 0.65,
        "public_ev_multiplier": 0.85,
        "depot_policy": "profiled",
        "flexibility_policy": "none",
        "baseline_multiplier": 1.00,
        "depot_background_multiplier": 0.95,
        "repair_enabled": False,
    },
    "public_ev_pressure_low": {
        "depot_ev_multiplier": 0.35,
        "public_ev_multiplier": 0.45,
        "depot_policy": "profiled",
        "flexibility_policy": "none",
        "baseline_multiplier": 0.90,
        "depot_background_multiplier": 0.80,
        "repair_enabled": False,
    },
    "public_ev_pressure_high": {
        "depot_ev_multiplier": 0.85,
        "public_ev_multiplier": 1.45,
        "depot_policy": "profiled",
        "flexibility_policy": "none",
        "baseline_multiplier": 1.08,
        "depot_background_multiplier": 1.02,
        "repair_enabled": True,
    },
    "stress_boundary": {
        "depot_ev_multiplier": 1.90,
        "public_ev_multiplier": 2.20,
        "depot_policy": "unmanaged",
        "flexibility_policy": "off",
        "baseline_multiplier": 1.20,
        "depot_background_multiplier": 1.15,
        "repair_enabled": True,
    },
    "uncertainty_bridge_alternative": {
        "depot_ev_multiplier": 1.10,
        "public_ev_multiplier": 1.05,
        "depot_policy": "profiled",
        "flexibility_policy": "uncertainty",
        "baseline_multiplier": 1.03,
        "depot_background_multiplier": 1.00,
        "repair_enabled": False,
    },
    "repair_case": {
        "depot_ev_multiplier": 2.40,
        "public_ev_multiplier": 2.70,
        "depot_policy": "unmanaged",
        "flexibility_policy": "repair_required",
        "baseline_multiplier": 1.25,
        "depot_background_multiplier": 1.20,
        "repair_enabled": True,
    },
}


@dataclass
class BuiltNetwork:
    network_id: str
    net: Any
    bus_lookup: dict[str, int]
    base_load_indices: list[int]
    base_load_p_mw: np.ndarray
    base_load_q_mvar: np.ndarray
    build_notes: list[str]
    bus_ref_column: str = "simbench_node_id"
    bus_metadata: pd.DataFrame | None = None
    line_metadata: pd.DataFrame | None = None
    trafo_metadata: pd.DataFrame | None = None


def run_phase4_scenario_solver(
    *,
    implementation_root: Path,
    bridge_snapshot_id: str | None = None,
    topology_snapshot_id: str | None = None,
    topology_source: str = DEFAULT_TOPOLOGY_SOURCE,
    scenario_batch_id: str | None = None,
    target_count: int = DEFAULT_TARGET_SCENARIOS,
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
    time_resolution_minutes: int = DEFAULT_TIME_RESOLUTION_MINUTES,
    time_grid_start_utc: str = DEFAULT_TIME_GRID_START_UTC,
    run_solver: bool = True,
    qa_pass_only: bool = True,
    scenario_families: list[str] | tuple[str, ...] | None = None,
    max_topology_candidates: int | None = None,
    allow_deprecated_phase3_8_diagnostic: bool = False,
) -> dict[str, Any]:
    """Run Phase 4 from the latest or specified Phase 3 bridge snapshot."""
    if pp is None:
        raise RuntimeError("pandapower is required for Phase 4 solver execution.")

    implementation_root = Path(implementation_root)
    bridge_meta = _load_bridge_snapshot_metadata(implementation_root, bridge_snapshot_id)
    bridge_snapshot_id = str(bridge_meta["bridge_snapshot_id"])
    graph_snapshot_id = str(bridge_meta["graph_snapshot_id"])
    canonical_snapshot_id = str(bridge_meta["canonical_snapshot_id"])
    topology_meta = _load_topology_snapshot_metadata(
        implementation_root,
        topology_snapshot_id,
        bridge_snapshot_id,
        topology_source=topology_source,
    )
    _enforce_topology_source_gate(
        topology_meta,
        requested_source=topology_source,
        run_solver=run_solver,
        qa_pass_only=qa_pass_only,
        allow_deprecated_phase3_8_diagnostic=allow_deprecated_phase3_8_diagnostic,
    )
    topology_snapshot_id = str(topology_meta.get("topology_snapshot_id", ""))
    topology_source = str(topology_meta.get("topology_source", "phase3_bridge_placements")) if topology_meta else "phase3_bridge_placements"
    topology_root = Path(str(topology_meta["topology_root"])) if topology_meta else None
    scenario_batch_id = scenario_batch_id or _utc_snapshot_id()

    scenario_root = implementation_root / "scenario_factory" / f"snapshot={scenario_batch_id}"
    solver_root = implementation_root / "solver" / f"snapshot={scenario_batch_id}"
    reports_root = implementation_root / "reports" / f"snapshot={scenario_batch_id}"
    docs_root = implementation_root / "docs" / f"snapshot={scenario_batch_id}"
    for path in [scenario_root, solver_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    bridge_frames = _load_bridge_frames(Path(bridge_meta["bridge_root"]), topology_root=topology_root, qa_pass_only=qa_pass_only)
    time_grid = _build_time_grid(
        scenario_batch_id=scenario_batch_id,
        start_utc=time_grid_start_utc,
        horizon_steps=horizon_steps,
        time_resolution_minutes=time_resolution_minutes,
    )
    source_time_policy = _build_source_time_policy(scenario_batch_id)
    depot_profile_shapes = _build_depot_profile_shapes(implementation_root, canonical_snapshot_id, time_grid)
    public_profile_shape = _build_public_ev_profile_shape(implementation_root, canonical_snapshot_id, time_grid)
    baseline_profile_shape = _build_baseline_profile_shape(implementation_root, canonical_snapshot_id, time_grid)

    scenario_manifest = _build_scenario_manifest(
        bridge_frames=bridge_frames,
        scenario_batch_id=scenario_batch_id,
        bridge_snapshot_id=bridge_snapshot_id,
        topology_snapshot_id=topology_snapshot_id,
        topology_source=topology_source,
        topology_meta=topology_meta,
        topology_consumed=bool(topology_meta),
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        target_count=target_count,
        horizon_steps=horizon_steps,
        time_resolution_minutes=time_resolution_minutes,
        scenario_families=scenario_families,
        max_topology_candidates=max_topology_candidates,
    )
    injection_timeseries, nodal_injections = _build_injections(
        scenario_manifest=scenario_manifest,
        bridge_frames=bridge_frames,
        time_grid=time_grid,
        baseline_profile_shape=baseline_profile_shape,
        depot_profile_shapes=depot_profile_shapes,
        public_profile_shape=public_profile_shape,
    )

    if run_solver:
        factory = _network_factory_for_topology(
            implementation_root=implementation_root,
            canonical_snapshot_id=canonical_snapshot_id,
            topology_root=topology_root,
            topology_source=topology_source,
        )
        solver_outputs = _run_solver_batch(
            scenario_manifest=scenario_manifest,
            injection_timeseries=injection_timeseries,
            nodal_injections=nodal_injections,
            network_factory=factory,
            scenario_batch_id=scenario_batch_id,
        )
    else:
        solver_outputs = _empty_solver_outputs(scenario_batch_id)

    tables = {
        "source_time_policy": source_time_policy,
        "time_grid": time_grid,
        "public_ev_behaviour_profile": public_profile_shape,
        "scenario_manifest": scenario_manifest,
        "injection_timeseries": injection_timeseries,
        "nodal_injections": nodal_injections,
        **solver_outputs,
    }
    tables = _attach_phase4_provenance(tables)
    _assert_phase4_hash_contract(tables)
    paths = _write_phase4_tables(tables, scenario_root=scenario_root, solver_root=solver_root)
    qa_report = _build_phase4_qa_report(tables, run_solver=run_solver)
    summary = _build_phase4_summary(
        scenario_batch_id=scenario_batch_id,
        bridge_snapshot_id=bridge_snapshot_id,
        topology_snapshot_id=topology_snapshot_id,
        topology_source=topology_source,
        topology_consumed=bool(topology_meta),
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        tables=tables,
        qa_report=qa_report,
        scenario_root=scenario_root,
        solver_root=solver_root,
        reports_root=reports_root,
        docs_root=docs_root,
    )
    _write_phase4_reports(
        summary=summary,
        qa_report=qa_report,
        tables=tables,
        reports_root=reports_root,
        docs_root=docs_root,
    )

    latest_payload = {
        "scenario_batch_id": scenario_batch_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "topology_snapshot_id": topology_snapshot_id,
        "topology_source": topology_source,
        "topology_consumed": bool(topology_meta),
        "route_truth_status": topology_meta.get("route_truth_status", "") if topology_meta else "",
        "truth_status": topology_meta.get("truth_status", "") if topology_meta else "",
        "routing_source": topology_meta.get("routing_source", "") if topology_meta else "",
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "scenario_root": str(scenario_root),
        "solver_root": str(solver_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }
    latest_path = implementation_root / "solver" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "scenario_batch_id": scenario_batch_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "topology_snapshot_id": topology_snapshot_id,
        "topology_source": topology_source,
        "topology_consumed": bool(topology_meta),
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "summary": summary,
        "qa_report": qa_report,
        "counts": {
            "scenario_rows": len(scenario_manifest),
            "injection_timeseries_rows": len(injection_timeseries),
            "nodal_injection_rows": len(nodal_injections),
            "solver_step_rows": len(tables["solver_step_results"]),
            "solver_summary_rows": len(tables["solver_scenario_summary"]),
        },
        "paths": paths,
    }


def _load_bridge_snapshot_metadata(implementation_root: Path, bridge_snapshot_id: str | None) -> dict[str, Any]:
    if bridge_snapshot_id:
        bridge_root = implementation_root / "bridge" / "phase3" / f"snapshot={bridge_snapshot_id}"
        reports_root = implementation_root / "reports" / f"snapshot={bridge_snapshot_id}"
        summary_path = reports_root / "phase3_bridge_summary.json"
        if summary_path.exists():
            summary = _load_json(summary_path)
            return {
                "bridge_snapshot_id": bridge_snapshot_id,
                "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
                "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
                "bridge_root": str(bridge_root),
                "reports_root": str(reports_root),
            }
        latest = _load_json(implementation_root / "bridge" / "phase3" / "latest_snapshot.json")
        return {
            "bridge_snapshot_id": bridge_snapshot_id,
            "graph_snapshot_id": latest.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": latest.get("canonical_snapshot_id", ""),
            "bridge_root": str(bridge_root),
            "reports_root": str(reports_root),
        }

    latest_path = implementation_root / "bridge" / "phase3" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3 bridge snapshot found. Run phase3_build_bridges.py first.")
    return _load_json(latest_path)


def _normalise_requested_topology_source(topology_source: str | None) -> str:
    requested = (topology_source or DEFAULT_TOPOLOGY_SOURCE).strip().lower()
    if requested in PHASE39_TOPOLOGY_ALIASES:
        return "phase3_9"
    return requested


def _canonical_topology_source_label(topology_source: str | None) -> str:
    requested = _normalise_requested_topology_source(topology_source)
    return PHASE39_TOPOLOGY_SOURCE if requested == "phase3_9" else requested


def _load_topology_snapshot_metadata(
    implementation_root: Path,
    topology_snapshot_id: str | None,
    bridge_snapshot_id: str,
    *,
    topology_source: str = DEFAULT_TOPOLOGY_SOURCE,
) -> dict[str, Any]:
    requested_source = _normalise_requested_topology_source(topology_source)
    if requested_source not in {"auto", "phase3_9", "phase3_8", "phase3_7", "phase3_6", "phase3_5", "none"}:
        raise ValueError(
            "Unsupported topology source. Use one of: auto, phase3_9_london_rnm_lite, "
            "phase3_8, phase3_7, phase3_6, phase3_5, none."
        )
    if requested_source == "none":
        return {}

    if topology_snapshot_id:
        auto_phase39_exists = (
            requested_source == "auto"
            and (implementation_root / "topology" / "phase3_9" / f"snapshot={topology_snapshot_id}" / "metadata.json").exists()
        )
        explicit_source = (
            "phase3_9"
            if requested_source == "phase3_9" or auto_phase39_exists
            else
            "phase3_8"
            if requested_source in {"auto", "phase3_8"}
            else "phase3_7"
            if requested_source == "phase3_7"
            else "phase3_6"
            if requested_source == "phase3_6"
            else "phase3_5"
        )
        phase_dir = explicit_source
        summary_name = {
            "phase3_9": "metadata.json",
            "phase3_8": "phase3_8_electrical_topology_summary.json",
            "phase3_7": "phase3_7_road_constrained_cables_summary.json",
            "phase3_6": "phase3_6_synthetic_cables_summary.json",
            "phase3_5": "phase3_5_topology_summary.json",
        }[explicit_source]
        topology_root = implementation_root / "topology" / phase_dir / f"snapshot={topology_snapshot_id}"
        reports_root = topology_root if explicit_source == "phase3_9" else implementation_root / "reports" / f"snapshot={topology_snapshot_id}"
        summary_path = topology_root / summary_name if explicit_source == "phase3_9" else reports_root / summary_name
        if not summary_path.exists():
            raise FileNotFoundError(f"{explicit_source} topology summary not found: {summary_path}")
        summary = _load_json(summary_path)
        if explicit_source == "phase3_9":
            return _phase39_topology_metadata_from_summary(
                implementation_root=implementation_root,
                topology_root=topology_root,
                reports_root=reports_root,
                topology_snapshot_id=topology_snapshot_id,
                summary=summary,
            )
        if str(summary.get("bridge_snapshot_id", "")) != str(bridge_snapshot_id):
            raise ValueError(
                f"Requested {explicit_source} topology snapshot was built from bridge snapshot "
                f"{summary.get('bridge_snapshot_id')} but Phase 4 is using {bridge_snapshot_id}."
            )
        return {
            "topology_snapshot_id": topology_snapshot_id,
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
            "topology_source": (
                "phase3_8_electrical_node_topology"
                if explicit_source == "phase3_8"
                else "phase3_7_road_constrained_synthetic_cables"
                if explicit_source == "phase3_7"
                else "phase3_6_synthetic_underground_cables"
                if explicit_source == "phase3_6"
                else "phase3_5_materialized_topology"
            ),
            "truth_status": summary.get("truth_status", ""),
            "route_truth_status": summary.get("route_truth_status", ""),
            "routing_source": summary.get("routing_source", ""),
        }

    candidate_paths: list[tuple[str, Path]] = []
    if requested_source in {"auto", "phase3_9"}:
        candidate_paths.append((PHASE39_TOPOLOGY_SOURCE, implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"))
    if requested_source in {"auto", "phase3_8"}:
        candidate_paths.append((PHASE38_TOPOLOGY_SOURCE, implementation_root / "topology" / "phase3_8" / "latest_snapshot.json"))
    if requested_source in {"auto", "phase3_7"}:
        candidate_paths.append(("phase3_7_road_constrained_synthetic_cables", implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"))
    if requested_source in {"auto", "phase3_6"}:
        candidate_paths.append(("phase3_6_synthetic_underground_cables", implementation_root / "topology" / "phase3_6" / "latest_snapshot.json"))
    if requested_source in {"auto", "phase3_5"}:
        candidate_paths.append(("phase3_5_materialized_topology", implementation_root / "topology" / "phase3_5" / "latest_snapshot.json"))

    for source_label, latest_path in candidate_paths:
        if not latest_path.exists():
            continue
        latest = _load_json(latest_path)
        if source_label == PHASE39_TOPOLOGY_SOURCE:
            topology_snapshot = str(
                latest.get("topology_snapshot_id")
                or latest.get("phase39_snapshot_id")
                or latest.get("phase3_9_snapshot_id")
                or ""
            )
            topology_root = Path(latest.get("topology_root", "")) if latest.get("topology_root") else implementation_root / "topology" / "phase3_9" / f"snapshot={topology_snapshot}"
            summary_path = topology_root / "metadata.json"
            summary = _load_json(summary_path) if summary_path.exists() else latest
            return _phase39_topology_metadata_from_summary(
                implementation_root=implementation_root,
                topology_root=topology_root,
                reports_root=topology_root,
                topology_snapshot_id=topology_snapshot,
                summary=summary,
            )
        if str(latest.get("bridge_snapshot_id", "")) != str(bridge_snapshot_id):
            continue
        latest["topology_source"] = source_label
        if "topology_snapshot_id" not in latest and "topology36_snapshot_id" in latest:
            latest["topology_snapshot_id"] = latest["topology36_snapshot_id"]
        if "topology_snapshot_id" not in latest and "topology37_snapshot_id" in latest:
            latest["topology_snapshot_id"] = latest["topology37_snapshot_id"]
        if "topology_snapshot_id" not in latest and "topology38_snapshot_id" in latest:
            latest["topology_snapshot_id"] = latest["topology38_snapshot_id"]
        return latest
    return {}


def _phase39_topology_metadata_from_summary(
    *,
    implementation_root: Path,
    topology_root: Path,
    reports_root: Path,
    topology_snapshot_id: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    qa = _load_phase39_candidate_qa(topology_root)
    pass_candidates = qa[qa["qa_pass"].astype(bool)].copy() if "qa_pass" in qa.columns else pd.DataFrame()
    candidate_ids = pass_candidates["topology_candidate_id"].astype(str).tolist() if "topology_candidate_id" in pass_candidates.columns else []
    candidates_path = topology_root / "topology_candidates.parquet"
    candidate_types: dict[str, str] = {}
    secondary_area_ids: dict[str, str] = {}
    if candidates_path.exists() and candidate_ids:
        candidates = pd.read_parquet(candidates_path)
        candidates = candidates[candidates["topology_candidate_id"].astype(str).isin(candidate_ids)].copy()
        if "candidate_type" in candidates.columns:
            candidate_types = dict(
                zip(candidates["topology_candidate_id"].astype(str), candidates["candidate_type"].astype(str))
            )
        if "secondary_area_id" in candidates.columns:
            secondary_area_ids = dict(
                zip(candidates["topology_candidate_id"].astype(str), candidates["secondary_area_id"].astype(str))
            )
    return {
        "topology_snapshot_id": str(topology_snapshot_id or summary.get("phase3_9_snapshot_id") or summary.get("phase39_snapshot_id") or ""),
        "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
        "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
        "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "topology_source": PHASE39_TOPOLOGY_SOURCE,
        "truth_status": summary.get("truth_status", "phase3_9_representative_rnm_lite_completion"),
        "route_truth_status": summary.get("route_truth_status", "candidate_route_prior_not_observed_cable_truth"),
        "routing_source": summary.get("topology_method", summary.get("routing_source", "phase3_9_london_rnm_lite")),
        "phase39_qa_pass_count": int(len(candidate_ids)),
        "phase39_qa_candidate_count": int(len(qa)),
        "phase39_consumable_candidate_ids": candidate_ids,
        "phase39_candidate_types": candidate_types,
        "phase39_secondary_area_ids": secondary_area_ids,
        "phase39_snapshot_statement": summary.get(
            "truth_statement",
            "This is a representative RNM-lite LV completion, not exact hidden UKPN cable truth.",
        ),
        "topology_source_requested_root": str(implementation_root),
    }


def _load_phase39_candidate_qa(topology_root: Path) -> pd.DataFrame:
    results_path = topology_root / "base_powerflow_results.parquet"
    if results_path.exists():
        return pd.read_parquet(results_path)
    report_path = topology_root / "topology_qa_report.json"
    if not report_path.exists():
        return pd.DataFrame(columns=["topology_candidate_id", "qa_pass"])
    report = _load_json(report_path)
    candidates = report.get("candidates", [])
    return pd.DataFrame(candidates)


def _load_bridge_frames(
    bridge_root: Path,
    *,
    topology_root: Path | None = None,
    qa_pass_only: bool = True,
) -> dict[str, pd.DataFrame]:
    required = {
        "depot_final": "depot_to_ukpn_final.parquet",
        "public_final": "public_station_to_ukpn_final.parquet",
        "region_features": "ukpn_region_features.parquet",
        "region_final": "ukpn_region_to_simbench_final.parquet",
        "placements": "asset_node_placements.parquet",
        "placement_candidates": "asset_node_placement_candidates.parquet",
    }
    frames = {name: pd.read_parquet(bridge_root / filename) for name, filename in required.items()}
    frames["topology_consumed"] = pd.DataFrame(
        [{"topology_consumed": False, "topology_root": "", "topology_source": "phase3_bridge_placements"}]
    )
    if topology_root is not None:
        phase39_candidates_path = topology_root / "topology_candidates.parquet"
        phase39_demands_path = topology_root / "lv_demand_points.parquet"
        phase39_nodes_path = topology_root / "electrical_nodes.parquet"
        phase39_edges_path = topology_root / "electrical_edges.parquet"
        phase39_qa_path = topology_root / "base_powerflow_results.parquet"
        if phase39_candidates_path.exists() and phase39_demands_path.exists() and phase39_qa_path.exists():
            qa = pd.read_parquet(phase39_qa_path)
            if "topology_candidate_id" not in qa.columns:
                pass_ids = []
            elif qa_pass_only:
                pass_ids = (
                    qa.loc[qa["qa_pass"].astype(bool), "topology_candidate_id"].astype(str).tolist()
                    if "qa_pass" in qa.columns
                    else []
                )
            else:
                pass_ids = qa["topology_candidate_id"].astype(str).tolist()
            candidates = pd.read_parquet(phase39_candidates_path)
            candidates = candidates[candidates["topology_candidate_id"].astype(str).isin(pass_ids)].copy()
            frames["phase3_9_candidates"] = candidates.copy()
            frames["phase3_9_candidate_qa"] = qa.copy()
            frames["phase3_9_demand_points"] = pd.read_parquet(phase39_demands_path)
            if phase39_nodes_path.exists():
                frames["phase3_9_electrical_nodes"] = pd.read_parquet(phase39_nodes_path)
            if phase39_edges_path.exists():
                frames["phase3_9_electrical_edges"] = pd.read_parquet(phase39_edges_path)
            frames["topology_consumed"] = pd.DataFrame(
                [
                    {
                        "topology_consumed": True,
                        "topology_root": str(topology_root),
                        "topology_source": PHASE39_TOPOLOGY_SOURCE,
                    }
                ]
            )
            return frames
        synthetic_path = topology_root / "asset_to_synthetic_bus_placements.parquet"
        materialized_path = topology_root / "asset_to_materialized_bus_placements.parquet"
        phase35_summary_path = topology_root / "materialized_topology_summary_by_region.parquet"
        if synthetic_path.exists():
            synthetic = pd.read_parquet(synthetic_path)
            topology_source_label = (
                "phase3_8_electrical_node_topology"
                if (topology_root / "electrical_edges.parquet").exists()
                else "phase3_7_road_constrained_synthetic_cables"
                if (topology_root / "road_constrained_cable_edges.parquet").exists()
                else "phase3_6_synthetic_underground_cables"
            )
            if topology_source_label.startswith("phase3_8"):
                frames["phase3_8_placements"] = synthetic.copy()
            elif topology_source_label.startswith("phase3_7"):
                frames["phase3_7_placements"] = synthetic.copy()
            else:
                frames["phase3_6_placements"] = synthetic.copy()
            frames["placements"] = synthetic.copy()
            frames["topology_consumed"] = pd.DataFrame(
                [
                    {
                        "topology_consumed": True,
                        "topology_root": str(topology_root),
                        "topology_source": topology_source_label,
                    }
                ]
            )
        elif materialized_path.exists():
            materialized = pd.read_parquet(materialized_path)
            frames["phase3_5_placements"] = materialized.copy()
            frames["placements"] = materialized.copy()
            frames["topology_consumed"] = pd.DataFrame(
                [
                    {
                        "topology_consumed": True,
                        "topology_root": str(topology_root),
                        "topology_source": "phase3_5_materialized_topology",
                    }
                ]
            )
        if phase35_summary_path.exists():
            frames["phase3_5_region_summary"] = pd.read_parquet(phase35_summary_path)
    return frames


def _build_time_grid(
    *,
    scenario_batch_id: str,
    start_utc: str,
    horizon_steps: int,
    time_resolution_minutes: int,
) -> pd.DataFrame:
    start = pd.Timestamp(start_utc)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    times = pd.date_range(
        start=start,
        periods=int(horizon_steps),
        freq=f"{int(time_resolution_minutes)}min",
        tz="UTC",
    )
    return pd.DataFrame(
        {
            "scenario_batch_id": scenario_batch_id,
            "step": range(len(times)),
            "time_utc": times.astype(str),
            "hour_utc": [int(ts.hour) for ts in times],
            "minute_utc": [int(ts.minute) for ts in times],
            "slot_30min": range(len(times)),
            "time_resolution_minutes": int(time_resolution_minutes),
            "native_time_resolution_minutes": int(time_resolution_minutes),
            "solver_time_resolution_minutes": int(time_resolution_minutes),
            "resampling_method": "none_native_configured_grid",
            "step_hours": float(time_resolution_minutes) / 60.0,
            "day_type": "representative_weekday",
            "source": "phase4_configured_canonical_time_grid",
        }
    )


def _build_source_time_policy(scenario_batch_id: str) -> pd.DataFrame:
    rows = [
        {
            "scenario_batch_id": scenario_batch_id,
            "source_family": "optimise_prime",
            "raw_time_representation": "event timestamps and interval timestamps",
            "timezone_status": "mixed; normalized to UTC where parsed",
            "native_grain": "seconds to half-hour/hourly depending table",
            "target_grain": "configured scenario time grid",
            "aggregation_policy": "energy-like values summed or mean power averaged into configured time-grid bins",
            "interpolation_policy": "profile shapes forward-filled to configured time grid when source is hourly",
            "missing_value_policy": "fall back to deterministic depot profile by scenario policy",
            "quality_flags": "source_missing, parsed_timestamp_failure, synthetic_fallback",
        },
        {
            "scenario_batch_id": scenario_batch_id,
            "source_family": "ukpn",
            "raw_time_representation": "half-hourly operational data or monthly envelopes",
            "timezone_status": "treated as UTC for Phase 4 scenario grid",
            "native_grain": "half-hourly or monthly",
            "target_grain": "configured scenario time grid",
            "aggregation_policy": "half-hourly retained; monthly only informs envelope not faux telemetry",
            "interpolation_policy": "none for solver MVP",
            "missing_value_policy": "use Phase 3 region capacity and SimBench baseline profile",
            "quality_flags": "capacity_proxy_used",
        },
        {
            "scenario_batch_id": scenario_batch_id,
            "source_family": "simbench",
            "raw_time_representation": "benchmark profile index",
            "timezone_status": "profile index projected onto configured UTC day",
            "native_grain": "15 minutes",
            "target_grain": "configured scenario time grid",
            "aggregation_policy": "native SimBench profile rows averaged or resized into configured time-grid slots",
            "interpolation_policy": "cyclic fallback if profile rows are shorter than horizon",
            "missing_value_policy": "deterministic daily profile fallback",
            "quality_flags": "simbench_profile_used, synthetic_profile_fallback",
        },
        {
            "scenario_batch_id": scenario_batch_id,
            "source_family": "dundee_public_ev",
            "raw_time_representation": "irregular session start/end timestamps",
            "timezone_status": "parsed to UTC where feasible",
            "native_grain": "irregular sessions",
            "target_grain": "configured scenario time grid",
            "aggregation_policy": "derive duration-aware energy and occupancy pressure across configured time-grid slots",
            "interpolation_policy": "blend energy allocation and session occupancy into a normalized behavioural prior",
            "missing_value_policy": "fallback curve if Dundee parse is unavailable",
            "quality_flags": "behavioural_prior_not_local_truth, duration_aware_public_ev_shape",
        },
    ]
    return pd.DataFrame(rows)


def _build_baseline_profile_shape(
    implementation_root: Path,
    canonical_snapshot_id: str,
    time_grid: pd.DataFrame,
) -> pd.DataFrame:
    loadprofile_path = _canonical_path(implementation_root, "simbench", SIMBENCH_TABLES["loadprofile"], canonical_snapshot_id)
    columns = ["mv_semiurb_pload", "mv_urban_pload", "lv_semiurb4_pload", "lv_urban6_pload"]
    try:
        profile = pd.read_parquet(loadprofile_path, columns=["time", *columns]).head(len(time_grid) * 2)
        values = profile[columns].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(1.0).to_numpy()
        if len(values) >= len(time_grid) * 2:
            values = values[: len(time_grid) * 2].reshape(len(time_grid), 2).mean(axis=1)
        else:
            values = _fallback_baseline_shape(len(time_grid))
        source = "simbench_loadprofile_average"
    except Exception:
        values = _fallback_baseline_shape(len(time_grid))
        source = "synthetic_fallback_baseline_shape"
    values = _normalize_shape(values)
    return pd.DataFrame({"step": time_grid["step"], "baseline_multiplier_shape": values, "profile_source": source})


def _build_depot_profile_shapes(
    implementation_root: Path,
    canonical_snapshot_id: str,
    time_grid: pd.DataFrame,
) -> pd.DataFrame:
    load_profile_path = _canonical_path(
        implementation_root,
        "optimise_prime",
        OPTIMISE_PRIME_TABLES["load_profiles"],
        canonical_snapshot_id,
    )
    profiles: list[pd.DataFrame] = []
    try:
        raw = pd.read_parquet(
            load_profile_path,
            columns=[
                "depot_name",
                "timestamp",
                "ev_load_kw",
                "unmanaged_charging",
                "smart_charging",
                "profiled_connection",
                "flex_multi_event",
            ],
        )
        raw["parsed_timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce", dayfirst=True, utc=True)
        raw["hour"] = raw["parsed_timestamp"].dt.hour
        raw["ev_load_kw"] = pd.to_numeric(raw["ev_load_kw"], errors="coerce").fillna(0.0)
        for depot_name, depot_rows in raw.dropna(subset=["hour"]).groupby("depot_name"):
            by_hour = depot_rows.groupby("hour")["ev_load_kw"].median()
            hourly = np.array([float(by_hour.get(hour, 0.0)) for hour in range(24)], dtype=float)
            if np.nanmax(hourly) <= 0:
                continue
            historical = _hourly_to_half_hour(_normalize_shape(hourly), len(time_grid))
            profiles.append(
                _profile_frame(
                    time_grid,
                    depot_name=str(depot_name),
                    historical_shape=historical,
                    source="optimise_prime_load_profile_data_table",
                )
            )
    except Exception:
        profiles = []

    if profiles:
        return pd.concat(profiles, ignore_index=True)
    return _profile_frame(time_grid, depot_name="__fallback__", source="synthetic_depot_profile_fallback")


def _build_public_ev_profile_shape(
    implementation_root: Path,
    canonical_snapshot_id: str,
    time_grid: pd.DataFrame,
) -> pd.DataFrame:
    sessions_path = _canonical_path(implementation_root, "dundee", "dundee.sessions", canonical_snapshot_id)
    try:
        part_files = sorted(Path(sessions_path).glob("*.parquet"))
        if not part_files:
            raise FileNotFoundError(sessions_path)
        raw_parts = []
        wanted_columns = ["Start", "End", "Consum(kWh)", "Duration", "Connector Type", "Connector"]
        for part in part_files:
            try:
                raw_parts.append(pd.read_parquet(part, columns=wanted_columns))
            except Exception:
                frame = pd.read_parquet(part)
                raw_parts.append(frame[[column for column in wanted_columns if column in frame.columns]].copy())
        raw = pd.concat(raw_parts, ignore_index=True)
        for column in wanted_columns:
            if column not in raw.columns:
                raw[column] = pd.NA
        raw["start"] = pd.to_datetime(raw["Start"], errors="coerce", dayfirst=True, utc=True)
        raw["end"] = pd.to_datetime(raw["End"], errors="coerce", dayfirst=True, utc=True)
        raw["start_slot"] = raw["start"].dt.hour * 2 + (raw["start"].dt.minute >= 30).astype("Int64")
        raw["energy_kwh"] = pd.to_numeric(raw["Consum(kWh)"], errors="coerce").clip(lower=0)
        parsed_duration = raw["Duration"].map(_duration_to_hours)
        end_duration = (raw["end"] - raw["start"]).dt.total_seconds() / 3600.0
        raw["duration_hours"] = parsed_duration.fillna(end_duration).clip(lower=0.0833, upper=24.0)
        raw["duration_slots"] = np.ceil(raw["duration_hours"] * 2.0).clip(lower=1, upper=len(time_grid)).astype("Int64")
        raw["connector_class"] = raw.apply(_public_connector_class, axis=1)
        valid = raw[
            raw["start_slot"].notna()
            & raw["duration_slots"].notna()
            & raw["energy_kwh"].notna()
            & (raw["energy_kwh"] > 0)
        ].copy()
        if valid.empty:
            raise ValueError("Dundee public session energy distribution is empty.")

        energy_curve = np.zeros(len(time_grid), dtype=float)
        occupancy_curve = np.zeros(len(time_grid), dtype=float)
        connector_class_curves: dict[str, dict[str, np.ndarray]] = {}
        grouped = (
            valid.groupby(["start_slot", "duration_slots", "connector_class"], dropna=False)
            .agg(session_count=("energy_kwh", "size"), energy_kwh=("energy_kwh", "sum"))
            .reset_index()
        )
        for _, group in grouped.iterrows():
            start_slot = int(group["start_slot"]) % len(time_grid)
            duration_slots = max(1, min(int(group["duration_slots"]), len(time_grid)))
            energy_per_slot = float(group["energy_kwh"]) / duration_slots
            cc = str(group["connector_class"])
            if cc not in connector_class_curves:
                connector_class_curves[cc] = {
                    "energy": np.zeros(len(time_grid), dtype=float),
                    "occupancy": np.zeros(len(time_grid), dtype=float),
                }
            for offset in range(duration_slots):
                slot = (start_slot + offset) % len(time_grid)
                energy_curve[slot] += energy_per_slot
                occupancy_curve[slot] += float(group["session_count"])
                connector_class_curves[cc]["energy"][slot] += energy_per_slot
                connector_class_curves[cc]["occupancy"][slot] += float(group["session_count"])

        if np.nanmax(energy_curve) <= 0:
            raise ValueError("Dundee duration-aware public EV curve is empty.")
        energy_shape = _normalize_shape(energy_curve)
        occupancy_shape = _normalize_shape(occupancy_curve)
        shape = _normalize_shape((0.72 * energy_shape) + (0.28 * occupancy_shape))

        per_class_shapes: dict[str, np.ndarray] = {}
        for cc, curves in connector_class_curves.items():
            cc_energy = _normalize_shape(curves["energy"])
            cc_occupancy = _normalize_shape(curves["occupancy"])
            per_class_shapes[cc] = _normalize_shape((0.72 * cc_energy) + (0.28 * cc_occupancy))

        dundee_session_stats = _extract_dundee_session_stats(valid)

        connector_energy = valid.groupby("connector_class")["energy_kwh"].sum()
        total_energy = float(connector_energy.sum()) if len(connector_energy) else 0.0
        source = "dundee_duration_aware_session_energy_occupancy_prior"
        metadata = {
            "dundee_sessions_used": int(len(valid)),
            "dundee_parts_used": int(len(part_files)),
            "median_duration_hours": float(valid["duration_hours"].median()),
            "p90_duration_hours": float(valid["duration_hours"].quantile(0.90)),
            "median_energy_kwh": float(valid["energy_kwh"].median()),
            "p90_energy_kwh": float(valid["energy_kwh"].quantile(0.90)),
            "dominant_connector_class": str(connector_energy.idxmax()) if total_energy > 0 else "unknown",
            "rapid_dc_energy_share": float(connector_energy.get("rapid_dc", 0.0) / total_energy) if total_energy > 0 else 0.0,
            "ac_fast_energy_share": float(connector_energy.get("ac_fast", 0.0) / total_energy) if total_energy > 0 else 0.0,
            "unknown_connector_energy_share": float(connector_energy.get("unknown", 0.0) / total_energy) if total_energy > 0 else 0.0,
        }
    except Exception as exc:
        shape = _fallback_public_ev_shape(len(time_grid))
        energy_shape = shape
        occupancy_shape = shape
        per_class_shapes = {}
        dundee_session_stats = {}
        source = "synthetic_public_ev_profile_fallback"
        metadata = {
            "dundee_sessions_used": 0,
            "dundee_parts_used": 0,
            "median_duration_hours": math.nan,
            "p90_duration_hours": math.nan,
            "median_energy_kwh": math.nan,
            "p90_energy_kwh": math.nan,
            "dominant_connector_class": "fallback",
            "rapid_dc_energy_share": math.nan,
            "ac_fast_energy_share": math.nan,
            "unknown_connector_energy_share": math.nan,
            "fallback_reason": type(exc).__name__,
        }
    result = pd.DataFrame(
        {
            "step": time_grid["step"],
            "time_utc": time_grid["time_utc"],
            "public_ev_shape": _normalize_shape(shape),
            "public_ev_energy_shape": _normalize_shape(energy_shape),
            "public_ev_occupancy_shape": _normalize_shape(occupancy_shape),
            "profile_source": source,
            **metadata,
        }
    )
    result.attrs["per_class_shapes"] = per_class_shapes
    result.attrs["dundee_session_stats"] = dundee_session_stats
    return result


def _profile_frame(
    time_grid: pd.DataFrame,
    *,
    depot_name: str,
    historical_shape: np.ndarray | None = None,
    source: str,
) -> pd.DataFrame:
    steps = len(time_grid)
    historical = historical_shape if historical_shape is not None else _fallback_depot_ev_shape(steps, "historical_replay")
    out = pd.DataFrame(
        {
            "depot_name": depot_name,
            "step": time_grid["step"],
            "historical_shape": _normalize_shape(historical),
            "unmanaged_shape": _fallback_depot_ev_shape(steps, "unmanaged"),
            "smart_shape": _fallback_depot_ev_shape(steps, "smart"),
            "profiled_shape": _fallback_depot_ev_shape(steps, "profiled"),
            "background_shape": _fallback_depot_background_shape(steps),
            "profile_source": source,
        }
    )
    return out


def _build_scenario_manifest(
    *,
    bridge_frames: dict[str, pd.DataFrame],
    scenario_batch_id: str,
    bridge_snapshot_id: str,
    topology_snapshot_id: str,
    topology_source: str,
    topology_meta: dict[str, Any],
    topology_consumed: bool,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    target_count: int,
    horizon_steps: int,
    time_resolution_minutes: int,
    scenario_families: list[str] | tuple[str, ...] | None = None,
    max_topology_candidates: int | None = None,
) -> pd.DataFrame:
    depot_final = bridge_frames["depot_final"].copy()
    placements = bridge_frames["placements"].copy()
    region_features = bridge_frames["region_features"].copy()
    region_final = bridge_frames["region_final"].copy()
    topology_source = topology_source or "phase3_bridge_placements"
    topology_truth_status = str(topology_meta.get("truth_status", "")) if topology_meta else ""
    route_truth_status = str(topology_meta.get("route_truth_status", "")) if topology_meta else ""
    if _is_phase39_topology_source(topology_source):
        return _build_phase39_scenario_manifest(
            bridge_frames=bridge_frames,
            scenario_batch_id=scenario_batch_id,
            bridge_snapshot_id=bridge_snapshot_id,
            topology_snapshot_id=topology_snapshot_id,
            topology_source=PHASE39_TOPOLOGY_SOURCE,
            topology_truth_status=topology_truth_status,
            route_truth_status=route_truth_status,
            topology_consumed=topology_consumed,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
            target_count=target_count,
            horizon_steps=horizon_steps,
            time_resolution_minutes=time_resolution_minutes,
            scenario_families=scenario_families,
            max_topology_candidates=max_topology_candidates,
        )

    depot_placements = placements[placements["asset_type"] == "depot"].copy()
    placement_columns = [
        "asset_id",
        "asset_node_id",
        "ukpn_region_id",
        "simbench_network_id",
        "simbench_node_id",
        "assigned_kw",
        "assigned_fraction",
        "placement_mode",
        "confidence",
    ]
    for optional_column in [
        "review_required",
        "review_reason",
        "placement_truth_status",
        "materialized_node_id",
        "synthetic_bus_id",
        "route_truth_status",
        "truth_status",
        "limitation_flags",
    ]:
        if optional_column in depot_placements.columns:
            placement_columns.append(optional_column)
    depot_placements = depot_placements[placement_columns].rename(
        columns={
            "confidence": "placement_confidence",
            "review_required": "placement_review_required",
            "review_reason": "placement_review_reason",
        }
    )
    depot_rows = (
        depot_final.merge(
            depot_placements,
            left_on=["depot_id", "depot_node_id", "ukpn_region_id"],
            right_on=["asset_id", "asset_node_id", "ukpn_region_id"],
            how="left",
        )
        .sort_values(["depot_name", "depot_id"])
        .drop_duplicates(subset=["depot_id"], keep="first")
    )

    rows: list[dict[str, Any]] = []
    depot_families = [
        "base_no_ev",
        "depot_historical_replay",
        "depot_unmanaged",
        "depot_smart",
        "public_ev_pressure_medium",
    ]
    for _, depot in depot_rows.iterrows():
        for family in depot_families:
            rows.append(
                _scenario_row(
                    scenario_batch_id=scenario_batch_id,
                    bridge_snapshot_id=bridge_snapshot_id,
                    topology_snapshot_id=topology_snapshot_id,
                    topology_source=topology_source,
                    topology_truth_status=topology_truth_status,
                    route_truth_status=route_truth_status,
                    topology_consumed=topology_consumed,
                    graph_snapshot_id=graph_snapshot_id,
                    canonical_snapshot_id=canonical_snapshot_id,
                    family=family,
                    scenario_index=len(rows) + 1,
                    region_id=str(depot["ukpn_region_id"]),
                    simbench_network_id=str(depot["simbench_network_id"]),
                    target_depot_id=str(depot["depot_id"]),
                    target_depot_name=str(depot["depot_name"]),
                    target_asset_node_id=str(depot["depot_node_id"]),
                    target_simbench_node_id=str(depot["simbench_node_id"]),
                    bridge_confidence=float(depot.get("placement_confidence", depot.get("confidence", 0.75)) or 0.75),
                    review_required=bool(
                        depot.get("review_required", False) or depot.get("placement_review_required", False)
                    ),
                    placement_truth_status=str(depot.get("placement_truth_status", "")),
                    materialized_node_id=str(depot.get("materialized_node_id", "")),
                    synthetic_bus_id=str(depot.get("synthetic_bus_id", "")),
                    horizon_steps=horizon_steps,
                    time_resolution_minutes=time_resolution_minutes,
                )
            )

    public_regions = (
        region_features.merge(
            region_final[["ukpn_region_id", "simbench_network_id", "confidence", "completion_mode"]],
            on="ukpn_region_id",
            how="left",
            suffixes=("", "_completion"),
        )
        .sort_values(["ev_pressure_kw", "phase3_public_station_count", "region_required_capacity_kva"], ascending=False)
        .head(12)
    )
    targeted_families = [
        "public_ev_pressure_low",
        "public_ev_pressure_high",
        "stress_boundary",
        "uncertainty_bridge_alternative",
        "repair_case",
    ]
    for family, (_, region) in zip(targeted_families, public_regions.iterrows()):
        rows.append(
            _scenario_row(
                scenario_batch_id=scenario_batch_id,
                bridge_snapshot_id=bridge_snapshot_id,
                topology_snapshot_id=topology_snapshot_id,
                topology_source=topology_source,
                topology_truth_status=topology_truth_status,
                route_truth_status=route_truth_status,
                topology_consumed=topology_consumed,
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                family=family,
                scenario_index=len(rows) + 1,
                region_id=str(region["ukpn_region_id"]),
                simbench_network_id=str(region["simbench_network_id"]),
                target_depot_id="",
                target_depot_name="",
                target_asset_node_id="",
                target_simbench_node_id="",
                bridge_confidence=float(region.get("confidence", 0.75) or 0.75),
                review_required=bool(region.get("review_required", False)),
                placement_truth_status="region_level_public_ev_pressure",
                materialized_node_id="",
                synthetic_bus_id="",
                horizon_steps=horizon_steps,
                time_resolution_minutes=time_resolution_minutes,
            )
        )

    manifest = pd.DataFrame(rows).head(int(target_count)).copy()
    if len(manifest) < int(target_count):
        lhs_rows = _build_lhs_scenario_rows(
            existing_count=len(manifest),
            target_count=int(target_count),
            depot_rows=depot_rows,
            region_features=region_features,
            region_final=region_final,
            scenario_batch_id=scenario_batch_id,
            bridge_snapshot_id=bridge_snapshot_id,
            topology_snapshot_id=topology_snapshot_id,
            topology_source=topology_source,
            topology_truth_status=topology_truth_status,
            route_truth_status=route_truth_status,
            topology_consumed=topology_consumed,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
            horizon_steps=horizon_steps,
            time_resolution_minutes=time_resolution_minutes,
        )
        if lhs_rows:
            manifest = pd.concat([manifest, pd.DataFrame(lhs_rows)], ignore_index=True)
    if not manifest.empty:
        manifest = manifest.head(int(target_count)).copy()
        manifest["scenario_probability_weight"] = 1.0 / float(len(manifest))
    return manifest


def _build_phase39_scenario_manifest(
    *,
    bridge_frames: dict[str, pd.DataFrame],
    scenario_batch_id: str,
    bridge_snapshot_id: str,
    topology_snapshot_id: str,
    topology_source: str,
    topology_truth_status: str,
    route_truth_status: str,
    topology_consumed: bool,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    target_count: int,
    horizon_steps: int,
    time_resolution_minutes: int,
    scenario_families: list[str] | tuple[str, ...] | None = None,
    max_topology_candidates: int | None = None,
) -> pd.DataFrame:
    candidates = bridge_frames.get("phase3_9_candidates", pd.DataFrame()).copy()
    demands = bridge_frames.get("phase3_9_demand_points", pd.DataFrame()).copy()
    if candidates.empty:
        raise ValueError("Phase 3.9 topology source has no QA-passing candidates for Phase 4.")
    families = _normalise_scenario_families(
        scenario_families,
        default=[
            "base_no_ev",
            "public_ev_pressure_low",
            "public_ev_pressure_medium",
            "public_ev_pressure_high",
            "depot_unmanaged",
            "stress_boundary",
        ],
    )
    high_pressure_reinforcement_allowed = bool(
        not candidates.empty
        and "reinforcement_study" in candidates.columns
        and candidates["reinforcement_study"].fillna(False).astype(bool).any()
    )
    if scenario_families is not None and "public_ev_pressure_high" in families and not high_pressure_reinforcement_allowed:
        raise ValueError(
            "public_ev_pressure_high is not allowed in the first controlled Phase 3.9 pilot family set."
        )

    demand_counts = _phase39_demand_counts_by_area(demands)
    candidates = candidates.merge(demand_counts, on="secondary_area_id", how="left").fillna(
        {
            "public_ev_demand_count": 0,
            "depot_demand_count": 0,
            "base_demand_kw": 0.0,
            "public_ev_capacity_kw": 0.0,
            "depot_ev_capacity_kw": 0.0,
        }
    )
    candidates = candidates.sort_values(
        ["public_ev_demand_count", "depot_demand_count", "base_demand_kw", "topology_candidate_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    if max_topology_candidates is not None and int(max_topology_candidates) > 0:
        candidates = _limit_phase39_candidates_with_area_diversity(
            candidates,
            int(max_topology_candidates),
        )
    if candidates.empty:
        raise ValueError("Phase 3.9 topology source has no QA-passing candidates after candidate limiting.")

    rows: list[dict[str, Any]] = []
    scenario_index = 1
    while len(rows) < int(target_count):
        pair_index = scenario_index - 1
        candidate = candidates.iloc[(pair_index // len(families)) % len(candidates)]
        family = families[pair_index % len(families)]
        secondary_area_id = str(candidate.get("secondary_area_id", ""))
        topology_candidate_id = str(candidate.get("topology_candidate_id", ""))
        candidate_type = str(candidate.get("candidate_type", ""))
        central_dense_caveat = bool(candidate.get("central_dense_caveat", False) or candidate.get("central_london_like", False))
        radial_assumption_validity = str(
            candidate.get("radial_assumption_validity")
            or ("low_or_review" if central_dense_caveat else "representative_radial_screening_only")
        )
        row = _scenario_row(
            scenario_batch_id=scenario_batch_id,
            bridge_snapshot_id=bridge_snapshot_id,
            topology_snapshot_id=topology_snapshot_id,
            topology_source=topology_source,
            topology_truth_status=topology_truth_status,
            route_truth_status=route_truth_status,
            topology_consumed=topology_consumed,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
            family=family,
            scenario_index=scenario_index,
            region_id=secondary_area_id,
            simbench_network_id=topology_candidate_id,
            target_depot_id="",
            target_depot_name="",
            target_asset_node_id="",
            target_simbench_node_id="",
            bridge_confidence=float(candidate.get("confidence", 0.75) or 0.75),
            review_required=bool(candidate.get("review_required", False)),
            placement_truth_status="phase3_9_secondary_area_candidate",
            materialized_node_id="",
            synthetic_bus_id="",
            horizon_steps=horizon_steps,
            time_resolution_minutes=time_resolution_minutes,
            topology_candidate_id=topology_candidate_id,
            candidate_type=candidate_type,
            secondary_area_id=secondary_area_id,
            scenario_variant_id=f"phase39_{_safe_id(candidate_type)}",
        )
        row["central_dense_caveat"] = central_dense_caveat
        row["radial_assumption_validity"] = radial_assumption_validity
        reinforcement_study = bool(candidate.get("reinforcement_study", False))
        row["reinforcement_study"] = reinforcement_study
        row["reinforcement_strategy"] = str(candidate.get("reinforcement_strategy", ""))
        row["production_label_allowed"] = bool(candidate.get("production_label_allowed", not reinforcement_study))
        row["stress_label_allowed"] = bool(candidate.get("stress_label_allowed", reinforcement_study))
        row["baseline_existing_grid_candidate"] = bool(candidate.get("baseline_existing_grid_candidate", not reinforcement_study))
        row["label_usage_scope"] = (
            "engineering_stress_reinforcement_study_not_production_label"
            if reinforcement_study
            else "phase4_screening_label"
        )
        row["screening_label_not_operational_approval"] = True
        row["phase4_limitation_caveats"] = json.dumps(
            [
                caveat
                for caveat in [
                    "reinforcement_planning_candidate_not_existing_grid_truth" if reinforcement_study else "",
                    "representative_radial_approximation_for_dense_area" if central_dense_caveat else "",
                    "unbalanced_3ph_not_validated",
                    "harmonics_not_modelled",
                    "transformer_thermal_ageing_not_modelled",
                    "protection_fault_n1_not_modelled",
                ]
                if caveat
            ],
            sort_keys=True,
        )
        rows.append(
            row
        )
        scenario_index += 1
    manifest = pd.DataFrame(rows).head(int(target_count)).copy()
    if not manifest.empty:
        manifest["scenario_probability_weight"] = 1.0 / float(len(manifest))
    return manifest


def _limit_phase39_candidates_with_area_diversity(candidates: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Prefer distinct secondary areas when a controlled Phase 3.9 pilot is capped."""

    if candidates.empty or int(limit) <= 0:
        return candidates.head(0).copy()
    limit = int(limit)
    if "secondary_area_id" not in candidates.columns:
        return candidates.head(limit).copy()
    diverse = candidates.drop_duplicates("secondary_area_id", keep="first").head(limit).copy()
    if len(diverse) >= limit:
        return diverse.reset_index(drop=True)
    if "topology_candidate_id" not in candidates.columns:
        return diverse.reset_index(drop=True)
    used_ids = set(diverse["topology_candidate_id"].astype(str))
    fill = candidates[~candidates["topology_candidate_id"].astype(str).isin(used_ids)].head(limit - len(diverse))
    return pd.concat([diverse, fill], ignore_index=True).head(limit).reset_index(drop=True)


def _phase39_demand_counts_by_area(demands: pd.DataFrame) -> pd.DataFrame:
    if demands.empty:
        return pd.DataFrame(
            columns=[
                "secondary_area_id",
                "public_ev_demand_count",
                "depot_demand_count",
                "base_demand_kw",
                "public_ev_capacity_kw",
                "depot_ev_capacity_kw",
            ]
        )
    working = demands.copy()
    if "demand_type" not in working.columns:
        working["demand_type"] = ""
    if "secondary_area_id" not in working.columns:
        working["secondary_area_id"] = ""
    working["demand_type"] = working["demand_type"].astype(str)
    if "p_base_kw" not in working.columns:
        working["p_base_kw"] = 0.0
    working["p_base_kw"] = pd.to_numeric(working["p_base_kw"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if "p_ev_capacity_kw" not in working.columns:
        working["p_ev_capacity_kw"] = 0.0
    working["p_ev_capacity_kw"] = pd.to_numeric(
        working["p_ev_capacity_kw"], errors="coerce"
    ).fillna(0.0).clip(lower=0.0)
    public_mask = working["demand_type"].eq("public_ev")
    depot_mask = working["demand_type"].eq("depot")
    working["public_ev_demand_count"] = public_mask.astype(int)
    working["depot_demand_count"] = depot_mask.astype(int)
    working["public_ev_capacity_component_kw"] = working["p_ev_capacity_kw"].where(public_mask, 0.0)
    working["depot_ev_capacity_component_kw"] = working["p_ev_capacity_kw"].where(depot_mask, 0.0)
    return (
        working.groupby("secondary_area_id", dropna=False, as_index=False)
        .agg(
            public_ev_demand_count=("public_ev_demand_count", "sum"),
            depot_demand_count=("depot_demand_count", "sum"),
            base_demand_kw=("p_base_kw", "sum"),
            public_ev_capacity_kw=("public_ev_capacity_component_kw", "sum"),
            depot_ev_capacity_kw=("depot_ev_capacity_component_kw", "sum"),
        )
    )


def _normalise_scenario_families(
    scenario_families: list[str] | tuple[str, ...] | None,
    *,
    default: list[str],
) -> list[str]:
    if scenario_families is None:
        return list(default)
    families: list[str] = []
    for item in scenario_families:
        for family in str(item).split(","):
            family = family.strip()
            if family:
                families.append(family)
    if not families:
        raise ValueError("At least one scenario family is required.")
    unknown = [family for family in families if family not in SCENARIO_FAMILY_CONFIG]
    if unknown:
        raise ValueError(
            "Unsupported scenario family/families: "
            + ", ".join(unknown)
            + ". Supported families: "
            + ", ".join(sorted(SCENARIO_FAMILY_CONFIG))
        )
    return families


def _build_lhs_scenario_rows(
    *,
    existing_count: int,
    target_count: int,
    depot_rows: pd.DataFrame,
    region_features: pd.DataFrame,
    region_final: pd.DataFrame,
    scenario_batch_id: str,
    bridge_snapshot_id: str,
    topology_snapshot_id: str,
    topology_source: str,
    topology_truth_status: str,
    route_truth_status: str,
    topology_consumed: bool,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    horizon_steps: int,
    time_resolution_minutes: int,
) -> list[dict[str, Any]]:
    """Create a deterministic Latin-hypercube ensemble for broad Phase 1 coverage.

    The deterministic rows above are design points.  When the requested batch is
    larger, this function fills the rest with probabilistic coverage over
    baseline load, depot EV pressure, public EV pressure, temperature/day-type,
    and bridge-confidence uncertainty.  It deliberately keeps the same Phase 1
    scenario families so downstream injection code remains stable.
    """
    needed = max(int(target_count) - int(existing_count), 0)
    if needed <= 0:
        return []

    region_pool = (
        region_features.merge(
            region_final[["ukpn_region_id", "simbench_network_id", "confidence", "completion_mode"]],
            on="ukpn_region_id",
            how="left",
            suffixes=("", "_completion"),
        )
        .sort_values(
            ["ev_pressure_kw", "phase3_public_station_count", "region_required_capacity_kva"],
            ascending=False,
        )
        .drop_duplicates("ukpn_region_id")
        .head(max(60, min(160, int(target_count))))
        .reset_index(drop=True)
    )
    if region_pool.empty and depot_rows.empty:
        return []

    depot_rows = depot_rows.reset_index(drop=True)
    samples = _latin_hypercube_unit_samples(needed, dimensions=8, seed=_stable_int(f"{scenario_batch_id}:phase4_lhs") % (2**32 - 1))
    families = [
        "base_no_ev",
        "depot_historical_replay",
        "depot_unmanaged",
        "depot_smart",
        "public_ev_pressure_low",
        "public_ev_pressure_medium",
        "public_ev_pressure_high",
        "stress_boundary",
        "uncertainty_bridge_alternative",
        "repair_case",
    ]
    rows: list[dict[str, Any]] = []
    for offset, sample in enumerate(samples, start=1):
        scenario_index = int(existing_count) + offset
        family = families[min(int(sample[0] * len(families)), len(families) - 1)]
        use_depot = not depot_rows.empty and family in {
            "depot_historical_replay",
            "depot_unmanaged",
            "depot_smart",
            "stress_boundary",
            "uncertainty_bridge_alternative",
            "repair_case",
        }
        if use_depot:
            depot = depot_rows.iloc[min(int(sample[1] * len(depot_rows)), len(depot_rows) - 1)]
            region_id = str(depot.get("ukpn_region_id", ""))
            simbench_network_id = str(depot.get("simbench_network_id", ""))
            target_depot_id = str(depot.get("depot_id", ""))
            target_depot_name = str(depot.get("depot_name", ""))
            target_asset_node_id = str(depot.get("depot_node_id", ""))
            target_simbench_node_id = str(depot.get("simbench_node_id", ""))
            materialized_node_id = str(depot.get("materialized_node_id", ""))
            synthetic_bus_id = str(depot.get("synthetic_bus_id", ""))
            placement_truth_status = str(depot.get("placement_truth_status", ""))
            review_required = bool(depot.get("review_required", False) or depot.get("placement_review_required", False))
            bridge_confidence = float(depot.get("placement_confidence", depot.get("confidence", 0.75)) or 0.75)
        else:
            region = region_pool.iloc[min(int(sample[1] * len(region_pool)), len(region_pool) - 1)] if not region_pool.empty else depot_rows.iloc[0]
            region_id = str(region.get("ukpn_region_id", ""))
            simbench_network_id = str(region.get("simbench_network_id", ""))
            target_depot_id = ""
            target_depot_name = ""
            target_asset_node_id = ""
            target_simbench_node_id = ""
            materialized_node_id = ""
            synthetic_bus_id = ""
            placement_truth_status = "region_level_lhs_public_ev_pressure"
            review_required = bool(region.get("review_required", False))
            bridge_confidence = float(region.get("confidence", 0.75) or 0.75)

        baseline_multiplier = _scale_range(sample[2], 0.72, 1.30)
        public_multiplier = _scale_range(sample[3], 0.00, 3.20)
        depot_multiplier = _scale_range(sample[4], 0.00, 2.80)
        background_multiplier = _scale_range(sample[5], 0.65, 1.25)
        confidence_adjustment = _scale_range(sample[6], -0.16, 0.08)
        temperature_band = _temperature_band(sample[7])
        day_type = _day_type(sample[7])
        if temperature_band == "cold_snap":
            baseline_multiplier *= 1.08
            public_multiplier *= 0.92
        elif temperature_band == "hot_day":
            baseline_multiplier *= 1.04
        if day_type == "weekend":
            depot_multiplier *= 0.74
            public_multiplier *= 1.18

        overrides = {
            "baseline_multiplier": _bounded_float(baseline_multiplier, 0.55, 1.45),
            "depot_background_multiplier": _bounded_float(background_multiplier, 0.45, 1.45),
            "depot_ev_multiplier": _bounded_float(depot_multiplier, 0.0, 3.0),
            "public_ev_multiplier": _bounded_float(public_multiplier, 0.0, 3.4),
            "repair_enabled": bool(family in {"stress_boundary", "repair_case"} or sample[3] > 0.82 or sample[4] > 0.82),
        }
        rows.append(
            _scenario_row(
                scenario_batch_id=scenario_batch_id,
                bridge_snapshot_id=bridge_snapshot_id,
                topology_snapshot_id=topology_snapshot_id,
                topology_source=topology_source,
                topology_truth_status=topology_truth_status,
                route_truth_status=route_truth_status,
                topology_consumed=topology_consumed,
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                family=family,
                scenario_index=scenario_index,
                region_id=region_id,
                simbench_network_id=simbench_network_id,
                target_depot_id=target_depot_id,
                target_depot_name=target_depot_name,
                target_asset_node_id=target_asset_node_id,
                target_simbench_node_id=target_simbench_node_id,
                bridge_confidence=_bounded_float(bridge_confidence + confidence_adjustment, 0.2, 0.95),
                review_required=review_required,
                placement_truth_status=placement_truth_status,
                materialized_node_id=materialized_node_id,
                synthetic_bus_id=synthetic_bus_id,
                horizon_steps=horizon_steps,
                time_resolution_minutes=time_resolution_minutes,
                overrides=overrides,
                scenario_sampling_method="latin_hypercube_probabilistic_coverage",
                scenario_variant_id=f"lhs_{offset:04d}",
                temperature_band=temperature_band,
                day_type=day_type,
                public_ev_adoption_level=_adoption_level(public_multiplier, low=0.65, high=1.75),
                depot_fleet_electrification_level=_adoption_level(depot_multiplier, low=0.65, high=1.55),
                baseline_percentile=float(sample[2]),
                public_ev_percentile=float(sample[3]),
                depot_ev_percentile=float(sample[4]),
            )
        )
    return rows


def _scenario_row(
    *,
    scenario_batch_id: str,
    bridge_snapshot_id: str,
    topology_snapshot_id: str,
    topology_source: str,
    topology_truth_status: str,
    route_truth_status: str,
    topology_consumed: bool,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    family: str,
    scenario_index: int,
    region_id: str,
    simbench_network_id: str,
    target_depot_id: str,
    target_depot_name: str,
    target_asset_node_id: str,
    target_simbench_node_id: str,
    bridge_confidence: float,
    review_required: bool,
    placement_truth_status: str,
    materialized_node_id: str,
    synthetic_bus_id: str,
    horizon_steps: int,
    time_resolution_minutes: int,
    overrides: dict[str, Any] | None = None,
    scenario_sampling_method: str = "deterministic_design_point",
    scenario_variant_id: str = "",
    scenario_probability_weight: float | None = None,
    temperature_band: str = "typical",
    day_type: str = "representative_weekday",
    public_ev_adoption_level: str = "baseline",
    depot_fleet_electrification_level: str = "baseline",
    baseline_percentile: float | None = None,
    public_ev_percentile: float | None = None,
    depot_ev_percentile: float | None = None,
    topology_candidate_id: str = "",
    candidate_type: str = "",
    secondary_area_id: str = "",
) -> dict[str, Any]:
    config = _scenario_family_config(family, overrides)
    candidate_suffix = f"__{_safe_id(candidate_type or topology_candidate_id)}" if topology_candidate_id else ""
    scenario_id = f"{family}__{scenario_index:03d}__{_safe_id(region_id)}{candidate_suffix}"
    limitation_flags = [
        "representative_scenario_not_forecast",
        "phase1_balanced_ac_power_flow",
    ]
    if route_truth_status:
        limitation_flags.append(route_truth_status)
    return {
        "scenario_batch_id": scenario_batch_id,
        "scenario_id": scenario_id,
        "scenario_index": int(scenario_index),
        "scenario_family": family,
        "scenario_class": _scenario_class(family),
        "ukpn_region_id": region_id,
        "simbench_network_id": simbench_network_id,
        "target_depot_id": target_depot_id,
        "target_depot_name": target_depot_name,
        "target_asset_node_id": target_asset_node_id,
        "target_simbench_node_id": target_simbench_node_id,
        "time_resolution_minutes": int(time_resolution_minutes),
        "native_time_resolution_minutes": int(time_resolution_minutes),
        "solver_time_resolution_minutes": int(time_resolution_minutes),
        "resampling_method": "none_native_configured_grid",
        "step_hours": float(time_resolution_minutes) / 60.0,
        "horizon_steps": int(horizon_steps),
        "baseline_multiplier": float(config["baseline_multiplier"]),
        "depot_background_multiplier": float(config["depot_background_multiplier"]),
        "depot_ev_multiplier": float(config["depot_ev_multiplier"]),
        "public_ev_multiplier": float(config["public_ev_multiplier"]),
        "depot_policy": str(config["depot_policy"]),
        "flexibility_policy": str(config["flexibility_policy"]),
        "repair_enabled": bool(config["repair_enabled"]),
        "bridge_variant": "baseline" if family != "uncertainty_bridge_alternative" else "phase3_topk_uncertainty_variant",
        "bridge_confidence": float(bridge_confidence),
        "review_required": bool(review_required),
        "bridge_snapshot_id": bridge_snapshot_id,
        "topology_snapshot_id": topology_snapshot_id,
        "topology_candidate_id": topology_candidate_id,
        "candidate_type": candidate_type,
        "secondary_area_id": secondary_area_id or region_id,
        "topology_hash": _hash_id(topology_source, topology_snapshot_id, topology_candidate_id),
        "scenario_hash": _hash_id(scenario_batch_id, scenario_id, family, topology_candidate_id),
        "config_hash": _hash_id(family, horizon_steps, time_resolution_minutes, json.dumps(config, sort_keys=True)),
        "equipment_catalogue_hash": _hash_id(topology_source, "equipment_catalogue_phase3_9"),
        "code_commit": "unknown_no_git_context",
        "random_seed": _stable_int(scenario_id) % (2**32 - 1),
        "data_snapshot_ids": json.dumps(
            {
                "bridge_snapshot_id": bridge_snapshot_id,
                "topology_snapshot_id": topology_snapshot_id,
                "graph_snapshot_id": graph_snapshot_id,
                "canonical_snapshot_id": canonical_snapshot_id,
            },
            sort_keys=True,
        ),
        "os_data_caveats": "OS OpenData/OpenMap/road corridors are routing priors, not cable truth; no OS APIs called.",
        "ukpn_data_caveats": "UKPN secondary/site data may be redacted or aggregate; hidden LV feeders are not observed.",
        "topology_consumed": bool(topology_consumed),
        "topology_source": topology_source if topology_consumed else "phase3_bridge_placements",
        "topology_truth_status": topology_truth_status,
        "route_truth_status": route_truth_status,
        "placement_truth_status": placement_truth_status,
        "materialized_node_id": materialized_node_id,
        "synthetic_bus_id": synthetic_bus_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "scenario_sampling_method": scenario_sampling_method,
        "scenario_variant_id": scenario_variant_id,
        "scenario_probability_weight": (
            float(scenario_probability_weight)
            if scenario_probability_weight is not None
            else math.nan
        ),
        "temperature_band": temperature_band,
        "day_type": day_type,
        "public_ev_adoption_level": public_ev_adoption_level,
        "depot_fleet_electrification_level": depot_fleet_electrification_level,
        "baseline_percentile": float(baseline_percentile) if baseline_percentile is not None else math.nan,
        "public_ev_percentile": float(public_ev_percentile) if public_ev_percentile is not None else math.nan,
        "depot_ev_percentile": float(depot_ev_percentile) if depot_ev_percentile is not None else math.nan,
        "limitation_flags": json.dumps(limitation_flags, sort_keys=True),
        "scenario_notes": _scenario_notes(family),
    }


def _scenario_family_config(family: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = dict(SCENARIO_FAMILY_CONFIG[family])
    if overrides:
        config.update(overrides)
    if family == "base_no_ev":
        config["public_ev_multiplier"] = 0.0
        config["depot_ev_multiplier"] = 0.0
        config["depot_policy"] = "none"
        assert float(config["public_ev_multiplier"]) == 0.0
        assert float(config["depot_ev_multiplier"]) == 0.0
    if family in {"depot_historical_replay", "depot_unmanaged", "depot_smart"} and not config.get(
        "explicit_public_ev_enabled", False
    ):
        config["public_ev_multiplier"] = 0.0
    return config


def _build_injections(
    *,
    scenario_manifest: pd.DataFrame,
    bridge_frames: dict[str, pd.DataFrame],
    time_grid: pd.DataFrame,
    baseline_profile_shape: pd.DataFrame,
    depot_profile_shapes: pd.DataFrame,
    public_profile_shape: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if _is_phase39_manifest(scenario_manifest):
        return _build_phase39_injections(
            scenario_manifest=scenario_manifest,
            bridge_frames=bridge_frames,
            time_grid=time_grid,
            baseline_profile_shape=baseline_profile_shape,
            depot_profile_shapes=depot_profile_shapes,
            public_profile_shape=public_profile_shape,
        )

    placements = bridge_frames["placements"].copy()
    depot_final = bridge_frames["depot_final"].copy()
    public_final = bridge_frames["public_final"].copy()

    depot_asset_lookup = depot_final.set_index("depot_id", drop=False)
    public_power = public_final[["public_station_id", "estimated_public_ev_kw"]].copy()
    public_power["public_station_id"] = public_power["public_station_id"].astype(str)
    public_power["estimated_public_ev_kw"] = pd.to_numeric(public_power["estimated_public_ev_kw"], errors="coerce").fillna(7.4)

    public_placements = placements[placements["asset_type"] == "public_ev_station"].copy()
    public_placements["asset_id"] = public_placements["asset_id"].astype(str)
    public_placements = public_placements.merge(public_power, left_on="asset_id", right_on="public_station_id", how="left")
    public_placements["estimated_public_ev_kw"] = public_placements["estimated_public_ev_kw"].fillna(
        pd.to_numeric(public_placements["assigned_kw"], errors="coerce").fillna(7.4)
    )
    public_placements["station_capacity_kw"] = public_placements["estimated_public_ev_kw"].clip(lower=0.0)

    injection_rows: list[dict[str, Any]] = []
    nodal_rows: list[dict[str, Any]] = []
    baseline_shape = baseline_profile_shape.set_index("step")["baseline_multiplier_shape"].to_dict()
    public_shape = public_profile_shape.set_index("step")["public_ev_shape"].to_dict()

    for _, scenario in scenario_manifest.iterrows():
        scenario_id = str(scenario["scenario_id"])
        region_id = str(scenario["ukpn_region_id"])
        network_id = str(scenario["simbench_network_id"])
        family = str(scenario["scenario_family"])
        depot_policy = str(scenario["depot_policy"])
        _scenario_family_config(family)

        depot_name = str(scenario.get("target_depot_name") or "")
        depot_profiles = _select_depot_profiles(depot_profile_shapes, depot_name)
        depot_placement_rows = placements[
            (placements["asset_type"] == "depot")
            & (placements["asset_id"].astype(str) == str(scenario.get("target_depot_id") or ""))
        ].copy()
        region_public = public_placements[public_placements["ukpn_region_id"] == region_id].copy()
        public_station_profiles = _build_public_station_profiles(
            scenario=scenario,
            stations=region_public,
            public_profile_shape=public_profile_shape,
            time_grid=time_grid,
            station_id_column="asset_id",
            capacity_column="station_capacity_kw",
        )

        for _, step_row in time_grid.iterrows():
            step = int(step_row["step"])
            step_hours = _step_hours_for_row(step_row, time_grid)
            baseline_multiplier = float(scenario["baseline_multiplier"]) * float(baseline_shape.get(step, 1.0))
            public_pressure_multiplier = float(scenario["public_ev_multiplier"])
            global_public_shape = float(public_shape.get(step, 0.0))
            depot_shape_row = depot_profiles.loc[depot_profiles["step"] == step]
            if depot_shape_row.empty:
                depot_background_shape = float(_fallback_depot_background_shape(len(time_grid))[step])
                depot_ev_shape = float(_fallback_depot_ev_shape(len(time_grid), depot_policy)[step])
            else:
                depot_background_shape = float(depot_shape_row.iloc[0]["background_shape"])
                depot_ev_shape = float(_shape_for_policy(depot_shape_row.iloc[0], depot_policy))

            depot_background_kw = 0.0
            depot_ev_kw = 0.0
            if not depot_placement_rows.empty and scenario.get("target_depot_id"):
                depot_id = int(float(scenario["target_depot_id"]))
                depot_truth = depot_asset_lookup.loc[depot_id] if depot_id in depot_asset_lookup.index else None
                depot_peak_kw = float(depot_truth.get("estimated_depot_kw", depot_placement_rows["assigned_kw"].sum())) if depot_truth is not None else float(depot_placement_rows["assigned_kw"].sum())
                depot_background_kw = depot_peak_kw * 0.34 * float(scenario["depot_background_multiplier"]) * depot_background_shape
                depot_ev_kw = depot_peak_kw * float(scenario["depot_ev_multiplier"]) * depot_ev_shape
                for _, placement in depot_placement_rows.iterrows():
                    fraction = float(placement.get("assigned_fraction", 1.0) or 1.0)
                    if depot_background_kw:
                        nodal_rows.append(
                            _nodal_row(
                                scenario,
                                step_row,
                                simbench_node_id=str(placement["simbench_node_id"]),
                                component="depot_background",
                                p_kw=depot_background_kw * fraction,
                                source_policy="optimise_prime_depot_background_proxy",
                                asset_id=str(placement.get("asset_id", "")),
                                asset_type="depot",
                                synthetic_bus_id=str(placement.get("synthetic_bus_id", "")),
                                asset_placement_id=str(placement.get("synthetic_asset_placement_id", placement.get("asset_node_placement_id", ""))),
                                assigned_kw=float(placement.get("assigned_kw", 0.0) or 0.0),
                                placement_truth_status=str(placement.get("placement_truth_status", "")),
                            )
                        )
                    if depot_ev_kw:
                        nodal_rows.append(
                            _nodal_row(
                                scenario,
                                step_row,
                                simbench_node_id=str(placement["simbench_node_id"]),
                                component="depot_ev",
                                p_kw=depot_ev_kw * fraction,
                                source_policy=f"optimise_prime_{depot_policy}_profile",
                                asset_id=str(placement.get("asset_id", "")),
                                asset_type="depot",
                                synthetic_bus_id=str(placement.get("synthetic_bus_id", "")),
                                asset_placement_id=str(placement.get("synthetic_asset_placement_id", placement.get("asset_node_placement_id", ""))),
                                assigned_kw=float(placement.get("assigned_kw", 0.0) or 0.0),
                                placement_truth_status=str(placement.get("placement_truth_status", "")),
                            )
                        )

            public_ev_kw = 0.0
            if public_station_profiles and public_pressure_multiplier > 0:
                for station_load in _public_station_step_loads(
                    public_station_profiles,
                    step=step,
                    public_pressure_multiplier=public_pressure_multiplier,
                    global_public_shape=global_public_shape,
                ):
                    public_asset = station_load["station_row"]
                    station_kw = station_load["p_kw"]
                    public_ev_kw += station_kw
                    nodal_rows.append(
                        _nodal_row(
                            scenario,
                            step_row,
                            simbench_node_id=str(public_asset["simbench_node_id"]),
                            component="public_ev_ambient",
                            p_kw=station_kw,
                            source_policy="public_station_inventory_x_dundee_behavioural_prior",
                            asset_count=1,
                            confidence=float(public_asset.get("confidence", scenario["bridge_confidence"]) or scenario["bridge_confidence"]),
                            asset_id=str(public_asset.get("asset_id", "")),
                            asset_type="public_ev_station",
                            synthetic_bus_id=str(public_asset.get("synthetic_bus_id", "")),
                            asset_placement_id=str(public_asset.get("synthetic_asset_placement_id", public_asset.get("asset_node_placement_id", ""))),
                            assigned_kw=station_load["station_capacity_kw"],
                            placement_truth_status=str(public_asset.get("placement_truth_status", "")),
                            station_profile=station_load,
                        )
                    )

            injection_rows.append(
                {
                    "scenario_batch_id": scenario["scenario_batch_id"],
                    "scenario_id": scenario_id,
                    "step": step,
                    "time_utc": step_row["time_utc"],
                    "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                    "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                    "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                    "ukpn_region_id": region_id,
                    "simbench_network_id": network_id,
                    "baseline_multiplier": baseline_multiplier,
                    "depot_background_kw": depot_background_kw,
                    "depot_ev_kw": depot_ev_kw,
                    "public_ev_kw": public_ev_kw,
                    "total_incremental_kw": depot_background_kw + depot_ev_kw + public_ev_kw,
                    "step_hours": step_hours,
                    "depot_background_energy_kwh": depot_background_kw * step_hours,
                    "depot_ev_energy_kwh": depot_ev_kw * step_hours,
                    "public_ev_energy_kwh": public_ev_kw * step_hours,
                    "total_incremental_energy_kwh": (depot_background_kw + depot_ev_kw + public_ev_kw) * step_hours,
                    "depot_policy": depot_policy,
                    "flexibility_policy": scenario["flexibility_policy"],
                    "reactive_power_factor": DEFAULT_POWER_FACTOR,
                }
            )

    nodal = pd.DataFrame(nodal_rows)
    if not nodal.empty:
        for column in PUBLIC_EV_STATION_PROFILE_COLUMNS:
            if column not in nodal.columns:
                nodal[column] = ""
        nodal = (
            nodal.groupby(
                [
                    "scenario_batch_id",
                    "scenario_id",
                    "step",
                    "time_utc",
                    "native_time_resolution_minutes",
                    "solver_time_resolution_minutes",
                    "resampling_method",
                    "step_hours",
                    "ukpn_region_id",
                    "simbench_network_id",
                    "simbench_node_id",
                    "asset_id",
                    "asset_type",
                    "synthetic_bus_id",
                    "asset_placement_id",
                    "component",
                    "source_policy",
                    "placement_truth_status",
                    *PUBLIC_EV_STATION_PROFILE_COLUMNS,
                ],
                dropna=False,
            )
            .agg(
                p_mw=("p_mw", "sum"),
                q_mvar=("q_mvar", "sum"),
                active_power_kw=("active_power_kw", "sum"),
                assigned_kw=("assigned_kw", "max"),
                asset_count=("asset_count", "sum"),
                confidence=("confidence", "mean"),
            )
            .reset_index()
        )
    else:
        nodal = pd.DataFrame(
            columns=[
                "scenario_batch_id",
                "scenario_id",
                "step",
                "time_utc",
                "ukpn_region_id",
                "simbench_network_id",
                "simbench_node_id",
                "asset_id",
                "asset_type",
                "synthetic_bus_id",
                "asset_placement_id",
                "component",
                "source_policy",
                "placement_truth_status",
                "p_mw",
                "q_mvar",
                "active_power_kw",
                "assigned_kw",
                "asset_count",
                "confidence",
                *PUBLIC_EV_STATION_PROFILE_COLUMNS,
            ]
        )
    return pd.DataFrame(injection_rows), nodal


def _build_phase39_injections(
    *,
    scenario_manifest: pd.DataFrame,
    bridge_frames: dict[str, pd.DataFrame],
    time_grid: pd.DataFrame,
    baseline_profile_shape: pd.DataFrame,
    depot_profile_shapes: pd.DataFrame,
    public_profile_shape: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    demands = bridge_frames.get("phase3_9_demand_points", pd.DataFrame()).copy()
    if demands.empty:
        return pd.DataFrame(), pd.DataFrame()

    numeric_columns = ["p_base_kw", "q_base_kvar", "p_ev_capacity_kw", "q_ev_capacity_kvar"]
    for column in numeric_columns:
        if column not in demands.columns:
            demands[column] = 0.0
        demands[column] = pd.to_numeric(demands[column], errors="coerce").fillna(0.0).clip(lower=0.0)
    for column in ["demand_type", "demand_point_id", "secondary_area_id"]:
        if column not in demands.columns:
            demands[column] = ""
        demands[column] = demands[column].astype(str)

    baseline_shape = baseline_profile_shape.set_index("step")["baseline_multiplier_shape"].to_dict()
    public_shape = public_profile_shape.set_index("step")["public_ev_shape"].to_dict()
    injection_rows: list[dict[str, Any]] = []
    nodal_rows: list[dict[str, Any]] = []

    for _, scenario in scenario_manifest.iterrows():
        scenario_id = str(scenario["scenario_id"])
        area_id = str(scenario.get("secondary_area_id") or scenario.get("ukpn_region_id") or "")
        area_demands = demands[demands["secondary_area_id"].eq(area_id)].copy()
        public_station_profiles = _build_public_station_profiles(
            scenario=scenario,
            stations=area_demands[area_demands["demand_type"].eq("public_ev")].copy(),
            public_profile_shape=public_profile_shape,
            time_grid=time_grid,
            station_id_column="demand_point_id",
            capacity_column="p_ev_capacity_kw",
        )
        depot_policy = str(scenario["depot_policy"])
        depot_profiles = _select_depot_profiles(depot_profile_shapes, "__fallback__")

        for _, step_row in time_grid.iterrows():
            step = int(step_row["step"])
            step_hours = _step_hours_for_row(step_row, time_grid)
            baseline_multiplier = float(scenario["baseline_multiplier"]) * float(baseline_shape.get(step, 1.0))
            public_pressure_multiplier = float(scenario["public_ev_multiplier"])
            global_public_shape = float(public_shape.get(step, 0.0))
            depot_shape_row = depot_profiles.loc[depot_profiles["step"] == step]
            depot_ev_shape = (
                float(_fallback_depot_ev_shape(len(time_grid), depot_policy)[step])
                if depot_shape_row.empty
                else float(_shape_for_policy(depot_shape_row.iloc[0], depot_policy))
            )

            base_kw = 0.0
            base_q_kvar = 0.0
            depot_ev_kw = 0.0
            public_ev_kw = 0.0
            for _, demand in area_demands.iterrows():
                demand_type = str(demand["demand_type"])
                include_base_load = _phase39_include_existing_base_load(str(scenario["scenario_family"]), demand_type)
                base_p = float(demand["p_base_kw"]) * baseline_multiplier if include_base_load else 0.0
                base_q = float(demand["q_base_kvar"]) * baseline_multiplier if include_base_load else 0.0
                if base_p > 0 or base_q > 0:
                    base_kw += base_p
                    base_q_kvar += base_q
                    nodal_rows.append(
                        _phase39_nodal_row(
                            scenario,
                            step_row,
                            demand=demand,
                            component="baseline_background",
                            p_kw=base_p,
                            q_kvar=base_q,
                            source_policy="phase3_9_demand_point_base_load",
                        )
                    )

                if demand_type == "depot" and float(scenario["depot_ev_multiplier"]) > 0:
                    p_kw = float(demand["p_ev_capacity_kw"]) * float(scenario["depot_ev_multiplier"]) * depot_ev_shape
                    q_kvar = float(demand["q_ev_capacity_kvar"]) * float(scenario["depot_ev_multiplier"]) * depot_ev_shape
                    depot_ev_kw += p_kw
                    nodal_rows.append(
                        _phase39_nodal_row(
                            scenario,
                            step_row,
                            demand=demand,
                            component="depot_ev",
                            p_kw=p_kw,
                            q_kvar=q_kvar,
                            source_policy=f"phase3_9_depot_{depot_policy}_profile",
                        )
                    )

            if public_station_profiles and public_pressure_multiplier > 0:
                for station_load in _public_station_step_loads(
                    public_station_profiles,
                    step=step,
                    public_pressure_multiplier=public_pressure_multiplier,
                    global_public_shape=global_public_shape,
                ):
                    demand = station_load["station_row"]
                    capacity = max(float(station_load["station_capacity_kw"]), 0.0)
                    q_ratio = (
                        float(demand.get("q_ev_capacity_kvar", 0.0)) / capacity
                        if capacity > 0
                        else _reactive_scale()
                    )
                    p_kw = station_load["p_kw"]
                    q_kvar = max(p_kw * q_ratio, 0.0)
                    public_ev_kw += p_kw
                    nodal_rows.append(
                        _phase39_nodal_row(
                            scenario,
                            step_row,
                            demand=demand,
                            component="public_ev_ambient",
                            p_kw=p_kw,
                            q_kvar=q_kvar,
                            source_policy="phase3_9_public_ev_capacity_x_behavioural_prior",
                            station_profile=station_load,
                        )
                    )

            injection_rows.append(
                {
                    "scenario_batch_id": scenario["scenario_batch_id"],
                    "scenario_id": scenario_id,
                    "scenario_family": scenario.get("scenario_family", ""),
                    "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                    "candidate_type": scenario.get("candidate_type", ""),
                    "secondary_area_id": area_id,
                    **_scenario_label_usage_fields(scenario),
                    "step": step,
                    "time_utc": step_row["time_utc"],
                    "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                    "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                    "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                    "ukpn_region_id": scenario["ukpn_region_id"],
                    "simbench_network_id": scenario["simbench_network_id"],
                    "baseline_multiplier": baseline_multiplier,
                    "depot_background_kw": base_kw,
                    "depot_ev_kw": depot_ev_kw,
                    "public_ev_kw": public_ev_kw,
                    "total_incremental_kw": base_kw + depot_ev_kw + public_ev_kw,
                    "step_hours": step_hours,
                    "depot_background_energy_kwh": base_kw * step_hours,
                    "depot_ev_energy_kwh": depot_ev_kw * step_hours,
                    "public_ev_energy_kwh": public_ev_kw * step_hours,
                    "total_incremental_energy_kwh": (base_kw + depot_ev_kw + public_ev_kw) * step_hours,
                    "depot_policy": depot_policy,
                    "flexibility_policy": scenario["flexibility_policy"],
                    "reactive_power_factor": DEFAULT_POWER_FACTOR,
                }
            )

    nodal = pd.DataFrame(nodal_rows)
    phase39_nodal_group_columns = [
        "scenario_batch_id",
        "scenario_id",
        "scenario_family",
        "topology_candidate_id",
        "candidate_type",
        "secondary_area_id",
        "reinforcement_study",
        "reinforcement_strategy",
        "production_label_allowed",
        "stress_label_allowed",
        "label_usage_scope",
        "screening_label_not_operational_approval",
        "step",
        "time_utc",
        "native_time_resolution_minutes",
        "solver_time_resolution_minutes",
        "resampling_method",
        "step_hours",
        "ukpn_region_id",
        "simbench_network_id",
        "demand_point_id",
        "simbench_node_id",
        "asset_id",
        "asset_type",
        "synthetic_bus_id",
        "asset_placement_id",
        "component",
        "source_policy",
        "placement_truth_status",
        *PUBLIC_EV_STATION_PROFILE_COLUMNS,
    ]
    phase39_nodal_value_columns = [
        "p_mw",
        "q_mvar",
        "active_power_kw",
        "assigned_kw",
        "asset_count",
        "confidence",
    ]
    if not nodal.empty:
        for column in PUBLIC_EV_STATION_PROFILE_COLUMNS:
            if column not in nodal.columns:
                nodal[column] = ""
        nodal = (
            nodal.groupby(
                phase39_nodal_group_columns,
                dropna=False,
            )
            .agg(
                p_mw=("p_mw", "sum"),
                q_mvar=("q_mvar", "sum"),
                active_power_kw=("active_power_kw", "sum"),
                assigned_kw=("assigned_kw", "max"),
                asset_count=("asset_count", "sum"),
                confidence=("confidence", "mean"),
            )
            .reset_index()
        )
    else:
        nodal = pd.DataFrame(columns=[*phase39_nodal_group_columns, *phase39_nodal_value_columns])
    return pd.DataFrame(injection_rows), nodal


def _phase39_include_existing_base_load(scenario_family: str, demand_type: str) -> bool:
    """Keep base_no_ev clean while allowing current-known EV in other families."""
    if str(scenario_family) == "base_no_ev" and str(demand_type) in {"public_ev", "depot"}:
        return False
    return True


def _scenario_label_usage_fields(scenario: pd.Series) -> dict[str, Any]:
    reinforcement_study = _truthy(scenario.get("reinforcement_study", False))
    return {
        "reinforcement_study": reinforcement_study,
        "reinforcement_strategy": str(scenario.get("reinforcement_strategy", "") or ""),
        "production_label_allowed": _truthy(
            scenario.get("production_label_allowed", not reinforcement_study)
        ),
        "stress_label_allowed": _truthy(scenario.get("stress_label_allowed", reinforcement_study)),
        "label_usage_scope": str(
            scenario.get(
                "label_usage_scope",
                "engineering_stress_reinforcement_study_not_production_label"
                if reinforcement_study
                else "phase4_screening_label",
            )
            or ""
        ),
        "screening_label_not_operational_approval": True,
    }


def _truthy(value: Any) -> bool:
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _phase39_nodal_row(
    scenario: pd.Series,
    step_row: pd.Series,
    *,
    demand: pd.Series,
    component: str,
    p_kw: float,
    q_kvar: float,
    source_policy: str,
    station_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p_kw = max(float(p_kw), 0.0)
    q_kvar = max(float(q_kvar), 0.0)
    row = {
        "scenario_batch_id": scenario["scenario_batch_id"],
        "scenario_id": scenario["scenario_id"],
        "scenario_family": scenario.get("scenario_family", ""),
        "topology_candidate_id": scenario.get("topology_candidate_id", ""),
        "candidate_type": scenario.get("candidate_type", ""),
        "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
        **_scenario_label_usage_fields(scenario),
        "step": int(step_row["step"]),
        "time_utc": step_row["time_utc"],
        "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
        "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
        "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
        "step_hours": _step_hours_for_row(step_row, pd.DataFrame([step_row])),
        "ukpn_region_id": scenario["ukpn_region_id"],
        "simbench_network_id": scenario["simbench_network_id"],
        "demand_point_id": str(demand.get("demand_point_id", "")),
        "simbench_node_id": "",
        "asset_id": str(demand.get("source_asset_id", demand.get("demand_point_id", ""))),
        "asset_type": str(demand.get("demand_type", "")),
        "synthetic_bus_id": "",
        "asset_placement_id": "",
        "component": component,
        "source_policy": source_policy,
        "placement_truth_status": str(demand.get("truth_status", "phase3_9_inferred_electrical_attachment")),
        "p_mw": p_kw / 1000.0,
        "q_mvar": q_kvar / 1000.0,
        "active_power_kw": p_kw,
        "assigned_kw": max(float(demand.get("p_ev_capacity_kw", demand.get("p_base_kw", 0.0)) or 0.0), 0.0),
        "asset_count": 1,
        "confidence": float(demand.get("confidence", scenario.get("bridge_confidence", 0.75)) or 0.75),
    }
    if station_profile:
        row.update(_station_profile_output_fields(station_profile))
    return row


def _build_public_station_profiles(
    *,
    scenario: pd.Series,
    stations: pd.DataFrame,
    public_profile_shape: pd.DataFrame,
    time_grid: pd.DataFrame,
    station_id_column: str,
    capacity_column: str,
) -> list[dict[str, Any]]:
    if stations.empty or float(scenario.get("public_ev_multiplier", 0.0) or 0.0) <= 0:
        return []
    base_shape = _profile_shape_array(public_profile_shape, len(time_grid))
    per_class_shapes = public_profile_shape.attrs.get("per_class_shapes", {}) if hasattr(public_profile_shape, "attrs") else {}
    rows: list[dict[str, Any]] = []
    for _, station in stations.iterrows():
        station_id = str(station.get(station_id_column, "") or station.get("source_asset_id", "") or station.name)
        capacity_kw = _station_capacity_kw(station, capacity_column)
        if capacity_kw <= 0:
            continue
        connector_class = _station_connector_class(station, capacity_kw)
        class_shape = np.asarray(per_class_shapes.get(connector_class, base_shape), dtype=float)
        if class_shape.size != len(time_grid):
            class_shape = np.resize(class_shape, len(time_grid))
        seed = _stable_int(f"{scenario.get('scenario_id', '')}:{station_id}") % (2**32 - 1)
        profile = _station_profile_metadata(
            scenario=scenario,
            station=station,
            station_id=station_id,
            capacity_kw=capacity_kw,
            connector_class=connector_class,
            seed=seed,
            base_shape=_normalize_shape(class_shape),
        )
        rows.append(profile)
    return rows


def _station_profile_metadata(
    *,
    scenario: pd.Series,
    station: pd.Series,
    station_id: str,
    capacity_kw: float,
    connector_class: str,
    seed: int,
    base_shape: np.ndarray,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    shift = int(rng.integers(-3, 4))
    local_multiplier = float(np.clip(rng.lognormal(mean=0.0, sigma=0.18), 0.68, 1.38))
    utilization_base = {
        "rapid_dc": 0.74,
        "ac_fast": 0.56,
        "slow_ac": 0.38,
        "unknown": 0.48,
    }.get(connector_class, 0.48)
    utilization_factor = float(np.clip(utilization_base * rng.uniform(0.72, 1.26), 0.15, 0.95))
    active_probability = float(np.clip(0.42 + utilization_factor * rng.uniform(0.38, 0.72), 0.18, 0.98))
    dwell_class = _choose_profile_class(rng.random(), ["short_dwell", "medium_dwell", "long_dwell"])
    energy_class = _choose_profile_class(rng.random(), ["low_session_energy", "typical_session_energy", "high_session_energy"])
    dwell_steps = {"short_dwell": 2, "medium_dwell": 4, "long_dwell": 8}[dwell_class]
    energy_multiplier = {"low_session_energy": 0.35, "typical_session_energy": 0.60, "high_session_energy": 0.88}[energy_class]
    weekday_weekend_factor = 1.0 if str(scenario.get("day_type", "representative_weekday")) != "weekend" else float(rng.uniform(0.82, 1.16))
    local_coincidence_factor = float(np.clip(rng.beta(3.5, 2.2), 0.20, 0.98))
    exponent = {"short_dwell": 1.22, "medium_dwell": 1.0, "long_dwell": 0.78}[dwell_class]
    shifted = np.roll(base_shape, shift)
    jitter = rng.normal(loc=1.0, scale=0.045, size=shifted.size)
    shaped = np.power(np.clip(shifted * jitter, 0.0, None), exponent)
    shaped = _normalize_shape(shaped)
    profile_class = f"{connector_class}:{dwell_class}:{energy_class}"
    return {
        "station_row": station,
        "station_id": station_id,
        "station_profile_id": f"pevprof:{_safe_id(str(scenario.get('scenario_id', '')))}:{_safe_id(station_id)}",
        "public_ev_profile_class": profile_class,
        "profile_seed": int(seed),
        "local_multiplier": local_multiplier,
        "arrival_shift_steps": shift,
        "utilization_factor": utilization_factor,
        "active_probability": active_probability,
        "coincidence_factor": local_coincidence_factor,
        "public_ev_shape_source": "dundee_behavioural_prior_station_varied_not_london_truth",
        "profile_source": "dundee_behavioural_prior_station_varied_not_london_truth",
        "profile_shape_id": profile_class,
        "dwell_session_duration_class": dwell_class,
        "dwell_steps": dwell_steps,
        "energy_session_class": energy_class,
        "session_energy_kwh": float(capacity_kw * dwell_steps * 0.5 * utilization_factor * energy_multiplier),
        "weekday_weekend_factor": weekday_weekend_factor,
        "local_coincidence_factor": local_coincidence_factor,
        "station_capacity_kw": capacity_kw,
        "connector_class": connector_class,
        "shape": shaped,
    }


def _public_station_step_loads(
    profiles: list[dict[str, Any]],
    *,
    step: int,
    public_pressure_multiplier: float,
    global_public_shape: float,
) -> list[dict[str, Any]]:
    if not profiles or public_pressure_multiplier <= 0 or global_public_shape <= 0:
        return []
    target_total_kw = sum(float(item["station_capacity_kw"]) for item in profiles) * min(
        max(public_pressure_multiplier * global_public_shape, 0.0),
        1.0,
    )
    raw_values = []
    for item in profiles:
        shape = np.asarray(item["shape"], dtype=float)
        shape_value = float(shape[int(step) % len(shape)]) if len(shape) else 0.0
        raw_kw = (
            float(item["station_capacity_kw"])
            * shape_value
            * float(item["local_multiplier"])
            * float(item["utilization_factor"])
            * float(item["active_probability"])
            * float(item["weekday_weekend_factor"])
            * float(item["local_coincidence_factor"])
        )
        raw_values.append(max(raw_kw, 0.0))
    raw_total = sum(raw_values)
    scale = target_total_kw / raw_total if raw_total > 0 else 0.0
    loads = []
    for item, raw_kw in zip(profiles, raw_values):
        p_kw = min(float(item["station_capacity_kw"]), max(raw_kw * scale, 0.0))
        out = dict(item)
        out["p_kw"] = p_kw
        out["public_pressure_multiplier"] = float(public_pressure_multiplier)
        loads.append(out)
    return loads


def _station_profile_output_fields(station_profile: dict[str, Any]) -> dict[str, Any]:
    return {
        column: station_profile.get(column, "")
        for column in PUBLIC_EV_STATION_PROFILE_COLUMNS
    }


def _profile_shape_array(public_profile_shape: pd.DataFrame, steps: int) -> np.ndarray:
    if public_profile_shape.empty or "public_ev_shape" not in public_profile_shape.columns:
        return _fallback_public_ev_shape(steps)
    values = pd.to_numeric(public_profile_shape["public_ev_shape"], errors="coerce").fillna(0.0).to_numpy()
    if len(values) != steps:
        values = np.resize(values, steps)
    return _normalize_shape(values)


def _station_capacity_kw(station: pd.Series, capacity_column: str) -> float:
    capacity = _to_float(station.get(capacity_column), math.nan)
    if math.isfinite(capacity) and capacity > 0:
        return capacity
    for fallback in ["assigned_kw", "estimated_public_ev_kw", "p_ev_capacity_kw"]:
        capacity = _to_float(station.get(fallback), math.nan)
        if math.isfinite(capacity) and capacity > 0:
            return capacity
    return 7.4


def _station_connector_class(station: pd.Series, capacity_kw: float) -> str:
    for column in ["connector_class", "Connector Class", "connector_type", "Connector Type", "Connector"]:
        value = str(station.get(column, "") or "").strip()
        if value:
            inferred = _public_connector_class(pd.Series({"Connector Type": value, "Connector": value}))
            if inferred != "unknown":
                return inferred
    if capacity_kw >= 43.0:
        return "rapid_dc"
    if capacity_kw >= 7.0:
        return "ac_fast"
    return "slow_ac"


def _choose_profile_class(value: float, labels: list[str]) -> str:
    index = min(int(float(value) * len(labels)), len(labels) - 1)
    return labels[index]


def _run_solver_batch(
    *,
    scenario_manifest: pd.DataFrame,
    injection_timeseries: pd.DataFrame,
    nodal_injections: pd.DataFrame,
    network_factory: Any,
    scenario_batch_id: str,
) -> dict[str, pd.DataFrame]:
    network_cache: dict[str, BuiltNetwork] = {}
    step_rows: list[dict[str, Any]] = []
    bus_step_rows: list[dict[str, Any]] = []
    line_step_rows: list[dict[str, Any]] = []
    trafo_step_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []

    grouped_injections = {
        scenario_id: frame.copy()
        for scenario_id, frame in nodal_injections.groupby("scenario_id", dropna=False)
    }
    grouped_time = {
        scenario_id: frame.copy()
        for scenario_id, frame in injection_timeseries.groupby("scenario_id", dropna=False)
    }

    for _, scenario in scenario_manifest.iterrows():
        network_id = (
            network_factory.network_key(scenario)
            if hasattr(network_factory, "network_key")
            else str(scenario["simbench_network_id"])
        )
        scenario_id = str(scenario["scenario_id"])
        if network_id not in network_cache:
            network_cache[network_id] = network_factory.build(network_id)
        built = network_cache[network_id]
        scenario_steps, convergence, bus_results, line_results, trafo_results = _run_single_scenario(
            built_network=built,
            scenario=scenario,
            injection_timeseries=grouped_time.get(scenario_id, pd.DataFrame()),
            nodal_injections=grouped_injections.get(scenario_id, pd.DataFrame()),
            ev_scale=1.0,
            repair_attempt_id="base",
        )
        step_rows.extend(scenario_steps)
        bus_step_rows.extend(bus_results)
        line_step_rows.extend(line_results)
        trafo_step_rows.extend(trafo_results)
        convergence_rows.extend(convergence)
        summary = _summarize_scenario(scenario, scenario_steps, repair_status="not_attempted")
        repair_action = _repair_action_not_needed(scenario, summary)

        if summary["overall_tier"] in {"violation", "infeasible"} and bool(scenario.get("repair_enabled", False)):
            repair_action, repaired_summary = _attempt_repair(
                built_network=built,
                scenario=scenario,
                injection_timeseries=grouped_time.get(scenario_id, pd.DataFrame()),
                nodal_injections=grouped_injections.get(scenario_id, pd.DataFrame()),
            )
            summary.update(
                {
                    "repair_status": repair_action["repair_status"],
                    "repair_action": repair_action["repair_action"],
                    "repair_ev_scale": repair_action["ev_scale"],
                    "repaired_overall_tier": repaired_summary.get("overall_tier"),
                    "repaired_stress_max": repaired_summary.get("stress_max"),
                }
            )
        else:
            summary.update(
                {
                    "repair_status": repair_action["repair_status"],
                    "repair_action": repair_action["repair_action"],
                    "repair_ev_scale": repair_action["ev_scale"],
                    "repaired_overall_tier": summary["overall_tier"],
                    "repaired_stress_max": summary["stress_max"],
                }
            )

        summary_rows.append(summary)
        repair_rows.append(repair_action)

    step_results = pd.DataFrame(step_rows)
    bus_step_results = pd.DataFrame(bus_step_rows)
    line_step_results = pd.DataFrame(line_step_rows)
    trafo_step_results = pd.DataFrame(trafo_step_rows)
    scenario_summary = pd.DataFrame(summary_rows)
    repair_actions = pd.DataFrame(repair_rows)
    stress_metrics = _build_stress_metrics(scenario_summary)
    convergence_log = pd.DataFrame(convergence_rows)
    return {
        "solver_step_results": step_results,
        "solver_bus_step_results": bus_step_results,
        "solver_line_step_results": line_step_results,
        "solver_trafo_step_results": trafo_step_results,
        "solver_scenario_summary": scenario_summary,
        "repair_actions": repair_actions,
        "stress_metrics": stress_metrics,
        "convergence_log": convergence_log,
    }


def _run_single_scenario(
    *,
    built_network: BuiltNetwork,
    scenario: pd.Series,
    injection_timeseries: pd.DataFrame,
    nodal_injections: pd.DataFrame,
    ev_scale: float,
    repair_attempt_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    net = copy.deepcopy(built_network.net)
    injection_loads: dict[tuple[str, str], int] = {}
    missing_nodes: set[str] = set()

    if not nodal_injections.empty:
        working = nodal_injections.copy()
        working["solver_bus_ref"] = working.apply(lambda row: _injection_bus_ref(row, built_network), axis=1)
        for _, row in working[["solver_bus_ref", "component"]].drop_duplicates().iterrows():
            node_id = str(row["solver_bus_ref"])
            if node_id not in built_network.bus_lookup:
                missing_nodes.add(node_id)
                continue
            load_idx = pp.create_load(
                net,
                bus=int(built_network.bus_lookup[node_id]),
                p_mw=0.0,
                q_mvar=0.0,
                name=f"phase4:{scenario['scenario_id']}:{row['component']}:{node_id}",
            )
            injection_loads[(node_id, str(row["component"]))] = int(load_idx)

    step_rows: list[dict[str, Any]] = []
    bus_step_rows: list[dict[str, Any]] = []
    line_step_rows: list[dict[str, Any]] = []
    trafo_step_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    nodal_by_step = {
        int(step): frame.copy()
        for step, frame in nodal_injections.groupby("step", dropna=False)
    } if not nodal_injections.empty else {}

    for _, step_row in injection_timeseries.sort_values("step").iterrows():
        step = int(step_row["step"])
        baseline_multiplier = float(step_row["baseline_multiplier"])
        for position, load_idx in enumerate(built_network.base_load_indices):
            net.load.at[load_idx, "p_mw"] = float(built_network.base_load_p_mw[position]) * baseline_multiplier
            net.load.at[load_idx, "q_mvar"] = float(built_network.base_load_q_mvar[position]) * baseline_multiplier

        for load_idx in injection_loads.values():
            net.load.at[load_idx, "p_mw"] = 0.0
            net.load.at[load_idx, "q_mvar"] = 0.0

        step_injections = nodal_by_step.get(step)
        if step_injections is not None:
            step_injections = step_injections.copy()
            step_injections["solver_bus_ref"] = step_injections.apply(lambda row: _injection_bus_ref(row, built_network), axis=1)
            for _, injection in step_injections.iterrows():
                key = (str(injection["solver_bus_ref"]), str(injection["component"]))
                if key not in injection_loads:
                    continue
                scale = ev_scale if injection["component"] in {"depot_ev", "public_ev_ambient"} else 1.0
                load_idx = injection_loads[key]
                net.load.at[load_idx, "p_mw"] = float(net.load.at[load_idx, "p_mw"]) + float(injection["p_mw"]) * scale
                net.load.at[load_idx, "q_mvar"] = float(net.load.at[load_idx, "q_mvar"]) + float(injection["q_mvar"]) * scale

        converged = False
        solver_method = "nr"
        warning = ""
        warnings: list[str] = []
        for init_mode in ["auto", "flat", "dc"]:
            try:
                pp.runpp(net, numba=False, algorithm="nr", max_iteration=50, init=init_mode)
                converged = bool(getattr(net, "converged", False))
                solver_method = f"nr_init_{init_mode}"
                if converged:
                    break
                warnings.append(f"nr_init_{init_mode}_nonconverged")
            except Exception as err:
                warnings.append(f"nr_init_{init_mode}_failed:{type(err).__name__}")
        if not converged:
            warning = ";".join(warnings) if warnings else "nonconverged"
            solver_method = "nonconverged"
        else:
            warning = ";".join(warnings)
        label_valid = bool(converged)
        label_status = "normal_regression_label" if label_valid else "unsafe_unknown_nonconverged"
        solver_status = "converged" if label_valid else "nonconverged"
        feasibility_class = "screening_feasible" if label_valid else "unknown_or_infeasible"
        exclude_from_regression_targets = not label_valid

        metrics = _extract_solver_step_metrics(net, converged)
        critical = _critical_element_for_step(net, built_network, metrics, converged)
        bus_step_rows.extend(_extract_bus_step_results(net, built_network, scenario, step_row, repair_attempt_id, converged))
        line_step_rows.extend(_extract_line_step_results(net, built_network, scenario, step_row, repair_attempt_id, converged))
        trafo_step_rows.extend(_extract_trafo_step_results(net, built_network, scenario, step_row, repair_attempt_id, converged))
        tier, voltage_tier, thermal_tier = _classify_tier(metrics["v_min_pu"], metrics["max_loading_percent"], converged)
        stress = _stress_score(metrics["v_min_pu"], metrics["max_loading_percent"], converged)
        step_rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                "candidate_type": scenario.get("candidate_type", ""),
                "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
                "scenario_family": scenario.get("scenario_family", ""),
                **_scenario_label_usage_fields(scenario),
                "ukpn_region_id": scenario["ukpn_region_id"],
                "simbench_network_id": scenario["simbench_network_id"],
                "step": step,
                "time_utc": step_row["time_utc"],
                "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                "step_hours": _step_hours_for_row(step_row, injection_timeseries),
                "repair_attempt_id": repair_attempt_id,
                "converged": bool(converged),
                "solver_method": solver_method,
                "solver_status": solver_status,
                "overall_tier": tier,
                "voltage_tier": voltage_tier,
                "thermal_tier": thermal_tier,
                "v_min_pu": metrics["v_min_pu"],
                "v_max_pu": metrics["v_max_pu"],
                "line_loading_max_percent": metrics["line_loading_max_percent"],
                "trafo_loading_max_percent": metrics["trafo_loading_max_percent"],
                "max_loading_percent": metrics["max_loading_percent"],
                "stress_score": stress,
                "incremental_load_mw": float(step_row["total_incremental_kw"]) / 1000.0 * ev_scale,
                "baseline_multiplier": float(step_row["baseline_multiplier"]),
                "missing_injection_node_count": len(missing_nodes),
                "critical_element_type": critical["critical_element_type"],
                "critical_element_id": critical["critical_element_id"],
                "critical_element_source_class": critical["critical_element_source_class"],
                "critical_element_voltage_layer": critical["critical_element_voltage_layer"],
                "critical_element_installation_type": critical["critical_element_installation_type"],
                "critical_step": step,
                "label_status": label_status,
                "label_valid": label_valid,
                "feasibility_class": feasibility_class,
                "exclude_from_regression_targets": exclude_from_regression_targets,
                "warning": warning,
            }
        )
        convergence_rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                "candidate_type": scenario.get("candidate_type", ""),
                "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
                "scenario_family": scenario.get("scenario_family", ""),
                **_scenario_label_usage_fields(scenario),
                "step": step,
                "time_utc": step_row["time_utc"],
                "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                "step_hours": _step_hours_for_row(step_row, injection_timeseries),
                "repair_attempt_id": repair_attempt_id,
                "converged": bool(converged),
                "solver_method": solver_method,
                "solver_status": solver_status,
                "warning": warning,
                "label_status": label_status,
                "label_valid": label_valid,
                "feasibility_class": feasibility_class,
                "exclude_from_regression_targets": exclude_from_regression_targets,
                "missing_nodes": ";".join(sorted(missing_nodes)),
            }
        )
    return step_rows, convergence_rows, bus_step_rows, line_step_rows, trafo_step_rows


def _injection_bus_ref(row: pd.Series, built_network: BuiltNetwork) -> str:
    preferred = str(row.get(built_network.bus_ref_column, "") or "")
    if preferred and preferred.lower() != "nan":
        return preferred
    demand_point_id = str(row.get("demand_point_id", "") or "")
    if demand_point_id and demand_point_id.lower() != "nan" and demand_point_id in built_network.bus_lookup:
        return demand_point_id
    synthetic = str(row.get("synthetic_bus_id", "") or "")
    if synthetic and synthetic.lower() != "nan" and synthetic in built_network.bus_lookup:
        return synthetic
    return str(row.get("simbench_node_id", "") or "")


def _extract_solver_step_metrics(net: Any, converged: bool) -> dict[str, float]:
    if not converged:
        return {
            "v_min_pu": math.nan,
            "v_max_pu": math.nan,
            "line_loading_max_percent": math.nan,
            "trafo_loading_max_percent": math.nan,
            "max_loading_percent": math.nan,
        }
    bus = pd.to_numeric(net.res_bus.get("vm_pu", pd.Series(dtype=float)), errors="coerce")
    line = pd.to_numeric(net.res_line.get("loading_percent", pd.Series(dtype=float)), errors="coerce") if len(net.line) else pd.Series(dtype=float)
    trafo = pd.to_numeric(net.res_trafo.get("loading_percent", pd.Series(dtype=float)), errors="coerce") if len(net.trafo) else pd.Series(dtype=float)
    line_max = float(line.max()) if not line.empty else 0.0
    trafo_max = float(trafo.max()) if not trafo.empty else 0.0
    return {
        "v_min_pu": float(bus.min()) if not bus.empty else math.nan,
        "v_max_pu": float(bus.max()) if not bus.empty else math.nan,
        "line_loading_max_percent": line_max,
        "trafo_loading_max_percent": trafo_max,
        "max_loading_percent": max(line_max, trafo_max),
    }


def _critical_element_for_step(
    net: Any,
    built_network: BuiltNetwork,
    metrics: dict[str, float],
    converged: bool,
) -> dict[str, Any]:
    if not converged:
        return {
            "critical_element_type": "network",
            "critical_element_id": built_network.network_id,
            "critical_element_source_class": "powerflow_nonconverged",
            "critical_element_voltage_layer": "unknown",
            "critical_element_installation_type": "unknown",
        }

    line_loading = metrics.get("line_loading_max_percent", math.nan)
    trafo_loading = metrics.get("trafo_loading_max_percent", math.nan)
    if math.isfinite(line_loading) and (not math.isfinite(trafo_loading) or line_loading >= trafo_loading):
        if hasattr(net, "res_line") and not net.res_line.empty:
            idx = pd.to_numeric(net.res_line["loading_percent"], errors="coerce").idxmax()
            meta = _metadata_for_element(
                built_network.line_metadata,
                "pandapower_line_index",
                int(idx),
            )
            line = net.line.loc[idx]
            return {
                "critical_element_type": "line",
                "critical_element_id": str(meta.get("line_ref", line.get("name", idx))),
                "critical_element_source_class": str(meta.get("source_class", line.get("source_class", ""))),
                "critical_element_voltage_layer": str(
                    meta.get("voltage_layer", _voltage_layer_for_kv(float(net.bus.loc[line.from_bus, "vn_kv"])))
                ),
                "critical_element_installation_type": str(meta.get("installation_type", line.get("type", ""))),
            }
    if hasattr(net, "res_trafo") and not net.res_trafo.empty:
        idx = pd.to_numeric(net.res_trafo["loading_percent"], errors="coerce").idxmax()
        meta = _metadata_for_element(
            built_network.trafo_metadata,
            "pandapower_trafo_index",
            int(idx),
        )
        trafo = net.trafo.loc[idx]
        return {
            "critical_element_type": "transformer",
            "critical_element_id": str(meta.get("trafo_ref", trafo.get("name", idx))),
            "critical_element_source_class": str(meta.get("source_class", trafo.get("source_class", ""))),
            "critical_element_voltage_layer": str(meta.get("voltage_layer", "MV/LV")),
            "critical_element_installation_type": str(meta.get("installation_type", trafo.get("installation_type", ""))),
        }
    return {
        "critical_element_type": "network",
        "critical_element_id": built_network.network_id,
        "critical_element_source_class": "",
        "critical_element_voltage_layer": "unknown",
        "critical_element_installation_type": "unknown",
    }


def _metadata_for_element(metadata: pd.DataFrame | None, index_column: str, index_value: int) -> dict[str, Any]:
    if metadata is None or metadata.empty or index_column not in metadata.columns:
        return {}
    rows = metadata[metadata[index_column].astype(int).eq(int(index_value))]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def _extract_bus_step_results(
    net: Any,
    built_network: BuiltNetwork,
    scenario: pd.Series,
    step_row: pd.Series,
    repair_attempt_id: str,
    converged: bool,
) -> list[dict[str, Any]]:
    metadata = built_network.bus_metadata if built_network.bus_metadata is not None else pd.DataFrame()
    meta_by_idx = metadata.set_index("pandapower_bus_index", drop=False) if "pandapower_bus_index" in metadata.columns else pd.DataFrame()
    load_by_bus = (
        net.load.groupby("bus", dropna=False)[["p_mw", "q_mvar"]].sum()
        if len(net.load)
        else pd.DataFrame(columns=["p_mw", "q_mvar"])
    )
    rows: list[dict[str, Any]] = []
    for bus_idx, bus in net.bus.iterrows():
        meta = meta_by_idx.loc[bus_idx] if not meta_by_idx.empty and bus_idx in meta_by_idx.index else {}
        res = net.res_bus.loc[bus_idx] if converged and bus_idx in net.res_bus.index else {}
        loads = load_by_bus.loc[bus_idx] if bus_idx in load_by_bus.index else {}
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                "candidate_type": scenario.get("candidate_type", ""),
                "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
                "scenario_family": scenario.get("scenario_family", ""),
                **_scenario_label_usage_fields(scenario),
                "step": int(step_row["step"]),
                "time_utc": step_row["time_utc"],
                "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                "step_hours": _step_hours_for_row(step_row, pd.DataFrame([step_row])),
                "repair_attempt_id": repair_attempt_id,
                "ukpn_region_id": scenario["ukpn_region_id"],
                "simbench_network_id": scenario["simbench_network_id"],
                "solver_network_id": built_network.network_id,
                "bus_index": int(bus_idx),
                "bus_ref": str(meta.get("bus_ref", bus.get("name", bus_idx))),
                "synthetic_bus_id": str(meta.get("synthetic_bus_id", "")),
                "simbench_node_id": str(meta.get("simbench_node_id", "")),
                "bus_kind": str(meta.get("bus_kind", "")),
                "node_type": str(meta.get("node_type", "")),
                "latitude": _to_float(meta.get("latitude"), math.nan),
                "longitude": _to_float(meta.get("longitude"), math.nan),
                "nominal_voltage_kv": _to_float(bus.get("vn_kv"), math.nan),
                "vm_pu": _to_float(res.get("vm_pu"), math.nan),
                "va_degree": _to_float(res.get("va_degree"), math.nan),
                "p_load_mw": _to_float(loads.get("p_mw"), 0.0),
                "q_load_mvar": _to_float(loads.get("q_mvar"), 0.0),
                "converged": bool(converged),
            }
        )
    return rows


def _extract_line_step_results(
    net: Any,
    built_network: BuiltNetwork,
    scenario: pd.Series,
    step_row: pd.Series,
    repair_attempt_id: str,
    converged: bool,
) -> list[dict[str, Any]]:
    metadata = built_network.line_metadata if built_network.line_metadata is not None else pd.DataFrame()
    meta_by_idx = metadata.set_index("pandapower_line_index", drop=False) if "pandapower_line_index" in metadata.columns else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for line_idx, line in net.line.iterrows():
        meta = meta_by_idx.loc[line_idx] if not meta_by_idx.empty and line_idx in meta_by_idx.index else {}
        res = net.res_line.loc[line_idx] if converged and line_idx in net.res_line.index else {}
        max_i_ka = _to_float(line.get("max_i_ka"), math.nan)
        i_from_ka = _to_float(res.get("i_from_ka"), math.nan)
        i_to_ka = _to_float(res.get("i_to_ka"), math.nan)
        loading_percent = _line_loading_percent(i_from_ka, i_to_ka, max_i_ka)
        from_vn = _to_float(net.bus.loc[line.from_bus, "vn_kv"], math.nan)
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                "candidate_type": scenario.get("candidate_type", ""),
                "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
                "scenario_family": scenario.get("scenario_family", ""),
                **_scenario_label_usage_fields(scenario),
                "step": int(step_row["step"]),
                "time_utc": step_row["time_utc"],
                "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                "step_hours": _step_hours_for_row(step_row, pd.DataFrame([step_row])),
                "repair_attempt_id": repair_attempt_id,
                "ukpn_region_id": scenario["ukpn_region_id"],
                "simbench_network_id": scenario["simbench_network_id"],
                "solver_network_id": built_network.network_id,
                "line_index": int(line_idx),
                "line_ref": str(meta.get("line_ref", line.get("name", line_idx))),
                "synthetic_cable_id": str(meta.get("synthetic_cable_id", "")),
                "from_synthetic_bus_id": str(meta.get("from_synthetic_bus_id", "")),
                "to_synthetic_bus_id": str(meta.get("to_synthetic_bus_id", "")),
                "cable_role": str(meta.get("cable_role", "")),
                "route_length_km": _to_float(line.get("length_km"), math.nan),
                "i_from_ka": i_from_ka,
                "i_to_ka": i_to_ka,
                "i_ka": _max_current_ka(i_from_ka, i_to_ka),
                "max_i_ka": max_i_ka,
                "p_from_mw": _to_float(res.get("p_from_mw"), math.nan),
                "q_from_mvar": _to_float(res.get("q_from_mvar"), math.nan),
                "p_to_mw": _to_float(res.get("p_to_mw"), math.nan),
                "q_to_mvar": _to_float(res.get("q_to_mvar"), math.nan),
                "loading_percent": loading_percent,
                "pandapower_loading_percent": _to_float(res.get("loading_percent"), math.nan),
                "loading_formula_match": _line_loading_formula_match(loading_percent, i_from_ka, i_to_ka, max_i_ka),
                "critical_element_source_class": str(meta.get("source_class", line.get("source_class", ""))),
                "critical_element_voltage_layer": str(meta.get("voltage_layer", _voltage_layer_for_kv(from_vn))),
                "critical_element_installation_type": str(meta.get("installation_type", line.get("type", ""))),
                "label_status": "normal_regression_label" if converged else "unsafe_unknown_nonconverged",
                "label_valid": bool(converged),
                "feasibility_class": "screening_feasible" if converged else "unknown_or_infeasible",
                "exclude_from_regression_targets": not bool(converged),
                "converged": bool(converged),
            }
        )
    return rows


def _extract_trafo_step_results(
    net: Any,
    built_network: BuiltNetwork,
    scenario: pd.Series,
    step_row: pd.Series,
    repair_attempt_id: str,
    converged: bool,
) -> list[dict[str, Any]]:
    metadata = built_network.trafo_metadata if built_network.trafo_metadata is not None else pd.DataFrame()
    meta_by_idx = metadata.set_index("pandapower_trafo_index", drop=False) if "pandapower_trafo_index" in metadata.columns else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for trafo_idx, trafo in net.trafo.iterrows():
        meta = meta_by_idx.loc[trafo_idx] if not meta_by_idx.empty and trafo_idx in meta_by_idx.index else {}
        res = net.res_trafo.loc[trafo_idx] if converged and trafo_idx in net.res_trafo.index else {}
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                "candidate_type": scenario.get("candidate_type", ""),
                "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
                "scenario_family": scenario.get("scenario_family", ""),
                **_scenario_label_usage_fields(scenario),
                "step": int(step_row["step"]),
                "time_utc": step_row["time_utc"],
                "native_time_resolution_minutes": int(step_row.get("native_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "solver_time_resolution_minutes": int(step_row.get("solver_time_resolution_minutes", step_row.get("time_resolution_minutes", DEFAULT_TIME_RESOLUTION_MINUTES))),
                "resampling_method": str(step_row.get("resampling_method", "none_native_configured_grid")),
                "step_hours": _step_hours_for_row(step_row, pd.DataFrame([step_row])),
                "repair_attempt_id": repair_attempt_id,
                "ukpn_region_id": scenario["ukpn_region_id"],
                "simbench_network_id": scenario["simbench_network_id"],
                "solver_network_id": built_network.network_id,
                "trafo_index": int(trafo_idx),
                "trafo_ref": str(meta.get("trafo_ref", trafo.get("name", trafo_idx))),
                "synthetic_transformer_link_id": str(meta.get("synthetic_transformer_link_id", "")),
                "hv_synthetic_bus_id": str(meta.get("hv_synthetic_bus_id", "")),
                "lv_synthetic_bus_id": str(meta.get("lv_synthetic_bus_id", "")),
                "rated_power_mva": _to_float(trafo.get("sn_mva"), math.nan),
                "loading_percent": _to_float(res.get("loading_percent"), math.nan),
                "p_hv_mw": _to_float(res.get("p_hv_mw"), math.nan),
                "q_hv_mvar": _to_float(res.get("q_hv_mvar"), math.nan),
                "p_lv_mw": _to_float(res.get("p_lv_mw"), math.nan),
                "q_lv_mvar": _to_float(res.get("q_lv_mvar"), math.nan),
                "critical_element_source_class": str(meta.get("source_class", trafo.get("source_class", ""))),
                "critical_element_voltage_layer": str(meta.get("voltage_layer", "MV/LV")),
                "critical_element_installation_type": str(meta.get("installation_type", trafo.get("installation_type", ""))),
                "label_status": "normal_regression_label" if converged else "unsafe_unknown_nonconverged",
                "label_valid": bool(converged),
                "feasibility_class": "screening_feasible" if converged else "unknown_or_infeasible",
                "exclude_from_regression_targets": not bool(converged),
                "converged": bool(converged),
            }
        )
    return rows


def _summarize_scenario(
    scenario: pd.Series,
    step_rows: list[dict[str, Any]],
    *,
    repair_status: str,
) -> dict[str, Any]:
    frame = pd.DataFrame(step_rows)
    if frame.empty:
        return {
            "scenario_batch_id": scenario["scenario_batch_id"],
            "scenario_id": scenario["scenario_id"],
            "topology_candidate_id": scenario.get("topology_candidate_id", ""),
            "candidate_type": scenario.get("candidate_type", ""),
            "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
            "scenario_family": scenario.get("scenario_family", ""),
            **_scenario_label_usage_fields(scenario),
            "ukpn_region_id": scenario["ukpn_region_id"],
            "simbench_network_id": scenario["simbench_network_id"],
            "overall_tier": "infeasible",
            "voltage_tier": "violation",
            "thermal_tier": "violation",
            "convergence_rate": 0.0,
            "nonconvergence_rate": 1.0,
            "label_valid": False,
            "feasibility_class": "unknown_or_infeasible",
            "exclude_from_regression_targets": True,
            "stress_max": 100.0,
            "stress_mean": 100.0,
            "v_min_pu": math.nan,
            "v_max_pu": math.nan,
            "line_loading_max_percent": math.nan,
            "trafo_loading_max_percent": math.nan,
            "max_loading_percent": math.nan,
            "worst_step": None,
            "critical_element_type": "network",
            "critical_element_id": scenario.get("topology_candidate_id", scenario.get("simbench_network_id", "")),
            "critical_element_source_class": "empty_step_results",
            "critical_element_voltage_layer": "unknown",
            "critical_element_installation_type": "unknown",
            "critical_step": None,
            "repair_status": repair_status,
        }
    converged = frame["converged"].astype(bool)
    v_min = pd.to_numeric(frame["v_min_pu"], errors="coerce")
    v_max = pd.to_numeric(frame["v_max_pu"], errors="coerce")
    max_loading = pd.to_numeric(frame["max_loading_percent"], errors="coerce")
    stress = pd.to_numeric(frame["stress_score"], errors="coerce")
    worst_idx = stress.idxmax() if stress.notna().any() else frame.index[0]
    tier, voltage_tier, thermal_tier = _classify_tier(
        float(v_min.min()) if v_min.notna().any() else math.nan,
        float(max_loading.max()) if max_loading.notna().any() else math.nan,
        bool(converged.all()),
    )
    return {
        "scenario_batch_id": scenario["scenario_batch_id"],
        "scenario_id": scenario["scenario_id"],
        "topology_candidate_id": scenario.get("topology_candidate_id", ""),
        "candidate_type": scenario.get("candidate_type", ""),
        "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
        "scenario_family": scenario.get("scenario_family", ""),
        **_scenario_label_usage_fields(scenario),
        "scenario_class": scenario["scenario_class"],
        "ukpn_region_id": scenario["ukpn_region_id"],
        "simbench_network_id": scenario["simbench_network_id"],
        "target_depot_name": scenario.get("target_depot_name", ""),
        "bridge_confidence": scenario.get("bridge_confidence", math.nan),
        "review_required": scenario.get("review_required", False),
        "overall_tier": tier,
        "voltage_tier": voltage_tier,
        "thermal_tier": thermal_tier,
        "convergence_rate": float(converged.mean()) if len(converged) else 0.0,
        "nonconvergence_rate": float((~converged).mean()) if len(converged) else 1.0,
        "converged_steps": int(converged.sum()),
        "diverged_steps": int((~converged).sum()),
        "label_valid": bool(converged.all()) if len(converged) else False,
        "feasibility_class": "screening_feasible" if bool(converged.all()) else "unknown_or_infeasible",
        "exclude_from_regression_targets": not bool(converged.all()) if len(converged) else True,
        "stress_max": float(stress.max()) if stress.notna().any() else 100.0,
        "stress_mean": float(stress.mean()) if stress.notna().any() else 100.0,
        "v_min_pu": float(v_min.min()) if v_min.notna().any() else math.nan,
        "v_max_pu": float(v_max.max()) if v_max.notna().any() else math.nan,
        "line_loading_max_percent": float(pd.to_numeric(frame["line_loading_max_percent"], errors="coerce").max()),
        "trafo_loading_max_percent": float(pd.to_numeric(frame["trafo_loading_max_percent"], errors="coerce").max()),
        "max_loading_percent": float(max_loading.max()) if max_loading.notna().any() else math.nan,
        "peak_incremental_load_mw": float(pd.to_numeric(frame["incremental_load_mw"], errors="coerce").max()),
        "worst_step": int(frame.loc[worst_idx, "step"]) if worst_idx is not None else None,
        "critical_element_type": str(frame.loc[worst_idx, "critical_element_type"]) if worst_idx is not None and "critical_element_type" in frame else "",
        "critical_element_id": str(frame.loc[worst_idx, "critical_element_id"]) if worst_idx is not None and "critical_element_id" in frame else "",
        "critical_element_source_class": str(frame.loc[worst_idx, "critical_element_source_class"]) if worst_idx is not None and "critical_element_source_class" in frame else "",
        "critical_element_voltage_layer": str(frame.loc[worst_idx, "critical_element_voltage_layer"]) if worst_idx is not None and "critical_element_voltage_layer" in frame else "",
        "critical_element_installation_type": str(frame.loc[worst_idx, "critical_element_installation_type"]) if worst_idx is not None and "critical_element_installation_type" in frame else "",
        "critical_step": int(frame.loc[worst_idx, "critical_step"]) if worst_idx is not None and "critical_step" in frame else None,
        "repair_status": repair_status,
    }


def _attempt_repair(
    *,
    built_network: BuiltNetwork,
    scenario: pd.Series,
    injection_timeseries: pd.DataFrame,
    nodal_injections: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    best_summary: dict[str, Any] | None = None
    for ev_scale in [0.8, 0.6, 0.4, 0.2, 0.0]:
        repaired_steps, _, _, _, _ = _run_single_scenario(
            built_network=built_network,
            scenario=scenario,
            injection_timeseries=injection_timeseries,
            nodal_injections=nodal_injections,
            ev_scale=ev_scale,
            repair_attempt_id=f"ev_scale_{ev_scale:.1f}",
        )
        repaired_summary = _summarize_scenario(scenario, repaired_steps, repair_status="attempted")
        best_summary = repaired_summary
        if repaired_summary["overall_tier"] in {"safe", "near"}:
            return (
                {
                    "scenario_batch_id": scenario["scenario_batch_id"],
                    "scenario_id": scenario["scenario_id"],
                    "topology_candidate_id": scenario.get("topology_candidate_id", ""),
                    "candidate_type": scenario.get("candidate_type", ""),
                    "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
                    "repair_status": "successful",
                    "repair_action": "minimum_ev_curtailment",
                    "ev_scale": ev_scale,
                    "curtailment_fraction": round(1.0 - ev_scale, 3),
                    "post_repair_tier": repaired_summary["overall_tier"],
                    "post_repair_stress_max": repaired_summary["stress_max"],
                    "notes": "Reduced depot/public EV charging until stress became acceptable.",
                },
                repaired_summary,
            )
    return (
        {
            "scenario_batch_id": scenario["scenario_batch_id"],
            "scenario_id": scenario["scenario_id"],
            "topology_candidate_id": scenario.get("topology_candidate_id", ""),
            "candidate_type": scenario.get("candidate_type", ""),
            "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
            "repair_status": "failed",
            "repair_action": "minimum_ev_curtailment",
            "ev_scale": 0.0,
            "curtailment_fraction": 1.0,
            "post_repair_tier": best_summary.get("overall_tier") if best_summary else "infeasible",
            "post_repair_stress_max": best_summary.get("stress_max") if best_summary else 100.0,
            "notes": "EV curtailment alone did not make the case acceptable; requires planning review.",
        },
        best_summary or {},
    )


def _repair_action_not_needed(scenario: pd.Series, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario_batch_id": scenario["scenario_batch_id"],
        "scenario_id": scenario["scenario_id"],
        "topology_candidate_id": scenario.get("topology_candidate_id", ""),
        "candidate_type": scenario.get("candidate_type", ""),
        "secondary_area_id": scenario.get("secondary_area_id", scenario.get("ukpn_region_id", "")),
        "repair_status": "not_needed" if summary["overall_tier"] in {"safe", "near"} else "not_enabled",
        "repair_action": "none",
        "ev_scale": 1.0,
        "curtailment_fraction": 0.0,
        "post_repair_tier": summary["overall_tier"],
        "post_repair_stress_max": summary["stress_max"],
        "notes": "Repair was not required or was not enabled for this scenario family.",
    }


def _build_stress_metrics(scenario_summary: pd.DataFrame) -> pd.DataFrame:
    if scenario_summary.empty:
        return pd.DataFrame()
    fields = [
        "scenario_batch_id",
        "scenario_id",
        "topology_candidate_id",
        "candidate_type",
        "secondary_area_id",
        "scenario_family",
        "overall_tier",
        "stress_max",
        "stress_mean",
        "v_min_pu",
        "max_loading_percent",
        "convergence_rate",
        "repair_status",
        "repaired_overall_tier",
        "repaired_stress_max",
    ]
    for field in fields:
        if field not in scenario_summary.columns:
            scenario_summary[field] = None
    out = scenario_summary[fields].copy()
    out["stress_rank"] = out["stress_max"].rank(method="dense", ascending=False).astype("Int64")
    out["stress_driver"] = np.where(
        pd.to_numeric(out["v_min_pu"], errors="coerce") < 0.95,
        "voltage",
        np.where(pd.to_numeric(out["max_loading_percent"], errors="coerce") >= 100.0, "thermal", "combined_or_nominal"),
    )
    return out


def _empty_solver_outputs(scenario_batch_id: str) -> dict[str, pd.DataFrame]:
    return {
        "solver_step_results": pd.DataFrame(),
        "solver_bus_step_results": pd.DataFrame(),
        "solver_line_step_results": pd.DataFrame(),
        "solver_trafo_step_results": pd.DataFrame(),
        "solver_scenario_summary": pd.DataFrame({"scenario_batch_id": [scenario_batch_id]}),
        "repair_actions": pd.DataFrame(),
        "stress_metrics": pd.DataFrame(),
        "convergence_log": pd.DataFrame(),
    }


def _network_factory_for_topology(
    *,
    implementation_root: Path,
    canonical_snapshot_id: str,
    topology_root: Path | None,
    topology_source: str,
) -> Any:
    if topology_root is not None and _is_phase39_topology_source(topology_source):
        return Phase39PandapowerFactory(topology_root)
    if topology_root is not None and str(topology_source).startswith("phase3_8"):
        return Phase38PandapowerFactory(topology_root)
    return SimBenchPandapowerFactory(implementation_root, canonical_snapshot_id)


def _enforce_topology_source_gate(
    topology_meta: dict[str, Any],
    *,
    requested_source: str,
    run_solver: bool,
    qa_pass_only: bool = True,
    allow_deprecated_phase3_8_diagnostic: bool = False,
) -> None:
    topology_source = str(topology_meta.get("topology_source", "")) if topology_meta else ""
    if not topology_source or not run_solver:
        return
    if _is_phase39_topology_source(topology_source):
        if not qa_pass_only:
            raise RuntimeError(
                "Phase 4 Phase 3.9 consumption requires qa_pass_only=True; qa_fail candidates are not solver-label inputs."
            )
        if int(topology_meta.get("phase39_qa_pass_count", 0)) <= 0:
            raise RuntimeError(
                "Phase 4 cannot consume Phase 3.9 topology because no topology candidate has qa_pass=True."
            )
        return
    if topology_source == PHASE38_TOPOLOGY_SOURCE:
        voltage_failed = _phase38_voltage_qa_failed(Path(str(topology_meta.get("topology_root", ""))))
        if voltage_failed and not allow_deprecated_phase3_8_diagnostic:
            raise RuntimeError(
                "Phase 3.8 electrical-node topology is deprecated for serious Phase 4 solver labels "
                "because voltage QA is failed or unavailable. Use topology_source=phase3_9_london_rnm_lite, "
                f"or pass {DEPRECATED_PHASE38_DIAGNOSTIC_FLAG} for diagnostic-only runs."
            )
        if allow_deprecated_phase3_8_diagnostic:
            topology_meta["diagnostic_only"] = True
            topology_meta["diagnostic_reason"] = "deprecated_phase3_8_topology_allowed_by_explicit_flag"


def _phase38_voltage_qa_failed(topology_root: Path) -> bool:
    nodes_path = topology_root / "electrical_nodes.parquet"
    edges_path = topology_root / "electrical_edges.parquet"
    if not nodes_path.exists() or not edges_path.exists():
        return True
    try:
        nodes = pd.read_parquet(nodes_path, columns=["electrical_node_id", "nominal_voltage_kv"])
        edges = pd.read_parquet(edges_path)
    except Exception:
        return True
    from_col = "from_electrical_node_id" if "from_electrical_node_id" in edges.columns else "from_synthetic_bus_id"
    to_col = "to_electrical_node_id" if "to_electrical_node_id" in edges.columns else "to_synthetic_bus_id"
    if from_col not in edges.columns or to_col not in edges.columns:
        return True
    node_v = nodes.set_index("electrical_node_id")["nominal_voltage_kv"].map(_to_float).to_dict()
    edge_role = edges.get("edge_role", edges.get("cable_role", pd.Series("", index=edges.index))).astype(str)
    line_like = ~edge_role.str.contains("transformer", case=False, na=False)
    for _, row in edges.loc[line_like, [from_col, to_col]].head(200000).iterrows():
        from_v = _to_float(node_v.get(str(row[from_col])), math.nan)
        to_v = _to_float(node_v.get(str(row[to_col])), math.nan)
        if not math.isfinite(from_v) or not math.isfinite(to_v) or abs(from_v - to_v) > 1e-6:
            return True
    return True


class Phase39PandapowerFactory:
    """Build Phase 4 solver networks from QA-passing Phase 3.9 candidates."""

    def __init__(self, topology_root: Path):
        self.topology_root = Path(topology_root)
        self._tables: dict[str, pd.DataFrame] | None = None

    def network_key(self, scenario: pd.Series) -> str:
        return str(scenario["topology_candidate_id"] or scenario["simbench_network_id"])

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        if self._tables is None:
            qa = pd.read_parquet(self.topology_root / "base_powerflow_results.parquet")
            pass_ids = qa.loc[qa["qa_pass"].astype(bool), "topology_candidate_id"].astype(str).tolist()
            self._tables = {
                "qa": qa,
                "pass_ids": pd.DataFrame({"topology_candidate_id": pass_ids}),
                "nodes": pd.read_parquet(self.topology_root / "electrical_nodes.parquet"),
                "edges": pd.read_parquet(self.topology_root / "electrical_edges.parquet"),
                "demands": pd.read_parquet(self.topology_root / "lv_demand_points.parquet"),
                "candidates": pd.read_parquet(self.topology_root / "topology_candidates.parquet"),
            }
        return self._tables

    def build(self, network_id: str) -> BuiltNetwork:
        tables = self._load_tables()
        candidate_id = str(network_id)
        if candidate_id not in set(tables["pass_ids"]["topology_candidate_id"].astype(str)):
            raise ValueError(f"Phase 3.9 candidate is not QA-passing and cannot be consumed by Phase 4: {candidate_id}")

        net_path = self.topology_root / "pandapower_nets" / f"{_safe_filename(candidate_id)}.p"
        if not net_path.exists():
            raise FileNotFoundError(f"Phase 3.9 pandapower net pickle not found: {net_path}")
        net = pp.from_pickle(str(net_path))
        _assert_no_mixed_voltage_lines(net)

        nodes = tables["nodes"][tables["nodes"]["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        edges = tables["edges"][tables["edges"]["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        bus_lookup: dict[str, int] = {}
        bus_meta_rows: list[dict[str, Any]] = []
        node_by_id = nodes.set_index("electrical_node_id", drop=False) if "electrical_node_id" in nodes.columns else pd.DataFrame()
        for bus_idx, bus in net.bus.iterrows():
            electrical_node_id = str(bus.get("electrical_node_id", bus.get("name", bus_idx)))
            bus_lookup[electrical_node_id] = int(bus_idx)
            meta = node_by_id.loc[electrical_node_id] if not node_by_id.empty and electrical_node_id in node_by_id.index else {}
            demand_id = str(meta.get("linked_demand_point_id", ""))
            if demand_id and demand_id.lower() != "nan":
                bus_lookup[demand_id] = int(bus_idx)
            bus_meta_rows.append(
                {
                    "pandapower_bus_index": int(bus_idx),
                    "bus_ref": electrical_node_id,
                    "synthetic_bus_id": electrical_node_id,
                    "simbench_node_id": "",
                    "demand_point_id": demand_id,
                    "bus_kind": str(meta.get("bus_role", bus.get("bus_role", ""))),
                    "node_type": str(meta.get("bus_role", "")),
                    "latitude": math.nan,
                    "longitude": math.nan,
                    "topology_candidate_id": candidate_id,
                    "secondary_area_id": str(meta.get("secondary_area_id", "")),
                    "source_class": str(meta.get("source_class", bus.get("source_class", ""))),
                    "truth_status": str(meta.get("truth_status", bus.get("truth_status", ""))),
                }
            )

        line_meta_rows = []
        edge_by_id = edges.set_index("electrical_edge_id", drop=False) if "electrical_edge_id" in edges.columns else pd.DataFrame()
        for line_idx, line in net.line.iterrows():
            edge_id = str(line.get("electrical_edge_id", line.get("name", line_idx)))
            meta = edge_by_id.loc[edge_id] if not edge_by_id.empty and edge_id in edge_by_id.index else {}
            line_meta_rows.append(
                {
                    "pandapower_line_index": int(line_idx),
                    "line_ref": edge_id,
                    "synthetic_cable_id": edge_id,
                    "from_synthetic_bus_id": str(meta.get("from_node_id", "")),
                    "to_synthetic_bus_id": str(meta.get("to_node_id", "")),
                    "cable_role": str(meta.get("element_type", "")),
                    "topology_candidate_id": candidate_id,
                    "secondary_area_id": str(meta.get("secondary_area_id", "")),
                    "candidate_type": str(meta.get("candidate_type", "")),
                    "source_class": str(meta.get("source_class", line.get("source_class", ""))),
                    "route_truth_status": str(meta.get("route_truth_status", line.get("route_truth_status", ""))),
                    "electrical_truth_status": str(meta.get("electrical_truth_status", line.get("electrical_truth_status", ""))),
                    "installation_type": str(meta.get("installation_type", line.get("installation_type", ""))),
                    "voltage_layer": _voltage_layer_for_kv(float(net.bus.loc[line.from_bus, "vn_kv"])),
                }
            )

        trafo_meta_rows = []
        for trafo_idx, trafo in net.trafo.iterrows():
            edge_id = str(trafo.get("electrical_edge_id", trafo.get("name", trafo_idx)))
            meta = edge_by_id.loc[edge_id] if not edge_by_id.empty and edge_id in edge_by_id.index else {}
            trafo_meta_rows.append(
                {
                    "pandapower_trafo_index": int(trafo_idx),
                    "trafo_ref": edge_id,
                    "synthetic_transformer_link_id": edge_id,
                    "hv_synthetic_bus_id": str(meta.get("from_node_id", "")),
                    "lv_synthetic_bus_id": str(meta.get("to_node_id", "")),
                    "topology_candidate_id": candidate_id,
                    "secondary_area_id": str(meta.get("secondary_area_id", "")),
                    "candidate_type": str(meta.get("candidate_type", "")),
                    "source_class": str(meta.get("source_class", trafo.get("source_class", ""))),
                    "installation_type": str(meta.get("installation_type", trafo.get("installation_type", ""))),
                    "voltage_layer": "MV/LV",
                }
            )

        base_load_indices = [int(idx) for idx in net.load.index]
        # Phase 3.9 nets are topology/equipment carriers for Phase 4. Scenario
        # demand is re-injected from lv_demand_points so base_no_ev can exclude
        # existing EV load cleanly and avoid double-counting static QA loads.
        base_p = np.zeros(len(base_load_indices), dtype=float)
        base_q = np.zeros(len(base_load_indices), dtype=float)
        return BuiltNetwork(
            network_id=candidate_id,
            net=net,
            bus_lookup=bus_lookup,
            base_load_indices=base_load_indices,
            base_load_p_mw=base_p,
            base_load_q_mvar=base_q,
            build_notes=["phase3_9_qa_passing_candidate"],
            bus_ref_column="demand_point_id",
            bus_metadata=pd.DataFrame(bus_meta_rows),
            line_metadata=pd.DataFrame(line_meta_rows),
            trafo_metadata=pd.DataFrame(trafo_meta_rows),
        )
