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
