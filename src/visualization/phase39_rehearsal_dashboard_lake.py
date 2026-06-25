"""Partitioned dashboard data lake for Phase 3.9/Phase 4 rehearsal outputs.

The lake is intentionally static-file friendly: Parquet index tables are kept
for analytics, while JSON mirrors and detail partitions are emitted for the
React dashboard lazy loader.  No Phase 4 solving or GNN training happens here.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # pragma: no cover - optional but available in the project environment
    from pyproj import Transformer
except Exception:  # pragma: no cover
    Transformer = None  # type: ignore


CONTRACT_VERSION = "phase39_rehearsal_1000_dashboard_lake_v1"
DEFAULT_PHASE39_SNAPSHOT = "phase39_rehearsal_1000_topology_001"
DEFAULT_PHASE4_SNAPSHOT = "phase4_rehearsal_1000_001"
DEFAULT_SELECTION = "topology/phase3_9/rehearsal_1000_canonical_selection.parquet"
DEFAULT_ALTERNATIVES = "topology/phase3_9/rehearsal_1000_candidate_alternatives.parquet"

REQUIRED_CAVEATS = [
    "representative RNM-lite topology",
    "not exact hidden UKPN LV cable truth",
    "production vs stress label status",
    "balanced AC only",
    "unbalanced 3ph not validated",
    "harmonics not modelled",
    "transformer ageing not modelled",
    "protection / fault / N-1 not modelled",
    "Screening label, not operational approval.",
]

STARTUP_FILES = ["manifest.json", "area_index.json"]


class DashboardLakeError(RuntimeError):
    """Raised when the dashboard lake would violate Phase 3.9/4 gates."""


def build_phase39_rehearsal_dashboard_lake(
    *,
    implementation_root: Path,
    phase3_9_snapshot_id: str = DEFAULT_PHASE39_SNAPSHOT,
    phase4_snapshot_id: str = DEFAULT_PHASE4_SNAPSHOT,
    selection_file: Path | None = None,
    alternatives_file: Path | None = None,
    output_dir: Path | None = None,
    dashboard_public_dir: Path | None = None,
    timestep_chunk_size: int = 12,
) -> dict[str, Any]:
    """Build a lazy-load dashboard lake for the 1,000-area rehearsal."""

    implementation_root = Path(implementation_root)
    topology_root = implementation_root / "topology" / "phase3_9" / f"snapshot={phase3_9_snapshot_id}"
    scenario_root = implementation_root / "scenario_factory" / f"snapshot={phase4_snapshot_id}"
    solver_root = implementation_root / "solver" / f"snapshot={phase4_snapshot_id}"
    selection_file = selection_file or implementation_root / DEFAULT_SELECTION
    alternatives_file = alternatives_file or implementation_root / DEFAULT_ALTERNATIVES
    output_dir = output_dir or implementation_root / "dashboard" / "phase39_rehearsal_1000"
    output_dir = Path(output_dir)

    if not topology_root.exists():
        raise FileNotFoundError(topology_root)
    if not scenario_root.exists() or not solver_root.exists():
        raise FileNotFoundError(f"Phase 4 snapshot missing: {phase4_snapshot_id}")

    tables = _load_tables(topology_root, scenario_root, solver_root, selection_file, alternatives_file)
    canonical = _canonical_production(tables["selection"])
    _assert_phase4_manifest_is_gated(tables["scenario_manifest"], canonical)

    _reset_output_dirs(output_dir)
    _ensure_dirs(output_dir)

    context = _BuildContext(
        implementation_root=implementation_root,
        output_dir=output_dir,
        phase3_9_snapshot_id=phase3_9_snapshot_id,
        phase4_snapshot_id=phase4_snapshot_id,
        timestep_chunk_size=max(int(timestep_chunk_size), 1),
    )

    area_index = _build_area_index(tables, canonical, context)
    candidate_index = _build_candidate_index(tables, canonical, context)
    scenario_index = _build_scenario_index(tables, context)
    timestep_index = _build_timestep_index(tables, context)
    asset_index = _build_asset_index(tables, context)
    summary_metrics = _build_summary_metrics(tables)
    critical_elements = _build_critical_elements(tables)

    indexes = {
        "area_index": area_index,
        "candidate_index": candidate_index,
        "scenario_index": scenario_index,
        "timestep_index": timestep_index,
        "asset_index": asset_index,
        "summary_metrics": summary_metrics,
        "critical_elements": critical_elements,
    }
    for name, frame in indexes.items():
        _write_table(output_dir, name, frame)

    path_maps = {
        "areas": _write_area_partitions(tables, area_index, candidate_index, scenario_index, asset_index, context),
        "candidates": _write_candidate_topology_partitions(tables, candidate_index, context),
        "scenarios": _write_scenario_partitions(tables, scenario_index, asset_index, context),
        "timesteps": _write_timestep_partitions(tables, timestep_index, context),
        "assets": _write_asset_partitions(tables, asset_index, scenario_index, context),
    }

    manifest = _build_manifest(
        context=context,
        area_index=area_index,
        candidate_index=candidate_index,
        scenario_index=scenario_index,
        asset_index=asset_index,
        timestep_index=timestep_index,
        path_maps=path_maps,
    )
    metadata = _build_metadata(context, tables, indexes)
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "metadata.json", metadata)

    audit = audit_phase39_rehearsal_dashboard_lake(output_dir)
    _write_json(output_dir / "dashboard_readiness_report.json", audit)
    (output_dir / "dashboard_readiness_report.md").write_text(_readiness_markdown(audit), encoding="utf-8")

    if dashboard_public_dir is not None:
        _mirror_json_lake(output_dir, Path(dashboard_public_dir))

    return {"manifest": manifest, "metadata": metadata, "audit": audit}


class _BuildContext:
    def __init__(
        self,
        *,
        implementation_root: Path,
        output_dir: Path,
        phase3_9_snapshot_id: str,
        phase4_snapshot_id: str,
        timestep_chunk_size: int,
    ) -> None:
        self.implementation_root = implementation_root
        self.output_dir = output_dir
        self.phase3_9_snapshot_id = phase3_9_snapshot_id
        self.phase4_snapshot_id = phase4_snapshot_id
        self.timestep_chunk_size = timestep_chunk_size
        self.transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True) if Transformer else None

    def rel(self, path: Path) -> str:
        return path.relative_to(self.output_dir).as_posix()


def audit_phase39_rehearsal_dashboard_lake(output_dir: Path) -> dict[str, Any]:
    """Audit the generated lake against dashboard readiness rules."""

    output_dir = Path(output_dir)
    manifest = _read_json(output_dir / "manifest.json")
    area_index = _read_json(output_dir / "area_index.json")
    candidate_index = _read_json(output_dir / "candidate_index.json")
    scenario_index = _read_json(output_dir / "scenario_index.json")
    timestep_index = _read_json(output_dir / "timestep_index.json")
    asset_index = _read_json(output_dir / "asset_index.json")
    critical_elements = _read_json(output_dir / "critical_elements.json")

    checks = [
        _check(
            "lazy_loader_startup_contract",
            manifest.get("startup_files") == STARTUP_FILES
            and manifest.get("lazy_loading_policy", {}).get("loads_full_dataset_at_startup") is False
            and "scenario_index.json" not in manifest.get("startup_files", []),
            "Startup loads only manifest and area index; scenario/topology/timestep details are lazy.",
        ),
        _check(
            "selectors_available",
            set(
                [
                    "secondary_area",
                    "topology_candidate",
                    "candidate_type",
                    "scenario_family",
                    "scenario_id",
                    "timestep",
                    "asset",
                    "lane",
                ]
            ).issubset(set(manifest.get("selectors", []))),
            "Required dashboard selectors are advertised.",
        ),
        _check(
            "qa_fail_not_production_selectable",
            all(row.get("qa_pass") is True for row in candidate_index if row.get("production_selectable") is True),
            "Production-selectable candidates must be qa_pass=True.",
        ),
        _check(
            "stress_reinforcement_mode_only",
            all(
                row.get("lane") == "stress_reinforcement"
                and row.get("production_selectable") is False
                for row in candidate_index
                if row.get("stress_only") is True or row.get("reinforcement_only") is True
            ),
            "Stress/reinforcement candidates are selectable only in stress/reinforcement mode.",
        ),
        _check(
            "scope_semantics_present",
            _sample_scenario_scope_ok(output_dir, scenario_index),
            "Scenario summaries keep selected asset, local network, area, and global scopes separate.",
        ),
        _check(
            "missing_asset_data_not_zero",
            _sample_missing_asset_not_zero(output_dir, scenario_index),
            "Missing selected-asset data is unavailable/null rather than zero-filled.",
        ),
        _check(
            "topology_rendering_labels_present",
            _sample_topology_labels_ok(output_dir, candidate_index),
            "Topology partitions distinguish feeder, service/PCC approximation, transformer, public EV, load cluster, and truth labels.",
        ),
        _check(
            "scenario_visualization_fields_present",
            _sample_timestep_chunk_ok(output_dir, timestep_index),
            "Timestep chunks contain voltage/loading colouring, active EV stations, critical highlights, and solver/label status.",
        ),
        _check(
            "caveats_visible",
            all(caveat in manifest.get("caveats", []) for caveat in REQUIRED_CAVEATS),
            "Required RNM-lite, hidden-truth, balanced AC, PQ, ageing, and protection caveats are visible.",
        ),
        _check(
            "critical_elements_attributed",
            len(critical_elements) > 0
            and all(row.get("critical_element_id") and row.get("critical_element_type") for row in critical_elements),
            "Critical elements are attributed for violating scenarios.",
        ),
    ]
    failed = [row for row in checks if not row["passed"]]
    verdict = "DASHBOARD_TOPOLOGY_READY_FOR_INTERNAL_REVIEW" if not failed else "DASHBOARD_BLOCKED"
    supervisor_ready = verdict == "DASHBOARD_TOPOLOGY_READY_FOR_INTERNAL_REVIEW" and manifest.get("ui_caveat_visibility_required") is True
    if supervisor_ready and len(area_index) >= 1000 and len(scenario_index) >= 1600:
        # Keep internal-review as the default until a human visually reviews the
        # rendered frontend; the audit proves semantics, not presentation polish.
        verdict = "DASHBOARD_TOPOLOGY_READY_FOR_INTERNAL_REVIEW"
    return {
        "contract_version": CONTRACT_VERSION,
        "verdict": verdict,
        "area_count": len(area_index),
        "candidate_count": len(candidate_index),
        "scenario_count": len(scenario_index),
        "timestep_chunk_count": len(timestep_index),
        "asset_count": len(asset_index),
        "checks": checks,
    }


def _load_tables(
    topology_root: Path,
    scenario_root: Path,
    solver_root: Path,
    selection_file: Path,
    alternatives_file: Path,
) -> dict[str, pd.DataFrame]:
    return {
        "area_inventory": _read_parquet(topology_root / "area_inventory.parquet"),
        "area_status": _read_parquet(topology_root / "area_status.parquet"),
        "topology_candidates": _read_parquet(topology_root / "topology_candidates.parquet"),
        "electrical_nodes": _read_parquet(topology_root / "electrical_nodes.parquet"),
        "electrical_edges": _read_parquet(topology_root / "electrical_edges.parquet"),
        "topology_qa": _read_parquet(topology_root / "base_powerflow_results.parquet"),
        "demand_points": _read_parquet(topology_root / "lv_demand_points.parquet"),
        "selection": _read_parquet(selection_file),
        "alternatives": _read_parquet(alternatives_file),
        "scenario_manifest": _read_parquet(scenario_root / "scenario_manifest.parquet"),
        "injection_timeseries": _read_parquet(scenario_root / "injection_timeseries.parquet"),
        "nodal_injections": _read_parquet(scenario_root / "nodal_injections.parquet"),
        "solver_steps": _read_parquet(solver_root / "solver_step_results.parquet"),
        "bus_steps": _read_parquet(solver_root / "solver_bus_step_results.parquet"),
        "line_steps": _read_parquet(solver_root / "solver_line_step_results.parquet"),
        "trafo_steps": _read_parquet(solver_root / "solver_trafo_step_results.parquet"),
        "solver_summary": _read_parquet(solver_root / "solver_scenario_summary.parquet"),
    }


def _canonical_production(selection: pd.DataFrame) -> pd.DataFrame:
    mask = selection["qa_pass"].fillna(False).astype(bool)
    mask &= selection["production_eligible"].fillna(False).astype(bool)
    if "final_area_status" in selection.columns:
        mask &= selection["final_area_status"].astype(str).eq("canonical_production")
    for column in ["stress_only", "reinforcement_only", "stress_dashboard_only"]:
        if column in selection.columns:
            mask &= ~selection[column].fillna(False).astype(bool)
    out = selection.loc[mask].copy()
    if out.empty:
        raise DashboardLakeError("No canonical QA-passing production candidates found.")
    return out


def _assert_phase4_manifest_is_gated(manifest: pd.DataFrame, canonical: pd.DataFrame) -> None:
    canonical_ids = set(canonical["topology_candidate_id"].astype(str))
    manifest_ids = set(manifest["topology_candidate_id"].dropna().astype(str))
    unknown = manifest_ids.difference(canonical_ids)
    if unknown:
        raise DashboardLakeError(f"Phase 4 manifest contains non-canonical/non-production candidates: {sorted(unknown)[:5]}")
    if "production_label_allowed" in manifest.columns and not manifest["production_label_allowed"].fillna(False).astype(bool).all():
        raise DashboardLakeError("Phase 4 manifest contains production_label_allowed=False rows.")
    if "reinforcement_study" in manifest.columns and manifest["reinforcement_study"].fillna(False).astype(bool).any():
        raise DashboardLakeError("Phase 4 manifest contains reinforcement/stress rows.")


def _build_area_index(tables: dict[str, pd.DataFrame], canonical: pd.DataFrame, context: _BuildContext) -> pd.DataFrame:
    area = tables["area_inventory"].copy()
    if area.empty:
        area = canonical[["secondary_area_id"]].drop_duplicates().copy()
    status = tables["area_status"].copy()
    if not status.empty:
        status_cols = [
            column
            for column in [
                "secondary_area_id",
                "status_class",
                "production_qa_pass_candidate_count",
                "fallback_qa_pass_candidate_count",
                "stress_or_reinforcement_only",
                "selected_scope_bucket",
            ]
            if column in status.columns
        ]
        area = area.merge(status[status_cols].drop_duplicates("secondary_area_id"), on="secondary_area_id", how="left", suffixes=("", "_status"))
    canonical_summary = (
        canonical.groupby("secondary_area_id", dropna=False)
        .agg(
            canonical_production_candidate_count=("topology_candidate_id", "count"),
            canonical_candidate_id=("topology_candidate_id", "first"),
            canonical_candidate_type=("candidate_type", "first"),
        )
        .reset_index()
    )
    area = area.merge(canonical_summary, on="secondary_area_id", how="left")
    scenario_counts = (
        tables["scenario_manifest"].groupby("secondary_area_id", dropna=False)
        .agg(scenario_count=("scenario_id", "count"), scenario_family_count=("scenario_family", "nunique"))
        .reset_index()
    )
    area = area.merge(scenario_counts, on="secondary_area_id", how="left")
    demand = tables["demand_points"].copy()
    if not demand.empty:
        demand_counts = (
            demand.groupby("secondary_area_id", dropna=False)
            .agg(
                asset_count=("demand_point_id", "count"),
                public_ev_asset_count=("demand_type", lambda s: int(s.astype(str).eq("public_ev").sum())),
            )
            .reset_index()
        )
        area = area.merge(demand_counts, on="secondary_area_id", how="left")
    coords = _area_centroids(tables["electrical_nodes"], context)
    area = area.merge(coords, on="secondary_area_id", how="left")
    area["safe_area_id"] = area["secondary_area_id"].map(safe_name)
    area["area_summary_path"] = area["safe_area_id"].map(lambda name: f"areas/{name}/summary.json")
    area["candidate_count"] = area["canonical_production_candidate_count"].fillna(0).astype(int)
    area["scenario_count"] = area["scenario_count"].fillna(0).astype(int)
    area["asset_count"] = area.get("asset_count", pd.Series(0, index=area.index)).fillna(0).astype(int)
    area["public_ev_asset_count"] = area.get("public_ev_asset_count", pd.Series(0, index=area.index)).fillna(0).astype(int)
    area["production_lane_available"] = area["canonical_production_candidate_count"].fillna(0).gt(0)
    area["stress_reinforcement_lane_available"] = area.get("stress_or_reinforcement_only", pd.Series(False, index=area.index)).fillna(False).astype(bool)
    return _json_safe_frame(area)


def _build_candidate_index(tables: dict[str, pd.DataFrame], canonical: pd.DataFrame, context: _BuildContext) -> pd.DataFrame:
    alternatives = tables["alternatives"].copy()
    candidates = tables["topology_candidates"].copy()
    qa = tables["topology_qa"].copy()
    if alternatives.empty:
        alternatives = candidates[["secondary_area_id", "topology_candidate_id", "candidate_type"]].copy()
    if "topology_candidate_id" in candidates.columns:
        extra_cols = [
            column
            for column in [
                "topology_candidate_id",
                "generation_stage",
                "central_dense_caveat",
                "radial_assumption_validity",
                "route_truth_status",
                "electrical_truth_status",
                "review_required",
                "review_reason",
                "production_label_allowed",
                "stress_label_allowed",
                "reinforcement_study",
                "reinforcement_strategy",
            ]
            if column in candidates.columns
        ]
        alternatives = alternatives.merge(candidates[extra_cols].drop_duplicates("topology_candidate_id"), on="topology_candidate_id", how="left")
    if "topology_candidate_id" in qa.columns:
        qa_cols = [
            column
            for column in [
                "topology_candidate_id",
                "qa_pass",
                "converged",
                "v_min_pu",
                "v_max_pu",
                "line_loading_max_percent",
                "trafo_loading_max_percent",
                "failure_reason",
            ]
            if column in qa.columns
        ]
        alternatives = alternatives.merge(qa[qa_cols].drop_duplicates("topology_candidate_id"), on="topology_candidate_id", how="left", suffixes=("", "_qa"))
    canonical_ids = set(canonical["topology_candidate_id"].astype(str))
    alternatives["canonical_selected"] = alternatives["topology_candidate_id"].astype(str).isin(canonical_ids)
    alternatives["production_selectable"] = (
        alternatives["canonical_selected"].fillna(False).astype(bool)
        & alternatives.get("qa_pass", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
        & alternatives.get("production_eligible", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
        & ~alternatives.get("stress_only", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
        & ~alternatives.get("reinforcement_only", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
    )
    stress_mask = (
        alternatives.get("stress_only", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
        | alternatives.get("reinforcement_only", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
        | alternatives.get("stress_label_allowed", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
        | alternatives.get("reinforcement_study", pd.Series(False, index=alternatives.index)).fillna(False).astype(bool)
    )
    alternatives["lane"] = np.where(stress_mask, "stress_reinforcement", "production")
    alternatives.loc[stress_mask, "production_selectable"] = False
    alternatives["dashboard_visible"] = alternatives.get("dashboard_visible", pd.Series(True, index=alternatives.index)).fillna(True).astype(bool)
    alternatives["safe_candidate_id"] = alternatives["topology_candidate_id"].map(safe_name)
    alternatives["topology_path"] = alternatives["safe_candidate_id"].map(lambda name: f"candidates/{name}/topology.json")
    return _json_safe_frame(alternatives)


def _build_scenario_index(tables: dict[str, pd.DataFrame], context: _BuildContext) -> pd.DataFrame:
    manifest = tables["scenario_manifest"].copy()
    summary = tables["solver_summary"].copy()
    summary_cols = [
        column
        for column in [
            "scenario_id",
            "overall_tier",
            "label_valid",
            "convergence_rate",
            "nonconvergence_rate",
            "v_min_pu",
            "v_max_pu",
            "line_loading_max_percent",
            "trafo_loading_max_percent",
            "max_loading_percent",
            "critical_element_type",
            "critical_element_id",
            "critical_element_source_class",
            "critical_element_voltage_layer",
            "critical_element_installation_type",
            "critical_step",
        ]
        if column in summary.columns
    ]
    scenario = manifest.merge(summary[summary_cols].drop_duplicates("scenario_id"), on="scenario_id", how="left", suffixes=("", "_summary"))
    scenario["safe_scenario_id"] = scenario["scenario_id"].map(safe_name)
    scenario["scenario_summary_path"] = scenario["safe_scenario_id"].map(lambda name: f"scenarios/{name}/summary.json")
    scenario["timestep_index_path"] = scenario["safe_scenario_id"].map(lambda name: f"scenarios/{name}/timestep_index.json")
    scenario["production_lane"] = True
    scenario["stress_reinforcement_lane"] = False
    return _json_safe_frame(scenario)


def _build_timestep_index(tables: dict[str, pd.DataFrame], context: _BuildContext) -> pd.DataFrame:
    injections = tables["injection_timeseries"]
    rows = []
    for scenario_id, frame in injections.groupby("scenario_id", dropna=False):
        safe_scenario = safe_name(scenario_id)
        steps = sorted(pd.to_numeric(frame["step"], errors="coerce").dropna().astype(int).unique().tolist())
        for start in range(0, len(steps), context.timestep_chunk_size):
            chunk_steps = steps[start:start + context.timestep_chunk_size]
            if not chunk_steps:
                continue
            chunk_id = f"chunk_{start // context.timestep_chunk_size:03d}"
            rows.append(
                {
                    "scenario_id": str(scenario_id),
                    "safe_scenario_id": safe_scenario,
                    "chunk_id": chunk_id,
                    "step_start": int(min(chunk_steps)),
                    "step_end": int(max(chunk_steps)),
                    "step_count": int(len(chunk_steps)),
                    "path": f"timesteps/{safe_scenario}/{chunk_id}.json",
                }
            )
    return pd.DataFrame(rows)
