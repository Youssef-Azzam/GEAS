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


def _build_asset_index(tables: dict[str, pd.DataFrame], context: _BuildContext) -> pd.DataFrame:
    demand = tables["demand_points"].copy()
    if demand.empty:
        demand = pd.DataFrame(columns=["demand_point_id", "secondary_area_id", "demand_type"])
    demand["asset_id"] = demand.get("source_asset_id", demand.get("demand_point_id", "")).astype(str)
    demand.loc[demand["asset_id"].isin(["", "nan", "None"]), "asset_id"] = demand["demand_point_id"].astype(str)
    demand["asset_type"] = demand.get("demand_type", "").astype(str)
    active = tables["nodal_injections"].copy()
    if not active.empty:
        active_counts = (
            active.groupby("asset_id", dropna=False)
            .agg(
                active_scenario_count=("scenario_id", "nunique"),
                active_row_count=("scenario_id", "count"),
                peak_active_power_kw=("active_power_kw", "max"),
            )
            .reset_index()
        )
        demand = demand.merge(active_counts, on="asset_id", how="left")
    demand["active_scenario_count"] = demand.get("active_scenario_count", pd.Series(0, index=demand.index)).fillna(0).astype(int)
    demand["active_row_count"] = demand.get("active_row_count", pd.Series(0, index=demand.index)).fillna(0).astype(int)
    demand["safe_asset_id"] = demand["asset_id"].map(safe_name)
    demand["asset_detail_path"] = demand["safe_asset_id"].map(lambda name: f"detail/assets/{name}.json")
    return _json_safe_frame(demand)


def _build_summary_metrics(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = tables["solver_summary"].copy()
    columns = [
        column
        for column in [
            "scenario_id",
            "topology_candidate_id",
            "candidate_type",
            "secondary_area_id",
            "scenario_family",
            "overall_tier",
            "label_valid",
            "convergence_rate",
            "nonconvergence_rate",
            "v_min_pu",
            "v_max_pu",
            "line_loading_max_percent",
            "trafo_loading_max_percent",
            "max_loading_percent",
            "stress_max",
            "critical_element_type",
            "critical_element_id",
            "critical_step",
        ]
        if column in summary.columns
    ]
    return _json_safe_frame(summary[columns].copy())


def _build_critical_elements(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = tables["solver_summary"].copy()
    if summary.empty:
        return pd.DataFrame()
    violating = summary[summary.get("overall_tier", pd.Series(dtype=str)).astype(str).isin(["violation", "infeasible"])].copy()
    columns = [
        column
        for column in [
            "scenario_id",
            "topology_candidate_id",
            "candidate_type",
            "secondary_area_id",
            "scenario_family",
            "overall_tier",
            "critical_element_type",
            "critical_element_id",
            "critical_element_source_class",
            "critical_element_voltage_layer",
            "critical_element_installation_type",
            "critical_step",
            "screening_label_not_operational_approval",
        ]
        if column in violating.columns
    ]
    return _json_safe_frame(violating[columns].copy())


def _write_area_partitions(
    tables: dict[str, pd.DataFrame],
    area_index: pd.DataFrame,
    candidate_index: pd.DataFrame,
    scenario_index: pd.DataFrame,
    asset_index: pd.DataFrame,
    context: _BuildContext,
) -> dict[str, str]:
    paths = {}
    for row in area_index.to_dict(orient="records"):
        area_id = str(row["secondary_area_id"])
        safe_area = safe_name(area_id)
        area_dir = context.output_dir / "areas" / safe_area
        area_dir.mkdir(parents=True, exist_ok=True)
        candidates = candidate_index[candidate_index["secondary_area_id"].astype(str).eq(area_id)]
        scenarios = scenario_index[scenario_index["secondary_area_id"].astype(str).eq(area_id)]
        assets = asset_index[asset_index["secondary_area_id"].astype(str).eq(area_id)]
        payload = {
            "area": _json_safe(row),
            "candidates": _records(candidates),
            "scenarios": _records(scenarios),
            "assets": _records(assets),
            "available_candidate_types": sorted(candidates["candidate_type"].dropna().astype(str).unique().tolist()) if not candidates.empty else [],
            "available_scenario_families": sorted(scenarios["scenario_family"].dropna().astype(str).unique().tolist()) if not scenarios.empty else [],
            "available_lanes": sorted(candidates["lane"].dropna().astype(str).unique().tolist()) if not candidates.empty and "lane" in candidates.columns else ["production"],
            "caveats": REQUIRED_CAVEATS,
        }
        path = area_dir / "summary.json"
        _write_json(path, payload)
        paths[area_id] = context.rel(path)
    return paths


def _write_candidate_topology_partitions(
    tables: dict[str, pd.DataFrame],
    candidate_index: pd.DataFrame,
    context: _BuildContext,
) -> dict[str, str]:
    nodes = _with_lonlat(tables["electrical_nodes"], context, x_col="x", y_col="y")
    edges = tables["electrical_edges"].copy()
    demand = _with_lonlat(tables["demand_points"], context, x_col="x", y_col="y")
    paths = {}
    for row in candidate_index.to_dict(orient="records"):
        candidate_id = str(row["topology_candidate_id"])
        safe_candidate = safe_name(candidate_id)
        candidate_dir = context.output_dir / "candidates" / safe_candidate
        candidate_dir.mkdir(parents=True, exist_ok=True)
        c_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        c_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        area_id = str(row.get("secondary_area_id", ""))
        area_assets = demand[demand["secondary_area_id"].astype(str).eq(area_id)].copy()
        node_lookup = c_nodes.set_index("electrical_node_id", drop=False).to_dict(orient="index") if not c_nodes.empty else {}
        edge_records = [_edge_display_record(edge, node_lookup) for edge in c_edges.to_dict(orient="records")]
        asset_records = [_asset_display_record(asset) for asset in area_assets.to_dict(orient="records")]
        payload = {
            "candidate": _json_safe(row),
            "nodes": _records(_node_display_frame(c_nodes)),
            "edges": edge_records,
            "assets": asset_records,
            "legend": {
                "road_prior_geometry": "OS geospatial/road corridor prior, not cable truth",
                "generated_lv_feeder_lines": "generated RNM-lite representative line",
                "generated_service_edges": "service/PCC approximation",
                "transformer": "synthetic transformer metadata at observed/anchored site",
                "public_ev_station": "observed EV location with inferred LV attachment",
                "load_cluster": "representative load cluster",
                "critical_element": "screening critical element, not operational approval",
            },
            "hideable_layers": ["service_edges", "road_prior_geometry"],
            "truth_labels": [
                "observed UKPN anchor",
                "OS geospatial prior",
                "generated RNM-lite representative line",
                "service/PCC approximation",
                "reinforcement/stress-only candidate",
                "not exact hidden UKPN cable truth",
            ],
            "caveats": REQUIRED_CAVEATS,
        }
        path = candidate_dir / "topology.json"
        _write_json(path, payload)
        paths[candidate_id] = context.rel(path)
    return paths


def _write_scenario_partitions(
    tables: dict[str, pd.DataFrame],
    scenario_index: pd.DataFrame,
    asset_index: pd.DataFrame,
    context: _BuildContext,
) -> dict[str, str]:
    paths = {}
    injections_by_scenario = {sid: frame.copy() for sid, frame in tables["injection_timeseries"].groupby("scenario_id", dropna=False)}
    steps_by_scenario = {sid: frame.copy() for sid, frame in tables["solver_steps"].groupby("scenario_id", dropna=False)}
    nodal_by_scenario = {sid: frame.copy() for sid, frame in tables["nodal_injections"].groupby("scenario_id", dropna=False)} if not tables["nodal_injections"].empty else {}
    bus_by_scenario = {sid: frame.copy() for sid, frame in tables["bus_steps"].groupby("scenario_id", dropna=False)} if not tables["bus_steps"].empty else {}
    line_by_scenario = {sid: frame.copy() for sid, frame in tables["line_steps"].groupby("scenario_id", dropna=False)} if not tables["line_steps"].empty else {}
    trafo_by_scenario = {sid: frame.copy() for sid, frame in tables["trafo_steps"].groupby("scenario_id", dropna=False)} if not tables["trafo_steps"].empty else {}

    assets_by_area = {
        area_id: frame.copy()
        for area_id, frame in asset_index.groupby("secondary_area_id", dropna=False)
    } if not asset_index.empty else {}

    for row in scenario_index.to_dict(orient="records"):
        scenario_id = str(row["scenario_id"])
        safe_scenario = safe_name(scenario_id)
        scenario_dir = context.output_dir / "scenarios" / safe_scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        injections = injections_by_scenario.get(scenario_id, pd.DataFrame())
        steps = steps_by_scenario.get(scenario_id, pd.DataFrame())
        nodal = nodal_by_scenario.get(scenario_id, pd.DataFrame())
        bus = bus_by_scenario.get(scenario_id, pd.DataFrame())
        line = line_by_scenario.get(scenario_id, pd.DataFrame())
        trafo = trafo_by_scenario.get(scenario_id, pd.DataFrame())
        area_assets = assets_by_area.get(str(row.get("secondary_area_id", "")), pd.DataFrame())
        selected_asset = _select_asset_for_scenario(row, area_assets, nodal)
        payload = _scenario_summary_payload(
            row=row,
            injections=injections,
            steps=steps,
            nodal=nodal,
            bus=bus,
            line=line,
            trafo=trafo,
            selected_asset=selected_asset,
            context=context,
        )
        path = scenario_dir / "summary.json"
        _write_json(path, payload)
        paths[scenario_id] = context.rel(path)
    return paths


def _write_timestep_partitions(
    tables: dict[str, pd.DataFrame],
    timestep_index: pd.DataFrame,
    context: _BuildContext,
) -> dict[str, str]:
    paths = {}
    data_by_name = {
        "injection_timeseries": tables["injection_timeseries"],
        "solver_steps": tables["solver_steps"],
        "bus_step_results": tables["bus_steps"],
        "line_step_results": tables["line_steps"],
        "trafo_step_results": tables["trafo_steps"],
        "nodal_injections": tables["nodal_injections"],
    }
    grouped = {
        name: {sid: frame.copy() for sid, frame in table.groupby("scenario_id", dropna=False)}
        for name, table in data_by_name.items()
        if not table.empty and "scenario_id" in table.columns
    }
    summary = tables["solver_summary"].set_index("scenario_id", drop=False) if not tables["solver_summary"].empty else pd.DataFrame()
    for row in timestep_index.to_dict(orient="records"):
        scenario_id = str(row["scenario_id"])
        safe_scenario = str(row["safe_scenario_id"])
        step_start = int(row["step_start"])
        step_end = int(row["step_end"])
        timestep_dir = context.output_dir / "timesteps" / safe_scenario
        timestep_dir.mkdir(parents=True, exist_ok=True)
        scenario_summary = summary.loc[scenario_id].to_dict() if not summary.empty and scenario_id in summary.index else {}
        payload: dict[str, Any] = {
            "scenario_id": scenario_id,
            "chunk_id": row["chunk_id"],
            "step_start": step_start,
            "step_end": step_end,
            "caveats": REQUIRED_CAVEATS,
        }
        for name in data_by_name:
            frame = grouped.get(name, {}).get(scenario_id, pd.DataFrame()).copy()
            if frame.empty or "step" not in frame.columns:
                payload[name] = []
                continue
            frame = frame[pd.to_numeric(frame["step"], errors="coerce").between(step_start, step_end)].copy()
            if name == "bus_step_results":
                frame["voltage_status"] = frame["vm_pu"].map(_voltage_status)
            if name == "line_step_results":
                frame["loading_status"] = frame["loading_percent"].map(_loading_status)
                frame["is_critical_element"] = frame.apply(lambda r: _is_critical_row(r, scenario_summary, "line"), axis=1)
            if name == "trafo_step_results":
                frame["loading_status"] = frame["loading_percent"].map(_loading_status)
                frame["is_critical_element"] = frame.apply(lambda r: _is_critical_row(r, scenario_summary, "transformer"), axis=1)
            if name == "nodal_injections":
                frame["active_ev_station"] = frame.get("component", pd.Series("", index=frame.index)).astype(str).eq("public_ev_ambient")
            payload[name] = _records(_compact_timestep_frame(frame))
        path = timestep_dir / f"{row['chunk_id']}.json"
        _write_json(path, payload)
        paths[f"{scenario_id}:{row['chunk_id']}"] = context.rel(path)
    scenario_groups = timestep_index.groupby("scenario_id", dropna=False)
    for scenario_id, frame in scenario_groups:
        safe_scenario = safe_name(scenario_id)
        path = context.output_dir / "scenarios" / safe_scenario / "timestep_index.json"
        _write_json(path, _records(frame))
    return paths


def _write_asset_partitions(
    tables: dict[str, pd.DataFrame],
    asset_index: pd.DataFrame,
    scenario_index: pd.DataFrame,
    context: _BuildContext,
) -> dict[str, str]:
    nodal = tables["nodal_injections"].copy()
    paths = {}
    by_asset = {asset_id: frame.copy() for asset_id, frame in nodal.groupby("asset_id", dropna=False)} if not nodal.empty and "asset_id" in nodal.columns else {}
    for row in asset_index.to_dict(orient="records"):
        asset_id = str(row.get("asset_id", ""))
        safe_asset = safe_name(asset_id)
        asset_dir = context.output_dir / "detail" / "assets"
        asset_dir.mkdir(parents=True, exist_ok=True)
        asset_rows = by_asset.get(asset_id, pd.DataFrame())
        payload = {
            "asset": _json_safe(row),
            "active_in_any_scenario": not asset_rows.empty,
            "no_data_reason": None if not asset_rows.empty else "not active in selected scenario",
            "time_series": _records(
                asset_rows[
                    [
                        column
                        for column in [
                            "scenario_id",
                            "scenario_family",
                            "topology_candidate_id",
                            "secondary_area_id",
                            "step",
                            "time_utc",
                            "active_power_kw",
                            "p_mw",
                            "q_mvar",
                            "component",
                            "source_policy",
                        ]
                        if column in asset_rows.columns
                    ]
                ]
            )
            if not asset_rows.empty
            else [],
            "caveats": REQUIRED_CAVEATS,
        }
        path = asset_dir / f"{safe_asset}.json"
        _write_json(path, payload)
        paths[asset_id] = context.rel(path)
    return paths


def _scenario_summary_payload(
    *,
    row: dict[str, Any],
    injections: pd.DataFrame,
    steps: pd.DataFrame,
    nodal: pd.DataFrame,
    bus: pd.DataFrame,
    line: pd.DataFrame,
    trafo: pd.DataFrame,
    selected_asset: dict[str, Any] | None,
    context: _BuildContext,
) -> dict[str, Any]:
    selected_asset = selected_asset or {}
    asset_id = str(selected_asset.get("asset_id", ""))
    asset_rows = nodal[nodal.get("asset_id", pd.Series("", index=nodal.index)).astype(str).eq(asset_id)].copy() if not nodal.empty and asset_id else pd.DataFrame()
    active_asset = not asset_rows.empty
    asset_series = _records(
        asset_rows[["step", "time_utc", "active_power_kw", "p_mw", "q_mvar", "component"]]
        if not asset_rows.empty
        else pd.DataFrame()
    )
    p_values = pd.to_numeric(asset_rows.get("active_power_kw", pd.Series(dtype=float)), errors="coerce").dropna() if not asset_rows.empty else pd.Series(dtype=float)
    q_values = pd.to_numeric(asset_rows.get("q_mvar", pd.Series(dtype=float)), errors="coerce").dropna() * 1000.0 if not asset_rows.empty else pd.Series(dtype=float)
    global_series = _global_series(injections, steps)
    selected_local_network = _local_network_scope(selected_asset, line, trafo)
    scenario_global = _scenario_global_scope(row, global_series)
    return {
        "scenario": _json_safe(row),
        "selected_asset": {
            "asset_id": asset_id or None,
            "asset_type": selected_asset.get("asset_type"),
            "active_in_selected_scenario": active_asset,
            "no_data_reason": None if active_asset else "not active in selected scenario",
            "p_kw_series": [
                {"step": int(item["step"]), "p_kw": _safe_float(item.get("active_power_kw"))}
                for item in asset_series
            ]
            if active_asset
            else [],
            "q_kvar_series": [
                {"step": int(item["step"]), "q_kvar": _safe_float(item.get("q_mvar")) * 1000.0 if _safe_float(item.get("q_mvar")) is not None else None}
                for item in asset_series
            ]
            if active_asset
            else [],
            "current_p_kw": float(p_values.iloc[-1]) if active_asset and len(p_values) else None,
            "peak_p_kw": float(p_values.max()) if active_asset and len(p_values) else None,
            "mean_p_kw": float(p_values.mean()) if active_asset and len(p_values) else None,
            "current_q_kvar": float(q_values.iloc[-1]) if active_asset and len(q_values) else None,
            "peak_q_kvar": float(q_values.max()) if active_asset and len(q_values) else None,
            "mean_q_kvar": float(q_values.mean()) if active_asset and len(q_values) else None,
            "local_profile_source": "phase4_nodal_injections" if active_asset else None,
        },
        "selected_bus": _selected_bus_scope(bus),
        "selected_local_network": selected_local_network,
        "selected_secondary_area": {
            "secondary_area_id": row.get("secondary_area_id"),
            "topology_candidate_id": row.get("topology_candidate_id"),
            "candidate_type": row.get("candidate_type"),
            "scenario_family": row.get("scenario_family"),
            "total_injection_series": global_series["total_injection_series"],
            "worst_local_loading_series": global_series["worst_loading_series"],
            "local_stress_score_series": global_series["stress_score_series"],
            "local_headroom_series": global_series["headroom_series"],
            "scope_note": "Area scope is the selected Phase 3.9 secondary-area candidate; not scenario-global across London.",
        },
        "scenario_global": scenario_global,
        "metadata": {
            "topology_source": row.get("topology_source", "phase3_9_london_rnm_lite"),
            "topology_candidate_id": row.get("topology_candidate_id"),
            "candidate_type": row.get("candidate_type"),
            "secondary_area_id": row.get("secondary_area_id"),
            "scenario_family": row.get("scenario_family"),
            "phase3_9_snapshot_id": context.phase3_9_snapshot_id,
            "phase4_snapshot_id": context.phase4_snapshot_id,
            "qa_pass": True,
            "label_valid": bool(row.get("label_valid", True)),
            "screening_label_not_operational_approval": True,
            "lane": "production",
            "production_label_allowed": True,
            "caveats": REQUIRED_CAVEATS,
        },
        "time_series": {
            "total_load": global_series["total_injection_series"],
            "public_ev_load": global_series["public_ev_series"],
            "max_line_loading": global_series["line_loading_series"],
            "max_transformer_loading": global_series["trafo_loading_series"],
            "min_voltage": global_series["voltage_series"],
            "violation_markers": global_series["violation_markers"],
        },
        "critical_elements": _critical_rows_for_scenario(row, steps),
        "timestep_chunks_path": f"scenarios/{safe_name(row.get('scenario_id'))}/timestep_index.json",
    }


def _global_series(injections: pd.DataFrame, steps: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    merged = injections.merge(
        steps[
            [
                column
                for column in [
                    "step",
                    "v_min_pu",
                    "line_loading_max_percent",
                    "trafo_loading_max_percent",
                    "max_loading_percent",
                    "stress_score",
                    "overall_tier",
                    "solver_status",
                    "label_valid",
                ]
                if column in steps.columns
            ]
        ],
        on="step",
        how="left",
    ) if not injections.empty and not steps.empty else injections.copy()
    records = []
    public_ev = []
    line_loading = []
    trafo_loading = []
    voltage = []
    headroom = []
    stress = []
    violations = []
    for item in merged.sort_values("step").to_dict(orient="records"):
        step = int(item.get("step", 0))
        total_kw = _safe_float(item.get("total_incremental_kw"))
        public_kw = _safe_float(item.get("public_ev_kw"))
        max_loading = _safe_float(item.get("max_loading_percent"))
        line_max = _safe_float(item.get("line_loading_max_percent"))
        trafo_max = _safe_float(item.get("trafo_loading_max_percent"))
        v_min = _safe_float(item.get("v_min_pu"))
        stress_score = _safe_float(item.get("stress_score"))
        headroom_pct = None if max_loading is None else max(0.0, 100.0 - max_loading)
        row = {"step": step, "total_incremental_kw": total_kw, "public_ev_kw": public_kw, "depot_ev_kw": _safe_float(item.get("depot_ev_kw"))}
        records.append(row)
        public_ev.append({"step": step, "public_ev_kw": public_kw})
        line_loading.append({"step": step, "loading_percent": line_max})
        trafo_loading.append({"step": step, "loading_percent": trafo_max})
        voltage.append({"step": step, "v_min_pu": v_min})
        headroom.append({"step": step, "headroom_percent": headroom_pct, "headroom_mw": None})
        stress.append({"step": step, "stress_score": stress_score})
        if str(item.get("overall_tier", "")) in {"violation", "infeasible"}:
            violations.append({"step": step, "overall_tier": item.get("overall_tier"), "solver_status": item.get("solver_status"), "label_valid": bool(item.get("label_valid", False))})
    return {
        "total_injection_series": records,
        "public_ev_series": public_ev,
        "line_loading_series": line_loading,
        "trafo_loading_series": trafo_loading,
        "voltage_series": voltage,
        "headroom_series": headroom,
        "stress_score_series": stress,
        "worst_loading_series": [{"step": row["step"], "loading_percent": max(_none_to_nan(line_loading[idx]["loading_percent"]), _none_to_nan(trafo_loading[idx]["loading_percent"]))} for idx, row in enumerate(records)],
        "violation_markers": violations,
    }


def _scenario_global_scope(row: dict[str, Any], global_series: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "scenario_id": row.get("scenario_id"),
        "scenario_family": row.get("scenario_family"),
        "global_total_injection_series": global_series["total_injection_series"],
        "global_worst_loading_series": global_series["worst_loading_series"],
        "global_stress_score_series": global_series["stress_score_series"],
        "global_headroom_series": global_series["headroom_series"],
        "global_critical_element_id": row.get("critical_element_id"),
        "global_critical_element_type": row.get("critical_element_type"),
        "global_critical_element_source_class": row.get("critical_element_source_class"),
        "global_critical_element_voltage_layer": row.get("critical_element_voltage_layer"),
        "global_critical_element_installation_type": row.get("critical_element_installation_type"),
        "critical_step": row.get("critical_step"),
        "screening_label_not_operational_approval": True,
        "scope_note": "Scenario-global metrics are not selected-local metrics.",
    }


def _selected_bus_scope(bus: pd.DataFrame) -> dict[str, Any]:
    if bus.empty:
        return {"bus_id": None, "vm_pu_series": [], "current_vm_pu": None, "min_vm_pu": None, "voltage_tier": "unavailable"}
    candidate = bus.sort_values(["step", "vm_pu"], ascending=[True, True]).iloc[0]
    bus_id = str(candidate.get("bus_ref") or candidate.get("synthetic_bus_id") or "")
    series = bus[bus.get("bus_ref", pd.Series("", index=bus.index)).astype(str).eq(bus_id)].sort_values("step")
    values = pd.to_numeric(series.get("vm_pu", pd.Series(dtype=float)), errors="coerce").dropna()
    return {
        "bus_id": bus_id,
        "vm_pu_series": [{"step": int(row["step"]), "vm_pu": _safe_float(row.get("vm_pu"))} for row in series.to_dict(orient="records")],
        "current_vm_pu": float(values.iloc[-1]) if len(values) else None,
        "min_vm_pu": float(values.min()) if len(values) else None,
        "voltage_tier": _voltage_status(float(values.min())) if len(values) else "unavailable",
    }


def _local_network_scope(selected_asset: dict[str, Any], line: pd.DataFrame, trafo: pd.DataFrame) -> dict[str, Any]:
    if line.empty and trafo.empty:
        return {
            "incident_line_loading_series": [],
            "parent_transformer_loading_series": [],
            "selected_asset_service_headroom_series": [],
            "selected_bus_headroom_series": [],
            "local_critical_element_id": None,
            "local_critical_element_type": None,
            "no_data_reason": "selected local network not available",
        }
    # If exact selected-asset incident edges are not available, keep the local
    # scope empty rather than substituting scenario-global loading.
    return {
        "incident_line_loading_series": [],
        "parent_transformer_loading_series": [],
        "selected_asset_service_headroom_series": [],
        "selected_bus_headroom_series": [],
        "local_critical_element_id": None,
        "local_critical_element_type": None,
        "no_data_reason": "selected asset incident edge mapping unavailable; scenario-global metrics shown separately",
    }


def _select_asset_for_scenario(row: dict[str, Any], area_assets: pd.DataFrame, nodal: pd.DataFrame) -> dict[str, Any] | None:
    if not nodal.empty and "component" in nodal.columns:
        public = nodal[nodal["component"].astype(str).eq("public_ev_ambient")]
        if not public.empty:
            asset_id = str(public.iloc[0].get("asset_id", ""))
            match = area_assets[area_assets["asset_id"].astype(str).eq(asset_id)] if not area_assets.empty else pd.DataFrame()
            return match.iloc[0].to_dict() if not match.empty else {"asset_id": asset_id, "asset_type": "public_ev"}
    if not area_assets.empty:
        public_assets = area_assets[area_assets["asset_type"].astype(str).eq("public_ev")]
        if not public_assets.empty:
            return public_assets.iloc[0].to_dict()
        return area_assets.iloc[0].to_dict()
    return None


def _critical_rows_for_scenario(row: dict[str, Any], steps: pd.DataFrame) -> list[dict[str, Any]]:
    if steps.empty:
        return []
    violating = steps[steps.get("overall_tier", pd.Series(dtype=str)).astype(str).isin(["violation", "infeasible"])]
    columns = [
        column
        for column in [
            "step",
            "overall_tier",
            "critical_element_type",
            "critical_element_id",
            "critical_element_source_class",
            "critical_element_voltage_layer",
            "critical_element_installation_type",
            "solver_status",
            "label_valid",
        ]
        if column in violating.columns
    ]
    return _records(violating[columns].head(200))


def _area_centroids(nodes: pd.DataFrame, context: _BuildContext) -> pd.DataFrame:
    if nodes.empty or "secondary_area_id" not in nodes.columns:
        return pd.DataFrame(columns=["secondary_area_id", "latitude", "longitude"])
    work = nodes.copy()
    work["x"] = pd.to_numeric(work.get("x"), errors="coerce")
    work["y"] = pd.to_numeric(work.get("y"), errors="coerce")
    grouped = work.groupby("secondary_area_id", dropna=False).agg(x=("x", "mean"), y=("y", "mean")).reset_index()
    return _with_lonlat(grouped, context, x_col="x", y_col="y")[["secondary_area_id", "latitude", "longitude"]]


def _with_lonlat(frame: pd.DataFrame, context: _BuildContext, *, x_col: str, y_col: str) -> pd.DataFrame:
    out = frame.copy()
    x = pd.to_numeric(out.get(x_col), errors="coerce")
    y = pd.to_numeric(out.get(y_col), errors="coerce")
    out["longitude"] = np.nan
    out["latitude"] = np.nan
    valid = x.notna() & y.notna()
    if context.transformer is not None and valid.any():
        lon, lat = context.transformer.transform(x.loc[valid].to_numpy(), y.loc[valid].to_numpy())
        out.loc[valid, "longitude"] = lon
        out.loc[valid, "latitude"] = lat
    return out


def _node_display_frame(nodes: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in [
            "electrical_node_id",
            "secondary_area_id",
            "topology_candidate_id",
            "bus_role",
            "vn_kv",
            "x",
            "y",
            "latitude",
            "longitude",
            "source_class",
            "truth_status",
            "linked_asset_id",
            "linked_demand_point_id",
        ]
        if column in nodes.columns
    ]
    return nodes[columns].copy()


def _edge_display_record(edge: dict[str, Any], node_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from_node = node_lookup.get(str(edge.get("from_node_id")), {})
    to_node = node_lookup.get(str(edge.get("to_node_id")), {})
    element_type = str(edge.get("element_type", ""))
    route_truth = str(edge.get("route_truth_status", ""))
    source_class = str(edge.get("source_class", ""))
    is_service = "service" in source_class.lower() or "service" in element_type.lower() or "pcc" in source_class.lower()
    is_transformer = "transformer" in element_type.lower()
    is_fallback = "fallback" in route_truth.lower() or "euclidean" in route_truth.lower()
    if is_transformer:
        display_layer = "transformer"
        truth_label = "observed UKPN anchor with synthetic transformer metadata"
    elif is_service:
        display_layer = "generated_service_edge"
        truth_label = "service/PCC approximation"
    else:
        display_layer = "generated_lv_feeder_line"
        truth_label = "generated RNM-lite representative line"
    return {
        **_json_safe(edge),
        "display_layer": display_layer,
        "truth_label": truth_label,
        "geometry_source": "straight_line_service_pcc_approximation" if is_service or is_fallback else "generated_rnm_lite_route_prior",
        "show_as_observed_cable_truth": False,
        "hideable_layer": "service_edges" if is_service else None,
        "positions": [
            [_safe_float(from_node.get("latitude")), _safe_float(from_node.get("longitude"))],
            [_safe_float(to_node.get("latitude")), _safe_float(to_node.get("longitude"))],
        ],
    }


def _asset_display_record(asset: dict[str, Any]) -> dict[str, Any]:
    asset_type = str(asset.get("demand_type", asset.get("asset_type", "")))
    if asset_type == "public_ev":
        display_layer = "public_ev_station"
        truth_label = "observed EV location with inferred LV attachment"
    else:
        display_layer = "load_cluster"
        truth_label = "representative load cluster"
    return {
        **_json_safe(asset),
        "asset_id": str(asset.get("source_asset_id") or asset.get("demand_point_id") or ""),
        "asset_type": asset_type,
        "display_layer": display_layer,
        "truth_label": truth_label,
        "show_as_observed_cable_truth": False,
    }


def _compact_timestep_frame(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [
        column
        for column in [
            "scenario_id",
            "topology_candidate_id",
            "candidate_type",
            "secondary_area_id",
            "scenario_family",
            "step",
            "time_utc",
            "bus_ref",
            "synthetic_bus_id",
            "vm_pu",
            "voltage_status",
            "line_ref",
            "synthetic_cable_id",
            "loading_percent",
            "loading_status",
            "is_critical_element",
            "trafo_ref",
            "synthetic_transformer_link_id",
            "asset_id",
            "asset_type",
            "component",
            "active_power_kw",
            "active_ev_station",
            "total_incremental_kw",
            "public_ev_kw",
            "depot_ev_kw",
            "solver_status",
            "label_valid",
            "converged",
            "overall_tier",
            "critical_element_type",
            "critical_element_id",
        ]
        if column in frame.columns
    ]
    return frame[keep].copy() if keep else frame.head(0).copy()


def _build_manifest(
    *,
    context: _BuildContext,
    area_index: pd.DataFrame,
    candidate_index: pd.DataFrame,
    scenario_index: pd.DataFrame,
    asset_index: pd.DataFrame,
    timestep_index: pd.DataFrame,
    path_maps: dict[str, dict[str, str]],
) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "phase3_9_snapshot_id": context.phase3_9_snapshot_id,
        "phase4_snapshot_id": context.phase4_snapshot_id,
        "topology_source": "phase3_9_london_rnm_lite",
        "area_count": int(len(area_index)),
        "candidate_count": int(len(candidate_index)),
        "production_candidate_count": int(candidate_index.get("production_selectable", pd.Series(False)).fillna(False).astype(bool).sum()),
        "scenario_count": int(len(scenario_index)),
        "asset_count": int(len(asset_index)),
        "timestep_chunk_count": int(len(timestep_index)),
        "startup_files": STARTUP_FILES,
        "lazy_loading_policy": {
            "loads_full_dataset_at_startup": False,
            "startup_sequence": [
                "global manifest",
                "area index",
                "selected area summary",
                "selected candidate topology",
                "selected scenario summary",
                "selected timestep chunk",
                "selected asset detail",
            ],
        },
        "selectors": [
            "secondary_area",
            "topology_candidate",
            "candidate_type",
            "scenario_family",
            "scenario_id",
            "timestep",
            "asset",
            "lane",
        ],
        "path_templates": {
            "areas": "areas/{safe_area_id}/summary.json",
            "candidate_topology": "candidates/{safe_candidate_id}/topology.json",
            "scenario_summary": "scenarios/{safe_scenario_id}/summary.json",
            "scenario_timestep_index": "scenarios/{safe_scenario_id}/timestep_index.json",
            "timestep_chunk": "timesteps/{safe_scenario_id}/{chunk_id}.json",
            "asset_detail": "detail/assets/{safe_asset_id}.json",
        },
        "api_equivalent_endpoints": [
            "GET /api/phase39/areas",
            "GET /api/phase39/areas/{area_id}/candidates",
            "GET /api/phase39/candidates/{candidate_id}/topology",
            "GET /api/phase39/scenarios",
            "GET /api/phase39/scenarios/{scenario_id}/summary",
            "GET /api/phase39/scenarios/{scenario_id}/timesteps/{chunk_id}",
            "GET /api/phase39/assets/{asset_id}",
        ],
        "ui_caveat_visibility_required": True,
        "caveats": REQUIRED_CAVEATS,
        "path_maps_available": sorted(path_maps.keys()),
    }


def _build_metadata(context: _BuildContext, tables: dict[str, pd.DataFrame], indexes: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "phase3_9_snapshot_id": context.phase3_9_snapshot_id,
        "phase4_snapshot_id": context.phase4_snapshot_id,
        "created_from": {
            "canonical_selection": "implementation_root/topology/phase3_9/rehearsal_1000_canonical_selection.parquet",
            "alternatives": "implementation_root/topology/phase3_9/rehearsal_1000_candidate_alternatives.parquet",
        },
        "counts": {name: int(len(frame)) for name, frame in indexes.items()},
        "scenario_families": sorted(tables["scenario_manifest"]["scenario_family"].dropna().astype(str).unique().tolist()),
        "production_stress_policy": {
            "production_uses_qa_pass_only": True,
            "qa_fail_candidates_selectable_as_production": False,
            "reinforcement_only_production_labels": False,
            "stress_only_production_labels": False,
        },
        "truth_statement": "Representative RNM-lite topology; not exact hidden UKPN LV cable truth.",
        "caveats": REQUIRED_CAVEATS,
    }


def _reset_output_dirs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for child in ["areas", "candidates", "scenarios", "timesteps", "detail"]:
        path = output_dir / child
        if path.exists():
            shutil.rmtree(path)


def _ensure_dirs(output_dir: Path) -> None:
    for child in ["areas", "candidates", "scenarios", "timesteps", "detail", "detail/assets"]:
        (output_dir / child).mkdir(parents=True, exist_ok=True)


def _mirror_json_lake(output_dir: Path, dashboard_public_dir: Path) -> None:
    if dashboard_public_dir.exists():
        shutil.rmtree(dashboard_public_dir)
    dashboard_public_dir.mkdir(parents=True, exist_ok=True)
    for source in output_dir.rglob("*.json"):
        rel = source.relative_to(output_dir)
        target = dashboard_public_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _write_table(output_dir: Path, name: str, frame: pd.DataFrame) -> None:
    frame.to_parquet(output_dir / f"{name}.parquet", index=False)
    _write_json(output_dir / f"{name}.json", _records(frame))


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    return [_json_safe(row) for row in frame.to_dict(orient="records")]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True), encoding="utf-8")


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_safe_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if pd.api.types.is_object_dtype(out[column]):
            out[column] = out[column].map(lambda value: None if _is_missing(value) else value)
    return out


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return None
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if _is_missing(value):
        return None
    return value


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, bytes)):
        return False
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except Exception:
        return None
    return parsed if math.isfinite(parsed) else None


def _none_to_nan(value: Any) -> float:
    parsed = _safe_float(value)
    return parsed if parsed is not None else float("nan")


def _voltage_status(value: Any) -> str:
    parsed = _safe_float(value)
    if parsed is None:
        return "unavailable"
    if parsed < 0.90:
        return "violation"
    if parsed < 0.95:
        return "near"
    return "safe"


def _loading_status(value: Any) -> str:
    parsed = _safe_float(value)
    if parsed is None:
        return "unavailable"
    if parsed > 100.0:
        return "violation"
    if parsed > 85.0:
        return "near"
    return "safe"


def _is_critical_row(row: pd.Series, scenario_summary: dict[str, Any], element_type: str) -> bool:
    if str(scenario_summary.get("critical_element_type", "")).lower() != element_type:
        return False
    element_id = str(scenario_summary.get("critical_element_id", ""))
    if not element_id:
        return False
    values = [str(row.get("line_ref", "")), str(row.get("synthetic_cable_id", "")), str(row.get("trafo_ref", "")), str(row.get("synthetic_transformer_link_id", ""))]
    return element_id in values


def _check(name: str, passed: bool, requirement: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "requirement": requirement}


def _sample_scenario_scope_ok(output_dir: Path, scenario_index: list[dict[str, Any]]) -> bool:
    if not scenario_index:
        return False
    scenario = next((row for row in scenario_index if row.get("scenario_family") == "base_no_ev"), scenario_index[0])
    path = output_dir / scenario["scenario_summary_path"]
    payload = _read_json(path)
    scopes = {"selected_asset", "selected_bus", "selected_local_network", "selected_secondary_area", "scenario_global", "metadata"}
    if not scopes.issubset(payload):
        return False
    return "global_headroom_series" not in payload["selected_local_network"] and "selected_asset_service_headroom_series" not in payload["scenario_global"]


def _sample_missing_asset_not_zero(output_dir: Path, scenario_index: list[dict[str, Any]]) -> bool:
    bases = [row for row in scenario_index if row.get("scenario_family") == "base_no_ev"]
    for row in bases[:50]:
        payload = _read_json(output_dir / row["scenario_summary_path"])
        selected = payload.get("selected_asset", {})
        if selected.get("active_in_selected_scenario") is False:
            return (
                selected.get("no_data_reason") is not None
                and selected.get("current_p_kw") is None
                and selected.get("peak_p_kw") is None
                and selected.get("p_kw_series") == []
            )
    return True


def _sample_topology_labels_ok(output_dir: Path, candidate_index: list[dict[str, Any]]) -> bool:
    candidates = [row for row in candidate_index if row.get("production_selectable") is True]
    if not candidates:
        return False
    payload = _read_json(output_dir / candidates[0]["topology_path"])
    layers = {edge.get("display_layer") for edge in payload.get("edges", [])}
    asset_layers = {asset.get("display_layer") for asset in payload.get("assets", [])}
    truth_ok = all(edge.get("show_as_observed_cable_truth") is False for edge in payload.get("edges", []))
    return "transformer" in layers and ("generated_lv_feeder_line" in layers or "generated_service_edge" in layers) and truth_ok and bool(asset_layers)


def _sample_timestep_chunk_ok(output_dir: Path, timestep_index: list[dict[str, Any]]) -> bool:
    if not timestep_index:
        return False
    payload = _read_json(output_dir / timestep_index[0]["path"])
    bus_ok = all("voltage_status" in row for row in payload.get("bus_step_results", [])[:10])
    line_ok = all("loading_status" in row for row in payload.get("line_step_results", [])[:10])
    label_ok = all("label_valid" in row for row in payload.get("solver_steps", [])[:10])
    return bus_ok and line_ok and label_ok and "nodal_injections" in payload


def _readiness_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Rehearsal 1000 Dashboard Readiness",
        "",
        f"- Verdict: **{audit['verdict']}**",
        f"- Areas: {audit['area_count']}",
        f"- Candidates: {audit['candidate_count']}",
        f"- Scenarios: {audit['scenario_count']}",
        f"- Timestep chunks: {audit['timestep_chunk_count']}",
        f"- Assets: {audit['asset_count']}",
        "",
        "## Checks",
        "",
        "| Check | Pass | Requirement |",
        "|---|---:|---|",
    ]
    for check in audit["checks"]:
        lines.append(f"| {check['name']} | {check['passed']} | {check['requirement']} |")
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            *[f"- {caveat}" for caveat in REQUIRED_CAVEATS],
            "",
            "Supervisor-demo readiness is intentionally withheld until a human visually reviews the rendered frontend.",
        ]
    )
    return "\n".join(lines) + "\n"


def safe_name(value: Any, max_len: int = 180) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("_")
    return (text or "unknown")[:max_len]
