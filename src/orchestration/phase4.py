"""Phase 4 orchestration for rebuilt scenario and solver outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase4.scenario_solver import run_phase4_scenario_solver


def run_phase4(
    config: Config | None = None,
    *,
    bridge_snapshot_id: str | None = None,
    topology_snapshot_id: str | None = None,
    topology_source: str = "auto",
    scenario_batch_id: str | None = None,
    target_count: int = 50,
    horizon_steps: int = 48,
    time_resolution_minutes: int = 30,
    time_grid_start_utc: str = "2026-01-15T00:00:00Z",
    run_solver: bool = True,
    qa_pass_only: bool = True,
    scenario_families: list[str] | tuple[str, ...] | None = None,
    max_topology_candidates: int | None = None,
    allow_deprecated_phase3_8_diagnostic: bool = False,
) -> Dict[str, Any]:
    """Execute rebuilt Phase 4 scenario generation, injections, solver, and repair."""
    config = config or get_config()
    setup_logging(config)
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "scenario_factory",
        config.implementation_root / "solver",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase4_scenario_solver(
        implementation_root=config.implementation_root,
        bridge_snapshot_id=bridge_snapshot_id,
        topology_snapshot_id=topology_snapshot_id,
        topology_source=topology_source,
        scenario_batch_id=scenario_batch_id,
        target_count=target_count,
        horizon_steps=horizon_steps,
        time_resolution_minutes=time_resolution_minutes,
        time_grid_start_utc=time_grid_start_utc,
        run_solver=run_solver,
        qa_pass_only=qa_pass_only,
        scenario_families=scenario_families,
        max_topology_candidates=max_topology_candidates,
        allow_deprecated_phase3_8_diagnostic=allow_deprecated_phase3_8_diagnostic,
    )


def load_phase4_summary(
    config: Config | None = None,
    *,
    scenario_batch_id: str | None = None,
) -> Dict[str, Any]:
    """Load rebuilt Phase 4 outputs in a notebook-friendly form."""
    config = config or get_config()
    snapshot_metadata = _load_phase4_snapshot_metadata(config, scenario_batch_id=scenario_batch_id)
    scenario_root = Path(snapshot_metadata["scenario_root"])
    solver_root = Path(snapshot_metadata["solver_root"])
    reports_root = Path(snapshot_metadata["reports_root"])
    docs_root = Path(snapshot_metadata["docs_root"])

    return {
        "snapshot_metadata": snapshot_metadata,
        "summary": _load_json(reports_root / "phase4_summary.json"),
        "phase4_qa_report": pd.read_csv(reports_root / "phase4_qa_report.csv"),
        "scenario_manifest": pd.read_parquet(scenario_root / "scenario_manifest.parquet"),
        "solver_scenario_summary": pd.read_parquet(solver_root / "solver_scenario_summary.parquet"),
        "stress_metrics": pd.read_parquet(solver_root / "stress_metrics.parquet"),
        "repair_actions": pd.read_parquet(solver_root / "repair_actions.parquet"),
        "paths": {
            "scenario_root": scenario_root,
            "solver_root": solver_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": reports_root / "phase4_summary.json",
            "qa_report_csv": reports_root / "phase4_qa_report.csv",
            "qa_report_md": reports_root / "phase4_qa_report.md",
            "data_dictionary_md": docs_root / "phase4_data_dictionary.md",
            "status_statement_md": docs_root / "phase4_status_statement.md",
            "scenario_manifest_csv": scenario_root / "scenario_manifest.csv",
            "injection_timeseries_csv": scenario_root / "injection_timeseries.csv",
            "nodal_injections_csv": scenario_root / "nodal_injections.csv",
            "solver_step_results_csv": solver_root / "solver_step_results.csv",
            "solver_scenario_summary_csv": solver_root / "solver_scenario_summary.csv",
            "repair_actions_csv": solver_root / "repair_actions.csv",
            "stress_metrics_csv": solver_root / "stress_metrics.csv",
        },
    }


def _load_phase4_snapshot_metadata(
    config: Config,
    *,
    scenario_batch_id: str | None,
) -> Dict[str, Any]:
    if scenario_batch_id:
        scenario_root = config.implementation_root / "scenario_factory" / f"snapshot={scenario_batch_id}"
        solver_root = config.implementation_root / "solver" / f"snapshot={scenario_batch_id}"
        reports_root = config.implementation_reports_path / f"snapshot={scenario_batch_id}"
        docs_root = config.implementation_docs_path / f"snapshot={scenario_batch_id}"
        summary_path = reports_root / "phase4_summary.json"
        summary = _load_json(summary_path) if summary_path.exists() else {}
        return {
            "scenario_batch_id": scenario_batch_id,
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "topology_snapshot_id": summary.get("topology_snapshot_id", ""),
            "topology_source": summary.get("topology_source", ""),
            "topology_consumed": summary.get("topology_consumed", False),
            "route_truth_status": summary.get("route_truth_status", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "scenario_root": str(scenario_root),
            "solver_root": str(solver_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
        }

    latest_snapshot_path = config.implementation_root / "solver" / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No rebuilt Phase 4 latest snapshot metadata found. Run phase4_run_scenarios.py first."
        )
    return _load_json(latest_snapshot_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
