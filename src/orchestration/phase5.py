"""Reusable Phase 5 orchestration helpers for the implemented dashboard bundle stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

import dashboard.build_dashboard_payload_v3_presentation as dashboard_builder_v3
from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase5.validation_calibration import run_phase5_validation


def run_phase5(
    config: Config | None = None,
    *,
    validation_snapshot_id: str | None = None,
    scenario_batch_id: str | None = None,
    topology36_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Execute real Phase 5 validation, calibration, uncertainty, and readiness gates."""
    config = config or get_config()
    setup_logging(config)
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "validation" / "phase5",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase5_validation(
        implementation_root=config.implementation_root,
        validation_snapshot_id=validation_snapshot_id,
        scenario_batch_id=scenario_batch_id,
        topology36_snapshot_id=topology36_snapshot_id,
    )


def load_phase5_validation_summary(
    config: Config | None = None,
    *,
    validation_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load Phase 5 validation outputs in a notebook-friendly form."""
    config = config or get_config()
    metadata = _load_phase5_snapshot_metadata(config, validation_snapshot_id=validation_snapshot_id)
    validation_root = Path(metadata["validation_root"])
    reports_root = Path(metadata["reports_root"])
    docs_root = Path(metadata["docs_root"])

    return {
        "snapshot_metadata": metadata,
        "summary": _load_json(reports_root / "phase5_validation_summary.json"),
        "phase5_validation_report": pd.read_parquet(validation_root / "phase5_validation_report.parquet"),
        "readiness_gates": pd.read_parquet(validation_root / "readiness_gates.parquet"),
        "uncertainty_registry": pd.read_parquet(validation_root / "uncertainty_registry.parquet"),
        "sensitivity_results": pd.read_parquet(validation_root / "sensitivity_results.parquet"),
        "model_limitations": pd.read_parquet(validation_root / "model_limitations.parquet"),
        "final_phase1_status": pd.read_parquet(validation_root / "final_phase1_status.parquet"),
        "paths": {
            "validation_root": validation_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": reports_root / "phase5_validation_summary.json",
            "validation_report_md": reports_root / "phase5_validation_report.md",
            "readiness_gates_md": reports_root / "phase5_readiness_gates.md",
            "status_statement_md": docs_root / "phase5_final_status_statement.md",
        },
    }


def run_phase5_dashboard_bundle(config: Config | None = None) -> Dict[str, Any]:
    """Build the final dashboard payload bundle and return the generated paths."""
    config = config or get_config()
    return dashboard_builder_v3.build_bundle()


def load_phase5_dashboard_summary(config: Config | None = None) -> Dict[str, Any]:
    """Load the latest dashboard bundle summary in a notebook-friendly format."""
    config = config or get_config()
    bundle_root = config.project_root / "dashboard" / "public" / "data" / "phase1" / "dashboard_bundle"
    manifest_path = bundle_root / "manifest.json"
    kpis_path = bundle_root / "kpis_dataset.json"
    scenarios_path = bundle_root / "scenarios.json"
    nodes_path = bundle_root / "nodes.json"
    edges_path = bundle_root / "edges.json"
    demo_scenarios_path = bundle_root / "demo_scenarios.json"

    manifest = _load_json(manifest_path)
    kpis = _load_json(kpis_path)
    demo_scenarios = _load_json(demo_scenarios_path)
    scenarios = pd.read_json(scenarios_path)
    nodes = pd.read_json(nodes_path)
    edges = pd.read_json(edges_path)

    return {
        "manifest": manifest,
        "kpis": kpis,
        "demo_scenarios": demo_scenarios,
        "scenarios": scenarios,
        "nodes": nodes,
        "edges": edges,
        "paths": {
            "bundle_root": bundle_root,
            "manifest_json": manifest_path,
            "kpis_json": kpis_path,
            "scenarios_json": scenarios_path,
            "nodes_json": nodes_path,
            "edges_json": edges_path,
            "demo_scenarios_json": demo_scenarios_path,
            "contract_markdown": config.reports_path / "dashboard_payload_contract_v3_presentation.md",
            "vehicle_presence_markdown": config.reports_path / "dashboard_vehicle_presence_simulation_audit_v1.md",
            "presentation_notebook": config.project_root / "notebooks" / "09_dashboard_payload_generation_v3_presentation.ipynb",
        },
    }


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_phase5_snapshot_metadata(
    config: Config,
    *,
    validation_snapshot_id: str | None,
) -> Dict[str, Any]:
    if validation_snapshot_id:
        validation_root = config.implementation_root / "validation" / "phase5" / f"snapshot={validation_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={validation_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={validation_snapshot_id}"
        summary_path = reports_root / "phase5_validation_summary.json"
        summary = _load_json(summary_path) if summary_path.exists() else {}
        return {
            "validation_snapshot_id": validation_snapshot_id,
            "validation_root": str(validation_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
            **summary,
        }

    latest_snapshot_path = config.implementation_root / "validation" / "phase5" / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError("No Phase 5 validation latest snapshot found. Run phase5_validate.py first.")
    return _load_json(latest_snapshot_path)
