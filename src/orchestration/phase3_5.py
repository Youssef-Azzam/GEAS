"""Phase 3.5 orchestration for representative feeder topology materialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase3_5.topology_materialization import run_phase3_5_topology_materialization


def run_phase3_5(
    config: Config | None = None,
    *,
    bridge_snapshot_id: str | None = None,
    topology_snapshot_id: str | None = None,
    region_limit: int | None = None,
) -> Dict[str, Any]:
    """Execute Phase 3.5 materialized representative feeder topology."""
    config = config or get_config()
    setup_logging(config)
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "topology" / "phase3_5",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase3_5_topology_materialization(
        implementation_root=config.implementation_root,
        bridge_snapshot_id=bridge_snapshot_id,
        topology_snapshot_id=topology_snapshot_id,
        region_limit=region_limit,
    )


def load_phase3_5_summary(
    config: Config | None = None,
    *,
    topology_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load Phase 3.5 outputs in a notebook-friendly form."""
    config = config or get_config()
    snapshot_metadata = _load_topology_snapshot_metadata(config, topology_snapshot_id=topology_snapshot_id)
    topology_root = Path(snapshot_metadata["topology_root"])
    reports_root = Path(snapshot_metadata["reports_root"])
    docs_root = Path(snapshot_metadata["docs_root"])

    return {
        "snapshot_metadata": snapshot_metadata,
        "summary": _load_json(reports_root / "phase3_5_topology_summary.json"),
        "phase3_5_topology_qa_report": pd.read_csv(reports_root / "phase3_5_topology_qa_report.csv"),
        "region_topology_materialization_plan": pd.read_parquet(topology_root / "region_topology_materialization_plan.parquet"),
        "materialized_topology_summary_by_region": pd.read_parquet(topology_root / "materialized_topology_summary_by_region.parquet"),
        "asset_to_materialized_bus_placements": pd.read_parquet(topology_root / "asset_to_materialized_bus_placements.parquet"),
        "paths": {
            "topology_root": topology_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": reports_root / "phase3_5_topology_summary.json",
            "qa_report_csv": reports_root / "phase3_5_topology_qa_report.csv",
            "qa_report_md": reports_root / "phase3_5_topology_qa_report.md",
            "data_dictionary_md": docs_root / "phase3_5_topology_data_dictionary.md",
            "status_statement_md": docs_root / "phase3_5_topology_status_statement.md",
            "materialized_feeder_nodes_csv": topology_root / "materialized_feeder_nodes.csv",
            "materialized_feeder_lines_csv": topology_root / "materialized_feeder_lines.csv",
            "asset_to_materialized_bus_placements_csv": topology_root / "asset_to_materialized_bus_placements.csv",
        },
    }


def _load_topology_snapshot_metadata(
    config: Config,
    *,
    topology_snapshot_id: str | None,
) -> Dict[str, Any]:
    if topology_snapshot_id:
        topology_root = config.implementation_root / "topology" / "phase3_5" / f"snapshot={topology_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={topology_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={topology_snapshot_id}"
        summary_path = reports_root / "phase3_5_topology_summary.json"
        summary = _load_json(summary_path) if summary_path.exists() else {}
        return {
            "topology_snapshot_id": topology_snapshot_id,
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
        }

    latest_snapshot_path = config.implementation_root / "topology" / "phase3_5" / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No Phase 3.5 latest topology snapshot found. Run phase3_5_materialize_topology.py first."
        )
    return _load_json(latest_snapshot_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
