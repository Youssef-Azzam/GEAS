"""Phase 3.6 orchestration for synthetic underground cable/GNN topology."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase3_6.synthetic_cables import run_phase3_6_synthetic_cables


def run_phase3_6(
    config: Config | None = None,
    *,
    topology35_snapshot_id: str | None = None,
    topology36_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Execute the Phase 3.6 synthetic underground cable/RNM patch."""
    config = config or get_config()
    setup_logging(config)
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "topology" / "phase3_6",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase3_6_synthetic_cables(
        implementation_root=config.implementation_root,
        topology35_snapshot_id=topology35_snapshot_id,
        topology36_snapshot_id=topology36_snapshot_id,
    )


def load_phase3_6_summary(
    config: Config | None = None,
    *,
    topology36_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load Phase 3.6 outputs in a notebook-friendly form."""
    config = config or get_config()
    snapshot_metadata = _load_topology_snapshot_metadata(config, topology36_snapshot_id=topology36_snapshot_id)
    topology_root = Path(snapshot_metadata["topology_root"])
    reports_root = Path(snapshot_metadata["reports_root"])
    docs_root = Path(snapshot_metadata["docs_root"])

    return {
        "snapshot_metadata": snapshot_metadata,
        "summary": _load_json(reports_root / "phase3_6_synthetic_cables_summary.json"),
        "qa_report": pd.read_csv(reports_root / "phase3_6_synthetic_cables_qa_report.csv"),
        "synthetic_underground_buses": pd.read_parquet(topology_root / "synthetic_underground_buses.parquet"),
        "synthetic_underground_cable_edges": pd.read_parquet(topology_root / "synthetic_underground_cable_edges.parquet"),
        "asset_to_synthetic_bus_placements": pd.read_parquet(topology_root / "asset_to_synthetic_bus_placements.parquet"),
        "gnn_node_features": pd.read_parquet(topology_root / "gnn_node_features.parquet"),
        "gnn_edge_index": pd.read_parquet(topology_root / "gnn_edge_index.parquet"),
        "paths": {
            "topology_root": topology_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": reports_root / "phase3_6_synthetic_cables_summary.json",
            "qa_report_csv": reports_root / "phase3_6_synthetic_cables_qa_report.csv",
            "qa_report_md": reports_root / "phase3_6_synthetic_cables_qa_report.md",
            "data_dictionary_md": docs_root / "phase3_6_synthetic_cables_data_dictionary.md",
            "status_statement_md": docs_root / "phase3_6_synthetic_cables_status_statement.md",
        },
    }


def _load_topology_snapshot_metadata(
    config: Config,
    *,
    topology36_snapshot_id: str | None,
) -> Dict[str, Any]:
    if topology36_snapshot_id:
        topology_root = config.implementation_root / "topology" / "phase3_6" / f"snapshot={topology36_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={topology36_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={topology36_snapshot_id}"
        summary_path = reports_root / "phase3_6_synthetic_cables_summary.json"
        summary = _load_json(summary_path) if summary_path.exists() else {}
        return {
            "topology36_snapshot_id": topology36_snapshot_id,
            "topology_snapshot_id": topology36_snapshot_id,
            "topology35_snapshot_id": summary.get("topology35_snapshot_id", ""),
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
            "topology_source": "phase3_6_synthetic_underground_cables",
            "truth_status": summary.get("truth_status", ""),
            "route_truth_status": summary.get("route_truth_status", ""),
        }

    latest_snapshot_path = config.implementation_root / "topology" / "phase3_6" / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No Phase 3.6 latest topology snapshot found. Run phase3_6_build_synthetic_cables.py first."
        )
    return _load_json(latest_snapshot_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
