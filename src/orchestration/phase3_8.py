"""Phase 3.8 orchestration for electrical-node topology compression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase3_8.electrical_topology import run_phase3_8_electrical_topology


def run_phase3_8(
    config: Config | None = None,
    *,
    topology37_snapshot_id: str | None = None,
    topology38_snapshot_id: str | None = None,
    max_regions: int | None = None,
) -> Dict[str, Any]:
    """Execute the Phase 3.8 electrical-node topology compression."""
    config = config or get_config()
    setup_logging(config)
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "topology" / "phase3_8",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase3_8_electrical_topology(
        implementation_root=config.implementation_root,
        topology37_snapshot_id=topology37_snapshot_id,
        topology38_snapshot_id=topology38_snapshot_id,
        max_regions=max_regions,
    )


def load_phase3_8_summary(
    config: Config | None = None,
    *,
    topology38_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load Phase 3.8 outputs in a notebook-friendly form."""
    config = config or get_config()
    metadata = _load_topology_snapshot_metadata(config, topology38_snapshot_id=topology38_snapshot_id)
    topology_root = Path(metadata["topology_root"])
    reports_root = Path(metadata["reports_root"])
    docs_root = Path(metadata["docs_root"])
    return {
        "snapshot_metadata": metadata,
        "summary": _load_json(reports_root / "phase3_8_electrical_topology_summary.json"),
        "qa_report": pd.read_csv(reports_root / "phase3_8_electrical_topology_qa_report.csv"),
        "electrical_nodes": pd.read_parquet(topology_root / "electrical_nodes.parquet"),
        "electrical_edges": pd.read_parquet(topology_root / "electrical_edges.parquet"),
        "asset_service_connections": pd.read_parquet(topology_root / "asset_service_connections.parquet"),
        "asset_to_synthetic_bus_placements": pd.read_parquet(topology_root / "asset_to_synthetic_bus_placements.parquet"),
        "electrical_topology_summary_by_region": pd.read_parquet(topology_root / "electrical_topology_summary_by_region.parquet"),
        "paths": {
            "topology_root": topology_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": reports_root / "phase3_8_electrical_topology_summary.json",
            "qa_report_csv": reports_root / "phase3_8_electrical_topology_qa_report.csv",
            "qa_report_md": reports_root / "phase3_8_electrical_topology_qa_report.md",
            "data_dictionary_md": docs_root / "phase3_8_electrical_topology_data_dictionary.md",
            "status_statement_md": docs_root / "phase3_8_electrical_topology_status_statement.md",
        },
    }


def _load_topology_snapshot_metadata(config: Config, *, topology38_snapshot_id: str | None) -> Dict[str, Any]:
    if topology38_snapshot_id:
        topology_root = config.implementation_root / "topology" / "phase3_8" / f"snapshot={topology38_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={topology38_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={topology38_snapshot_id}"
        summary = _load_json(reports_root / "phase3_8_electrical_topology_summary.json")
        return {
            "topology38_snapshot_id": topology38_snapshot_id,
            "topology_snapshot_id": topology38_snapshot_id,
            "topology37_snapshot_id": summary.get("topology37_snapshot_id", ""),
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
            "topology_source": "phase3_8_electrical_node_topology",
            "truth_status": summary.get("truth_status", ""),
            "route_truth_status": summary.get("route_truth_status", ""),
            "routing_source": summary.get("routing_source", ""),
        }
    latest_path = config.implementation_root / "topology" / "phase3_8" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3.8 latest topology snapshot found. Run phase3_8_build_electrical_topology.py first.")
    return _load_json(latest_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
