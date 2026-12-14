"""Phase 2 orchestration for rebuilt UKPN observed graph construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase2.ukpn_graph import run_phase2_ukpn_graph_build


def run_phase2(
    config: Config | None = None,
    *,
    canonical_snapshot_id: str | None = None,
    graph_snapshot_id: str | None = None,
    depot_mapping_path: Path | None = None,
    public_station_secondary_threshold_km: float = 2.5,
    public_station_primary_fallback_threshold_km: float = 10.0,
) -> Dict[str, Any]:
    """Execute the rebuilt Phase 2 UKPN observed graph workflow."""
    config = config or get_config()
    setup_logging(config)
    config.ensure_phase2_graph_output_directories()

    return run_phase2_ukpn_graph_build(
        implementation_root=config.implementation_root,
        canonical_snapshot_id=canonical_snapshot_id,
        graph_snapshot_id=graph_snapshot_id,
        depot_mapping_path=depot_mapping_path,
        public_station_secondary_threshold_km=public_station_secondary_threshold_km,
        public_station_primary_fallback_threshold_km=public_station_primary_fallback_threshold_km,
    )


def load_phase2_summary(
    config: Config | None = None,
    *,
    graph_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load the latest rebuilt Phase 2 graph outputs in notebook-friendly form."""
    config = config or get_config()
    snapshot_metadata = _load_graph_snapshot_metadata(config, graph_snapshot_id=graph_snapshot_id)
    graph_snapshot_id = str(snapshot_metadata["graph_snapshot_id"])
    graph_root = Path(snapshot_metadata["graph_root"])
    reports_root = Path(snapshot_metadata["reports_root"])
    docs_root = Path(snapshot_metadata["docs_root"])

    summary_path = reports_root / "phase2_graph_summary.json"
    qa_path = reports_root / "graph_qa_report.csv"
    nodes_path = graph_root / "nodes.csv"
    edges_path = graph_root / "edges.csv"
    unresolved_regions_path = graph_root / "unresolved_regions.csv"
    region_membership_path = graph_root / "region_membership.csv"
    node_counts_path = graph_root / "node_counts_by_type.csv"
    edge_counts_path = graph_root / "edge_counts_by_type.csv"

    return {
        "snapshot_metadata": snapshot_metadata,
        "summary": _load_json(summary_path),
        "graph_qa_report": pd.read_csv(qa_path),
        "node_counts_by_type": pd.read_csv(node_counts_path),
        "edge_counts_by_type": pd.read_csv(edge_counts_path),
        "paths": {
            "graph_root": graph_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": summary_path,
            "graph_qa_report_csv": qa_path,
            "nodes_csv": nodes_path,
            "edges_csv": edges_path,
            "unresolved_regions_csv": unresolved_regions_path,
            "region_membership_csv": region_membership_path,
            "node_counts_by_type_csv": node_counts_path,
            "edge_counts_by_type_csv": edge_counts_path,
            "phase2_graph_data_dictionary_md": docs_root / "phase2_graph_data_dictionary.md",
        },
    }


def _load_graph_snapshot_metadata(
    config: Config,
    *,
    graph_snapshot_id: str | None,
) -> Dict[str, Any]:
    if graph_snapshot_id:
        graph_root = config.graph_ukpn_path / f"snapshot={graph_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={graph_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={graph_snapshot_id}"
        return {
            "graph_snapshot_id": graph_snapshot_id,
            "graph_root": str(graph_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
        }

    latest_snapshot_path = config.graph_ukpn_path / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No Phase 2 latest snapshot metadata found. Run phase2_build_ukpn_graph.py first."
        )
    return _load_json(latest_snapshot_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
