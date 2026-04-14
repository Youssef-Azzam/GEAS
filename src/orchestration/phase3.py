"""Phase 3 orchestration for rebuilt bridge and regional completion outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase3.bridge_completion import run_phase3_bridge_completion


def run_phase3(
    config: Config | None = None,
    *,
    graph_snapshot_id: str | None = None,
    canonical_snapshot_id: str | None = None,
    bridge_snapshot_id: str | None = None,
    depot_mapping_path: Path | None = None,
) -> Dict[str, Any]:
    """Execute the rebuilt graph-first Phase 3 bridge workflow."""
    config = config or get_config()
    setup_logging(config)
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "bridge" / "phase3",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase3_bridge_completion(
        implementation_root=config.implementation_root,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        bridge_snapshot_id=bridge_snapshot_id,
        depot_mapping_path=depot_mapping_path or config.project_root / "bridge" / "depot_to_ukpn_final_v2.csv",
    )


def load_phase3_summary(
    config: Config | None = None,
    *,
    bridge_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load rebuilt Phase 3 outputs in a notebook-friendly form."""
    config = config or get_config()
    snapshot_metadata = _load_bridge_snapshot_metadata(config, bridge_snapshot_id=bridge_snapshot_id)
    bridge_snapshot_id = str(snapshot_metadata["bridge_snapshot_id"])
    bridge_root = Path(snapshot_metadata["bridge_root"])
    reports_root = Path(snapshot_metadata["reports_root"])
    docs_root = Path(snapshot_metadata["docs_root"])

    summary_path = reports_root / "phase3_bridge_summary.json"
    qa_path = reports_root / "phase3_bridge_qa_report.csv"
    return {
        "snapshot_metadata": snapshot_metadata,
        "summary": _load_json(summary_path),
        "phase3_bridge_qa_report": pd.read_csv(qa_path),
        "paths": {
            "bridge_root": bridge_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": summary_path,
            "qa_report_csv": qa_path,
            "qa_report_md": reports_root / "phase3_bridge_qa_report.md",
            "data_dictionary_md": docs_root / "phase3_bridge_data_dictionary.md",
            "depot_to_ukpn_final_csv": bridge_root / "depot_to_ukpn_final.csv",
            "public_station_to_ukpn_final_csv": bridge_root / "public_station_to_ukpn_final.csv",
            "ukpn_region_to_simbench_final_csv": bridge_root / "ukpn_region_to_simbench_final.csv",
            "asset_node_placements_csv": bridge_root / "asset_node_placements.csv",
            "completed_region_references_csv": bridge_root / "completed_region_references.csv",
        },
    }


def _load_bridge_snapshot_metadata(
    config: Config,
    *,
    bridge_snapshot_id: str | None,
) -> Dict[str, Any]:
    if bridge_snapshot_id:
        bridge_root = config.implementation_root / "bridge" / "phase3" / f"snapshot={bridge_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={bridge_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={bridge_snapshot_id}"
        latest_graph_path = config.graph_ukpn_path / "latest_snapshot.json"
        graph_snapshot_id = ""
        canonical_snapshot_id = ""
        if latest_graph_path.exists():
            latest_graph = _load_json(latest_graph_path)
            graph_snapshot_id = str(latest_graph.get("graph_snapshot_id", ""))
            canonical_snapshot_id = str(latest_graph.get("canonical_snapshot_id", ""))
        return {
            "bridge_snapshot_id": bridge_snapshot_id,
            "graph_snapshot_id": graph_snapshot_id,
            "canonical_snapshot_id": canonical_snapshot_id,
            "bridge_root": str(bridge_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
        }

    latest_snapshot_path = config.implementation_root / "bridge" / "phase3" / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No rebuilt Phase 3 latest snapshot metadata found. Run phase3_build_bridges.py first."
        )
    return _load_json(latest_snapshot_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
