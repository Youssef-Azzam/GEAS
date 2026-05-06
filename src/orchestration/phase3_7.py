"""Phase 3.7 orchestration for road-constrained representative feeder routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase3_7.road_constrained_cables import run_phase3_7_road_constrained_cables


DEFAULT_ROAD_GPKG = Path("data") / "Data" / "oproad_gb.gpkg"


def run_phase3_7(
    config: Config | None = None,
    *,
    road_gpkg_path: Path | str | None = None,
    topology36_snapshot_id: str | None = None,
    topology37_snapshot_id: str | None = None,
    max_regions: int | None = None,
    max_terminals_per_region: int = 0,
    road_buffer_m: float = 1800.0,
) -> Dict[str, Any]:
    """Execute the Phase 3.7 road-constrained cable reconstruction."""
    config = config or get_config()
    setup_logging(config)
    road_path = Path(road_gpkg_path) if road_gpkg_path else config.project_root / DEFAULT_ROAD_GPKG
    for path in [
        config.logs_path,
        config.implementation_root,
        config.implementation_root / "topology" / "phase3_7",
        config.implementation_reports_path,
        config.implementation_docs_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    return run_phase3_7_road_constrained_cables(
        project_root=config.project_root,
        implementation_root=config.implementation_root,
        road_gpkg_path=road_path,
        topology36_snapshot_id=topology36_snapshot_id,
        topology37_snapshot_id=topology37_snapshot_id,
        max_regions=max_regions,
        max_terminals_per_region=max_terminals_per_region,
        road_buffer_m=road_buffer_m,
    )


def load_phase3_7_summary(
    config: Config | None = None,
    *,
    topology37_snapshot_id: str | None = None,
) -> Dict[str, Any]:
    """Load Phase 3.7 outputs in a notebook-friendly form."""
    config = config or get_config()
    metadata = _load_topology_snapshot_metadata(config, topology37_snapshot_id=topology37_snapshot_id)
    topology_root = Path(metadata["topology_root"])
    reports_root = Path(metadata["reports_root"])
    docs_root = Path(metadata["docs_root"])
    return {
        "snapshot_metadata": metadata,
        "summary": _load_json(reports_root / "phase3_7_road_constrained_cables_summary.json"),
        "qa_report": pd.read_csv(reports_root / "phase3_7_road_constrained_cables_qa_report.csv"),
        "road_constrained_buses": pd.read_parquet(topology_root / "road_constrained_buses.parquet"),
        "road_constrained_cable_edges": pd.read_parquet(topology_root / "road_constrained_cable_edges.parquet"),
        "asset_to_road_bus_placements": pd.read_parquet(topology_root / "asset_to_road_bus_placements.parquet"),
        "topology_constructor_scores": pd.read_parquet(topology_root / "topology_constructor_scores.parquet"),
        "paths": {
            "topology_root": topology_root,
            "reports_root": reports_root,
            "docs_root": docs_root,
            "summary_json": reports_root / "phase3_7_road_constrained_cables_summary.json",
            "qa_report_csv": reports_root / "phase3_7_road_constrained_cables_qa_report.csv",
            "qa_report_md": reports_root / "phase3_7_road_constrained_cables_qa_report.md",
            "data_dictionary_md": docs_root / "phase3_7_road_constrained_cables_data_dictionary.md",
            "status_statement_md": docs_root / "phase3_7_road_constrained_cables_status_statement.md",
        },
    }


def _load_topology_snapshot_metadata(config: Config, *, topology37_snapshot_id: str | None) -> Dict[str, Any]:
    if topology37_snapshot_id:
        topology_root = config.implementation_root / "topology" / "phase3_7" / f"snapshot={topology37_snapshot_id}"
        reports_root = config.implementation_reports_path / f"snapshot={topology37_snapshot_id}"
        docs_root = config.implementation_docs_path / f"snapshot={topology37_snapshot_id}"
        summary = _load_json(reports_root / "phase3_7_road_constrained_cables_summary.json")
        return {
            "topology37_snapshot_id": topology37_snapshot_id,
            "topology_snapshot_id": topology37_snapshot_id,
            "topology36_snapshot_id": summary.get("topology36_snapshot_id", ""),
            "bridge_snapshot_id": summary.get("bridge_snapshot_id", ""),
            "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
            "topology_root": str(topology_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
            "topology_source": "phase3_7_road_constrained_synthetic_cables",
            "truth_status": summary.get("truth_status", ""),
            "route_truth_status": summary.get("route_truth_status", ""),
            "routing_source": summary.get("routing_source", ""),
        }
    latest_path = config.implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3.7 latest topology snapshot found. Run phase3_7_build_road_constrained_cables.py first.")
    return _load_json(latest_path)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
