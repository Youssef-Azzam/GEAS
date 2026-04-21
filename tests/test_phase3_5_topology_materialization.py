from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"


def _latest_phase3_5_metadata() -> dict:
    latest_path = IMPLEMENTATION_ROOT / "topology" / "phase3_5" / "latest_snapshot.json"
    assert latest_path.exists(), "Phase 3.5 latest snapshot pointer is missing."
    metadata = json.loads(latest_path.read_text(encoding="utf-8"))
    assert metadata["topology_snapshot_id"]
    assert metadata["bridge_snapshot_id"]
    return metadata


def _paths(metadata: dict) -> dict[str, Path]:
    return {
        "topology_root": Path(metadata["topology_root"]),
        "reports_root": Path(metadata["reports_root"]),
        "docs_root": Path(metadata["docs_root"]),
    }


def _load_phase3_5_tables() -> dict[str, pd.DataFrame]:
    metadata = _latest_phase3_5_metadata()
    paths = _paths(metadata)
    topology_root = paths["topology_root"]
    reports_root = paths["reports_root"]
    return {
        "metadata": pd.DataFrame([metadata]),
        "plan": pd.read_csv(topology_root / "region_topology_materialization_plan.csv"),
        "nodes": pd.read_parquet(topology_root / "materialized_feeder_nodes.parquet"),
        "lines": pd.read_parquet(topology_root / "materialized_feeder_lines.parquet"),
        "transformers": pd.read_parquet(topology_root / "materialized_feeder_transformers.parquet"),
        "placements": pd.read_csv(topology_root / "asset_to_materialized_bus_placements.csv"),
        "summary_by_region": pd.read_csv(topology_root / "materialized_topology_summary_by_region.csv"),
        "review_queue": pd.read_csv(topology_root / "materialized_topology_review_queue.csv"),
        "qa_report": pd.read_csv(reports_root / "phase3_5_topology_qa_report.csv"),
    }


def test_phase3_5_latest_snapshot_points_to_completed_topology() -> None:
    metadata = _latest_phase3_5_metadata()
    paths = _paths(metadata)
    for path in paths.values():
        assert path.exists()
    assert Path(metadata["topology_root"]).name == f"snapshot={metadata['topology_snapshot_id']}"
    assert metadata["truth_status"] == "surrogate_representative_topology"
    assert metadata["geometry_policy"] == "surrogate_display_embedding_not_observed_route"


def test_phase3_5_materializes_feeder_structure_and_assets() -> None:
    tables = _load_phase3_5_tables()
    assert len(tables["plan"]) >= 2000
    assert len(tables["nodes"]) > 100_000
    assert len(tables["lines"]) > 50_000
    assert len(tables["placements"]) > 20_000
    assert len(tables["summary_by_region"]) == len(tables["plan"])
    assert tables["placements"]["materialized_node_id"].astype(str).ne("").all()


def test_phase3_5_line_and_transformer_endpoints_resolve() -> None:
    tables = _load_phase3_5_tables()
    materialized_node_ids = set(tables["nodes"]["materialized_node_id"].astype(str))
    line_node_ids = set(tables["lines"]["from_materialized_node_id"].astype(str)).union(
        set(tables["lines"]["to_materialized_node_id"].astype(str))
    )
    assert line_node_ids.issubset(materialized_node_ids)
    if not tables["transformers"].empty:
        transformer_node_ids = set(tables["transformers"]["hv_materialized_node_id"].astype(str)).union(
            set(tables["transformers"]["lv_materialized_node_id"].astype(str))
        )
        assert transformer_node_ids.issubset(materialized_node_ids)


def test_phase3_5_critique_sensitive_semantics_are_explicit() -> None:
    tables = _load_phase3_5_tables()
    plan = tables["plan"]
    lines = tables["lines"]
    placements = tables["placements"]
    assert set(plan["truth_status"]) == {"surrogate_representative_topology"}
    assert set(plan["geometry_policy"]) == {"surrogate_display_embedding_not_observed_route"}
    assert set(lines["electrical_length_policy"]) == {"simbench_source_length_preserved_for_solver"}
    depot_split = placements[
        (placements["asset_type"] == "depot")
        & (placements["placement_mode"].isin(["split_node", "multi_node_composition"]))
    ]
    if not depot_split.empty:
        assert depot_split["review_required"].astype(str).str.lower().isin(["true", "1"]).all()
        assert depot_split["placement_truth_status"].str.contains("review").all()


def test_phase3_5_qa_report_and_docs_are_valid() -> None:
    metadata = _latest_phase3_5_metadata()
    paths = _paths(metadata)
    qa = pd.read_csv(paths["reports_root"] / "phase3_5_topology_qa_report.csv")
    status_statement = (paths["docs_root"] / "phase3_5_topology_status_statement.md").read_text(encoding="utf-8")
    data_dictionary = (paths["docs_root"] / "phase3_5_topology_data_dictionary.md").read_text(encoding="utf-8")
    assert set(qa["status"]) == {"pass"}
    assert "representative feeder topology" in status_statement.lower()
    assert "observed UKPN underground cable routes" in status_statement
    assert "`materialized_feeder_lines`" in data_dictionary
