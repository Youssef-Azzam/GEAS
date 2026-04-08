from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"


def _latest() -> dict:
    path = IMPLEMENTATION_ROOT / "topology" / "phase3_8" / "latest_snapshot.json"
    assert path.exists(), "Phase 3.8 latest snapshot pointer is missing."
    return json.loads(path.read_text(encoding="utf-8"))


def test_phase3_8_latest_snapshot_and_qa() -> None:
    meta = _latest()
    topology_root = Path(meta["topology_root"])
    reports_root = Path(meta["reports_root"])
    assert topology_root.exists()
    assert meta["topology_source"] == "phase3_8_electrical_node_topology"
    assert "not_observed_ukpn_cable" in meta["route_truth_status"]

    qa = pd.read_csv(reports_root / "phase3_8_electrical_topology_qa_report.csv")
    assert set(qa["status"]) == {"pass"}


def test_phase3_8_edges_assets_and_service_connections_are_valid() -> None:
    topology_root = Path(_latest()["topology_root"])
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")
    assets = pd.read_parquet(topology_root / "asset_to_synthetic_bus_placements.parquet")
    services = pd.read_parquet(topology_root / "asset_service_connections.parquet")

    node_ids = set(nodes["synthetic_bus_id"].astype(str))
    edge_ids = set(edges["from_synthetic_bus_id"].astype(str)).union(set(edges["to_synthetic_bus_id"].astype(str)))
    asset_node_ids = set(assets["synthetic_bus_id"].astype(str))
    service_asset_ids = set(services["to_synthetic_bus_id"].astype(str))

    assert edge_ids.issubset(node_ids)
    assert asset_node_ids.issubset(node_ids)
    assert asset_node_ids.issubset(service_asset_ids)
    assert len(services) == len(assets)
    assert edges[["route_length_km", "r_total_ohm", "x_total_ohm", "thermal_rating_kva"]].notna().all().all()
    assert edges["route_truth_status"].astype(str).str.contains("not_observed_ukpn_cable", regex=False).all()


def test_phase3_8_collapses_road_vertices_but_keeps_pcc_assets() -> None:
    topology_root = Path(_latest()["topology_root"])
    nodes = pd.read_parquet(topology_root / "electrical_nodes.parquet")
    edges = pd.read_parquet(topology_root / "electrical_edges.parquet")

    assert "road_corridor_junction" not in set(nodes["bus_kind"].astype(str))
    assert "electrical_asset_pcc" in set(nodes["bus_kind"].astype(str))
    assert "electrical_service_connection" in set(edges["cable_role"].astype(str))
    assert {"compressed_electrical_feeder", "asset_service_connection"}.issubset(set(edges["edge_class"].astype(str)))


def test_phase3_8_gnn_index_is_valid() -> None:
    topology_root = Path(_latest()["topology_root"])
    nodes = pd.read_parquet(topology_root / "gnn_node_features.parquet")
    edge_index = pd.read_parquet(topology_root / "gnn_edge_index.parquet")
    edge_features = pd.read_parquet(topology_root / "gnn_edge_features.parquet")

    node_indices = set(pd.to_numeric(nodes["bus_index"], errors="coerce").dropna().astype(int))
    edge_indices = set(pd.to_numeric(edge_index["source_node_index"], errors="coerce").dropna().astype(int)).union(
        set(pd.to_numeric(edge_index["target_node_index"], errors="coerce").dropna().astype(int))
    )
    assert edge_indices.issubset(node_indices)
    assert len(edge_index) == len(edge_features)
