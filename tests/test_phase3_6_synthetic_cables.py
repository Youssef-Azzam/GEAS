from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"


def _latest() -> dict:
    path = IMPLEMENTATION_ROOT / "topology" / "phase3_6" / "latest_snapshot.json"
    assert path.exists(), "Phase 3.6 latest snapshot pointer is missing."
    return json.loads(path.read_text(encoding="utf-8"))


def test_phase3_6_latest_snapshot_is_complete() -> None:
    meta = _latest()
    topology_root = Path(meta["topology_root"])
    assert topology_root.exists()
    required = [
        "synthetic_underground_buses.parquet",
        "synthetic_underground_cable_edges.parquet",
        "synthetic_transformer_links.parquet",
        "asset_to_synthetic_bus_placements.parquet",
        "cable_route_segments.parquet",
        "cable_route_review_queue.parquet",
        "gnn_node_features.parquet",
        "gnn_edge_index.parquet",
        "gnn_edge_features.parquet",
        "gnn_graph_manifest.parquet",
    ]
    for name in required:
        assert (topology_root / name).exists(), name
    assert meta["topology_source"] == "phase3_6_synthetic_underground_cables"
    assert meta["route_truth_status"] == "synthetic_not_observed_ukpn_cable"


def test_phase3_6_endpoints_assets_and_gnn_are_valid() -> None:
    topology_root = Path(_latest()["topology_root"])
    buses = pd.read_parquet(topology_root / "synthetic_underground_buses.parquet")
    cables = pd.read_parquet(topology_root / "synthetic_underground_cable_edges.parquet")
    assets = pd.read_parquet(topology_root / "asset_to_synthetic_bus_placements.parquet")
    gnn_nodes = pd.read_parquet(topology_root / "gnn_node_features.parquet")
    gnn_edges = pd.read_parquet(topology_root / "gnn_edge_index.parquet")

    bus_ids = set(buses["synthetic_bus_id"].astype(str))
    assert set(cables["from_synthetic_bus_id"].astype(str)).issubset(bus_ids)
    assert set(cables["to_synthetic_bus_id"].astype(str)).issubset(bus_ids)
    assert set(assets["synthetic_bus_id"].astype(str)).issubset(bus_ids)
    assert not assets.duplicated(["asset_type", "asset_id"]).any()
    assert set(cables["route_truth_status"]) == {"synthetic_not_observed_ukpn_cable"}
    assert cables[["r_total_ohm", "x_total_ohm", "thermal_rating_kva"]].notna().all().all()

    node_indices = set(pd.to_numeric(gnn_nodes["bus_index"], errors="coerce").dropna().astype(int))
    edge_indices = set(pd.to_numeric(gnn_edges["source_node_index"], errors="coerce").dropna().astype(int)).union(
        set(pd.to_numeric(gnn_edges["target_node_index"], errors="coerce").dropna().astype(int))
    )
    assert edge_indices.issubset(node_indices)
