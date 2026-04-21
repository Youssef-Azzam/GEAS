from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"


def _latest() -> dict:
    path = IMPLEMENTATION_ROOT / "topology" / "phase3_7" / "latest_snapshot.json"
    assert path.exists(), "Phase 3.7 latest snapshot pointer is missing."
    return json.loads(path.read_text(encoding="utf-8"))


def test_phase3_7_latest_snapshot_and_qa() -> None:
    meta = _latest()
    topology_root = Path(meta["topology_root"])
    reports_root = Path(meta["reports_root"])
    assert topology_root.exists()
    assert meta["topology_source"] == "phase3_7_road_constrained_synthetic_cables"
    assert meta["route_truth_status"] == "street_constrained_synthetic_not_observed_ukpn_cable"

    qa = pd.read_csv(reports_root / "phase3_7_road_constrained_cables_qa_report.csv")
    assert set(qa["status"]) == {"pass"}


def test_phase3_7_road_constrained_edges_are_valid() -> None:
    topology_root = Path(_latest()["topology_root"])
    buses = pd.read_parquet(topology_root / "road_constrained_buses.parquet")
    edges = pd.read_parquet(topology_root / "road_constrained_cable_edges.parquet")
    assets = pd.read_parquet(topology_root / "asset_to_road_bus_placements.parquet")
    scores = pd.read_parquet(topology_root / "topology_constructor_scores.parquet")

    bus_ids = set(buses["road_bus_id"].astype(str))
    edge_bus_ids = set(edges["from_road_bus_id"].astype(str)).union(set(edges["to_road_bus_id"].astype(str)))
    asset_bus_ids = set(assets["road_bus_id"].astype(str))
    assert edge_bus_ids.issubset(bus_ids)
    assert asset_bus_ids.issubset(bus_ids)
    assert edges["route_length_km"].gt(0).all()
    assert edges[["r_total_ohm", "x_total_ohm", "thermal_rating_kva"]].notna().all().all()
    assert "road_constrained_root_shortest_path_tree" in set(scores["constructor_name"])


def test_phase3_7_dashboard_visible_layer_excludes_stitches() -> None:
    topology_root = Path(_latest()["topology_root"])
    edges = pd.read_parquet(topology_root / "road_constrained_cable_edges.parquet")
    assert "synthetic_connectivity_stitch" not in set(edges["cable_role"].astype(str))
    road_edges = edges[edges["route_truth_status"].astype(str).str.contains("street_constrained", regex=False)]
    assert len(road_edges) > 0
    assert set(road_edges["routing_source"]) == {"os_open_roads_road_constrained_rnm_candidate"}
