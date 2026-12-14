from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.feeder_clustering import build_feeder_clusters
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_build_feeder_clusters_assigns_selected_pilot_demand_deterministically(tmp_path: Path) -> None:
    root = tmp_path
    implementation_root = root / "implementation_root"
    snapshot_dir = implementation_root / "topology" / "phase3_9" / "snapshot=test-feeders"
    snapshot_dir.mkdir(parents=True)
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    latest_path.write_text(
        json.dumps({"phase39_snapshot_id": "test-feeders", "topology_root": str(snapshot_dir)}),
        encoding="utf-8",
    )

    containers = _containers()
    demand_points = _demand_points()
    routes = _route_matrix(demand_points)
    config = _config(root, implementation_root, latest_path)

    first = build_feeder_clusters(
        config,
        containers,
        demand_points,
        routes,
        snapshot_dir=snapshot_dir,
        selected_area_ids=["area-high-ev", "area-normal"],
    )
    second = build_feeder_clusters(
        config,
        containers,
        demand_points,
        routes,
        snapshot_dir=snapshot_dir,
        selected_area_ids=["area-high-ev", "area-normal"],
    )

    selected_points = demand_points[
        demand_points["secondary_area_id"].isin(["area-high-ev", "area-normal"])
    ]
    assert len(first) == len(selected_points)
    assert first["demand_point_id"].is_unique
    assert first["feeder_cluster_id"].notna().all()
    assert first["estimated_p_kw"].ge(0).all()
    assert first["estimated_q_kvar"].ge(0).all()

    high_ev = first[first["secondary_area_id"].eq("area-high-ev")]
    assert high_ev["feeder_index"].nunique() >= 3
    assert high_ev[high_ev["demand_type"].eq("public_ev")]["feeder_index"].nunique() > 1
    assert "road_distance_seeded_greedy_brownfield_load_balanced" in set(first["cluster_method"])

    comparable_columns = [
        "feeder_cluster_id",
        "secondary_area_id",
        "feeder_index",
        "demand_point_id",
        "assigned_order",
    ]
    pd.testing.assert_frame_equal(
        first[comparable_columns].sort_values("demand_point_id").reset_index(drop=True),
        second[comparable_columns].sort_values("demand_point_id").reset_index(drop=True),
    )

    report_path = snapshot_dir / "feeder_clustering_report.json"
    assert (snapshot_dir / "feeder_clusters.parquet").exists()
    assert report_path.exists()
    assert (snapshot_dir / "feeder_clustering_report.md").exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["area_count"] == 2
    assert report["random_seed"] == 123
    assert report["areas"][0]["feeders"]
    feeder_summary = pd.DataFrame(report["areas"][0]["feeders"])
    assert {"estimated_p_kw", "public_ev_count", "customer_proxy"}.issubset(feeder_summary.columns)


def _containers() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "secondary_area_id": ["area-high-ev", "area-normal"],
            "secondary_site_id": ["site-high-ev", "site-normal"],
            "customer_count": [80, 40],
            "public_ev_count": [12, 0],
            "area_m2": [40000.0, 40000.0],
        },
        geometry=[
            Polygon([(0, 0), (200, 0), (200, 200), (0, 200), (0, 0)]),
            Polygon([(500, 0), (700, 0), (700, 200), (500, 200), (500, 0)]),
        ],
        crs="EPSG:27700",
    ).rename_geometry("area_geometry")


def _demand_points() -> gpd.GeoDataFrame:
    rows = []
    geometries = []
    for index in range(12):
        x = 15 + (index % 4) * 45
        y = 15 + (index // 4) * 55
        rows.append(
            {
                "demand_point_id": f"ev-{index}",
                "secondary_area_id": "area-high-ev",
                "demand_type": "public_ev",
                "x": float(x),
                "y": float(y),
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
                "p_ev_capacity_kw": 22.0,
                "q_ev_capacity_kvar": 4.0,
                "estimated_customer_count": 0.0,
                "uprn_count": 0.0,
                "review_required": False,
                "review_reason": "",
            }
        )
        geometries.append(Point(x, y))
    for index in range(8):
        x = 20 + index * 20
        y = 180
        rows.append(
            {
                "demand_point_id": f"res-{index}",
                "secondary_area_id": "area-high-ev",
                "demand_type": "residential_cluster",
                "x": float(x),
                "y": float(y),
                "p_base_kw": 10.0,
                "q_base_kvar": 2.5,
                "p_ev_capacity_kw": 0.0,
                "q_ev_capacity_kvar": 0.0,
                "estimated_customer_count": 8.0,
                "uprn_count": 8.0,
                "review_required": False,
                "review_reason": "",
            }
        )
        geometries.append(Point(x, y))
    for index in range(5):
        x = 520 + index * 25
        y = 30 + index * 20
        rows.append(
            {
                "demand_point_id": f"normal-{index}",
                "secondary_area_id": "area-normal",
                "demand_type": "residential_cluster",
                "x": float(x),
                "y": float(y),
                "p_base_kw": 12.0,
                "q_base_kvar": 3.0,
                "p_ev_capacity_kw": 0.0,
                "q_ev_capacity_kvar": 0.0,
                "estimated_customer_count": 10.0,
                "uprn_count": 10.0,
                "review_required": False,
                "review_reason": "",
            }
        )
        geometries.append(Point(x, y))
    return gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:27700")


def _route_matrix(demand_points: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    for area_id, group in demand_points.groupby("secondary_area_id"):
        ids = group["demand_point_id"].tolist()
        points = group.set_index("demand_point_id")
        for from_id, to_id in combinations(ids, 2):
            distance = points.loc[from_id].geometry.distance(points.loc[to_id].geometry) * 1.2
            rows.append(
                {
                    "secondary_area_id": area_id,
                    "from_demand_point_id": from_id,
                    "to_demand_point_id": to_id,
                    "route_distance_m": distance,
                    "road_path_distance_m": distance,
                    "straight_line_distance_m": points.loc[from_id].geometry.distance(points.loc[to_id].geometry),
                    "route_method": "road_graph_shortest_path_with_snap_offsets",
                    "review_required": False,
                }
            )
    return pd.DataFrame(rows)


def _config(root: Path, implementation_root: Path, latest_path: Path) -> Phase39Config:
    config_path = root / "phase3_9.yaml"
    config_path.write_text(
        """
feeder_clustering:
  random_seed: 123
  pilot_area_limit: 5
  max_customers_per_feeder: 50
  max_feeder_kw: 120
  max_public_ev_points_per_feeder: 4
  spatial_spread_minimum: 1
  spatial_spread_feeder_distance_m: 250
  max_feeders_per_area: 8
  public_ev_baseline_coincidence: 0.35
  depot_baseline_coincidence: 0.5
  public_ev_weight_multiplier: 2.5
  depot_weight_multiplier: 3.0
  route_penalty: 1.1
  euclidean_fallback_penalty: 1.3
  uneven_load_tolerance: 0.35
  max_cluster_imbalance_threshold: 2.5
  balance_penalty_multiplier: 600
  brownfield_imperfection_factor: 0.05
""",
        encoding="utf-8",
    )
    return Phase39Config(
        project_root=root,
        config_path=config_path,
        name="test",
        region_name="London",
        topology_source="phase3_9_ukpn_anchored_london_rnm_lite",
        implementation_root=implementation_root,
        snapshot_root=implementation_root / "topology" / "phase3_9",
        latest_snapshot_path=latest_path,
        required_inputs={},
        optional_inputs={},
        equipment_catalogues={
            "uk_lv_cable_catalogue": DatasetInput("uk_lv_cable_catalogue", root / "lv.yaml", "lv"),
            "uk_mv_cable_catalogue": DatasetInput("uk_mv_cable_catalogue", root / "mv.yaml", "mv"),
            "transformer_catalogue": DatasetInput("transformer_catalogue", root / "tx.yaml", "tx"),
        },
        expected_outputs=list(SNAPSHOT_OUTPUT_CONTRACT),
    )
