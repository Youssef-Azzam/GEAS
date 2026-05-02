from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.demand_point_builder import build_lv_demand_points
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_build_lv_demand_points_contract(tmp_path: Path) -> None:
    root = tmp_path
    implementation_root = root / "implementation_root"
    snapshot_dir = implementation_root / "topology" / "phase3_9" / "snapshot=test-demand"
    snapshot_dir.mkdir(parents=True)
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    latest_path.write_text(
        json.dumps({"phase39_snapshot_id": "test-demand", "topology_root": str(snapshot_dir)}),
        encoding="utf-8",
    )

    poly_a = Polygon([(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)])
    poly_b = Polygon([(200, 0), (300, 0), (300, 100), (200, 100), (200, 0)])
    containers = gpd.GeoDataFrame(
        {
            "secondary_area_id": ["area-a", "area-b"],
            "secondary_site_id": ["site-a", "site-b"],
            "area_m2": [poly_a.area, poly_b.area],
            "secondary_site_x": [50.0, 250.0],
            "secondary_site_y": [50.0, 50.0],
            "customer_count": [80.0, pd.NA],
            "onan_kva_total": [500.0, pd.NA],
            "public_ev_count": [1, 0],
            "depot_count": [1, 0],
            "building_count": [2, 0],
            "uprn_count": [4, 0],
            "review_required": [False, True],
        },
        geometry=[poly_a, poly_b],
        crs="EPSG:27700",
    ).rename_geometry("area_geometry")

    public_ev_dir = root / "public_ev"
    public_ev_dir.mkdir()
    ev_lonlat = _to_lonlat(Point(10, 10))
    pd.DataFrame(
        {
            "station_id": ["ev-1"],
            "latitude": [ev_lonlat.y],
            "longitude": [ev_lonlat.x],
            "connectors_json": [json.dumps([{"power_kw": 22.0, "count": 1}])],
        }
    ).to_parquet(public_ev_dir / "part-00000.parquet")

    public_bridge = root / "public_bridge.parquet"
    pd.DataFrame(
        {
            "public_station_id": ["ev-1"],
            "estimated_public_ev_kw": [22.0],
            "confidence": [0.8],
        }
    ).to_parquet(public_bridge)

    graph_root = implementation_root / "graph" / "ukpn"
    graph_snapshot = graph_root / "snapshot=test-graph"
    graph_snapshot.mkdir(parents=True)
    (graph_root / "latest_snapshot.json").write_text(json.dumps({"graph_snapshot_id": "test-graph"}), encoding="utf-8")
    depot_lonlat = _to_lonlat(Point(20, 20))
    pd.DataFrame(
        {
            "node_id": ["depot-1"],
            "node_type": ["depot_anchor"],
            "latitude": [depot_lonlat.y],
            "longitude": [depot_lonlat.x],
            "capacity_kva": [100.0],
            "attributes_json": [json.dumps({"confidence": 0.9})],
        }
    ).to_parquet(graph_snapshot / "nodes.parquet")

    uprn_path = root / "uprn.parquet"
    uprn_points = gpd.GeoDataFrame(
        {"UPRN": ["1", "2", "3", "4"]},
        geometry=[Point(10, 10), Point(20, 20), Point(30, 30), Point(40, 40)],
        crs="EPSG:27700",
    )
    uprn_points.to_parquet(uprn_path)

    buildings_path = root / "buildings.parquet"
    gpd.GeoDataFrame(geometry=[poly_a], crs="EPSG:27700").to_parquet(buildings_path)

    roads_path = root / "roads.parquet"
    gpd.GeoDataFrame(geometry=[], crs="EPSG:27700").to_parquet(roads_path)

    catalogue = root / "catalogue.yaml"
    catalogue.write_text("items: []", encoding="utf-8")

    config_path = root / "phase3_9.yaml"
    config_path.write_text(
        """
demand_points:
  diversified_peak_kw_per_customer: 1.0
  fallback_transformer_utilisation: 0.5
  base_load_power_factor: 0.95
  ev_power_factor: 0.98
  depot_power_factor: 0.95
  default_public_ev_kw: 7.4
  target_customers_per_background_cluster: 2
  cluster_caps:
    small_max_uprn: 10
    medium_max_uprn: 100
    small_max_clusters: 3
    medium_max_clusters: 5
    dense_max_clusters: 10
""",
        encoding="utf-8",
    )

    config = Phase39Config(
        project_root=root,
        config_path=config_path,
        name="test",
        region_name="London",
        topology_source="phase3_9_ukpn_anchored_london_rnm_lite",
        implementation_root=implementation_root,
        snapshot_root=implementation_root / "topology" / "phase3_9",
        latest_snapshot_path=latest_path,
        required_inputs={
            "public_ev_stations": DatasetInput("public_ev_stations", public_ev_dir, "ev", kind="directory"),
            "phase3_public_station_bridge": DatasetInput("phase3_public_station_bridge", public_bridge, "bridge"),
            "phase2_graph_latest": DatasetInput("phase2_graph_latest", graph_root / "latest_snapshot.json", "graph"),
            "os_open_uprn_london": DatasetInput("os_open_uprn_london", uprn_path, "uprn"),
            "openmap_local_buildings_london": DatasetInput("openmap_local_buildings_london", buildings_path, "buildings"),
            "os_open_roads_london": DatasetInput("os_open_roads_london", roads_path, "roads"),
        },
        optional_inputs={},
        equipment_catalogues={
            "uk_lv_cable_catalogue": DatasetInput("uk_lv_cable_catalogue", catalogue, "lv"),
            "uk_mv_cable_catalogue": DatasetInput("uk_mv_cable_catalogue", catalogue, "mv"),
            "transformer_catalogue": DatasetInput("transformer_catalogue", catalogue, "tx"),
        },
        expected_outputs=list(SNAPSHOT_OUTPUT_CONTRACT),
    )

    demand = build_lv_demand_points(config, containers)

    assert len(demand) > 0
    assert demand["secondary_area_id"].notna().all()
    assert {"public_ev", "depot", "residential_cluster", "residual_area_load"}.issubset(
        set(demand["demand_type"])
    )
    assert demand[["p_base_kw", "q_base_kvar", "p_ev_capacity_kw", "q_ev_capacity_kvar"]].ge(0).all().all()
    assert demand["source_class"].notna().all()
    assert demand["truth_status"].notna().all()
    assert demand["assignment_method"].notna().all()

    report_path = snapshot_dir / "lv_demand_point_report.json"
    assert (snapshot_dir / "lv_demand_points.parquet").exists()
    assert report_path.exists()
    assert (snapshot_dir / "lv_demand_point_report.md").exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "counts_by_type" in report
    assert "top_20_high_ev_secondary_areas" in report
    assert "areas_with_residual_load_fallback" in report


def _to_lonlat(point: Point) -> Point:
    series = gpd.GeoSeries([point], crs="EPSG:27700").to_crs("EPSG:4326")
    return series.iloc[0]
