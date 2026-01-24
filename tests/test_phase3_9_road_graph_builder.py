from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.road_graph_builder import (
    ROUTE_TRUTH_STATUS,
    build_road_graph_for_area,
    compute_route_distance_matrix,
    export_road_graph_layers,
    snap_points_to_road_graph,
)
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_export_road_graph_layers_builds_five_area_pilot(tmp_path: Path) -> None:
    root = tmp_path
    implementation_root = root / "implementation_root"
    snapshot_dir = implementation_root / "topology" / "phase3_9" / "snapshot=test-road"
    snapshot_dir.mkdir(parents=True)
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    latest_path.write_text(
        json.dumps({"phase39_snapshot_id": "test-road", "topology_root": str(snapshot_dir)}),
        encoding="utf-8",
    )

    containers = _containers()
    demand_points = _demand_points(containers)
    roads = _roads()
    water = gpd.GeoDataFrame(
        {"water_id": ["water-1"]},
        geometry=[LineString([(50, -10), (50, 110)])],
        crs="EPSG:27700",
    )

    roads_path = root / "roads.parquet"
    water_path = root / "water.parquet"
    roads.to_parquet(roads_path)
    water.to_parquet(water_path)

    config_path = root / "phase3_9.yaml"
    config_path.write_text(
        """
road_graph:
  area_buffer_m: 25
  snap_review_threshold_m: 20
  pilot_area_limit: 5
  max_matrix_points_per_area: 10
  water_crossing_penalty_m: 100
  barrier_penalty_m: 200
  block_barrier_crossings: false
  node_rounding_dp: 3
""",
        encoding="utf-8",
    )
    catalogue = root / "catalogue.yaml"
    catalogue.write_text("items: []", encoding="utf-8")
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
            "os_open_roads_london": DatasetInput("os_open_roads_london", roads_path, "roads"),
        },
        optional_inputs={
            "openmap_local_surface_water_line": DatasetInput(
                "openmap_local_surface_water_line",
                water_path,
                "water",
                required=False,
            )
        },
        equipment_catalogues={
            "uk_lv_cable_catalogue": DatasetInput("uk_lv_cable_catalogue", catalogue, "lv"),
            "uk_mv_cable_catalogue": DatasetInput("uk_mv_cable_catalogue", catalogue, "mv"),
            "transformer_catalogue": DatasetInput("transformer_catalogue", catalogue, "tx"),
        },
        expected_outputs=list(SNAPSHOT_OUTPUT_CONTRACT),
    )

    graph = build_road_graph_for_area(containers.iloc[0], roads, config)
    assert graph.number_of_edges() > 0

    snaps = snap_points_to_road_graph(demand_points, graph, config)
    assert not snaps.empty
    assert (snaps["nearest_road_node_id"].notna() | snaps["review_required"]).all()

    matrix = compute_route_distance_matrix(containers.iloc[0], demand_points, graph, config)
    assert not matrix.empty
    assert matrix["route_distance_m"].ge(0).all()

    report = export_road_graph_layers(
        config,
        containers,
        demand_points,
        roads,
        snapshot_dir=snapshot_dir,
        max_areas=5,
    )
    assert report["area_count"] == 5

    edges = gpd.read_parquet(snapshot_dir / "road_graph_edges.parquet")
    nodes = gpd.read_parquet(snapshot_dir / "road_graph_nodes.parquet")
    exported_snaps = gpd.read_parquet(snapshot_dir / "road_snap_points.parquet")
    exported_matrix = pd.read_parquet(snapshot_dir / "route_distance_matrix.parquet")

    assert (snapshot_dir / "road_graph_report.json").exists()
    assert len(edges) > 0
    assert len(nodes) > 0
    assert len(exported_snaps) == len(demand_points)
    assert len(exported_matrix) > 0
    assert edges["length_m"].gt(0).all()
    assert edges["route_truth_status"].eq(ROUTE_TRUTH_STATUS).all()
    assert edges["source_class"].eq("os_open_roads_or_openmap_road_prior").all()
    assert edges["water_crossing_penalty"].max() > 0
    assert (exported_snaps["nearest_road_node_id"].notna() | exported_snaps["review_required"]).all()
    assert not any("voltage" in column.lower() for column in edges.columns)
    assert not any("voltage" in column.lower() for column in nodes.columns)


def _containers() -> gpd.GeoDataFrame:
    rows = []
    polygons = []
    for index in range(5):
        x0 = index * 500
        polygon = Polygon([(x0, 0), (x0 + 200, 0), (x0 + 200, 200), (x0, 200), (x0, 0)])
        rows.append(
            {
                "secondary_area_id": f"area-{index}",
                "secondary_site_id": f"site-{index}",
                "public_ev_count": 5 - index,
                "road_edge_count": 2,
            }
        )
        polygons.append(polygon)
    return gpd.GeoDataFrame(rows, geometry=polygons, crs="EPSG:27700").rename_geometry("area_geometry")


def _demand_points(containers: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    rows = []
    geometries = []
    for area in containers.itertuples(index=False):
        x0 = area.area_geometry.bounds[0]
        for point_index, point in enumerate([Point(x0 + 10, 10), Point(x0 + 90, 50), Point(x0 + 180, 180)]):
            rows.append(
                {
                    "demand_point_id": f"{area.secondary_area_id}:demand-{point_index}",
                    "secondary_area_id": area.secondary_area_id,
                    "p_base_kw": float(point_index + 1),
                    "p_ev_capacity_kw": 10.0 if point_index == 0 else 0.0,
                }
            )
            geometries.append(point)
    return gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:27700")


def _roads() -> gpd.GeoDataFrame:
    rows = []
    geometries = []
    for index in range(5):
        x0 = index * 500
        rows.extend(
            [
                {
                    "id": f"road-{index}-a",
                    "start_node": f"node-{index}-a",
                    "end_node": f"node-{index}-b",
                    "road_classification": "Local Road",
                    "length": 180.0,
                },
                {
                    "id": f"road-{index}-b",
                    "start_node": f"node-{index}-b",
                    "end_node": f"node-{index}-c",
                    "road_classification": "Local Road",
                    "length": 120.0,
                },
            ]
        )
        geometries.extend(
            [
                LineString([(x0, 50), (x0 + 180, 50)]),
                LineString([(x0 + 180, 50), (x0 + 180, 170)]),
            ]
        )
    return gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:27700")
