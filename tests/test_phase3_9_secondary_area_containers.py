from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point, Polygon, mapping

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.secondary_area_builder import build_secondary_area_containers
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_build_secondary_area_containers_writes_contract_outputs(tmp_path: Path) -> None:
    root = tmp_path
    implementation_root = root / "implementation_root"
    snapshot_dir = implementation_root / "topology" / "phase3_9" / "snapshot=test-secondary"
    snapshot_dir.mkdir(parents=True)
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    latest_path.write_text(
        json.dumps(
            {
                "phase39_snapshot_id": "test-secondary",
                "topology_root": str(snapshot_dir),
            }
        ),
        encoding="utf-8",
    )

    lonlat_poly = Polygon(
        [
            (-0.105, 51.505),
            (-0.095, 51.505),
            (-0.095, 51.515),
            (-0.105, 51.515),
            (-0.105, 51.505),
        ]
    )
    bng_poly = gpd.GeoSeries([lonlat_poly], crs="EPSG:4326").to_crs("EPSG:27700").iloc[0]
    london_boundary = root / "boundary.parquet"
    gpd.GeoDataFrame({"name": ["test"]}, geometry=[bng_poly], crs="EPSG:27700").to_parquet(london_boundary)

    areas_dir = root / "areas"
    areas_dir.mkdir()
    pd.DataFrame(
        {
            "DNO": ["LPN"],
            "sitefunctionallocation": ["LPN-SITE-1"],
            "ONANRating": ["500"],
            "CustomerCount": ["120"],
            "utilisation band": ["Amber"],
            "demand_headroom": ["40-60%"],
            "source": ["Modelled"],
            "Geo Shape": [json.dumps(mapping(lonlat_poly))],
        }
    ).to_parquet(areas_dir / "part-00000.parquet")

    sites_dir = root / "sites"
    sites_dir.mkdir()
    pd.DataFrame(
        {
            "functionallocation": ["LPN-SITE-1"],
            "DNO": ["LPN"],
            "primaryfeederfunctionallocation": ["LPN-PRIMARY-1"],
            "Latitude": ["51.510"],
            "Longitude": ["-0.100"],
            "onanrating": ["500"],
            "CustomerCount": ["120"],
            "Utilisation Band": ["Amber"],
        }
    ).to_parquet(sites_dir / "part-00000.parquet")

    transformers_dir = root / "transformers"
    transformers_dir.mkdir()
    pd.DataFrame(
        {
            "Secondary Site Functional Location": ["LPN-SITE-1"],
            "Transformer Functional Location": ["LPN-TX-1"],
            "Onan Rating (kVA)": ["500"],
            "DNO": ["LPN"],
        }
    ).to_parquet(transformers_dir / "part-00000.parquet")

    public_ev_dir = root / "public_ev"
    public_ev_dir.mkdir()
    pd.DataFrame(
        {
            "station_id": ["EV-1"],
            "latitude": [51.510],
            "longitude": [-0.100],
        }
    ).to_parquet(public_ev_dir / "part-00000.parquet")

    graph_root = implementation_root / "graph" / "ukpn"
    graph_snapshot = graph_root / "snapshot=test-graph"
    graph_snapshot.mkdir(parents=True)
    (graph_root / "latest_snapshot.json").write_text(
        json.dumps({"graph_snapshot_id": "test-graph"}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "node_id": ["DEPOT-1"],
            "node_type": ["depot_anchor"],
            "latitude": [51.510],
            "longitude": [-0.100],
        }
    ).to_parquet(graph_snapshot / "nodes.parquet")

    buildings = root / "buildings.parquet"
    uprn = root / "uprn.parquet"
    roads = root / "roads.parquet"
    water = root / "water.parquet"
    gpd.GeoDataFrame(geometry=[bng_poly], crs="EPSG:27700").to_parquet(buildings)
    gpd.GeoDataFrame(geometry=[gpd.GeoSeries([Point(-0.100, 51.510)], crs="EPSG:4326").to_crs("EPSG:27700").iloc[0]], crs="EPSG:27700").to_parquet(uprn)
    gpd.GeoDataFrame(geometry=[LineString(list(bng_poly.exterior.coords)[:2])], crs="EPSG:27700").to_parquet(roads)
    gpd.GeoDataFrame(geometry=[bng_poly], crs="EPSG:27700").to_parquet(water)

    catalogue = root / "catalogue.yaml"
    catalogue.write_text("items: []", encoding="utf-8")

    config = Phase39Config(
        project_root=root,
        config_path=root / "phase3_9.yaml",
        name="test",
        region_name="London",
        topology_source="phase3_9_ukpn_anchored_london_rnm_lite",
        implementation_root=implementation_root,
        snapshot_root=implementation_root / "topology" / "phase3_9",
        latest_snapshot_path=latest_path,
        required_inputs={
            "london_boundary": DatasetInput("london_boundary", london_boundary, "boundary"),
            "os_open_roads_london": DatasetInput("os_open_roads_london", roads, "roads"),
            "os_open_uprn_london": DatasetInput("os_open_uprn_london", uprn, "uprn"),
            "openmap_local_buildings_london": DatasetInput("openmap_local_buildings_london", buildings, "buildings"),
            "ukpn_secondary_sites": DatasetInput("ukpn_secondary_sites", sites_dir, "sites", kind="directory"),
            "ukpn_secondary_transformers": DatasetInput("ukpn_secondary_transformers", transformers_dir, "transformers", kind="directory"),
            "ukpn_secondary_postcode_areas": DatasetInput("ukpn_secondary_postcode_areas", areas_dir, "areas", kind="directory"),
            "public_ev_stations": DatasetInput("public_ev_stations", public_ev_dir, "ev", kind="directory"),
            "phase2_graph_latest": DatasetInput("phase2_graph_latest", graph_root / "latest_snapshot.json", "graph"),
        },
        optional_inputs={
            "openmap_local_surface_water_area": DatasetInput(
                "openmap_local_surface_water_area",
                water,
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

    containers = build_secondary_area_containers(config, implementation_root)

    assert len(containers) >= 1
    assert containers["secondary_area_id"].notna().all()
    assert containers.geometry.notna().all()
    assert containers["source_class"].notna().all()
    assert containers["truth_status"].notna().all()
    for column in ["building_count", "uprn_count", "public_ev_count", "depot_count", "road_edge_count"]:
        assert containers[column].ge(0).all()
        method_column = f"{column}_assignment_method"
        assert method_column in containers.columns
        assert containers.loc[containers[column].gt(0), method_column].notna().all()

    assert (snapshot_dir / "secondary_area_containers.parquet").exists()
    report_json = snapshot_dir / "secondary_area_container_report.json"
    report_md = snapshot_dir / "secondary_area_container_report.md"
    assert report_json.exists()
    assert report_md.exists()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert "top_20_by_public_ev_count" in report
    assert "top_20_by_missing_transformer_rating" in report
    assert "EV-1" not in report_md.read_text(encoding="utf-8")
