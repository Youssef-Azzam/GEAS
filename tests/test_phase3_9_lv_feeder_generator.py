from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.lv_feeder_generator import build_lv_feeder_topologies
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_lv_feeder_generator_creates_voltage_safe_candidates(tmp_path: Path) -> None:
    root = tmp_path
    implementation_root = root / "implementation_root"
    snapshot_dir = implementation_root / "topology" / "phase3_9" / "snapshot=test-lv"
    snapshot_dir.mkdir(parents=True)
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    latest_path.write_text(
        json.dumps({"phase39_snapshot_id": "test-lv", "topology_root": str(snapshot_dir)}),
        encoding="utf-8",
    )
    equipment = _write_catalogues(root)
    config = _config(root, implementation_root, latest_path, equipment)
    containers = _containers()
    demand_points = _demand_points()
    feeder_clusters = _feeder_clusters(demand_points)
    route_matrix = _route_matrix(demand_points)

    candidates, nodes, edges = build_lv_feeder_topologies(
        config,
        containers,
        demand_points,
        feeder_clusters,
        route_matrix,
        snapshot_dir=snapshot_dir,
        selected_area_ids=["area-a"],
    )

    assert candidates["candidate_type"].nunique() >= 3
    assert len(candidates) >= 3
    assert {"average_brownfield", "efficient_short_route", "weak_grid_conservative"}.issubset(
        set(candidates["candidate_type"])
    )
    assert not nodes.empty
    assert not edges.empty

    line_like = edges[edges["element_type"].isin(["line", "service", "switch"])]
    assert line_like["from_vn_kv"].eq(0.4).all()
    assert line_like["to_vn_kv"].eq(0.4).all()
    assert line_like["vn_kv"].eq(0.4).all()

    transformers = edges[edges["element_type"].eq("transformer")]
    assert not transformers.empty
    assert transformers["from_vn_kv"].gt(transformers["to_vn_kv"]).all()
    assert transformers["transformer_type_id"].notna().all()

    assert edges[["source_class", "route_truth_status", "electrical_truth_status", "installation_type"]].notna().all().all()
    assert not (
        edges["element_type"].eq("line")
        & (edges["from_vn_kv"].ne(edges["to_vn_kv"]))
    ).any()

    ev_ids = set(demand_points[demand_points["demand_type"].eq("public_ev")]["demand_point_id"])
    load_bus_ev_ids = set(
        nodes[
            nodes["bus_role"].eq("load_bus")
            & nodes["linked_demand_point_id"].isin(ev_ids)
        ]["linked_demand_point_id"]
    )
    pcc_ev_ids = set(
        nodes[
            nodes["bus_role"].eq("service_pcc")
            & nodes["linked_demand_point_id"].isin(ev_ids)
        ]["linked_demand_point_id"]
    )
    assert ev_ids.issubset(load_bus_ev_ids)
    assert ev_ids.issubset(pcc_ev_ids)

    assert (snapshot_dir / "topology_candidates.parquet").exists()
    assert (snapshot_dir / "electrical_nodes.parquet").exists()
    assert (snapshot_dir / "electrical_edges.parquet").exists()
    assert (snapshot_dir / "topology_candidate_report.json").exists()
    assert (snapshot_dir / "topology_candidate_report.md").exists()


def _write_catalogues(root: Path) -> dict[str, Path]:
    lv = root / "lv.yaml"
    mv = root / "mv.yaml"
    tx = root / "tx.yaml"
    lv.write_text(
        """
cables:
  - cable_type_id: "lv_test_300_al"
    voltage_class: "LV"
    vn_kv: 0.4
    installation_type: "underground"
    conductor_material: "aluminium"
    cross_section_mm2: 300
    r_ohm_per_km: 0.1
    x_ohm_per_km: 0.07
    c_nf_per_km: null
    max_i_ka: 1.5
    allowed_loading_fraction: 0.8
    source: "test_assumption"
    caveat: "test only"
""",
        encoding="utf-8",
    )
    mv.write_text(
        """
cables:
  - cable_type_id: "mv_test_185_al"
    voltage_class: "MV"
    vn_kv: 11.0
    installation_type: "underground"
    conductor_material: "aluminium"
    cross_section_mm2: 185
    r_ohm_per_km: 0.164
    x_ohm_per_km: 0.095
    c_nf_per_km: null
    max_i_ka: 0.36
    allowed_loading_fraction: 0.8
    source: "test_assumption"
    caveat: "test only"
""",
        encoding="utf-8",
    )
    tx.write_text(
        """
transformers:
  - transformer_type_id: "tx_test_11_0p4_1mva"
    sn_mva: 1.0
    vn_hv_kv: 11.0
    vn_lv_kv: 0.4
    vk_percent: 5.0
    vkr_percent: 1.0
    pfe_kw: 1.0
    i0_percent: 1.0
    source: "test_assumption"
    caveat: "test only"
""",
        encoding="utf-8",
    )
    return {"lv": lv, "mv": mv, "tx": tx}


def _config(
    root: Path,
    implementation_root: Path,
    latest_path: Path,
    equipment: dict[str, Path],
) -> Phase39Config:
    config_path = root / "phase3_9.yaml"
    config_path.write_text(
        """
lv_feeder_generator:
  voltage_drop_limit_pu: 0.08
  service_length_km: 0.005
  transformer_root_offset_m: 1.0
  minimum_line_length_km: 0.001
  large_public_ev_mv_threshold_kw: 1000
  default_mv_kv: 11.0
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
            "uk_lv_cable_catalogue": DatasetInput("uk_lv_cable_catalogue", equipment["lv"], "lv"),
            "uk_mv_cable_catalogue": DatasetInput("uk_mv_cable_catalogue", equipment["mv"], "mv"),
            "transformer_catalogue": DatasetInput("transformer_catalogue", equipment["tx"], "tx"),
        },
        expected_outputs=list(SNAPSHOT_OUTPUT_CONTRACT),
    )


def _containers() -> gpd.GeoDataFrame:
    polygon = Polygon([(0, 0), (200, 0), (200, 200), (0, 200), (0, 0)])
    return gpd.GeoDataFrame(
        {
            "secondary_area_id": ["area-a"],
            "secondary_site_id": ["site-a"],
            "secondary_site_x": [100.0],
            "secondary_site_y": [100.0],
            "onan_kva_total": [1000.0],
        },
        geometry=[polygon],
        crs="EPSG:27700",
    ).rename_geometry("area_geometry")


def _demand_points() -> gpd.GeoDataFrame:
    rows = []
    geometries = []
    for index, point in enumerate([Point(20, 20), Point(80, 40), Point(130, 120), Point(180, 180)]):
        demand_type = "public_ev" if index in {0, 2} else "residential_cluster"
        rows.append(
            {
                "demand_point_id": f"demand-{index}",
                "secondary_area_id": "area-a",
                "demand_type": demand_type,
                "x": point.x,
                "y": point.y,
                "p_base_kw": 8.0 if demand_type != "public_ev" else 0.0,
                "q_base_kvar": 2.0 if demand_type != "public_ev" else 0.0,
                "p_ev_capacity_kw": 22.0 if demand_type == "public_ev" else 0.0,
                "q_ev_capacity_kvar": 4.0 if demand_type == "public_ev" else 0.0,
                "estimated_customer_count": 6.0,
                "uprn_count": 6.0,
            }
        )
        geometries.append(point)
    return gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:27700")


def _feeder_clusters(demand_points: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    for order, row in enumerate(demand_points.itertuples(index=False)):
        estimated_p = float(row.p_base_kw) + float(row.p_ev_capacity_kw) * 0.35
        estimated_q = float(row.q_base_kvar) + float(row.q_ev_capacity_kvar) * 0.35
        rows.append(
            {
                "feeder_cluster_id": f"cluster-{order % 2}",
                "secondary_area_id": "area-a",
                "feeder_index": order % 2,
                "demand_point_id": row.demand_point_id,
                "demand_type": row.demand_type,
                "cluster_method": "test",
                "cluster_weight": estimated_p,
                "estimated_p_kw": estimated_p,
                "estimated_q_kvar": estimated_q,
                "assigned_order": order,
                "review_required": False,
                "review_reason": "",
                "customer_proxy": 6.0,
            }
        )
    return pd.DataFrame(rows)


def _route_matrix(demand_points: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    points = demand_points.set_index("demand_point_id")
    ids = demand_points["demand_point_id"].tolist()
    for from_id, to_id in combinations(ids, 2):
        distance = points.loc[from_id].geometry.distance(points.loc[to_id].geometry) * 1.2
        rows.append(
            {
                "secondary_area_id": "area-a",
                "from_demand_point_id": from_id,
                "to_demand_point_id": to_id,
                "route_distance_m": distance,
            }
        )
    return pd.DataFrame(rows)
