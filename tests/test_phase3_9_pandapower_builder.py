from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.pandapower_builder import build_pandapower_networks
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_pandapower_builder_runs_voltage_safe_small_network(tmp_path: Path) -> None:
    bundle = _fixture_bundle(tmp_path, v_min_pu=0.90)

    results = build_pandapower_networks(
        bundle["config"],
        bundle["nodes"],
        bundle["edges"],
        bundle["demands"],
        bundle["candidates"],
        snapshot_dir=bundle["snapshot_dir"],
    )

    assert len(results) == 1
    assert bool(results.iloc[0]["converged"])
    assert bool(results.iloc[0]["qa_pass"])
    assert bool(results.iloc[0]["phase4_consumable"])
    assert results.iloc[0]["failure_reason"] == ""

    snapshot_dir = bundle["snapshot_dir"]
    assert (snapshot_dir / "base_powerflow_results.parquet").exists()
    assert (snapshot_dir / "topology_qa_report.json").exists()
    assert (snapshot_dir / "topology_qa_report.md").exists()
    assert list((snapshot_dir / "pandapower_nets").glob("*.p"))


def _fixture_bundle(tmp_path: Path, *, v_min_pu: float) -> dict[str, object]:
    root = tmp_path
    implementation_root = root / "implementation_root"
    snapshot_dir = implementation_root / "topology" / "phase3_9" / "snapshot=test-pp"
    snapshot_dir.mkdir(parents=True)
    latest_path = implementation_root / "topology" / "phase3_9" / "latest_snapshot.json"
    latest_path.write_text(
        json.dumps({"phase39_snapshot_id": "test-pp", "topology_root": str(snapshot_dir)}),
        encoding="utf-8",
    )
    tx_path = root / "tx.yaml"
    tx_path.write_text(
        """
transformers:
  - transformer_type_id: "tx_test"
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
    empty_catalogue = root / "empty.yaml"
    empty_catalogue.write_text("cables: []", encoding="utf-8")
    config_path = root / "phase3_9.yaml"
    config_path.write_text(
        f"""
pandapower:
  include_existing_public_ev_load: true
  existing_public_ev_load_fraction: 0.2
  include_existing_depot_load: true
  existing_depot_load_fraction: 0.5
  ext_grid_vm_pu: 1.0
  v_min_pu: {v_min_pu}
  v_max_pu: 1.10
  max_base_line_loading_percent: 100.0
  max_base_trafo_loading_percent: 100.0
  runpp_algorithm: "nr"
  max_iteration: 30
  tolerance_mva: 1.0e-8
  numba: false
  write_json: false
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
        required_inputs={},
        optional_inputs={},
        equipment_catalogues={
            "uk_lv_cable_catalogue": DatasetInput("uk_lv_cable_catalogue", empty_catalogue, "lv"),
            "uk_mv_cable_catalogue": DatasetInput("uk_mv_cable_catalogue", empty_catalogue, "mv"),
            "transformer_catalogue": DatasetInput("transformer_catalogue", tx_path, "tx"),
        },
        expected_outputs=list(SNAPSHOT_OUTPUT_CONTRACT),
    )
    nodes = gpd.GeoDataFrame(
        [
            _node("candidate-a:mv", "mv_anchor", 11.0, 0.0, 0.0),
            _node("candidate-a:lv", "lv_transformer_bus", 0.4, 0.0, 0.0),
            _node("candidate-a:root", "lv_feeder_bus", 0.4, 1.0, 0.0),
            _node("candidate-a:pcc", "service_pcc", 0.4, 50.0, 0.0, "demand-a"),
            _node("candidate-a:load", "load_bus", 0.4, 50.0, 0.0, "demand-a"),
        ],
        geometry=[Point(0, 0), Point(0, 0), Point(1, 0), Point(50, 0), Point(50, 0)],
        crs="EPSG:27700",
    )
    edges = gpd.GeoDataFrame(
        [
            _edge("edge-tx", "candidate-a:mv", "candidate-a:lv", "transformer", None, 11.0, 0.4, 0.0, pd.NA, "tx_test", pd.NA, "substation_transformer"),
            _edge("edge-switch", "candidate-a:lv", "candidate-a:root", "switch", 0.4, 0.4, 0.4, 0.0, pd.NA, pd.NA, pd.NA, "substation_lv_board"),
            _edge("edge-line", "candidate-a:root", "candidate-a:pcc", "line", 0.4, 0.4, 0.4, 0.05, "lv_test", pd.NA, 1.0, "underground"),
            _edge("edge-attach", "candidate-a:pcc", "candidate-a:load", "service", 0.4, 0.4, 0.4, 0.0, pd.NA, pd.NA, pd.NA, "load_attachment"),
        ],
        geometry=[
            LineString(),
            LineString([(0, 0), (1, 0)]),
            LineString([(1, 0), (50, 0)]),
            LineString([(50, 0), (50, 0)]),
        ],
        crs="EPSG:27700",
    )
    demands = gpd.GeoDataFrame(
        {
            "demand_point_id": ["demand-a"],
            "demand_type": ["residential_cluster"],
            "p_base_kw": [20.0],
            "q_base_kvar": [5.0],
            "p_ev_capacity_kw": [0.0],
            "q_ev_capacity_kvar": [0.0],
            "source_class": ["test_load"],
        },
        geometry=[Point(50, 0)],
        crs="EPSG:27700",
    )
    candidates = pd.DataFrame(
        {
            "topology_candidate_id": ["candidate-a"],
            "secondary_area_id": ["area-a"],
            "candidate_type": ["average_brownfield"],
        }
    )
    return {
        "config": config,
        "snapshot_dir": snapshot_dir,
        "nodes": nodes,
        "edges": edges,
        "demands": demands,
        "candidates": candidates,
    }


def _node(node_id: str, role: str, vn_kv: float, x: float, y: float, demand_id: str | None = None) -> dict[str, object]:
    return {
        "electrical_node_id": node_id,
        "secondary_area_id": "area-a",
        "topology_candidate_id": "candidate-a",
        "bus_role": role,
        "vn_kv": vn_kv,
        "x": x,
        "y": y,
        "source_class": "test_node",
        "truth_status": "test_truth",
        "linked_asset_id": None,
        "linked_demand_point_id": demand_id,
    }


def _edge(
    edge_id: str,
    from_node: str,
    to_node: str,
    element_type: str,
    vn_kv: float | None,
    from_vn: float,
    to_vn: float,
    length_km: float,
    cable_id: object,
    transformer_id: object,
    max_i_ka: object,
    installation_type: str,
) -> dict[str, object]:
    return {
        "electrical_edge_id": edge_id,
        "topology_candidate_id": "candidate-a",
        "secondary_area_id": "area-a",
        "from_node_id": from_node,
        "to_node_id": to_node,
        "element_type": element_type,
        "vn_kv": vn_kv,
        "from_vn_kv": from_vn,
        "to_vn_kv": to_vn,
        "length_km": length_km,
        "r_ohm_per_km": 0.1 if cable_id is not pd.NA else pd.NA,
        "x_ohm_per_km": 0.07 if cable_id is not pd.NA else pd.NA,
        "max_i_ka": max_i_ka,
        "transformer_type_id": transformer_id,
        "cable_type_id": cable_id,
        "installation_type": installation_type,
        "source_class": "test_edge",
        "route_truth_status": "test_route_truth",
        "electrical_truth_status": "test_electrical_truth",
        "candidate_type": "average_brownfield",
        "review_required": False,
        "review_reason": "",
        "required_current_ka": pd.NA,
    }
