from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import LineString, Point

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation_root.topology.phase3_9.pylovo_backbone_uprn_simbench_builder import (
    BuilderConfig,
    build_road_routed_backbone,
    cluster_premises_to_service_terminals,
    _prepare_service_terminals,
)
from implementation_root.topology.phase3_9.pylovo_backbone_uprn_simbench_qa import compute_topology_qa


def _nodes(rows):
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:27700")


def _edges(rows):
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:27700")


def test_star_topology_detection_catches_unique_root_supports():
    nodes = [
        {"electrical_node_id": "root", "node_type": "transformer", "bus_role": "lv_transformer_bus", "customer_count_proxy": 0, "uprn_count_proxy": 0, "building_count_proxy": 0, "geometry": Point(0, 0)},
    ]
    edges = []
    for idx in range(4):
        support = f"s{idx}"
        terminal = f"t{idx}"
        nodes.extend(
            [
                {"electrical_node_id": support, "node_type": "feeder_support", "bus_role": "lv_branch_bus", "customer_count_proxy": 0, "uprn_count_proxy": 0, "building_count_proxy": 0, "geometry": Point(idx + 1, 0)},
                {"electrical_node_id": terminal, "node_type": "service_terminal", "bus_role": "aggregated_service_terminal", "customer_count_proxy": 20, "uprn_count_proxy": 20, "building_count_proxy": 0, "geometry": Point(idx + 1, 1)},
            ]
        )
        edges.extend(
            [
                {"from_node_id": "root", "to_node_id": support, "edge_type": "lv_backbone_road_segment", "length_m": 10.0, "geometry": LineString([(0, 0), (idx + 1, 0)])},
                {"from_node_id": support, "to_node_id": terminal, "edge_type": "service_lateral", "length_m": 20.0, "geometry": LineString([(idx + 1, 0), (idx + 1, 1)])},
            ]
        )
    qa = compute_topology_qa(_nodes(nodes), _edges(edges))
    assert qa["root_to_unique_terminal_support_ratio"] == 1.0
    assert qa["topology_hard"] is True


def test_service_lateral_length_gate_marks_visual_hard():
    nodes = _nodes(
        [
            {"electrical_node_id": "root", "node_type": "transformer", "bus_role": "lv_transformer_bus", "customer_count_proxy": 0, "uprn_count_proxy": 0, "building_count_proxy": 0, "geometry": Point(0, 0)},
            {"electrical_node_id": "b1", "node_type": "backbone_node", "bus_role": "lv_backbone_bus", "customer_count_proxy": 0, "uprn_count_proxy": 0, "building_count_proxy": 0, "geometry": Point(100, 0)},
            {"electrical_node_id": "t1", "node_type": "service_terminal", "bus_role": "aggregated_service_terminal", "customer_count_proxy": 20, "uprn_count_proxy": 20, "building_count_proxy": 0, "geometry": Point(100, 200)},
        ]
    )
    edges = _edges(
        [
            {"from_node_id": "root", "to_node_id": "b1", "edge_type": "lv_backbone_road_segment", "length_m": 100.0, "geometry": LineString([(0, 0), (100, 0)])},
            {"from_node_id": "b1", "to_node_id": "t1", "edge_type": "service_lateral", "length_m": 200.0, "geometry": LineString([(100, 0), (100, 200)])},
        ]
    )
    qa = compute_topology_qa(nodes, edges)
    assert qa["max_service_lateral_length_m"] == 200.0
    assert qa["visual_hard"] is True


def test_prepare_service_terminals_reconstructs_missing_terminal_weight():
    terminals = gpd.GeoDataFrame(
        [
            {
                "cluster": 0,
                "service_terminal_id": "service_terminal:000",
                "customer_count_proxy": 20,
                "uprn_count_proxy": 20,
                "building_count_proxy": 0,
                "geometry": Point(0, 0),
            },
            {
                "cluster": 1,
                "service_terminal_id": "service_terminal:001",
                "customer_count_proxy": 10,
                "uprn_count_proxy": 0,
                "building_count_proxy": 5,
                "geometry": Point(10, 0),
            },
        ],
        geometry="geometry",
        crs="EPSG:27700",
    )
    prepared = _prepare_service_terminals(
        "phase3_9_secondary_area:LPN-TEST",
        pd.Series({"secondary_area_id": "phase3_9_secondary_area:LPN-TEST", "customer_count": 100}),
        terminals,
        nx.Graph(),
        [(0.0, 0.0), (10.0, 0.0)],
        BuilderConfig(area_count=100, snapshot_suffix="schema_test"),
    )
    assert "terminal_weight" in prepared.columns
    assert prepared["terminal_weight"].min() > 0
    assert round(float(prepared["p_base_kw"].sum()), 6) == 60.0


def test_small_customer_area_is_not_forced_into_three_terminals():
    uprns = gpd.GeoDataFrame(
        [{"geometry": Point(float(idx), 0.0)} for idx in range(24)],
        geometry="geometry",
        crs="EPSG:27700",
    )
    terminals = cluster_premises_to_service_terminals(
        uprns,
        gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:27700"),
        customer_count_proxy=24,
        config=BuilderConfig(),
    )
    assert len(terminals) == 1
    assert int(terminals["customer_count_proxy"].sum()) == 24


def test_prepare_service_terminals_caps_production_base_to_transformer_capacity():
    terminals = gpd.GeoDataFrame(
        [
            {
                "cluster": 0,
                "service_terminal_id": "service_terminal:000",
                "customer_count_proxy": 500,
                "terminal_weight": 1.0,
                "geometry": Point(0, 0),
            },
            {
                "cluster": 1,
                "service_terminal_id": "service_terminal:001",
                "customer_count_proxy": 500,
                "terminal_weight": 1.0,
                "geometry": Point(10, 0),
            },
        ],
        geometry="geometry",
        crs="EPSG:27700",
    )
    prepared = _prepare_service_terminals(
        "phase3_9_secondary_area:LPN-CAP",
        pd.Series({"secondary_area_id": "phase3_9_secondary_area:LPN-CAP", "customer_count": 1000, "onan_kva_total": 500.0}),
        terminals,
        nx.Graph(),
        [(0.0, 0.0), (10.0, 0.0)],
        BuilderConfig(area_count=100, snapshot_suffix="cap_test"),
    )
    assert round(float(prepared["p_base_kw"].sum()), 6) == 403.75
    assert prepared["base_load_capped_to_transformer"].all()
    assert round(float(prepared["effective_production_admd_kw_per_customer"].iloc[0]), 6) == 0.40375


def test_small_low_density_topology_is_warning_not_hard_failure():
    nodes = _nodes(
        [
            {"electrical_node_id": "root", "node_type": "transformer", "bus_role": "lv_transformer_bus", "customer_count_proxy": 0, "uprn_count_proxy": 0, "building_count_proxy": 0, "geometry": Point(0, 0)},
            {"electrical_node_id": "t1", "node_type": "service_terminal", "bus_role": "aggregated_service_terminal", "customer_count_proxy": 5, "uprn_count_proxy": 5, "building_count_proxy": 0, "geometry": Point(5, 0)},
        ]
    )
    edges = _edges(
        [
            {"from_node_id": "root", "to_node_id": "t1", "edge_type": "service_lateral", "length_m": 5.0, "geometry": LineString([(0, 0), (5, 0)])},
        ]
    )
    qa = compute_topology_qa(nodes, edges)
    assert qa["density_hard"] is False
    assert qa["topology_hard"] is False
    assert qa["visual_warning"] is True


def test_backbone_retains_root_when_terminal_snaps_to_root():
    graph = nx.Graph()
    root = (0.0, 0.0)
    graph.add_node(root, geometry=Point(root))
    backbone, root_node, terminal_nodes, meta = build_road_routed_backbone(
        Point(root),
        [Point(root)],
        graph,
    )
    assert root_node == root
    assert terminal_nodes == [root]
    assert root_node in backbone.nodes
    assert meta["connected_terminal_count"] == 1
