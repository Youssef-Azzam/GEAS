"""Phase 3.9 UKPN-anchored London RNM-lite LV/MV completion scaffold.

This package intentionally starts as a non-destructive architecture layer. It
defines configuration, schema contracts, preflight checks, snapshot metadata,
and physics guardrails before the RNM-lite feeder synthesis algorithms are
implemented.
"""

from src.phase3_9.config import Phase39Config, load_phase39_config
from src.phase3_9.demand_point_builder import build_lv_demand_points
from src.phase3_9.equipment_catalogue import (
    choose_lv_cable,
    choose_transformer,
    compute_three_phase_current_ka,
    estimate_voltage_drop_pu,
)
from src.phase3_9.feeder_clustering import build_feeder_clusters
from src.phase3_9.lv_feeder_generator import build_lv_feeder_topologies
from src.phase3_9.pandapower_builder import build_pandapower_networks
from src.phase3_9.road_graph_builder import export_road_graph_layers
from src.phase3_9.run_phase3_9 import run_phase3_9_london_rnm_lite
from src.phase3_9.secondary_area_builder import build_secondary_area_containers
from src.phase3_9.topology_candidate_generator import build_topology_candidate_table
from src.phase3_9.voltage_taxonomy import classify_voltage, validate_line_voltage

PHASE_NAME = "phase3_9"
TOPOLOGY_SOURCE = "phase3_9_ukpn_anchored_london_rnm_lite"

__all__ = [
    "PHASE_NAME",
    "TOPOLOGY_SOURCE",
    "Phase39Config",
    "build_secondary_area_containers",
    "build_lv_demand_points",
    "build_feeder_clusters",
    "build_lv_feeder_topologies",
    "build_pandapower_networks",
    "build_topology_candidate_table",
    "choose_lv_cable",
    "choose_transformer",
    "classify_voltage",
    "compute_three_phase_current_ka",
    "estimate_voltage_drop_pu",
    "export_road_graph_layers",
    "load_phase39_config",
    "run_phase3_9_london_rnm_lite",
    "validate_line_voltage",
]
