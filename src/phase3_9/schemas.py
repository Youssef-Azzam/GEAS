"""Schema contracts for Phase 3.9 candidate topology artifacts."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import ClassVar


SOURCE_CLASS_REQUIRED = "source_class"
ROUTE_TRUTH_STATUS_REQUIRED = "route_truth_status"
LOW_VOLTAGE_KV = 0.4
MEDIUM_VOLTAGE_KV = 11.0


@dataclass(frozen=True)
class SchemaMixin:
    """Common helper for dataclass schema contracts."""

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return tuple(field.name for field in fields(cls) if field.init)


@dataclass(frozen=True)
class SecondaryAreaContainer(SchemaMixin):
    """UKPN secondary supply container anchored to real secondary-site evidence."""

    REQUIRED_FIELDS: ClassVar[tuple[str, ...]]

    secondary_area_id: str
    source_secondary_site_id: str
    source_transformer_id: str | None
    boundary_geometry_wkb: bytes | None
    nominal_lv_kv: float = LOW_VOLTAGE_KV
    nominal_mv_kv: float = MEDIUM_VOLTAGE_KV
    source_class: str = "ukpn_observed_anchor"
    route_truth_status: str = "not_routed"


@dataclass(frozen=True)
class LVDemandPoint(SchemaMixin):
    """Pseudo-property/load point derived from OS UPRN/building priors."""

    demand_point_id: str
    secondary_area_id: str
    uprn: str | None
    x: float
    y: float
    estimated_peak_kw: float | None
    source_class: str = "os_uprn_building_prior"
    route_truth_status: str = "not_routed"


@dataclass(frozen=True)
class RoadGraphNode(SchemaMixin):
    """Road/prior graph node used for candidate cable-route construction."""

    road_node_id: str
    x: float
    y: float
    source_layer: str
    source_class: str = "os_open_roads_or_openmap_road_prior"
    route_truth_status: str = "observed_road_corridor_not_cable"


@dataclass(frozen=True)
class RoadGraphEdge(SchemaMixin):
    """Road/prior graph edge used as a routing cost surface."""

    road_edge_id: str
    from_road_node_id: str
    to_road_node_id: str
    length_m: float
    source_layer: str
    source_class: str = "os_open_roads_or_openmap_road_prior"
    route_truth_status: str = "observed_road_corridor_not_cable"


@dataclass(frozen=True)
class FeederCluster(SchemaMixin):
    """Candidate LV feeder cluster around a UKPN secondary transformer."""

    feeder_cluster_id: str
    secondary_area_id: str
    feeder_index: int
    demand_point_id: str
    demand_type: str
    cluster_method: str
    cluster_weight: float
    estimated_p_kw: float
    estimated_q_kvar: float
    assigned_order: int
    review_required: bool
    review_reason: str
    source_class: str = "phase3_9_generated_cluster"
    route_truth_status: str = "synthetic_brownfield_like_feeder_group_not_observed_cable_truth"


@dataclass(frozen=True)
class ElectricalNode(SchemaMixin):
    """Electrical bus/node contract with explicit nominal-voltage semantics."""

    electrical_node_id: str
    secondary_area_id: str | None
    node_kind: str
    nominal_voltage_kv: float
    x: float | None
    y: float | None
    source_class: str
    route_truth_status: str = "not_routed"


@dataclass(frozen=True)
class ElectricalEdge(SchemaMixin):
    """Electrical edge contract with Phase 3.9 provenance and voltage fields."""

    electrical_edge_id: str
    from_electrical_node_id: str
    to_electrical_node_id: str
    edge_kind: str
    from_nominal_voltage_kv: float
    to_nominal_voltage_kv: float
    length_m: float | None
    source_class: str
    route_truth_status: str
    equipment_id: str | None = None


@dataclass(frozen=True)
class TopologyCandidate(SchemaMixin):
    """One candidate LV/MV completion topology with scoring metadata."""

    topology_candidate_id: str
    secondary_area_id: str
    candidate_rank: int
    constructor_name: str
    score: float | None
    source_class: str = "phase3_9_candidate"
    route_truth_status: str = "synthetic_not_observed_ukpn_cable"


@dataclass(frozen=True)
class TopologyQAResult(SchemaMixin):
    """QA result contract for voltage, connectivity, and provenance checks."""

    check_id: str
    check_name: str
    status: str
    severity: str
    message: str
    affected_count: int = 0


SecondaryAreaContainer.REQUIRED_FIELDS = SecondaryAreaContainer.field_names()


SCHEMA_CLASSES = {
    "SecondaryAreaContainer": SecondaryAreaContainer,
    "LVDemandPoint": LVDemandPoint,
    "RoadGraphNode": RoadGraphNode,
    "RoadGraphEdge": RoadGraphEdge,
    "FeederCluster": FeederCluster,
    "ElectricalNode": ElectricalNode,
    "ElectricalEdge": ElectricalEdge,
    "TopologyCandidate": TopologyCandidate,
    "TopologyQAResult": TopologyQAResult,
}

SCHEMA_FIELD_SETS = {
    name: schema.field_names()
    for name, schema in SCHEMA_CLASSES.items()
}

REQUIRED_EDGE_PROVENANCE_FIELDS = (
    SOURCE_CLASS_REQUIRED,
    ROUTE_TRUTH_STATUS_REQUIRED,
)

SNAPSHOT_OUTPUT_CONTRACT = (
    "secondary_area_containers.parquet",
    "lv_demand_points.parquet",
    "road_graph_nodes.parquet",
    "road_graph_edges.parquet",
    "feeder_clusters.parquet",
    "topology_candidates.parquet",
    "electrical_nodes.parquet",
    "electrical_edges.parquet",
    "pandapower_nets/",
    "topology_qa_report.json",
    "candidate_summary.parquet",
    "metadata.json",
)
