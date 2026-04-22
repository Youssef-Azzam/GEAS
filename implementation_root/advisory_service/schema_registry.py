from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


try:
    from implementation_root.surrogate.pf_opf_v2.features import (
        CANONICAL_EDGE_TYPE_NAMES,
        CANONICAL_FEEDER_NAMES,
        CANONICAL_NODE_TYPE_NAMES,
        COMMON_EDGE_NUMERIC_FEATURES,
        COMMON_NODE_NUMERIC_FEATURES,
        FEATURE_SCHEMA_VERSION,
    )
except Exception:  # pragma: no cover - fallback for stripped deployments
    COMMON_NODE_NUMERIC_FEATURES = [
        "base_p_kw",
        "base_q_kvar",
        "ev_p_kw",
        "ev_q_kvar",
        "total_p_kw",
        "total_q_kvar",
        "depth_to_root",
        "path_r_ohm_to_root",
        "path_x_ohm_to_root",
    ]
    COMMON_EDGE_NUMERIC_FEATURES = ["length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"]
    CANONICAL_NODE_TYPE_NAMES = [
        "backbone_node", "branch_node", "public_ev", "service_terminal", "transformer", "missing", "other"
    ]
    CANONICAL_EDGE_TYPE_NAMES = [
        "lv_backbone_road_segment", "lv_branch_road_segment", "public_ev_lateral",
        "service_lateral", "transformer_link", "missing", "other"
    ]
    CANONICAL_FEEDER_NAMES = [f"feeder_{index:02d}" for index in range(1, 13)] + ["source", "missing", "other"]
    FEATURE_SCHEMA_VERSION = "runtime_fallback_common_core_v1"


@dataclass(frozen=True)
class RuntimeFeatureSchema:
    version: str
    node_features: tuple[str, ...]
    edge_features: tuple[str, ...]

    @property
    def schema_hash(self) -> str:
        payload = {
            "version": self.version,
            "node_features": list(self.node_features),
            "edge_features": list(self.edge_features),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


class SchemaRegistry:
    @staticmethod
    def active_schema() -> RuntimeFeatureSchema:
        node_features = [
            *COMMON_NODE_NUMERIC_FEATURES,
            *(f"node_node_type_{value}" for value in CANONICAL_NODE_TYPE_NAMES),
            *(f"node_feeder_id_{value}" for value in CANONICAL_FEEDER_NAMES),
        ]
        edge_features = [
            *COMMON_EDGE_NUMERIC_FEATURES,
            *(f"edge_edge_type_{value}" for value in CANONICAL_EDGE_TYPE_NAMES),
            *(f"edge_feeder_id_{value}" for value in CANONICAL_FEEDER_NAMES),
        ]
        return RuntimeFeatureSchema(
            version=FEATURE_SCHEMA_VERSION,
            node_features=tuple(node_features),
            edge_features=tuple(edge_features),
        )
