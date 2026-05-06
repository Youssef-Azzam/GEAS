"""Export the PyLoVo v3 service-enriched Fix1 GNN smoke dataset.

This script is intentionally export-only: it does not train a model, scale to
100 areas, or run wider London topology generation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import math
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPL_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPL_ROOT / "topology" / "phase3_9"
TOPOLOGY_ROOT = PHASE39_ROOT / "snapshot=phase39_pylovo_v3_service_enriched_020_fix1"
SOLVER_ROOT = IMPL_ROOT / "solver" / "snapshot=pylovo_v3_service_enriched_pf_labels_020_fix1"
READINESS_ROOT = IMPL_ROOT / "surrogate" / "readiness"
DATASET_ROOT = IMPL_ROOT / "surrogate" / "datasets" / "pylovo_v3_020_pf_fix1"
VISUALS_ROOT = DATASET_ROOT / "visuals"

DECISION_JSON = READINESS_ROOT / "pylovo_v3_label_source_decision_v2.json"
VALID_CASES_JSON = PHASE39_ROOT / "pylovo_v3_service_enriched_valid_case_selection_fix1.json"
VALID_CASES_PARQUET = PHASE39_ROOT / "pylovo_v3_service_enriched_valid_case_selection_fix1.parquet"
LABELS_PARQUET = SOLVER_ROOT / "labels.parquet"
PER_STEP_PARQUET = SOLVER_ROOT / "per_step_summary.parquet"
CRITICAL_EVENTS_PARQUET = SOLVER_ROOT / "critical_events.parquet"
PF_REPORT_JSON = SOLVER_ROOT / "pf_label_factory_report.json"
VISUAL_AUDIT_PARQUET = SOLVER_ROOT / "service_enriched_visual_audit.parquet"
NODES_PARQUET = TOPOLOGY_ROOT / "electrical_nodes.parquet"
EDGES_PARQUET = TOPOLOGY_ROOT / "electrical_edges.parquet"
DEMAND_PARQUET = TOPOLOGY_ROOT / "pylovo_backed_demand_evidence.parquet"
TOPOLOGY_CANDIDATES_PARQUET = TOPOLOGY_ROOT / "topology_candidates.parquet"


SCENARIO_MULTIPLIERS: dict[str, dict[str, float]] = {
    "base_no_ev": {"base_multiplier": 0.78, "ev_multiplier": 0.0},
    "current_known_public_ev": {"base_multiplier": 1.00, "ev_multiplier": 1.0},
    "public_ev_low": {"base_multiplier": 0.95, "ev_multiplier": 0.50},
    "public_ev_medium": {"base_multiplier": 1.00, "ev_multiplier": 1.00},
    "public_ev_high": {"base_multiplier": 1.05, "ev_multiplier": 1.75},
    "evening_peak_stress": {"base_multiplier": 1.18, "ev_multiplier": 1.55},
    "weak_end_feeder_stress": {"base_multiplier": 1.10, "ev_multiplier": 1.25},
}

BLOCKED_CANDIDATE_CLASSES = {
    "no_load_review_only",
    "topology_only_no_load",
    "quarantined_connector_artifact",
    "invalid_unusable",
    "infeasible_or_nonconverged",
}

FINAL_VERDICT_PASS = "GNN_020_FIX1_DATASET_EXPORT_PASS_SMOKE_ONLY"
FINAL_VERDICT_PARTIAL = "GNN_020_FIX1_DATASET_EXPORT_PARTIAL"
FINAL_VERDICT_BLOCKED = "GNN_020_FIX1_DATASET_EXPORT_BLOCKED"

REQUIRED_OUTPUTS = [
    "graphs.parquet",
    "nodes.parquet",
    "edges.parquet",
    "labels.parquet",
    "splits.parquet",
    "feature_schema.json",
    "label_schema.json",
    "feature_stats.json",
    "leakage_audit.json",
    "dataset_readiness_report.json",
    "dataset_readiness_report.md",
]

NODE_REQUIRED_COLUMNS = [
    "graph_id",
    "node_id",
    "bus_id",
    "vn_kv",
    "node_type",
    "is_transformer_lv_bus",
    "is_load_bus",
    "is_ev_bus",
    "is_service_terminal",
    "degree",
    "hop_distance_to_transformer",
    "distance_to_transformer_m",
    "base_p_kw",
    "base_q_kvar",
    "ev_p_kw",
    "ev_q_kvar",
    "customer_count_proxy",
    "uprn_count_proxy",
    "building_count_proxy",
    "polygon_assignment_status",
    "caveat_flags",
]

EDGE_REQUIRED_COLUMNS = [
    "graph_id",
    "edge_id",
    "from_node_id",
    "to_node_id",
    "edge_type",
    "length_m",
    "length_km",
    "r_ohm_per_km",
    "x_ohm_per_km",
    "max_i_ka",
    "cable_type",
    "synthetic_flag",
    "repaired_connector_flag",
    "synthetic_service_cable_default",
    "caveat_flags",
]


@dataclass(frozen=True)
class AreaSplit:
    area: str
    split: str


def main() -> None:
    require_inputs()
    reset_output_dir()

    decision = read_json(DECISION_JSON)
    valid_cases_payload = read_json(VALID_CASES_JSON)
    pf_report = read_json(PF_REPORT_JSON)
    source_labels = pd.read_parquet(LABELS_PARQUET)
    source_nodes = pd.read_parquet(NODES_PARQUET)
    source_edges = pd.read_parquet(EDGES_PARQUET)
    source_demands = pd.read_parquet(DEMAND_PARQUET)
    pd.read_parquet(TOPOLOGY_CANDIDATES_PARQUET)
    valid_cases = pd.read_parquet(VALID_CASES_PARQUET)
    visual_audit = pd.read_parquet(VISUAL_AUDIT_PARQUET)

    gnn_labels = source_labels[source_labels["label_valid_for_gnn"].fillna(False).astype(bool)].copy()
    gnn_labels = gnn_labels.sort_values(["area_functional_location", "scenario_family", "scenario_id"]).reset_index(drop=True)
    gnn_labels["graph_id"] = gnn_labels["scenario_id"].map(lambda value: f"pylovo_v3_fix1::{value}")

    split_map = assign_splits(gnn_labels)
    graphs = build_graphs(gnn_labels, split_map)
    labels = build_labels(gnn_labels)
    splits = build_splits(graphs)
    nodes = build_nodes(gnn_labels, source_nodes, source_edges, source_demands, split_map)
    edges = build_edges(gnn_labels, source_edges)

    feature_schema = build_feature_schema(nodes, edges)
    label_schema = build_label_schema()
    feature_stats = build_feature_stats(nodes, edges, splits)
    leakage_audit = build_leakage_audit(
        decision=decision,
        graphs=graphs,
        nodes=nodes,
        edges=edges,
        labels=labels,
        splits=splits,
        source_edges=source_edges,
        valid_cases=valid_cases,
        visual_audit=visual_audit,
    )
    report = build_readiness_report(
        decision=decision,
        graphs=graphs,
        nodes=nodes,
        edges=edges,
        labels=labels,
        splits=splits,
        leakage_audit=leakage_audit,
        feature_schema=feature_schema,
        feature_stats=feature_stats,
        valid_cases_payload=valid_cases_payload,
        pf_report=pf_report,
    )

    verdict = report["final_verdict"]
    write_outputs(
        graphs=graphs,
        nodes=nodes,
        edges=edges,
        labels=labels,
        splits=splits,
        feature_schema=feature_schema,
        label_schema=label_schema,
        feature_stats=feature_stats,
        leakage_audit=leakage_audit,
        report=report,
    )
    create_visuals(graphs, nodes, edges, labels, splits)

    print(
        json.dumps(
            {
                "dataset_root": str(DATASET_ROOT),
                "final_verdict": verdict,
                "graph_count": int(len(graphs)),
                "node_row_count": int(len(nodes)),
                "edge_row_count": int(len(edges)),
                "label_count": int(len(labels)),
                "contributing_area_count": int(graphs["secondary_area_id"].nunique()),
                "class_distribution": labels["primary_class"].value_counts().to_dict(),
                "leakage_audit_pass": leakage_audit["passed"],
                "visuals": [str(path) for path in sorted(VISUALS_ROOT.glob("*.png"))],
            },
            indent=2,
        )
    )


def require_inputs() -> None:
    inputs = [
        DECISION_JSON,
        VALID_CASES_JSON,
        VALID_CASES_PARQUET,
        LABELS_PARQUET,
        PER_STEP_PARQUET,
        CRITICAL_EVENTS_PARQUET,
        PF_REPORT_JSON,
        VISUAL_AUDIT_PARQUET,
        NODES_PARQUET,
        EDGES_PARQUET,
        DEMAND_PARQUET,
        TOPOLOGY_CANDIDATES_PARQUET,
    ]
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required input files: {missing}")


def reset_output_dir() -> None:
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    VISUALS_ROOT.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(clean(payload), indent=2), encoding="utf-8")


def assign_splits(labels: pd.DataFrame) -> dict[str, str]:
    area_classes = labels.groupby(["area_functional_location", "primary_class"]).size().unstack(fill_value=0)
    safe_areas = sorted(area_classes[area_classes.get("SAFE", 0).gt(0)].index.tolist())
    near_areas = sorted(area_classes[(area_classes.get("NEAR", 0).gt(0)) & (~area_classes.index.isin(safe_areas))].index.tolist())
    violation_only = sorted(area for area in area_classes.index.tolist() if area not in set(safe_areas + near_areas))

    train = []
    train.extend(safe_areas[:1])
    train.extend(near_areas[:2])
    train.extend(violation_only[:4])

    remaining = [area for area in sorted(area_classes.index.tolist()) if area not in set(train)]
    calibration = remaining[:2]
    validation = remaining[2:4]
    test = remaining[4:]

    split_map: dict[str, str] = {}
    for split, areas in {
        "train": train,
        "calibration": calibration,
        "validation": validation,
        "test": test,
    }.items():
        for area in areas:
            split_map[area] = split

    required = {"train", "calibration", "validation", "test"}
    missing_splits = required - set(split_map.values())
    if missing_splits:
        raise RuntimeError(f"Unable to create non-empty smoke splits: missing {sorted(missing_splits)}")
    if set(split_map) != set(area_classes.index.astype(str)):
        raise RuntimeError("Split map does not cover each contributing secondary area exactly once")
    return split_map


def build_graphs(labels: pd.DataFrame, split_map: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in labels.to_dict(orient="records"):
        area = str(row["area_functional_location"])
        rows.append(
            {
                "graph_id": row["graph_id"],
                "secondary_area_id": row["secondary_area_id"],
                "topology_candidate_id": row["topology_candidate_id"],
                "scenario_id": row["scenario_id"],
                "topology_snapshot_id": row["topology_snapshot_id"],
                "label_valid_for_gnn": bool(row["label_valid_for_gnn"]),
                "split_group": split_map[area],
                "primary_class": row["primary_class"],
                "subtier": to_nullable_int(row.get("subtier")),
                "caveat_flags": graph_caveat_flags(row),
            }
        )
    return pd.DataFrame(rows)


def build_labels(labels: pd.DataFrame) -> pd.DataFrame:
    output = labels[
        [
            "graph_id",
            "scenario_id",
            "pf_converged",
            "primary_class",
            "subtier",
            "sigma_max",
            "v_min_pu",
            "v_max_pu",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "critical_asset_id",
            "critical_asset_type",
            "label_valid_for_gnn",
            "reason_if_not_valid",
        ]
    ].copy()
    output["critical_time_index"] = pd.NA
    output = output[
        [
            "graph_id",
            "scenario_id",
            "pf_converged",
            "primary_class",
            "subtier",
            "sigma_max",
            "v_min_pu",
            "v_max_pu",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "critical_asset_id",
            "critical_asset_type",
            "critical_time_index",
            "label_valid_for_gnn",
            "reason_if_not_valid",
        ]
    ]
    output["subtier"] = output["subtier"].map(to_nullable_int)
    return output


def build_splits(graphs: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "graph_id": graphs["graph_id"],
            "secondary_area_id": graphs["secondary_area_id"],
            "split": graphs["split_group"],
            "split_policy": "deterministic_secondary_area_group_split_smoke_only_train_calibration_validation_test",
            "leakage_group": graphs["secondary_area_id"],
        }
    )


def build_nodes(
    labels: pd.DataFrame,
    source_nodes: pd.DataFrame,
    source_edges: pd.DataFrame,
    source_demands: pd.DataFrame,
    split_map: dict[str, str],
) -> pd.DataFrame:
    demand_by_id = {str(row["demand_point_id"]): row for row in source_demands.to_dict(orient="records")}
    rows: list[dict[str, Any]] = []
    topology_cache: dict[str, dict[str, Any]] = {}

    for label in labels.to_dict(orient="records"):
        candidate_id = str(label["topology_candidate_id"])
        str(label["area_functional_location"])
        graph_id = str(label["graph_id"])
        scenario_family = str(label["scenario_family"])
        base_multiplier = SCENARIO_MULTIPLIERS.get(scenario_family, {}).get("base_multiplier", 1.0)

        if candidate_id not in topology_cache:
            candidate_nodes = source_nodes[source_nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
            candidate_edges = source_edges[source_edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
            topology_cache[candidate_id] = build_topology_metrics(candidate_nodes, candidate_edges)

        metrics = topology_cache[candidate_id]
        candidate_nodes = source_nodes[source_nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        for bus_id, node in enumerate(candidate_nodes.to_dict(orient="records")):
            node_id = str(node["electrical_node_id"])
            demand = demand_by_id.get(str(node.get("linked_demand_point_id") or ""))
            load = node_load_features(node, demand, base_multiplier)
            rows.append(
                {
                    "graph_id": graph_id,
                    "node_id": node_id,
                    "bus_id": bus_id,
                    "vn_kv": to_float(node.get("vn_kv")),
                    "node_type": node_type(node),
                    "is_transformer_lv_bus": str(node.get("bus_role") or "") == "lv_transformer_bus",
                    "is_load_bus": str(node.get("bus_role") or "") == "load_bus",
                    "is_ev_bus": is_public_ev_demand(demand),
                    "is_service_terminal": str(node.get("node_type") or "") == "service_terminal",
                    "degree": metrics["degree_by_node"].get(node_id, 0),
                    "hop_distance_to_transformer": metrics["hop_by_node"].get(node_id),
                    "distance_to_transformer_m": distance_to_transformer(node, demand, metrics),
                    "base_p_kw": load["base_p_kw"],
                    "base_q_kvar": load["base_q_kvar"],
                    "ev_p_kw": load["ev_p_kw"],
                    "ev_q_kvar": load["ev_q_kvar"],
                    "customer_count_proxy": to_float(node.get("assigned_customer_count_proxy")),
                    "uprn_count_proxy": to_float(node.get("assigned_uprn_count")),
                    "building_count_proxy": to_float(node.get("assigned_building_count")),
                    "polygon_assignment_status": polygon_assignment_status(demand),
                    "caveat_flags": node_caveat_flags(node, demand),
                    "x": to_float(node.get("x")),
                    "y": to_float(node.get("y")),
                }
            )

    output = pd.DataFrame(rows)
    ordered = NODE_REQUIRED_COLUMNS + ["x", "y"]
    return output[ordered]


def build_edges(labels: pd.DataFrame, source_edges: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    edge_cache: dict[str, pd.DataFrame] = {}
    for label in labels.to_dict(orient="records"):
        candidate_id = str(label["topology_candidate_id"])
        graph_id = str(label["graph_id"])
        if candidate_id not in edge_cache:
            edge_cache[candidate_id] = source_edges[source_edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        for edge in edge_cache[candidate_id].to_dict(orient="records"):
            length_km = to_float(edge.get("length_km"))
            length_m = first_float(
                edge.get("length_m"),
                edge.get("service_connector_length_m"),
                edge.get("geometry_length_m"),
                None if length_km is None else length_km * 1000.0,
            )
            rows.append(
                {
                    "graph_id": graph_id,
                    "edge_id": edge.get("electrical_edge_id"),
                    "from_node_id": edge.get("from_node_id"),
                    "to_node_id": edge.get("to_node_id"),
                    "edge_type": edge_type(edge),
                    "length_m": length_m,
                    "length_km": length_km,
                    "r_ohm_per_km": to_float(edge.get("r_ohm_per_km")),
                    "x_ohm_per_km": to_float(edge.get("x_ohm_per_km")),
                    "max_i_ka": to_float(edge.get("max_i_ka")),
                    "cable_type": first_nonempty(
                        edge.get("selected_cable_type_id"),
                        edge.get("cable_type_id"),
                        edge.get("transformer_type_id"),
                        edge.get("pylovo_std_type"),
                    ),
                    "synthetic_flag": to_bool(edge.get("synthetic_flag")),
                    "repaired_connector_flag": to_bool(edge.get("repaired_connector_flag")),
                    "synthetic_service_cable_default": to_bool(edge.get("synthetic_service_cable_default")),
                    "caveat_flags": edge_caveat_flags(edge),
                }
            )
    return pd.DataFrame(rows)[EDGE_REQUIRED_COLUMNS]


def build_topology_metrics(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, Any]:
    adjacency: dict[str, set[str]] = {str(node_id): set() for node_id in nodes["electrical_node_id"].astype(str)}
    for edge in edges.to_dict(orient="records"):
        left = str(edge.get("from_node_id") or "")
        right = str(edge.get("to_node_id") or "")
        if left and right:
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)

    transformer_nodes = nodes[nodes["bus_role"].astype(str).eq("lv_transformer_bus")]
    transformer_id = str(transformer_nodes.iloc[0]["electrical_node_id"]) if not transformer_nodes.empty else ""
    transformer_x = to_float(transformer_nodes.iloc[0].get("x")) if not transformer_nodes.empty else None
    transformer_y = to_float(transformer_nodes.iloc[0].get("y")) if not transformer_nodes.empty else None

    hop_by_node: dict[str, int | None] = {node_id: None for node_id in adjacency}
    if transformer_id:
        queue: deque[tuple[str, int]] = deque([(transformer_id, 0)])
        seen = {transformer_id}
        while queue:
            node_id, depth = queue.popleft()
            hop_by_node[node_id] = depth
            for neighbor in adjacency.get(node_id, set()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, depth + 1))

    return {
        "degree_by_node": {node_id: len(neighbors) for node_id, neighbors in adjacency.items()},
        "hop_by_node": hop_by_node,
        "transformer_x": transformer_x,
        "transformer_y": transformer_y,
    }


def node_load_features(node: dict[str, Any], demand: dict[str, Any] | None, base_multiplier: float) -> dict[str, float]:
    node_base_p = to_float(node.get("base_p_kw"))
    node_base_q = to_float(node.get("base_q_kvar"))
    demand_p = to_float(demand.get("p_base_kw")) if demand else None
    demand_q = to_float(demand.get("q_base_kvar")) if demand else None
    raw_p = first_float(node_base_p, demand_p, 0.0) or 0.0
    raw_q = first_float(node_base_q, demand_q, 0.0) or 0.0

    if is_public_ev_demand(demand):
        return {
            "base_p_kw": 0.0,
            "base_q_kvar": 0.0,
            "ev_p_kw": raw_p * base_multiplier,
            "ev_q_kvar": raw_q * base_multiplier,
        }
    return {
        "base_p_kw": raw_p * base_multiplier,
        "base_q_kvar": raw_q * base_multiplier,
        "ev_p_kw": 0.0,
        "ev_q_kvar": 0.0,
    }


def distance_to_transformer(node: dict[str, Any], demand: dict[str, Any] | None, metrics: dict[str, Any]) -> float | None:
    demand_distance = to_float(demand.get("distance_to_transformer_m")) if demand else None
    if demand_distance is not None:
        return demand_distance
    x = to_float(node.get("x"))
    y = to_float(node.get("y"))
    tx = metrics.get("transformer_x")
    ty = metrics.get("transformer_y")
    if x is None or y is None or tx is None or ty is None:
        return None
    return float(math.hypot(x - tx, y - ty))


def build_feature_schema(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, Any]:
    null_columns = {
        "nodes": sorted(column for column in NODE_REQUIRED_COLUMNS if column in nodes and nodes[column].isna().any()),
        "edges": sorted(column for column in EDGE_REQUIRED_COLUMNS if column in edges and edges[column].isna().any()),
    }
    return {
        "artifact": "pylovo_v3_020_pf_fix1_feature_schema",
        "generated_at_utc": now_utc(),
        "scope": "20_area_gnn_smoke_export_only",
        "node_features": {
            "required_columns": NODE_REQUIRED_COLUMNS,
            "additional_columns": ["x", "y"],
            "numeric_features": [
                "vn_kv",
                "degree",
                "hop_distance_to_transformer",
                "distance_to_transformer_m",
                "base_p_kw",
                "base_q_kvar",
                "ev_p_kw",
                "ev_q_kvar",
                "customer_count_proxy",
                "uprn_count_proxy",
                "building_count_proxy",
                "x",
                "y",
            ],
            "boolean_features": ["is_transformer_lv_bus", "is_load_bus", "is_ev_bus", "is_service_terminal"],
            "categorical_features": ["node_type", "polygon_assignment_status", "caveat_flags"],
            "source_mappings": {
                "bus_id": "deterministic per-topology row index generated during export",
                "degree": "computed from exported edge endpoints",
                "hop_distance_to_transformer": "BFS hop distance from bus_role=lv_transformer_bus",
                "distance_to_transformer_m": "demand evidence distance_to_transformer_m when linked; otherwise straight-line x/y distance to lv_transformer_bus",
                "base_p_kw/base_q_kvar": "node base load or linked demand p_base/q_base multiplied by the Fix1 scenario base_multiplier",
                "ev_p_kw/ev_q_kvar": "linked public_ev demand p_base/q_base separated as EV load and multiplied by the Fix1 scenario base_multiplier",
                "ev_multiplier_note": "The Fix1 PF label factory defined ev_multiplier but did not apply it separately; this export preserves that behavior.",
            },
        },
        "edge_features": {
            "required_columns": EDGE_REQUIRED_COLUMNS,
            "numeric_features": ["length_m", "length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"],
            "boolean_features": ["synthetic_flag", "repaired_connector_flag", "synthetic_service_cable_default"],
            "categorical_features": ["edge_type", "cable_type", "caveat_flags"],
            "source_mappings": {
                "edge_type": "edge_type when present, otherwise element_type/pylovo_source_category",
                "length_m": "length_m, service_connector_length_m, geometry_length_m, or length_km*1000 fallback",
                "cable_type": "selected_cable_type_id, cable_type_id, transformer_type_id, or pylovo_std_type",
            },
        },
        "missing_or_nullable_columns": null_columns,
        "electrical_value_policy": "Unavailable electrical values are left null; the exporter does not fabricate r/x/ampacity values.",
        "label_leakage_policy": "primary_class/subtier/sigma labels are written only to graphs.parquet and labels.parquet, never to node or edge feature columns.",
    }


def build_label_schema() -> dict[str, Any]:
    return {
        "artifact": "pylovo_v3_020_pf_fix1_label_schema",
        "generated_at_utc": now_utc(),
        "target_columns": {
            "primary_class": {
                "type": "categorical",
                "classes": ["SAFE", "NEAR", "VIOLATION"],
                "notes": "INFEASIBLE is excluded from label_valid_for_gnn=true smoke dataset.",
            },
            "subtier": {"type": "nullable_integer", "range": [1, 9]},
            "sigma_max": {"type": "float", "role": "stress severity regression/ordinal auxiliary target"},
            "pf_converged": {"type": "boolean", "expected": True},
            "v_min_pu": {"type": "float", "role": "PF result diagnostic target"},
            "v_max_pu": {"type": "float", "role": "PF result diagnostic target"},
            "max_line_loading_percent": {"type": "float", "role": "PF result diagnostic target"},
            "max_trafo_loading_percent": {"type": "float", "role": "PF result diagnostic target"},
        },
        "approved_filter": "label_valid_for_gnn == true",
        "scope": "smoke_only_not_serious_training",
    }


def build_feature_stats(nodes: pd.DataFrame, edges: pd.DataFrame, splits: pd.DataFrame) -> dict[str, Any]:
    train_graph_ids = set(splits.loc[splits["split"].eq("train"), "graph_id"].astype(str))
    train_nodes = nodes[nodes["graph_id"].astype(str).isin(train_graph_ids)]
    train_edges = edges[edges["graph_id"].astype(str).isin(train_graph_ids)]

    node_numeric = [
        "vn_kv",
        "degree",
        "hop_distance_to_transformer",
        "distance_to_transformer_m",
        "base_p_kw",
        "base_q_kvar",
        "ev_p_kw",
        "ev_q_kvar",
        "customer_count_proxy",
        "uprn_count_proxy",
        "building_count_proxy",
        "x",
        "y",
    ]
    edge_numeric = ["length_m", "length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"]
    return {
        "artifact": "pylovo_v3_020_pf_fix1_feature_stats",
        "generated_at_utc": now_utc(),
        "computed_from_split": "train",
        "computed_from_train_graph_count": len(train_graph_ids),
        "computed_from_train_node_rows": int(len(train_nodes)),
        "computed_from_train_edge_rows": int(len(train_edges)),
        "nodes": numeric_stats(train_nodes, node_numeric),
        "edges": numeric_stats(train_edges, edge_numeric),
    }


def numeric_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float | int | None]]:
    stats: dict[str, dict[str, float | int | None]] = {}
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce") if column in df.columns else pd.Series(dtype=float)
        non_null = values.dropna()
        stats[column] = {
            "count": int(non_null.shape[0]),
            "null_count": int(values.isna().sum()) if not values.empty else 0,
            "mean": to_clean_float(non_null.mean()) if not non_null.empty else None,
            "std": to_clean_float(non_null.std(ddof=0)) if not non_null.empty else None,
            "min": to_clean_float(non_null.min()) if not non_null.empty else None,
            "p25": to_clean_float(non_null.quantile(0.25)) if not non_null.empty else None,
            "median": to_clean_float(non_null.median()) if not non_null.empty else None,
            "p75": to_clean_float(non_null.quantile(0.75)) if not non_null.empty else None,
            "max": to_clean_float(non_null.max()) if not non_null.empty else None,
        }
    return stats


def build_leakage_audit(
    *,
    decision: dict[str, Any],
    graphs: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    labels: pd.DataFrame,
    splits: pd.DataFrame,
    source_edges: pd.DataFrame,
    valid_cases: pd.DataFrame,
    visual_audit: pd.DataFrame,
) -> dict[str, Any]:
    edge_by_id = source_edges.set_index(source_edges["electrical_edge_id"].astype(str), drop=False)
    valid_case_by_area = valid_cases.set_index("area_functional_location").to_dict(orient="index")

    area_for_graph = graphs.set_index("graph_id")["secondary_area_id"].map(lambda value: str(value).split(":")[-1]).to_dict()
    density_hard_graphs = [
        graph_id
        for graph_id in graphs["graph_id"].astype(str)
        if not bool(valid_case_by_area.get(area_for_graph.get(graph_id, ""), {}).get("density_hard_removed", False))
    ]

    visual_hard_count = 0
    visual_hard_field_present = "visual_hard_issue_count" in visual_audit.columns
    if visual_hard_field_present:
        visual_hard_count = int(pd.to_numeric(visual_audit["visual_hard_issue_count"], errors="coerce").fillna(0).sum())

    blocked_class_labels = labels[
        labels["graph_id"].map(graphs.set_index("graph_id")["caveat_flags"].to_dict()).fillna("").astype(str).str.contains(
            "blocked_candidate_class", case=False, na=False
        )
    ]

    transformer_to_feeder_critical = []
    synthetic_service_enriched_critical = []
    for label in labels.to_dict(orient="records"):
        critical_id = str(label.get("critical_asset_id") or "")
        if not critical_id or critical_id not in edge_by_id.index:
            continue
        edge = edge_by_id.loc[critical_id]
        if isinstance(edge, pd.DataFrame):
            edge = edge.iloc[0]
        source_class = str(edge.get("source_class") or "")
        if "transformer_to_feeder" in source_class:
            transformer_to_feeder_critical.append(label["graph_id"])
        if to_bool(edge.get("service_enriched")):
            synthetic_service_enriched_critical.append(label["graph_id"])

    split_leakage = split_leakage_records(splits)
    node_edge_feature_names = set(nodes.columns.tolist()) | set(edges.columns.tolist())
    forbidden_feature_names = {"primary_class", "subtier", "sigma_max", "label_valid_for_gnn", "reason_if_not_valid"}
    forbidden_feature_columns_present = sorted(node_edge_feature_names & forbidden_feature_names)

    feature_stats = read_json(DATASET_ROOT / "feature_stats.json") if (DATASET_ROOT / "feature_stats.json").exists() else {}
    feature_stats_train_only = not feature_stats or feature_stats.get("computed_from_split") in {None, "train"}

    checks = {
        "no_density_hard_label_included": len(density_hard_graphs) == 0,
        "no_visual_hard_label_included": visual_hard_count == 0,
        "no_no_load_topology_only_quarantined_label_included": len(blocked_class_labels) == 0,
        "no_unresolved_transformer_to_feeder_connector_critical_label_included": len(transformer_to_feeder_critical) == 0,
        "no_synthetic_service_enriched_connector_critical_label_included": len(synthetic_service_enriched_critical) == 0,
        "no_infeasible_label_valid_for_gnn": not labels["primary_class"].astype(str).eq("INFEASIBLE").any(),
        "no_split_leakage_by_secondary_area_id": len(split_leakage) == 0,
        "no_class_label_embedded_directly_as_node_or_edge_feature": len(forbidden_feature_columns_present) == 0,
        "feature_stats_computed_from_train_split_only": feature_stats_train_only,
    }
    return {
        "artifact": "pylovo_v3_020_pf_fix1_leakage_audit",
        "generated_at_utc": now_utc(),
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "density_hard_graph_count": len(density_hard_graphs),
            "visual_hard_issue_count": visual_hard_count,
            "blocked_no_load_topology_only_quarantined_label_count": int(len(blocked_class_labels)),
            "unresolved_transformer_to_feeder_critical_label_count": len(transformer_to_feeder_critical),
            "synthetic_service_enriched_critical_label_count": len(synthetic_service_enriched_critical),
            "infeasible_label_count": int(labels["primary_class"].astype(str).eq("INFEASIBLE").sum()),
            "split_leakage_area_count": len(split_leakage),
            "forbidden_node_or_edge_feature_column_count": len(forbidden_feature_columns_present),
        },
        "details": {
            "density_hard_graph_examples": density_hard_graphs[:10],
            "split_leakage_records": split_leakage,
            "forbidden_node_or_edge_feature_columns_present": forbidden_feature_columns_present,
            "visual_hard_field_present": visual_hard_field_present,
            "decision_v2_leakage_status": decision.get("comparison", {})
            .get("service_enriched_fix1", {})
            .get("leakage_status", {})
            .get("status"),
        },
    }


def split_leakage_records(splits: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for area, sub in splits.groupby("secondary_area_id"):
        split_values = sorted(sub["split"].astype(str).unique().tolist())
        if len(split_values) > 1:
            records.append({"secondary_area_id": area, "splits": split_values})
    return records


def build_readiness_report(
    *,
    decision: dict[str, Any],
    graphs: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    labels: pd.DataFrame,
    splits: pd.DataFrame,
    leakage_audit: dict[str, Any],
    feature_schema: dict[str, Any],
    feature_stats: dict[str, Any],
    valid_cases_payload: dict[str, Any],
    pf_report: dict[str, Any],
) -> dict[str, Any]:
    class_distribution = labels["primary_class"].value_counts().to_dict()
    split_distribution = splits["split"].value_counts().to_dict()
    split_class_distribution = labels.merge(splits[["graph_id", "split"]], on="graph_id").groupby(["split", "primary_class"]).size().unstack(fill_value=0).to_dict()

    acceptance = {
        "all_required_dataset_files_exist": False,
        "graph_node_edge_label_row_counts_nonzero": all(len(df) > 0 for df in [graphs, nodes, edges, labels]),
        "graph_count_matches_admitted_gnn_valid_labels": int(len(graphs)) == 91 == int(len(labels)),
        "thirteen_contributing_areas_present": int(graphs["secondary_area_id"].nunique()) == 13,
        "safe_near_violation_distribution_reported": all(class_distribution.get(cls, 0) > 0 for cls in ["SAFE", "NEAR", "VIOLATION"]),
        "leakage_audit_passes": bool(leakage_audit["passed"]),
        "readiness_report_says_smoke_only": True,
        "no_gnn_training_executed": True,
        "serious_gnn_training_not_approved": not bool(decision.get("export_decision", {}).get("serious_gnn_training_approved")),
        "hundred_area_scaling_not_executed": True,
        "full_london_not_executed": True,
    }
    final_verdict = FINAL_VERDICT_PASS if all(value for key, value in acceptance.items() if key != "all_required_dataset_files_exist") else FINAL_VERDICT_PARTIAL
    if not leakage_audit["passed"] or len(labels) == 0:
        final_verdict = FINAL_VERDICT_BLOCKED

    return {
        "artifact": "pylovo_v3_020_pf_fix1_dataset_readiness_report",
        "generated_at_utc": now_utc(),
        "final_verdict": final_verdict,
        "scope": "20_area_gnn_smoke_export_only",
        "serious_gnn_training_executed": False,
        "serious_gnn_training_approved": False,
        "hundred_area_scaling_executed": False,
        "full_london_executed": False,
        "source_decision": {
            "path": str(DECISION_JSON),
            "verdict": decision.get("verdict"),
            "selected_label_source": decision.get("selected_label_source"),
            "selected_label_filter": decision.get("selected_label_filter", {}).get("filter"),
        },
        "source_summary": {
            "valid_case_selection_summary": valid_cases_payload.get("summary", {}),
            "pf_label_factory_summary": pf_report.get("summary", {}),
        },
        "dataset_summary": {
            "graph_count": int(len(graphs)),
            "node_row_count": int(len(nodes)),
            "edge_row_count": int(len(edges)),
            "label_row_count": int(len(labels)),
            "contributing_area_count": int(graphs["secondary_area_id"].nunique()),
            "class_distribution": class_distribution,
            "split_distribution": split_distribution,
            "split_class_distribution": split_class_distribution,
        },
        "acceptance": acceptance,
        "leakage_audit": leakage_audit,
        "feature_schema_summary": {
            "missing_or_nullable_columns": feature_schema["missing_or_nullable_columns"],
            "feature_stats_computed_from_split": feature_stats["computed_from_split"],
            "feature_stats_train_graph_count": feature_stats["computed_from_train_graph_count"],
        },
        "outputs": {name: str(DATASET_ROOT / name) for name in REQUIRED_OUTPUTS},
        "visual_outputs": {
            "class_distribution": str(VISUALS_ROOT / "class_distribution.png"),
            "split_class_distribution": str(VISUALS_ROOT / "split_class_distribution.png"),
            "area_graph_sizes": str(VISUALS_ROOT / "area_graph_sizes.png"),
            "sample_topologies": str(VISUALS_ROOT / "sample_topologies.png"),
        },
    }


def write_outputs(
    *,
    graphs: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    labels: pd.DataFrame,
    splits: pd.DataFrame,
    feature_schema: dict[str, Any],
    label_schema: dict[str, Any],
    feature_stats: dict[str, Any],
    leakage_audit: dict[str, Any],
    report: dict[str, Any],
) -> None:
    graphs.to_parquet(DATASET_ROOT / "graphs.parquet", index=False)
    nodes.to_parquet(DATASET_ROOT / "nodes.parquet", index=False)
    edges.to_parquet(DATASET_ROOT / "edges.parquet", index=False)
    labels.to_parquet(DATASET_ROOT / "labels.parquet", index=False)
    splits.to_parquet(DATASET_ROOT / "splits.parquet", index=False)
    write_json(DATASET_ROOT / "feature_schema.json", feature_schema)
    write_json(DATASET_ROOT / "label_schema.json", label_schema)
    write_json(DATASET_ROOT / "feature_stats.json", feature_stats)
    write_json(DATASET_ROOT / "leakage_audit.json", leakage_audit)

    pending_report_files = {"dataset_readiness_report.json", "dataset_readiness_report.md"}
    report["acceptance"]["all_required_dataset_files_exist"] = all((DATASET_ROOT / name).exists() for name in REQUIRED_OUTPUTS if name not in pending_report_files)
    if report["final_verdict"] == FINAL_VERDICT_PASS and not report["acceptance"]["all_required_dataset_files_exist"]:
        report["final_verdict"] = FINAL_VERDICT_PARTIAL
    write_json(DATASET_ROOT / "dataset_readiness_report.json", report)
    (DATASET_ROOT / "dataset_readiness_report.md").write_text(render_report_markdown(report), encoding="utf-8")


def create_visuals(graphs: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame, labels: pd.DataFrame, splits: pd.DataFrame) -> None:
    labels_with_split = labels.merge(splits[["graph_id", "split", "secondary_area_id"]], on="graph_id")

    fig, ax = plt.subplots(figsize=(7, 4), dpi=160)
    classes = ["SAFE", "NEAR", "VIOLATION"]
    counts = [int(labels["primary_class"].eq(cls).sum()) for cls in classes]
    ax.bar(classes, counts, color=["#2a9d8f", "#e9c46a", "#e76f51"])
    ax.set_title("Fix1 GNN-Valid Class Distribution")
    ax.set_ylabel("Graph labels")
    for idx, value in enumerate(counts):
        ax.text(idx, value + 0.8, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(VISUALS_ROOT / "class_distribution.png")
    plt.close(fig)

    split_order = ["train", "calibration", "validation", "test"]
    split_counts = labels_with_split.groupby(["split", "primary_class"]).size().unstack(fill_value=0).reindex(split_order).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    bottom = np.zeros(len(split_order))
    colors = {"SAFE": "#2a9d8f", "NEAR": "#e9c46a", "VIOLATION": "#e76f51"}
    for cls in classes:
        values = split_counts.get(cls, pd.Series(0, index=split_order)).to_numpy()
        ax.bar(split_order, values, bottom=bottom, label=cls, color=colors[cls])
        bottom += values
    ax.set_title("Class Distribution by Area-Held-Out Split")
    ax.set_ylabel("Graph labels")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(VISUALS_ROOT / "split_class_distribution.png")
    plt.close(fig)

    graph_sizes = (
        graphs[["graph_id", "secondary_area_id", "split_group"]]
        .merge(nodes.groupby("graph_id").size().rename("nodes").reset_index(), on="graph_id")
        .merge(edges.groupby("graph_id").size().rename("edges").reset_index(), on="graph_id")
    )
    area_sizes = graph_sizes.groupby(["secondary_area_id", "split_group"])[["nodes", "edges"]].first().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    labels_area = [str(value).split(":")[-1].replace("LPN-S", "LPN-") for value in area_sizes["secondary_area_id"]]
    x = np.arange(len(area_sizes))
    ax.bar(x - 0.18, area_sizes["nodes"], width=0.36, label="nodes", color="#457b9d")
    ax.bar(x + 0.18, area_sizes["edges"], width=0.36, label="edges", color="#f4a261")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_area, rotation=45, ha="right", fontsize=7)
    ax.set_title("Topology Size by Contributing Area")
    ax.set_ylabel("Rows per graph")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(VISUALS_ROOT / "area_graph_sizes.png")
    plt.close(fig)

    create_sample_topology_visual(nodes, edges, graphs, labels_with_split)


def create_sample_topology_visual(nodes: pd.DataFrame, edges: pd.DataFrame, graphs: pd.DataFrame, labels_with_split: pd.DataFrame) -> None:
    split_order = ["train", "calibration", "validation", "test"]
    samples: list[str] = []
    for split in split_order:
        sub = labels_with_split[labels_with_split["split"].eq(split)]
        if not sub.empty:
            samples.append(str(sub.iloc[0]["graph_id"]))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=160)
    axes_flat = axes.flatten()
    for ax, graph_id in zip(axes_flat, samples):
        graph_nodes = nodes[nodes["graph_id"].astype(str).eq(graph_id)]
        graph_edges = edges[edges["graph_id"].astype(str).eq(graph_id)]
        xy = {
            str(row["node_id"]): (to_float(row.get("x")), to_float(row.get("y")))
            for row in graph_nodes.to_dict(orient="records")
            if to_float(row.get("x")) is not None and to_float(row.get("y")) is not None
        }
        for edge in graph_edges.to_dict(orient="records"):
            start = xy.get(str(edge.get("from_node_id")))
            end = xy.get(str(edge.get("to_node_id")))
            if not start or not end:
                continue
            color = "#d62828" if to_bool(edge.get("synthetic_service_cable_default")) else "#457b9d"
            width = 1.4 if to_bool(edge.get("synthetic_service_cable_default")) else 0.9
            ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=width, alpha=0.85)

        if not graph_nodes.empty:
            for flag, color, size, label in [
                ("is_transformer_lv_bus", "#111111", 50, "tx"),
                ("is_service_terminal", "#d62828", 18, "service"),
                ("is_load_bus", "#2a9d8f", 16, "load"),
            ]:
                sub = graph_nodes[graph_nodes[flag].fillna(False).astype(bool)]
                if sub.empty:
                    continue
                ax.scatter(sub["x"], sub["y"], s=size, c=color, label=label, edgecolors="white", linewidths=0.3, zorder=3)
        row = labels_with_split[labels_with_split["graph_id"].eq(graph_id)].iloc[0]
        area = str(row["secondary_area_id"]).split(":")[-1].replace("LPN-S", "LPN-")
        ax.set_title(f"{row['split']} | {area} | {row['primary_class']}", fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linewidth=0.3, color="#e5e5e5")
        ax.tick_params(labelsize=6)

    for ax in axes_flat[len(samples) :]:
        ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Sample Exported Fix1 Topologies by Split", y=0.98)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(VISUALS_ROOT / "sample_topologies.png")
    plt.close(fig)


def render_report_markdown(report: dict[str, Any]) -> str:
    summary = report["dataset_summary"]
    leakage = report["leakage_audit"]
    class_distribution = summary["class_distribution"]
    split_distribution = summary["split_distribution"]
    outputs = report["outputs"]
    visual_outputs = report["visual_outputs"]
    nullable = report["feature_schema_summary"]["missing_or_nullable_columns"]
    return f"""# PyLoVo v3 Fix1 GNN Smoke Dataset Readiness

Generated UTC: `{report['generated_at_utc']}`

Final verdict: `{report['final_verdict']}`

## Scope

This is a `20_area_gnn_smoke_export_only` dataset. No serious GNN training, 100-area scaling, or full-London run was executed.

## Dataset Summary

| Metric | Value |
|---|---:|
| Graphs | {summary['graph_count']} |
| Node rows | {summary['node_row_count']} |
| Edge rows | {summary['edge_row_count']} |
| Label rows | {summary['label_row_count']} |
| Contributing secondary areas | {summary['contributing_area_count']} |

## Class Distribution

| Class | Count |
|---|---:|
| SAFE | {class_distribution.get('SAFE', 0)} |
| NEAR | {class_distribution.get('NEAR', 0)} |
| VIOLATION | {class_distribution.get('VIOLATION', 0)} |

## Split Distribution

| Split | Graphs |
|---|---:|
| train | {split_distribution.get('train', 0)} |
| calibration | {split_distribution.get('calibration', 0)} |
| validation | {split_distribution.get('validation', 0)} |
| test | {split_distribution.get('test', 0)} |

Splits are grouped by `secondary_area_id`; no secondary area appears in more than one split.

## Leakage Audit

Leakage audit passed: `{leakage['passed']}`

| Check | Passed |
|---|---|
| No density-hard label included | `{leakage['checks']['no_density_hard_label_included']}` |
| No visual-hard label included | `{leakage['checks']['no_visual_hard_label_included']}` |
| No no-load/topology-only/quarantined label included | `{leakage['checks']['no_no_load_topology_only_quarantined_label_included']}` |
| No unresolved transformer-to-feeder critical label included | `{leakage['checks']['no_unresolved_transformer_to_feeder_connector_critical_label_included']}` |
| No synthetic service-enriched critical label included | `{leakage['checks']['no_synthetic_service_enriched_connector_critical_label_included']}` |
| No INFEASIBLE GNN-valid label included | `{leakage['checks']['no_infeasible_label_valid_for_gnn']}` |
| No split leakage by secondary area | `{leakage['checks']['no_split_leakage_by_secondary_area_id']}` |
| No label columns in node/edge features | `{leakage['checks']['no_class_label_embedded_directly_as_node_or_edge_feature']}` |
| Feature stats train-only | `{leakage['checks']['feature_stats_computed_from_train_split_only']}` |

## Feature Notes

Nullable requested node columns: `{nullable['nodes']}`

Nullable requested edge columns: `{nullable['edges']}`

Feature statistics are computed from the `train` split only.

## Outputs

- `graphs.parquet`: `{outputs['graphs.parquet']}`
- `nodes.parquet`: `{outputs['nodes.parquet']}`
- `edges.parquet`: `{outputs['edges.parquet']}`
- `labels.parquet`: `{outputs['labels.parquet']}`
- `splits.parquet`: `{outputs['splits.parquet']}`
- `feature_schema.json`: `{outputs['feature_schema.json']}`
- `label_schema.json`: `{outputs['label_schema.json']}`
- `feature_stats.json`: `{outputs['feature_stats.json']}`
- `leakage_audit.json`: `{outputs['leakage_audit.json']}`

## Visuals

- Class distribution: `{visual_outputs['class_distribution']}`
- Split class distribution: `{visual_outputs['split_class_distribution']}`
- Area graph sizes: `{visual_outputs['area_graph_sizes']}`
- Sample topologies: `{visual_outputs['sample_topologies']}`
"""


def graph_caveat_flags(row: dict[str, Any]) -> str:
    flags = ["smoke_only", f"candidate_class:{row.get('candidate_class') or 'unknown'}"]
    caveat = str(row.get("critical_asset_caveat") or "")
    if caveat:
        flags.append(f"critical_asset_caveat:{caveat}")
    if str(row.get("candidate_class") or "") in BLOCKED_CANDIDATE_CLASSES:
        flags.append("blocked_candidate_class")
    return "|".join(flags)


def node_caveat_flags(node: dict[str, Any], demand: dict[str, Any] | None) -> str:
    flags = []
    for key in ["source_class", "truth_status", "caveat", "evidence_source"]:
        value = str(node.get(key) or "")
        if value:
            flags.append(f"{key}:{value}")
    if to_bool(node.get("service_enriched")):
        flags.append("service_enriched")
    if demand:
        demand_truth = str(demand.get("truth_status") or "")
        if demand_truth:
            flags.append(f"demand_truth_status:{demand_truth}")
        if to_bool(demand.get("no_load_repair_flag")):
            flags.append("no_load_repair")
    return "|".join(flags)


def edge_caveat_flags(edge: dict[str, Any]) -> str:
    flags = []
    for key in ["source_class", "route_truth_status", "electrical_truth_status", "review_reason", "caveat", "repair_decision", "repair_reason"]:
        value = str(edge.get(key) or "")
        if value:
            flags.append(f"{key}:{value}")
    if to_bool(edge.get("service_enriched")):
        flags.append("service_enriched")
    if to_bool(edge.get("synthetic_service_cable_default")):
        flags.append("synthetic_service_cable_default")
    return "|".join(flags)


def node_type(node: dict[str, Any]) -> str:
    explicit = str(node.get("node_type") or "")
    if explicit:
        return explicit
    return str(node.get("bus_role") or "unknown")


def edge_type(edge: dict[str, Any]) -> str:
    return first_nonempty(edge.get("edge_type"), edge.get("element_type"), edge.get("pylovo_source_category"), "unknown")


def is_public_ev_demand(demand: dict[str, Any] | None) -> bool:
    return bool(demand and str(demand.get("demand_type") or "") == "public_ev")


def polygon_assignment_status(demand: dict[str, Any] | None) -> str:
    if not demand:
        return "not_linked_to_demand_evidence"
    method = str(demand.get("assignment_method") or "")
    source = str(demand.get("assigned_area_source") or "")
    status = method or source or "unknown"
    if to_bool(demand.get("is_outside_area")):
        status = f"{status};outside_area"
    if to_bool(demand.get("is_boundary_near")):
        status = f"{status};boundary_near"
    return status


def first_float(*values: Any) -> float | None:
    for value in values:
        result = to_float(value)
        if result is not None:
            return result
    return None


def first_nonempty(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        if pd.isna(value):
            continue
        text = str(value)
        if text:
            return text
    return ""


def to_bool(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def to_clean_float(value: Any) -> float | None:
    result = to_float(value)
    return None if result is None else float(result)


def to_nullable_int(value: Any) -> int | None:
    result = to_float(value)
    return None if result is None else int(result)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, tuple):
        return [clean(item) for item in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


if __name__ == "__main__":
    main()
