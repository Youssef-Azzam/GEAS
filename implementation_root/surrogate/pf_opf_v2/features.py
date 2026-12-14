from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ALLOWED_NODE_FEATURES = [
    "base_p_kw",
    "base_q_kvar",
    "ev_p_kw",
    "ev_q_kvar",
    "total_p_kw",
    "total_q_kvar",
    "customer_count",
    "is_source",
    "is_transformer_node",
    "is_service_terminal",
    "is_public_ev_terminal",
    "depth_to_root",
    "path_length_m_to_root",
    "path_r_ohm_to_root",
    "path_x_ohm_to_root",
    "downstream_customer_count",
    "downstream_base_p_kw",
    "downstream_ev_p_kw",
]

ALLOWED_EDGE_FEATURES = [
    "length_km",
    "r_ohm_per_km",
    "x_ohm_per_km",
    "max_i_ka",
    "from_depth",
    "to_depth",
    "is_transformer_edge",
    "is_backbone_edge",
    "is_branch_edge",
    "is_service_lateral",
    "is_public_ev_lateral",
]

NODE_CATEGORICAL = ["node_type", "feeder_id"]
EDGE_CATEGORICAL = ["edge_type", "feeder_id"]

FEATURE_SCHEMA_VERSION = "pf_opf_v2_common_core_fixed_categorical_v1"

# Common-core numeric schema for mixed V2/V3 graph training.  These are the
# physical quantities that have been stable across the accepted solver roots.
# Optional physical features remain available to tabular summaries when present,
# but PyG graph tensors must not gain/drop widths root-by-root.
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

COMMON_EDGE_NUMERIC_FEATURES = [
    "length_km",
    "r_ohm_per_km",
    "x_ohm_per_km",
    "max_i_ka",
]

CANONICAL_NODE_TYPE_NAMES = [
    "backbone_node",
    "branch_node",
    "public_ev",
    "service_terminal",
    "transformer",
    "missing",
    "other",
]

CANONICAL_EDGE_TYPE_NAMES = [
    "lv_backbone_road_segment",
    "lv_branch_road_segment",
    "public_ev_lateral",
    "service_lateral",
    "transformer_link",
    "missing",
    "other",
]

# Maximum number of one-hot columns for feeder_id. Areas have variable feeder counts
# (typically 1–8). Padding to a fixed width prevents RuntimeError tensor size
# mismatches when PyG batches graphs from different roots during GNN training.
MAX_FEEDER_ONEHOT_COLUMNS = 12

# Canonical feeder column names used for deterministic one-hot padding.
# These are generated to cover feeder_01..feeder_{MAX_FEEDER_ONEHOT_COLUMNS}
# plus the "source", "missing", and "other" sentinel values.
CANONICAL_FEEDER_NAMES = [
    f"feeder_{i:02d}" for i in range(1, MAX_FEEDER_ONEHOT_COLUMNS + 1)
] + ["source", "missing", "other"]

METADATA_ONLY_FIELDS = [
    "scenario_family",
    "production_proxy",
    "stress_training",
    "synthetic_stress",
    "boundary_target",
    "target_subtier",
    "boundary_target_hit",
    "stress_ladder_step",
    "scenario_seed",
    "worker_id",
    "shard_id",
    "snapshot_suffix",
    "pf_detail_mode",
    "critical_time_index",
    "critical_reason",
]

FORBIDDEN_FEATURES = [
    "primary_class",
    "voltage_tier",
    "line_tier",
    "trafo_tier",
    "transformer_tier",
    "overall_tier",
    "v_min_pu",
    "v_max_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "voltage_margin",
    "line_margin",
    "trafo_margin",
    "thermal_margin",
    "stress_score",
    "critical_node_id",
    "critical_edge_id",
    "critical_element_id",
    "critical_element_type",
    "v_min_bus_id",
    "v_max_bus_id",
    "pf_converged",
    "label_valid_for_gnn",
    "invalid_reason",
    "reason_if_not_valid",
    "pf_error",
    "vm_pu",
    "va_degree",
    "p_from_kw",
    "q_from_kvar",
    "p_to_kw",
    "q_to_kvar",
    "i_from_ka",
    "i_to_ka",
    "loading_percent",
    "loss_p_kw",
    "loss_q_kvar",
    "voltage_drop_pu",
    "thermal_violation",
    "voltage_low_violation",
    "voltage_high_violation",
    "boundary_target_hit",
    "target_overall_tier",
    "target_subtier",
    "stress_ladder_step",
    "opf_solver_status",
    "post_control_feasible",
    "served_fraction",
    "curtailment_kw",
]


def feature_policy() -> dict[str, Any]:
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "allowed_node_features": ALLOWED_NODE_FEATURES,
        "allowed_edge_features": ALLOWED_EDGE_FEATURES,
        "common_node_numeric_features": COMMON_NODE_NUMERIC_FEATURES,
        "common_edge_numeric_features": COMMON_EDGE_NUMERIC_FEATURES,
        "node_categorical_features": NODE_CATEGORICAL,
        "edge_categorical_features": EDGE_CATEGORICAL,
        "canonical_node_type_values": CANONICAL_NODE_TYPE_NAMES,
        "canonical_edge_type_values": CANONICAL_EDGE_TYPE_NAMES,
        "canonical_feeder_id_values": CANONICAL_FEEDER_NAMES,
        "metadata_only_fields": METADATA_ONLY_FIELDS,
        "forbidden_features": FORBIDDEN_FEATURES,
        "claims": {
            "critical": "Critical-state/stress-boundary surrogate only.",
            "sampled_or_all": "Sampled/all detail modes are required for full time-slice PF claims.",
            "opf_proxy": "EV curtailment/maximum-served proxy, not full AC OPF.",
        },
    }


def target_policy() -> dict[str, Any]:
    return {
        "node_targets": ["vm_pu"],
        "edge_targets": ["loading_percent", "p_from_kw", "q_from_kvar", "p_to_kw", "q_to_kvar"],
        "graph_regression_targets": [
            "v_min_pu",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "voltage_margin",
            "thermal_margin",
        ],
        "graph_class_target": "primary_class",
        "edge_loading_transform": "log1p_optional_for_loss",
        "scaler_fit_policy": "fit_on_training_split_only",
        "invalid_label_policy": "exclude label_valid_for_gnn == False from default PF training views",
    }


def save_policies(run_root: Path) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "feature_policy.json").write_text(json.dumps(feature_policy(), indent=2), encoding="utf-8")
    (run_root / "target_policy.json").write_text(json.dumps(target_policy(), indent=2), encoding="utf-8")


def assert_no_forbidden_features(columns: list[str], context: str) -> None:
    present = sorted(set(columns) & set(FORBIDDEN_FEATURES))
    if present:
        raise ValueError(f"Forbidden leakage features in {context}: {present}")


def _safe_numeric(
    df: pd.DataFrame,
    cols: list[str],
    *,
    require_present: bool = False,
    context: str = "numeric feature matrix",
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    missing = [col for col in cols if col not in df.columns]
    if require_present and missing and not df.empty:
        raise ValueError(f"Missing required {context} columns: {missing}")
    for col in cols:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            out[col] = 0.0
    return out[cols]


def _canonical_category_values(prefix: str, col: str) -> list[str]:
    if col == "feeder_id":
        return CANONICAL_FEEDER_NAMES
    if prefix == "node" and col == "node_type":
        return CANONICAL_NODE_TYPE_NAMES
    if prefix == "edge" and col == "edge_type":
        return CANONICAL_EDGE_TYPE_NAMES
    return []


def _canonicalise_category(series: pd.Series, canonical_values: list[str]) -> pd.Series:
    out = series.fillna("missing").astype(str).str.strip()
    out = out.mask(out.eq("") | out.str.lower().eq("nan"), "missing")
    if "other" in canonical_values:
        out = out.where(out.isin(canonical_values), "other")
    else:
        out = out.where(out.isin(canonical_values), "missing")
    return out


def _one_hot(df: pd.DataFrame, cols: list[str], prefix: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for col in cols:
        canonical_values = _canonical_category_values(prefix, col)
        if not canonical_values:
            continue
        if col in df.columns:
            series = _canonicalise_category(df[col], canonical_values)
        else:
            series = pd.Series("missing", index=df.index)
        dummies = pd.DataFrame(index=df.index)
        for value in canonical_values:
            dummies[f"{prefix}_{col}_{value}"] = series.eq(value).astype(float)
        parts.append(dummies)
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)


def build_node_feature_matrix(nodes: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric = _safe_numeric(
        nodes,
        COMMON_NODE_NUMERIC_FEATURES,
        require_present=True,
        context="node common-core feature",
    )
    categorical = _one_hot(nodes, NODE_CATEGORICAL, "node")
    matrix = pd.concat([numeric, categorical], axis=1)
    assert_no_forbidden_features(list(matrix.columns), "node feature matrix")
    return matrix.astype(float), list(matrix.columns)


def build_edge_feature_matrix(edges: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric = _safe_numeric(
        edges,
        COMMON_EDGE_NUMERIC_FEATURES,
        require_present=True,
        context="edge common-core feature",
    )
    categorical = _one_hot(edges, EDGE_CATEGORICAL, "edge")
    matrix = pd.concat([numeric, categorical], axis=1)
    assert_no_forbidden_features(list(matrix.columns), "edge feature matrix")
    return matrix.astype(float), list(matrix.columns)


def build_graph_summary(labels: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    valid_labels = labels[labels.get("label_valid_for_gnn", pd.Series(True, index=labels.index)).fillna(False).astype(bool)].copy()
    node_num = _safe_numeric(nodes, [col for col in ALLOWED_NODE_FEATURES if col in nodes.columns])
    node_num["graph_id"] = nodes["graph_id"].values
    edge_num = _safe_numeric(edges, [col for col in ALLOWED_EDGE_FEATURES if col in edges.columns])
    edge_num["graph_id"] = edges["graph_id"].values
    node_agg = node_num.groupby("graph_id").agg(["count", "mean", "sum", "max"]).reset_index()
    node_agg.columns = ["graph_id"] + [f"node_{a}_{b}" for a, b in node_agg.columns[1:]]
    edge_agg = edge_num.groupby("graph_id").agg(["count", "mean", "sum", "max"]).reset_index()
    edge_agg.columns = ["graph_id"] + [f"edge_{a}_{b}" for a, b in edge_agg.columns[1:]]
    summary = valid_labels.merge(node_agg, on="graph_id", how="left").merge(edge_agg, on="graph_id", how="left")
    feature_cols = [c for c in summary.columns if c.startswith("node_") or c.startswith("edge_")]
    assert_no_forbidden_features(feature_cols, "graph summary feature matrix")
    summary[feature_cols] = summary[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return summary, feature_cols


def make_views(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    valid = labels[labels.get("label_valid_for_gnn", pd.Series(True, index=labels.index)).fillna(False).astype(bool)].copy()
    views = {
        "pf_graph_screening": valid.copy(),
        "production_proxy_clean": valid[valid.get("production_proxy", False).fillna(False).astype(bool)].copy()
        if "production_proxy" in valid
        else valid.iloc[0:0].copy(),
        "stress_training_clean": valid[valid.get("stress_training", False).fillna(False).astype(bool)].copy()
        if "stress_training" in valid
        else valid.iloc[0:0].copy(),
        "synthetic_stress_clean": valid[valid.get("synthetic_stress", False).fillna(False).astype(bool)].copy()
        if "synthetic_stress" in valid
        else valid.iloc[0:0].copy(),
        "deployment_screening_combined": valid.copy(),
    }
    if "pf_dataset_view" in valid.columns:
        views["pf_critical_state_live"] = valid[valid["pf_dataset_view"].astype(str).str.contains("CRITICAL", na=False)].copy()
        views["pf_sampled_or_alltime_diagnostic"] = valid[
            valid["pf_dataset_view"].astype(str).str.contains("TIME|SAMPLED|ALL", na=False)
        ].copy()
    else:
        views["pf_critical_state_live"] = valid.copy()
        views["pf_sampled_or_alltime_diagnostic"] = valid.iloc[0:0].copy()
    return views
