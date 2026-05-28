"""Export PF-surrogate v2 labels into GNN-ready feature/target tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validate_pf_surrogate_v2_outputs import EXCLUDE_FROM_DEFAULT_MODEL_FEATURES


NODE_TARGET_COLUMNS = ["graph_id", "scenario_id", "time_index", "node_id", "vm_pu", "va_degree", "voltage_low_violation", "voltage_high_violation"]
EDGE_TARGET_COLUMNS = [
    "graph_id",
    "scenario_id",
    "time_index",
    "edge_id",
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
]
GRAPH_TARGET_COLUMNS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "time_index",
    "primary_class",
    "voltage_tier",
    "line_tier",
    "transformer_tier",
    "v_min_pu",
    "v_max_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "total_loss_kw",
    "voltage_margin",
    "thermal_margin",
    "pf_converged",
    "label_valid_for_gnn",
]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def split_for_area(area_id: str) -> str:
    value = int(hashlib.sha256(str(area_id).encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 70:
        return "train"
    if value < 80:
        return "validation"
    if value < 90:
        return "calibration"
    return "test"


def stats_for(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for column in columns:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        if values.notna().sum() == 0:
            continue
        out[column] = {
            "count": int(values.notna().sum()),
            "mean": float(values.mean()),
            "std": float(values.std() or 0.0),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return out


def leakage_audit(graph_features: pd.DataFrame, node_features: pd.DataFrame, edge_features: pd.DataFrame, splits: pd.DataFrame) -> dict[str, Any]:
    input_columns = set(graph_features.columns) | set(node_features.columns) | set(edge_features.columns)
    leaked = sorted(input_columns.intersection(EXCLUDE_FROM_DEFAULT_MODEL_FEATURES))
    split_by_area = splits.groupby("secondary_area_id")["split"].nunique() if not splits.empty else pd.Series(dtype=int)
    checks = {
        "excluded_columns_absent_from_default_features": len(leaked) == 0,
        "secondary_area_id_not_split_across_partitions": bool((split_by_area <= 1).all()) if len(split_by_area) else True,
        "graph_ids_unique": int(splits.duplicated("graph_id").sum()) == 0 if "graph_id" in splits.columns else False,
    }
    return {
        "artifact": "pf_surrogate_v2_leakage_audit",
        "generated_at_utc": now_utc(),
        "passed": bool(all(checks.values())),
        "checks": checks,
        "leaked_default_feature_columns": leaked,
    }


def export_dataset(args: argparse.Namespace) -> dict[str, Any]:
    label_root = Path(args.label_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    labels = pd.read_parquet(label_root / "labels.parquet")
    node_labels = pd.read_parquet(label_root / "pf_node_labels.parquet")
    edge_labels = pd.read_parquet(label_root / "pf_edge_labels.parquet")

    valid_graph_ids = set(labels.loc[labels["label_valid_for_gnn"].astype(bool), "graph_id"].astype(str))
    node_labels = node_labels[node_labels["graph_id"].astype(str).isin(valid_graph_ids)].copy()
    edge_labels = edge_labels[edge_labels["graph_id"].astype(str).isin(valid_graph_ids)].copy()
    labels = labels[labels["graph_id"].astype(str).isin(valid_graph_ids)].copy()

    graph_feature_columns = [
        "graph_id",
        "scenario_id",
        "secondary_area_id",
        "time_index",
        "production_proxy",
        "stress_training",
        "synthetic_stress",
        "synthetic_ev_session",
        "admd_kw_per_customer",
        "source_vm_pu",
    ]
    node_feature_columns = [
        "graph_id",
        "scenario_id",
        "secondary_area_id",
        "time_index",
        "node_id",
        "node_type",
        "feeder_id",
        "depth_to_root",
        "path_r_ohm_to_root",
        "path_x_ohm_to_root",
        "base_p_kw",
        "base_q_kvar",
        "ev_p_kw",
        "ev_q_kvar",
        "total_p_kw",
        "total_q_kvar",
    ]
    edge_feature_columns = [
        "graph_id",
        "scenario_id",
        "secondary_area_id",
        "time_index",
        "edge_id",
        "from_node_id",
        "to_node_id",
        "edge_type",
        "feeder_id",
        "length_km",
        "r_ohm_per_km",
        "x_ohm_per_km",
        "max_i_ka",
    ]

    graph_features = labels[[column for column in graph_feature_columns if column in labels.columns]].copy()
    node_features = node_labels[[column for column in node_feature_columns if column in node_labels.columns]].copy()
    edge_features = edge_labels[[column for column in edge_feature_columns if column in edge_labels.columns]].copy()
    pf_node_targets = node_labels[[column for column in NODE_TARGET_COLUMNS if column in node_labels.columns]].copy()
    pf_edge_targets = edge_labels[[column for column in EDGE_TARGET_COLUMNS if column in edge_labels.columns]].copy()
    pf_graph_targets = labels[[column for column in GRAPH_TARGET_COLUMNS if column in labels.columns]].copy()

    splits = labels[["graph_id", "scenario_id", "secondary_area_id"]].drop_duplicates().copy()
    splits["split"] = splits["secondary_area_id"].map(split_for_area)

    graph_features.to_parquet(output_root / "graph_features.parquet", index=False)
    node_features.to_parquet(output_root / "node_features.parquet", index=False)
    edge_features.to_parquet(output_root / "edge_features.parquet", index=False)
    pf_node_targets.to_parquet(output_root / "pf_node_targets.parquet", index=False)
    pf_edge_targets.to_parquet(output_root / "pf_edge_targets.parquet", index=False)
    pf_graph_targets.to_parquet(output_root / "pf_graph_targets.parquet", index=False)
    splits.to_parquet(output_root / "splits.parquet", index=False)

    feature_policy = {
        "artifact": "pf_surrogate_v2_feature_policy",
        "generated_at_utc": now_utc(),
        "default_graph_feature_columns": [column for column in graph_features.columns if column not in {"graph_id", "scenario_id", "secondary_area_id"}],
        "default_node_feature_columns": [column for column in node_features.columns if column not in {"graph_id", "scenario_id", "secondary_area_id", "node_id"}],
        "default_edge_feature_columns": [column for column in edge_features.columns if column not in {"graph_id", "scenario_id", "secondary_area_id", "edge_id", "from_node_id", "to_node_id"}],
        "EXCLUDE_FROM_DEFAULT_MODEL_FEATURES": EXCLUDE_FROM_DEFAULT_MODEL_FEATURES,
    }
    target_policy = {
        "artifact": "pf_surrogate_v2_target_policy",
        "generated_at_utc": now_utc(),
        "pf_node_targets": [column for column in pf_node_targets.columns if column not in {"graph_id", "scenario_id", "time_index", "node_id"}],
        "pf_edge_targets": [column for column in pf_edge_targets.columns if column not in {"graph_id", "scenario_id", "time_index", "edge_id"}],
        "pf_graph_targets": [column for column in pf_graph_targets.columns if column not in {"graph_id", "scenario_id", "secondary_area_id", "time_index"}],
    }
    feature_stats = {
        "graph": stats_for(graph_features, feature_policy["default_graph_feature_columns"]),
        "node": stats_for(node_features, feature_policy["default_node_feature_columns"]),
        "edge": stats_for(edge_features, feature_policy["default_edge_feature_columns"]),
    }
    target_stats = {
        "node": stats_for(pf_node_targets, target_policy["pf_node_targets"]),
        "edge": stats_for(pf_edge_targets, target_policy["pf_edge_targets"]),
        "graph": stats_for(pf_graph_targets, target_policy["pf_graph_targets"]),
    }
    leakage = leakage_audit(graph_features, node_features, edge_features, splits)
    write_json(output_root / "feature_policy.json", feature_policy)
    write_json(output_root / "target_policy.json", target_policy)
    write_json(output_root / "feature_stats.json", feature_stats)
    write_json(output_root / "target_stats.json", target_stats)
    write_json(output_root / "leakage_audit.json", leakage)
    (output_root / "leakage_audit.md").write_text(
        "\n".join(
            [
                "# PF Surrogate v2 Leakage Audit",
                "",
                f"Generated: `{leakage['generated_at_utc']}`",
                "",
                f"- Passed: `{leakage['passed']}`",
                f"- Checks: `{leakage['checks']}`",
                f"- Leaked default feature columns: `{leakage['leaked_default_feature_columns']}`",
            ]
        ),
        encoding="utf-8",
    )
    report = {
        "artifact": "pf_surrogate_v2_dataset_export",
        "generated_at_utc": now_utc(),
        "output_root": str(output_root),
        "graph_count": int(len(graph_features)),
        "node_feature_rows": int(len(node_features)),
        "edge_feature_rows": int(len(edge_features)),
        "leakage_passed": bool(leakage["passed"]),
    }
    write_json(output_root / "dataset_export_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    report = export_dataset(args)
    print(json.dumps(report, indent=2))
    return 0 if report["leakage_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
