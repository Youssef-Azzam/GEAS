"""Validate PF-surrogate v2 topology/scenario/label outputs.

This script is intentionally small-run friendly. It checks schema, counts,
duplicate keys, boundary ladder coverage, OPF-proxy smoke outputs when present,
and writes the reports required before any 100-area or remote run is claimed
ready.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "implementation_root" / "reports"

REQUIRED_NODE_COLUMNS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "area_offset",
    "shard_id",
    "worker_id",
    "time_index",
    "is_critical_time",
    "critical_time_index",
    "node_id",
    "pandapower_bus_id",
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
    "vm_pu",
    "va_degree",
    "voltage_low_violation",
    "voltage_high_violation",
    "label_valid_for_gnn",
    "invalid_reason",
]

REQUIRED_EDGE_COLUMNS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "area_offset",
    "shard_id",
    "worker_id",
    "time_index",
    "is_critical_time",
    "critical_time_index",
    "edge_id",
    "from_node_id",
    "to_node_id",
    "edge_type",
    "feeder_id",
    "length_km",
    "r_ohm_per_km",
    "x_ohm_per_km",
    "max_i_ka",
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
    "label_valid_for_gnn",
    "invalid_reason",
]

REQUIRED_GRAPH_COLUMNS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "time_index",
    "critical_time_index",
    "scenario_family",
    "production_proxy",
    "stress_training",
    "synthetic_stress",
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
    "critical_node_id",
    "critical_edge_id",
    "critical_element_type",
    "pf_converged",
    "label_valid_for_gnn",
    "invalid_reason",
    "visual_hard",
    "density_hard",
    "topology_hard",
    "leakage_status",
    "boundary_target",
    "boundary_target_hit",
    "target_subtier",
    "stress_ladder_step",
]

EXCLUDE_FROM_DEFAULT_MODEL_FEATURES = [
    "primary_class",
    "v_min_pu",
    "v_max_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "voltage_margin",
    "thermal_margin",
    "line_margin",
    "trafo_margin",
    "critical_node_id",
    "critical_edge_id",
    "critical_element_id",
    "boundary_target",
    "target_subtier",
    "boundary_target_hit",
    "stop_if_overall_tier_at_least",
    "stress_ladder_step",
    "scenario_family",
    "voltage_tier",
    "line_tier",
    "trafo_tier",
    "transformer_tier",
    "overall_tier",
    "stress_score",
    "post_control_primary_class",
    "post_control_v_min_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
    "objective_total",
    "curtailment_cost",
    "voltage_penalty",
    "thermal_penalty",
    "unserved_energy_penalty",
]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_parquet_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def missing_columns(df: pd.DataFrame, required: list[str]) -> list[str]:
    return [column for column in required if column not in df.columns]


def duplicate_count(df: pd.DataFrame, keys: list[str]) -> int:
    if df.empty or any(key not in df.columns for key in keys):
        return 0
    return int(df.duplicated(keys).sum())


def null_count(df: pd.DataFrame, column: str) -> int:
    if df.empty or column not in df.columns:
        return 0
    return int(df[column].isna().sum())


def invalid_reason_counts(labels: pd.DataFrame, node_labels: pd.DataFrame, edge_labels: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, df in [("labels", labels), ("nodes", node_labels), ("edges", edge_labels)]:
        if df.empty or "invalid_reason" not in df.columns:
            out[name] = {}
            continue
        parts: dict[str, int] = {}
        for value in df.loc[~df.get("label_valid_for_gnn", True).astype(bool), "invalid_reason"].fillna("").astype(str):
            for item in value.split(";"):
                if item:
                    parts[item] = parts.get(item, 0) + 1
        out[name] = parts
    return out


def write_schema_contract() -> dict[str, Any]:
    contract = {
        "artifact": "pf_surrogate_v2_schema_contract",
        "generated_at_utc": now_utc(),
        "pf_node_labels_required_columns": REQUIRED_NODE_COLUMNS,
        "pf_edge_labels_required_columns": REQUIRED_EDGE_COLUMNS,
        "labels_required_columns": REQUIRED_GRAPH_COLUMNS,
        "pf_detail_modes": {
            "critical": "PF_CRITICAL_STATE; one node/edge state per scenario at critical_time_index.",
            "sampled": "PF_SAMPLED_TIME_SLICE; critical, peak base, peak EV, seeded random, and boundary-proxy time slices.",
            "all": "PF_TIME_SLICE; every scenario/time_index, partitioned by secondary_area_id.",
        },
    }
    write_json(REPORTS / "pf_surrogate_v2_schema_contract.json", contract)
    lines = [
        "# PF Surrogate v2 Schema Contract",
        "",
        f"Generated: `{contract['generated_at_utc']}`",
        "",
        "## PF Detail Modes",
        "",
        *[f"- `{key}`: {value}" for key, value in contract["pf_detail_modes"].items()],
        "",
        "## Node Labels",
        "",
        *[f"- `{column}`" for column in REQUIRED_NODE_COLUMNS],
        "",
        "## Edge Labels",
        "",
        *[f"- `{column}`" for column in REQUIRED_EDGE_COLUMNS],
        "",
        "## Graph Labels",
        "",
        *[f"- `{column}`" for column in REQUIRED_GRAPH_COLUMNS],
    ]
    (REPORTS / "pf_surrogate_v2_schema_contract.md").write_text("\n".join(lines), encoding="utf-8")
    return contract


def write_feature_policy() -> dict[str, Any]:
    policy = {
        "artifact": "pf_surrogate_v2_leakage_feature_policy",
        "generated_at_utc": now_utc(),
        "EXCLUDE_FROM_DEFAULT_MODEL_FEATURES": EXCLUDE_FROM_DEFAULT_MODEL_FEATURES,
        "allowed_uses_for_excluded_fields": "stratified evaluation, sampling, reweighting, diagnostics, and reporting only.",
        "default_rule": "PF/OPF result fields and scenario target hints are never default model input features.",
    }
    write_json(REPORTS / "pf_surrogate_v2_leakage_feature_policy.json", policy)
    lines = [
        "# PF Surrogate v2 Leakage Feature Policy",
        "",
        f"Generated: `{policy['generated_at_utc']}`",
        "",
        policy["default_rule"],
        "",
        "## EXCLUDE_FROM_DEFAULT_MODEL_FEATURES",
        "",
        *[f"- `{column}`" for column in EXCLUDE_FROM_DEFAULT_MODEL_FEATURES],
    ]
    (REPORTS / "pf_surrogate_v2_leakage_feature_policy.md").write_text("\n".join(lines), encoding="utf-8")
    return policy


def validate(args: argparse.Namespace) -> dict[str, Any]:
    topology_root = Path(args.topology_root)
    scenario_root = Path(args.scenario_root)
    label_root = Path(args.label_root)
    manifest = read_parquet_if_exists(scenario_root / "scenario_manifest.parquet")
    labels = read_parquet_if_exists(label_root / "labels.parquet")
    node_labels = read_parquet_if_exists(label_root / "pf_node_labels.parquet")
    edge_labels = read_parquet_if_exists(label_root / "pf_edge_labels.parquet")
    boundary = read_parquet_if_exists(label_root / "boundary_ladder_summary.parquet")
    run_manifest_path = label_root / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.exists() else {}

    actual_area_count = int(manifest["secondary_area_id"].nunique()) if not manifest.empty else 0
    expected_scenarios = actual_area_count * int(args.scenarios_per_area)
    valid_nodes = node_labels[node_labels.get("label_valid_for_gnn", pd.Series(False, index=node_labels.index)).fillna(False).astype(bool)] if not node_labels.empty else pd.DataFrame()
    valid_edges = edge_labels[edge_labels.get("label_valid_for_gnn", pd.Series(False, index=edge_labels.index)).fillna(False).astype(bool)] if not edge_labels.empty else pd.DataFrame()

    checks = {
        "scenario_count_matches_expected": int(len(manifest)) == expected_scenarios,
        "label_count_matches_scenarios": int(len(labels)) == int(len(manifest)) and len(labels) > 0,
        "node_labels_exist": not node_labels.empty,
        "edge_labels_exist": not edge_labels.empty,
        "node_schema_ok": not missing_columns(node_labels, REQUIRED_NODE_COLUMNS),
        "edge_schema_ok": not missing_columns(edge_labels, REQUIRED_EDGE_COLUMNS),
        "graph_schema_ok": not missing_columns(labels, REQUIRED_GRAPH_COLUMNS),
        "labels_unique_scenario_id": duplicate_count(labels, ["scenario_id"]) == 0,
        "node_keys_unique": duplicate_count(node_labels, ["graph_id", "time_index", "node_id"]) == 0,
        "edge_keys_unique": duplicate_count(edge_labels, ["graph_id", "time_index", "edge_id"]) == 0,
        "no_null_scenario_ids": null_count(labels, "scenario_id") == 0 and null_count(node_labels, "scenario_id") == 0 and null_count(edge_labels, "scenario_id") == 0,
        "no_null_secondary_area_id": null_count(labels, "secondary_area_id") == 0 and null_count(node_labels, "secondary_area_id") == 0 and null_count(edge_labels, "secondary_area_id") == 0,
        "no_null_valid_vm_pu": valid_nodes.empty or int(valid_nodes["vm_pu"].isna().sum()) == 0,
        "no_null_valid_loading": valid_edges.empty or int(valid_edges["loading_percent"].isna().sum()) == 0,
        "no_nonpositive_valid_line_length": valid_edges.empty or bool((pd.to_numeric(valid_edges["length_km"], errors="coerce") > 0.0).all()),
        "no_missing_valid_edge_rx_rating": valid_edges.empty
        or bool(valid_edges[["r_ohm_per_km", "x_ohm_per_km", "max_i_ka"]].notna().all().all()),
        "boundary_ladder_summary_exists": not boundary.empty,
        "near_count_reported": "NEAR" in labels.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "invalid_reasons_exist_for_invalid": bool(
            labels.loc[~labels.get("label_valid_for_gnn", pd.Series(True, index=labels.index)).fillna(False).astype(bool), "invalid_reason"].fillna("").astype(str).ne("").all()
        )
        if not labels.empty and "invalid_reason" in labels.columns
        else False,
        "visual_skip_semantics_correct": str(run_manifest.get("visual_review_status")) != "passed",
        "no_false_resume_warnings": run_manifest.get("completion_status") == "COMPLETE",
    }
    boundary_hits = {}
    if not labels.empty and "target_subtier" in labels.columns:
        bt = labels[labels.get("boundary_target", pd.Series(False, index=labels.index)).fillna(False).astype(bool)].copy()
        if not bt.empty:
            boundary_hits = (
                bt.groupby("target_subtier")["boundary_target_hit"]
                .agg(["count", "sum", "mean"])
                .reset_index()
                .to_dict("records")
            )
    report = {
        "artifact": "pf_surrogate_v2_fix_validation_report",
        "generated_at_utc": now_utc(),
        "topology_root": str(topology_root),
        "scenario_root": str(scenario_root),
        "label_root": str(label_root),
        "actual_area_count": actual_area_count,
        "scenario_count": int(len(manifest)),
        "expected_scenario_count": expected_scenarios,
        "label_count": int(len(labels)),
        "node_label_count": int(len(node_labels)),
        "edge_label_count": int(len(edge_labels)),
        "class_distribution": labels.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "scenario_family_distribution": manifest.get("scenario_family", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "production_proxy_count": int(manifest.get("production_proxy", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if not manifest.empty else 0,
        "stress_training_count": int(manifest.get("stress_training", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if not manifest.empty else 0,
        "synthetic_stress_count": int(manifest.get("synthetic_stress", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if not manifest.empty else 0,
        "near_count": int(labels.get("primary_class", pd.Series(dtype=str)).astype(str).eq("NEAR").sum()) if not labels.empty else 0,
        "boundary_target_hit_rates_by_target_subtier": boundary_hits,
        "boundary_ladder_availability": {
            "rows": int(len(boundary)),
            "first_near_or_worse_available": int(boundary.get("first_near_or_worse_ladder_step", pd.Series(dtype=float)).notna().sum()) if not boundary.empty else 0,
            "first_violation_available": int(boundary.get("first_violation_ladder_step", pd.Series(dtype=float)).notna().sum()) if not boundary.empty else 0,
            "last_safe_available": int(boundary.get("last_safe_ladder_step", pd.Series(dtype=float)).notna().sum()) if not boundary.empty else 0,
        },
        "pf_convergence_rate": float(labels.get("pf_converged", pd.Series(dtype=bool)).fillna(False).astype(bool).mean()) if not labels.empty else 0.0,
        "label_valid_for_gnn_count": int(labels.get("label_valid_for_gnn", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if not labels.empty else 0,
        "invalid_reason_counts": invalid_reason_counts(labels, node_labels, edge_labels),
        "missing_node_columns": missing_columns(node_labels, REQUIRED_NODE_COLUMNS),
        "missing_edge_columns": missing_columns(edge_labels, REQUIRED_EDGE_COLUMNS),
        "missing_graph_columns": missing_columns(labels, REQUIRED_GRAPH_COLUMNS),
        "duplicate_counts": {
            "labels_scenario_id": duplicate_count(labels, ["scenario_id"]),
            "labels_graph_id": duplicate_count(labels, ["graph_id"]) if "graph_id" in labels.columns else None,
            "node_key": duplicate_count(node_labels, ["graph_id", "time_index", "node_id"]),
            "edge_key": duplicate_count(edge_labels, ["graph_id", "time_index", "edge_id"]),
        },
        "checks": checks,
        "passed": bool(all(checks.values())),
    }
    write_json(REPORTS / "pf_surrogate_v2_fix_validation_report.json", report)
    lines = [
        "# PF Surrogate v2 Fix Validation Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        f"- Passed: `{report['passed']}`",
        f"- Areas: `{actual_area_count}`",
        f"- Scenario count: `{len(manifest)}` / expected `{expected_scenarios}`",
        f"- Labels: `{len(labels)}`",
        f"- Node labels: `{len(node_labels)}`",
        f"- Edge labels: `{len(edge_labels)}`",
        f"- Class distribution: `{report['class_distribution']}`",
        f"- NEAR count: `{report['near_count']}`",
        f"- GNN-valid labels: `{report['label_valid_for_gnn_count']}`",
        "",
        "## Checks",
        "",
        *[f"- `{key}`: `{value}`" for key, value in checks.items()],
    ]
    (REPORTS / "pf_surrogate_v2_fix_validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def write_resume_guard_report(validation: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "artifact": "pf_surrogate_v2_resume_guard_report",
        "generated_at_utc": now_utc(),
        "strict_manifest_fields_required": [
            "code_hash",
            "command_line",
            "scenario_suite",
            "pf_detail_mode",
            "source_vm_pu",
            "requested_area_count",
            "area_offset",
            "actual_area_count",
            "selected_area_ids_hash",
            "source_snapshot_hashes",
            "scenario_count_expected",
            "scenario_count_actual",
            "label_count_actual",
            "node_label_count_actual",
            "edge_label_count_actual",
            "created_at_utc",
            "completed_at_utc",
            "completion_status",
        ],
        "validation_passed": bool(validation.get("passed")),
        "resume_guard_status": "PASS" if validation.get("checks", {}).get("no_false_resume_warnings") else "BLOCKED_FALSE_RESUME_RISK",
    }
    write_json(REPORTS / "pf_surrogate_v2_resume_guard_report.json", payload)
    lines = [
        "# PF Surrogate v2 Resume Guard Report",
        "",
        f"Generated: `{payload['generated_at_utc']}`",
        "",
        f"- Resume guard status: `{payload['resume_guard_status']}`",
        f"- Validation passed: `{payload['validation_passed']}`",
    ]
    (REPORTS / "pf_surrogate_v2_resume_guard_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-root", required=True)
    parser.add_argument("--scenario-root", required=True)
    parser.add_argument("--label-root", required=True)
    parser.add_argument("--scenarios-per-area", type=int, default=22)
    args = parser.parse_args()
    write_schema_contract()
    write_feature_policy()
    validation = validate(args)
    write_resume_guard_report(validation)
    print(json.dumps({"passed": validation["passed"], "checks": validation["checks"]}, indent=2))
    return 0 if validation["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
