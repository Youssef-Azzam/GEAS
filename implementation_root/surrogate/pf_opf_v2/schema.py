from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import REQUIRED_PF_FILES


def _parquet_path_present(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        return any(path.rglob("*.parquet"))
    return path.stat().st_size > 0


def _duplicate_count(df: pd.DataFrame, keys: list[str]) -> int:
    if not set(keys).issubset(df.columns):
        return -1
    return int(df.duplicated(keys).sum())


def validate_root(root: Path, scenario_suite: str, actual_area_count: int, strict: bool = True) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root_path": str(root),
        "passed": True,
        "blocking_errors": [],
        "warnings": [],
        "file_rows": {},
        "duplicate_counts": {},
        "missing_value_counts": {},
    }
    for filename in REQUIRED_PF_FILES:
        path = root / filename
        if not _parquet_path_present(path):
            report["blocking_errors"].append(f"missing_or_empty:{filename}")
    if report["blocking_errors"]:
        report["passed"] = False
        return report

    labels = pd.read_parquet(root / "labels.parquet")
    nodes = pd.read_parquet(root / "pf_node_labels.parquet")
    edges = pd.read_parquet(root / "pf_edge_labels.parquet")
    per_step = pd.read_parquet(root / "per_step_summary.parquet")
    margins = pd.read_parquet(root / "timeseries_margins.parquet")
    ladder = pd.read_parquet(root / "boundary_ladder_summary.parquet")
    tables = {
        "labels": labels,
        "pf_node_labels": nodes,
        "pf_edge_labels": edges,
        "per_step_summary": per_step,
        "timeseries_margins": margins,
        "boundary_ladder_summary": ladder,
    }
    report["file_rows"] = {name: int(len(df)) for name, df in tables.items()}

    label_key = ["graph_id"] if "graph_id" in labels.columns else ["scenario_id"]
    report["duplicate_counts"]["labels"] = _duplicate_count(labels, label_key)
    report["duplicate_counts"]["pf_node_labels"] = _duplicate_count(nodes, ["graph_id", "time_index", "node_id"])
    report["duplicate_counts"]["pf_edge_labels"] = _duplicate_count(edges, ["graph_id", "time_index", "edge_id"])
    for name, count in report["duplicate_counts"].items():
        if count not in (0, -1):
            report["blocking_errors"].append(f"duplicate_keys:{name}:{count}")
        elif count == -1:
            report["blocking_errors"].append(f"missing_key_columns:{name}")

    for name, df in tables.items():
        if "secondary_area_id" in df.columns:
            missing = int(df["secondary_area_id"].isna().sum())
            report["missing_value_counts"][f"{name}.secondary_area_id"] = missing
            if missing:
                report["blocking_errors"].append(f"null_secondary_area_id:{name}:{missing}")

    valid_nodes = nodes[nodes.get("label_valid_for_gnn", pd.Series(True, index=nodes.index)).fillna(False).astype(bool)]
    valid_edges = edges[edges.get("label_valid_for_gnn", pd.Series(True, index=edges.index)).fillna(False).astype(bool)]
    if "vm_pu" in valid_nodes:
        vm_missing = int(valid_nodes["vm_pu"].isna().sum())
        report["missing_value_counts"]["pf_node_labels.vm_pu_valid"] = vm_missing
        if vm_missing:
            report["blocking_errors"].append(f"null_valid_node_vm_pu:{vm_missing}")
    else:
        report["blocking_errors"].append("missing_node_target:vm_pu")
    if "loading_percent" in valid_edges:
        loading_missing = int(valid_edges["loading_percent"].isna().sum())
        report["missing_value_counts"]["pf_edge_labels.loading_percent_valid"] = loading_missing
        if loading_missing:
            report["blocking_errors"].append(f"null_valid_edge_loading_percent:{loading_missing}")
    else:
        report["blocking_errors"].append("missing_edge_target:loading_percent")
    for col in ("length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"):
        if col not in valid_edges.columns:
            report["blocking_errors"].append(f"missing_edge_parameter:{col}")
        else:
            missing = int(valid_edges[col].isna().sum())
            report["missing_value_counts"][f"pf_edge_labels.{col}_valid"] = missing
            if missing:
                report["blocking_errors"].append(f"null_valid_edge_parameter:{col}:{missing}")

    if scenario_suite == "pf_surrogate_v2" and actual_area_count:
        expected = int(actual_area_count) * 22
        actual = int(len(labels))
        report["expected_labels"] = expected
        if actual != expected:
            report["blocking_errors"].append(f"label_count_expected_{expected}_actual_{actual}")
    elif scenario_suite.startswith("pf_surrogate_v2"):
        per_area = len(labels) / max(int(actual_area_count or 1), 1)
        report["warnings"].append(
            f"{scenario_suite} has {per_area:.1f} labels/area; treat as core/subset unless manifest documents full 22-scenario v2."
        )

    report["passed"] = len(report["blocking_errors"]) == 0
    if strict and not report["passed"]:
        report["blocking_failure"] = True
    return report


def audit_roots(registry: pd.DataFrame, strict: bool = True) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for _, row in registry[registry["status"].eq("eligible")].iterrows():
        result = validate_root(
            Path(row["root_path"]),
            str(row.get("scenario_suite") or ""),
            int(row.get("actual_area_count") or 0),
            strict=strict,
        )
        rows.append(result)
    return {
        "root_reports": rows,
        "passed_roots": [item["root_path"] for item in rows if item.get("passed")],
        "failed_roots": [item["root_path"] for item in rows if not item.get("passed")],
        "blocking_failure": any(not item.get("passed") for item in rows),
    }


def load_combined_roots(root_paths: list[str]) -> dict[str, pd.DataFrame]:
    frames: dict[str, list[pd.DataFrame]] = {
        "labels": [],
        "pf_node_labels": [],
        "pf_edge_labels": [],
        "per_step_summary": [],
        "timeseries_margins": [],
        "boundary_ladder_summary": [],
    }
    file_map = {
        "labels": "labels.parquet",
        "pf_node_labels": "pf_node_labels.parquet",
        "pf_edge_labels": "pf_edge_labels.parquet",
        "per_step_summary": "per_step_summary.parquet",
        "timeseries_margins": "timeseries_margins.parquet",
        "boundary_ladder_summary": "boundary_ladder_summary.parquet",
    }
    for root_text in root_paths:
        root = Path(root_text)
        for key, filename in file_map.items():
            path = root / filename
            df = pd.read_parquet(path)
            df["source_root"] = str(root)
            frames[key].append(df)
    return {
        key: pd.concat(values, ignore_index=True) if values else pd.DataFrame()
        for key, values in frames.items()
    }
