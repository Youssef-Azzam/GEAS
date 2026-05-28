"""Final Phase 1 GNN training graph export."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.audit_phase3_9_gnn_readiness import (
    ALLOW_LABEL_BANK_EXPANSION,
    ALLOW_SERIOUS_GNN_TRAINING,
    ALLOW_SMOKE_BASELINE_ONLY,
    audit_phase3_9_gnn_readiness,
)


GNN_TABLE_ORDER = [
    "gnn_node_features",
    "gnn_edge_index",
    "gnn_edge_features",
    "gnn_graph_labels",
    "gnn_train_val_test_split",
    "gnn_export_manifest",
]


def export_gnn_training_graph(
    *,
    implementation_root: Path,
    export_snapshot_id: str | None = None,
    topology36_snapshot_id: str | None = None,
    scenario_batch_id: str | None = None,
    validation_snapshot_id: str | None = None,
    enforce_readiness: bool = True,
    allow_smoke_baseline_export: bool = False,
) -> dict[str, Any]:
    implementation_root = Path(implementation_root)
    export_snapshot_id = export_snapshot_id or _utc_snapshot_id()
    topology_meta = _load_topology_meta(implementation_root, topology36_snapshot_id)
    phase4_meta = _load_phase4_meta(implementation_root, scenario_batch_id)
    phase5_meta = _load_phase5_meta(implementation_root, validation_snapshot_id)
    readiness = audit_phase3_9_gnn_readiness(implementation_root, write_report=True)
    allowed_verdicts = {ALLOW_SERIOUS_GNN_TRAINING}
    if allow_smoke_baseline_export:
        allowed_verdicts.update({ALLOW_SMOKE_BASELINE_ONLY, ALLOW_LABEL_BANK_EXPANSION})
    if enforce_readiness and readiness["final_verdict"] not in allowed_verdicts:
        raise RuntimeError(
            "GNN export blocked by Phase 3.9 readiness gates: "
            f"{readiness['final_verdict']}. See "
            f"{readiness.get('paths', {}).get('json', 'surrogate/readiness report')}."
        )

    topology_root = Path(str(topology_meta["topology_root"]))
    scenario_root = Path(str(phase4_meta["scenario_root"]))
    solver_root = Path(str(phase4_meta["solver_root"]))
    validation_root = Path(str(phase5_meta.get("validation_root", "")))

    node_features = pd.read_parquet(topology_root / "gnn_node_features.parquet").copy()
    edge_index = pd.read_parquet(topology_root / "gnn_edge_index.parquet").copy()
    edge_features = pd.read_parquet(topology_root / "gnn_edge_features.parquet").copy()
    manifest = pd.read_parquet(scenario_root / "scenario_manifest.parquet")
    solver = pd.read_parquet(solver_root / "solver_scenario_summary.parquet")
    uncertainty = _read_optional(validation_root / "uncertainty_registry.parquet")

    graph_labels = _build_graph_labels(manifest, solver)
    split = _build_split(node_features)
    node_features = node_features.merge(graph_labels[["ukpn_region_id", "region_label_id"]], on="ukpn_region_id", how="left")
    node_features["region_label_id"] = node_features["region_label_id"].fillna("").astype(str)
    node_features["source_snapshot_ids"] = json.dumps(_snapshot_ids(topology_meta, phase4_meta, phase5_meta), sort_keys=True)
    edge_features["source_snapshot_ids"] = json.dumps(_snapshot_ids(topology_meta, phase4_meta, phase5_meta), sort_keys=True)

    export_manifest = pd.DataFrame(
        [
            {
                "gnn_export_snapshot_id": export_snapshot_id,
                "topology38_snapshot_id": topology_meta.get("topology38_snapshot_id", ""),
                "topology37_snapshot_id": topology_meta.get("topology37_snapshot_id", ""),
                "topology36_snapshot_id": topology_meta.get("topology36_snapshot_id", ""),
                "scenario_batch_id": phase4_meta.get("scenario_batch_id", ""),
                "validation_snapshot_id": phase5_meta.get("validation_snapshot_id", ""),
                "node_count": int(len(node_features)),
                "directed_edge_count": int(len(edge_index)),
                "edge_feature_count": int(len(edge_features)),
                "region_label_count": int(len(graph_labels)),
                "is_bidirectional_edge_index": True,
                "feature_schema_version": "phase1_gnn_v1",
                "label_schema_version": "phase1_region_stress_labels_v1",
                "train_val_test_policy": "deterministic_region_hash_70_15_15",
                "truth_status": "gnn_ready_representative_hybrid_twin",
                "route_truth_status": topology_meta.get("route_truth_status", "synthetic_not_observed_ukpn_cable"),
                "limitation_flags": "representative_topology;synthetic_cables;road_constrained_where_available;balanced_ac_pf_labels",
                "phase3_9_gnn_readiness_verdict": readiness["final_verdict"],
                "phase3_9_gnn_readiness_report": readiness.get("paths", {}).get("json", ""),
                "uncertainty_rows_used": int(len(uncertainty)),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_snapshot_ids": json.dumps(_snapshot_ids(topology_meta, phase4_meta, phase5_meta), sort_keys=True),
            }
        ]
    )

    tables = {
        "gnn_node_features": node_features,
        "gnn_edge_index": edge_index,
        "gnn_edge_features": edge_features,
        "gnn_graph_labels": graph_labels,
        "gnn_train_val_test_split": split,
        "gnn_export_manifest": export_manifest,
    }
    export_root = implementation_root / "gnn" / "phase1" / f"snapshot={export_snapshot_id}"
    export_root.mkdir(parents=True, exist_ok=True)
    paths = _write_tables(tables, export_root)
    latest = {
        "gnn_export_snapshot_id": export_snapshot_id,
        "topology38_snapshot_id": topology_meta.get("topology38_snapshot_id", ""),
        "topology37_snapshot_id": topology_meta.get("topology37_snapshot_id", ""),
        "topology36_snapshot_id": topology_meta.get("topology36_snapshot_id", ""),
        "scenario_batch_id": phase4_meta.get("scenario_batch_id", ""),
        "validation_snapshot_id": phase5_meta.get("validation_snapshot_id", ""),
        "export_root": str(export_root),
        "truth_status": "gnn_ready_representative_hybrid_twin",
        "route_truth_status": topology_meta.get("route_truth_status", "synthetic_not_observed_ukpn_cable"),
        "phase3_9_gnn_readiness_verdict": readiness["final_verdict"],
        "phase3_9_gnn_readiness_report": readiness.get("paths", {}).get("json", ""),
    }
    latest_path = implementation_root / "gnn" / "phase1" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path
    return {
        "gnn_export_snapshot_id": export_snapshot_id,
        "summary": export_manifest.iloc[0].to_dict(),
        "counts": {
            "node_rows": len(node_features),
            "edge_index_rows": len(edge_index),
            "edge_feature_rows": len(edge_features),
            "label_rows": len(graph_labels),
        },
        "paths": paths,
    }


def _build_graph_labels(manifest: pd.DataFrame, solver: pd.DataFrame) -> pd.DataFrame:
    if manifest.empty or solver.empty:
        return pd.DataFrame(
            columns=[
                "region_label_id",
                "ukpn_region_id",
                "scenario_count",
                "worst_stress_max",
                "mean_stress_max",
                "violation_rate",
                "near_rate",
                "safe_rate",
                "label_class",
            ]
        )
    merged = solver.merge(
        manifest[["scenario_id", "ukpn_region_id"]].rename(columns={"ukpn_region_id": "manifest_ukpn_region_id"}),
        on="scenario_id",
        how="left",
    )
    if "ukpn_region_id" not in merged.columns:
        merged["ukpn_region_id"] = merged["manifest_ukpn_region_id"]
    else:
        merged["ukpn_region_id"] = merged["ukpn_region_id"].fillna(merged["manifest_ukpn_region_id"])
    rows: list[dict[str, Any]] = []
    for region_id, group in merged.groupby("ukpn_region_id", dropna=False):
        stress = pd.to_numeric(group.get("stress_max", pd.Series(dtype=float)), errors="coerce")
        tier = group.get("overall_tier", pd.Series(dtype=str)).astype(str)
        violation_rate = float((tier == "violation").mean()) if len(tier) else 0.0
        near_rate = float((tier == "near").mean()) if len(tier) else 0.0
        safe_rate = float((tier == "safe").mean()) if len(tier) else 0.0
        label_class = "violation_prone" if violation_rate >= 0.25 else "stress_prone" if near_rate + violation_rate >= 0.25 else "mostly_safe"
        rows.append(
            {
                "region_label_id": _stable_id("region_label", region_id),
                "ukpn_region_id": str(region_id),
                "scenario_count": int(len(group)),
                "worst_stress_max": float(stress.max()) if stress.notna().any() else np.nan,
                "mean_stress_max": float(stress.mean()) if stress.notna().any() else np.nan,
                "violation_rate": violation_rate,
                "near_rate": near_rate,
                "safe_rate": safe_rate,
                "label_class": label_class,
                "label_source": "phase4_solver_scenario_summary",
            }
        )
    return pd.DataFrame(rows)


def _build_split(node_features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in node_features[["synthetic_bus_id", "bus_index", "ukpn_region_id"]].iterrows():
        bucket = _stable_int(row["ukpn_region_id"]) % 100
        split = "train" if bucket < 70 else "validation" if bucket < 85 else "test"
        rows.append(
            {
                "synthetic_bus_id": str(row["synthetic_bus_id"]),
                "node_index": int(row["bus_index"]),
                "ukpn_region_id": str(row["ukpn_region_id"]),
                "split": split,
                "split_policy": "deterministic_region_hash_70_15_15",
            }
        )
    return pd.DataFrame(rows)


def _write_tables(tables: dict[str, pd.DataFrame], export_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {"export_root": export_root}
    for name in GNN_TABLE_ORDER:
        frame = _normalize_for_storage(tables[name].copy())
        csv_path = export_root / f"{name}.csv"
        parquet_path = export_root / f"{name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{name}_csv"] = csv_path
        paths[f"{name}_parquet"] = parquet_path
    return paths


def _load_topology_meta(implementation_root: Path, snapshot_id: str | None) -> dict[str, Any]:
    if snapshot_id:
        root = implementation_root / "topology" / "phase3_6" / f"snapshot={snapshot_id}"
        latest = {"topology36_snapshot_id": snapshot_id, "topology_snapshot_id": snapshot_id, "topology_root": str(root)}
    else:
        phase38 = implementation_root / "topology" / "phase3_8" / "latest_snapshot.json"
        phase37 = implementation_root / "topology" / "phase3_7" / "latest_snapshot.json"
        latest = (
            _load_json(phase38)
            if phase38.exists()
            else _load_json(phase37)
            if phase37.exists()
            else _load_json(implementation_root / "topology" / "phase3_6" / "latest_snapshot.json")
        )
    return latest


def _load_phase4_meta(implementation_root: Path, scenario_batch_id: str | None) -> dict[str, Any]:
    if scenario_batch_id:
        return {
            "scenario_batch_id": scenario_batch_id,
            "scenario_root": str(implementation_root / "scenario_factory" / f"snapshot={scenario_batch_id}"),
            "solver_root": str(implementation_root / "solver" / f"snapshot={scenario_batch_id}"),
        }
    return _load_json(implementation_root / "solver" / "latest_snapshot.json")


def _load_phase5_meta(implementation_root: Path, validation_snapshot_id: str | None) -> dict[str, Any]:
    if validation_snapshot_id:
        return {
            "validation_snapshot_id": validation_snapshot_id,
            "validation_root": str(implementation_root / "validation" / "phase5" / f"snapshot={validation_snapshot_id}"),
        }
    latest_path = implementation_root / "validation" / "phase5" / "latest_snapshot.json"
    return _load_json(latest_path) if latest_path.exists() else {}


def _read_optional(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _snapshot_ids(topology_meta: dict[str, Any], phase4_meta: dict[str, Any], phase5_meta: dict[str, Any]) -> dict[str, str]:
    return {
        "topology38_snapshot_id": str(topology_meta.get("topology38_snapshot_id", "")),
        "topology37_snapshot_id": str(topology_meta.get("topology37_snapshot_id", "")),
        "topology36_snapshot_id": str(topology_meta.get("topology36_snapshot_id", "")),
        "scenario_batch_id": str(phase4_meta.get("scenario_batch_id", "")),
        "validation_snapshot_id": str(phase5_meta.get("validation_snapshot_id", "")),
    }


def _stable_id(prefix: str, value: Any) -> str:
    return f"{prefix}:{hashlib.sha1(str(value).encode('utf-8')).hexdigest()[:18]}"


def _stable_int(value: Any) -> int:
    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:12], 16)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: "" if value is None else value)
    return frame


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
