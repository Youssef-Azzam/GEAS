from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from implementation_root.advisory_service.schema_registry import SchemaRegistry


PF_MODEL_ID = "edge_temporal_pfnet_20260604_provisional"
OPF_MODEL_ID = "edge_temporal_opfnet_20260618_repair_candidate"


def sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_immutable(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError(f"immutable_registry_conflict:{path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def copy_immutable(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise RuntimeError(f"immutable_registry_conflict:{target}")
        return
    shutil.copy2(source, target)


def package_plan3_models(project_root: Path, registry_root: Path) -> dict[str, Any]:
    pf_run = (
        project_root
        / "data"
        / "digital_twin_outputs"
        / "surrogate_outputs"
        / "temporal_pf_opf"
        / "runs"
        / "temporal_pf_opf_full_20260604T030957Z"
    )
    pf_checkpoint = pf_run / "checkpoints" / "edge_temporal_pfnet_best.pt"
    pf_metrics = pf_run / "temporal_torch_model_metrics.csv"
    pf_predictions = pf_run / "temporal_torch_model_predictions.csv"
    split_report = pf_run / "temporal_split_leakage_report.json"
    sequence_manifest = pf_run / "temporal_sequence_manifest.csv"
    opf_run = (
        project_root
        / "data"
        / "digital_twin_outputs"
        / "surrogate_outputs"
        / "opf_ac_ev"
        / "runs"
        / "opf_ac_ev_surrogate_full_20260618T060252Z"
    )
    opf_checkpoint = opf_run / "checkpoints" / "edge_temporal_opfnet.pt"
    required = [
        pf_checkpoint,
        pf_metrics,
        pf_predictions,
        split_report,
        sequence_manifest,
        opf_checkpoint,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing Plan 3 source artifacts: {missing}")

    pf_dir = registry_root / PF_MODEL_ID
    opf_dir = registry_root / OPF_MODEL_ID
    packaged_pf_checkpoint = pf_dir / pf_checkpoint.name
    packaged_opf_checkpoint = opf_dir / opf_checkpoint.name
    copy_immutable(pf_checkpoint, packaged_pf_checkpoint)
    copy_immutable(opf_checkpoint, packaged_opf_checkpoint)

    calibration = build_calibration(pf_predictions)
    ood_support = build_ood_support(sequence_manifest, split_report)
    calibration_path = pf_dir / "calibration.json"
    ood_path = pf_dir / "ood_support.json"
    write_json_immutable(calibration_path, calibration)
    write_json_immutable(ood_path, ood_support)

    metrics = load_pf_metrics(pf_metrics)
    checkpoint_metadata = load_checkpoint_metadata(pf_checkpoint)
    schema = SchemaRegistry.active_schema()
    split_integrity = json.loads(split_report.read_text(encoding="utf-8"))
    split_integrity = {
        "strategy": "area_held_out",
        "passed": bool(split_integrity.get("passed")),
        "leakage_detected": bool(split_integrity.get("leaking_area_examples")),
        "area_count": int(split_integrity.get("area_count") or 0),
        "split_sequence_counts": split_integrity.get("split_sequence_counts") or {},
        "split_area_counts": split_integrity.get("split_area_counts") or {},
        "source_artifact_hash": sha256(split_report),
    }
    pf_manifest = {
        "model_id": PF_MODEL_ID,
        "adapter_kind": "temporal_checkpoint",
        "acceptance_status": "unaccepted",
        "model_role": "primary_pf",
        "promotion_status": "provisional",
        "feature_schema_hash": schema.schema_hash,
        "data_manifest_id": "v3_empirical_balanced_plus_older_v3_20260603_strict_primary_20942",
        "artifact_uri": f"{PF_MODEL_ID}/{packaged_pf_checkpoint.name}",
        "artifact_hash": sha256(packaged_pf_checkpoint),
        "calibration_uri": f"{PF_MODEL_ID}/{calibration_path.name}",
        "calibration_hash": sha256(calibration_path),
        "ood_support_uri": f"{PF_MODEL_ID}/{ood_path.name}",
        "ood_support_hash": sha256(ood_path),
        "false_safe_threshold": 0.35,
        "calibration": {
            "method": calibration["method"],
            "uq_method": calibration["method"],
            "ood_method": ood_support["method"],
            "voltage_q": calibration["voltage_q"],
            "loading_q": calibration["loading_q"],
        },
        "metrics": metrics,
        "split_integrity": split_integrity,
        "model_tier": "best_start",
        "source_kind": "surrogate",
        "ood_method": ood_support["method"],
        "checkpoint_metadata": checkpoint_metadata,
        "limitations": [
            "Provisional promoted PF surrogate; false-safe rate is 0.30116345603662026.",
            "This checkpoint MUST NOT independently return confident OK.",
            "Final approval requires false_safe_rate <= 0.05.",
            "Maximum-voltage output is unavailable from this checkpoint and remains null.",
            "Calibration is post-hoc held-out residual evidence and is not model retraining.",
        ],
        "promoted_by": "plan3_existing_evidence",
        "generated_at_utc": datetime.fromtimestamp(pf_checkpoint.stat().st_mtime, timezone.utc).isoformat(),
    }
    write_json_immutable(pf_dir / "model_manifest.json", pf_manifest)

    opf_manifest = {
        "model_id": OPF_MODEL_ID,
        "adapter_kind": "temporal_checkpoint",
        "acceptance_status": "unaccepted",
        "model_role": "repair_candidate",
        "promotion_status": "candidate",
        "feature_schema_hash": schema.schema_hash,
        "data_manifest_id": "opf_ac_ev_surrogate_full_20260618T060252Z",
        "artifact_uri": f"{OPF_MODEL_ID}/{packaged_opf_checkpoint.name}",
        "artifact_hash": sha256(packaged_opf_checkpoint),
        "metrics": load_opf_metrics(opf_run),
        "split_integrity": json.loads((opf_run / "split_report.json").read_text(encoding="utf-8")),
        "model_tier": "proof",
        "source_kind": "surrogate",
        "limitations": [
            "Repair-model candidate only; not an active primary PF advisory model.",
            "Meaningful-change slices do not yet reliably outperform the no-op baseline.",
            "Scenario-level repair research must not be presented as a station-level schedule.",
        ],
        "generated_at_utc": datetime.fromtimestamp(opf_checkpoint.stat().st_mtime, timezone.utc).isoformat(),
    }
    write_json_immutable(opf_dir / "model_manifest.json", opf_manifest)

    active_pointer = {
        "model_id": PF_MODEL_ID,
        "manifest_uri": f"{PF_MODEL_ID}/model_manifest.json",
    }
    registry_root.mkdir(parents=True, exist_ok=True)
    (registry_root / "active_model_manifest.json").write_text(
        json.dumps(active_pointer, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "active_model_id": PF_MODEL_ID,
        "repair_candidate_model_id": OPF_MODEL_ID,
        "registry_root": str(registry_root),
        "artifact_hash": pf_manifest["artifact_hash"],
        "calibration_hash": pf_manifest["calibration_hash"],
        "ood_support_hash": pf_manifest["ood_support_hash"],
    }


def build_calibration(predictions_path: Path) -> dict[str, Any]:
    columns = [
        "model_name",
        "split",
        "secondary_area_id",
        "graph_v_min_pu_true",
        "graph_v_min_pu_pred",
        "graph_max_line_loading_percent_true",
        "graph_max_line_loading_percent_pred",
        "graph_max_trafo_loading_percent_true",
        "graph_max_trafo_loading_percent_pred",
    ]
    frame = pd.read_csv(predictions_path, usecols=columns)
    frame = frame[frame["model_name"].eq("edge_temporal_pfnet")].copy()
    voltage_residual = (frame["graph_v_min_pu_true"] - frame["graph_v_min_pu_pred"]).abs()
    line_residual = (
        frame["graph_max_line_loading_percent_true"] - frame["graph_max_line_loading_percent_pred"]
    ).abs()
    trafo_residual = (
        frame["graph_max_trafo_loading_percent_true"] - frame["graph_max_trafo_loading_percent_pred"]
    ).abs()
    return {
        "method": "area_held_out_residual_quantile",
        "quantile": 0.95,
        "voltage_q": float(voltage_residual.quantile(0.95)),
        "loading_q": float(pd.concat([line_residual, trafo_residual]).quantile(0.95)),
        "row_count": int(len(frame)),
        "area_count": int(frame["secondary_area_id"].nunique()),
        "splits": sorted(frame["split"].dropna().astype(str).unique().tolist()),
        "source_predictions_hash": sha256(predictions_path),
    }


def build_ood_support(sequence_manifest_path: Path, split_report_path: Path) -> dict[str, Any]:
    frame = pd.read_csv(
        sequence_manifest_path,
        usecols=["secondary_area_id", "scenario_family", "source_group", "split"],
    )
    area_ids = sorted(frame["secondary_area_id"].dropna().astype(str).unique().tolist())
    area_hash = hashlib.sha256("\n".join(area_ids).encode("utf-8")).hexdigest()
    return {
        "method": "area_held_out_support",
        "area_count": len(area_ids),
        "area_ids_sha256": area_hash,
        "scenario_families": sorted(frame["scenario_family"].dropna().astype(str).unique().tolist()),
        "source_groups": sorted(frame["source_group"].dropna().astype(str).unique().tolist()),
        "split_area_counts": frame.groupby("split")["secondary_area_id"].nunique().astype(int).to_dict(),
        "source_sequence_manifest_hash": sha256(sequence_manifest_path),
        "source_split_report_hash": sha256(split_report_path),
    }


def load_pf_metrics(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    row = frame[frame["model_name"].eq("edge_temporal_pfnet")].iloc[0]
    keys = (
        "false_safe_rate",
        "balanced_accuracy",
        "macro_f1",
        "near_f1",
        "violation_recall",
        "graph_v_min_pu_mae",
        "graph_max_line_loading_percent_mae",
        "graph_max_trafo_loading_percent_mae",
    )
    return {key: float(row[key]) for key in keys}


def load_checkpoint_metadata(path: Path) -> dict[str, Any]:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    return {
        "checkpoint_version": checkpoint.get("checkpoint_version"),
        "model_name": checkpoint.get("model_name"),
        "epoch": int(checkpoint.get("epoch") or 0),
        "input_dim": int(checkpoint.get("input_dim") or 0),
        "node_dim": int(checkpoint.get("node_dim") or 0),
        "edge_dim": int(checkpoint.get("edge_dim") or 0),
        "horizon_steps": 48,
        "node_feature_columns": checkpoint.get("node_feature_columns") or [],
        "edge_feature_columns": checkpoint.get("edge_feature_columns") or [],
    }


def load_opf_metrics(run_root: Path) -> dict[str, Any]:
    path = run_root / "notebook45_final_summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--registry-root", type=Path)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    registry_root = (args.registry_root or project_root / "outputs" / "advisory" / "model_registry").resolve()
    print(json.dumps(package_plan3_models(project_root, registry_root), indent=2))


if __name__ == "__main__":
    main()
