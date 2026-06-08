"""Train reproducible Plan 4 advisory candidates from cleaned scenario views."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from implementation_root.advisory_service.schema_registry import SchemaRegistry
from implementation_root.surrogate.pf_opf_v2.temporal_models import torch_model_factory
from implementation_root.surrogate.pf_opf_v2.temporal_training import (
    evaluate_torch_temporal_model,
    load_sequence,
    train_torch_temporal_models,
)


DEFAULT_VIEWS = ROOT / "data/project_intelligence/final_model_training_views_report.json"
DEFAULT_CACHE_MANIFEST = (
    ROOT
    / "data/digital_twin_outputs/surrogate_outputs/temporal_pf_opf/cache"
    / "v3_empirical_balanced_plus_older_v3_full_48steps/temporal_sequence_cache_manifest.csv"
)
DEFAULT_OUTPUT_ROOT = ROOT / "data/digital_twin_outputs/surrogate_outputs/final_advisory"
CLASS_ORDER = ("SAFE", "NEAR", "VIOLATION")


@dataclass(frozen=True)
class CandidateConfig:
    algorithm: str
    runner: str
    implementation: str
    runtime_compatible: bool
    default_view: str
    model_tier: str
    limitations: tuple[str, ...] = ()


class ModelCandidateFactory:
    """Factory for the model families required by the Plan 4 contract."""

    _CONFIGS = {
        "margin_first": CandidateConfig(
            algorithm="margin_first",
            runner="summary_margin",
            implementation="hierarchical SAFE-vs-nonSAFE then NEAR-vs-VIOLATION",
            runtime_compatible=False,
            default_view="deployment_screening_combined",
            model_tier="proof",
            limitations=("classification-only research baseline; no voltage/loading heads",),
        ),
        "circuit_gnn": CandidateConfig(
            algorithm="circuit_gnn",
            runner="static_graph_notebook",
            implementation="CircuitGNN static graph trainer",
            runtime_compatible=False,
            default_view="stress_training_clean",
            model_tier="proof",
            limitations=("proof workflow uses the Local1000 static graph path",),
        ),
        "edge_mpnn": CandidateConfig(
            algorithm="edge_mpnn",
            runner="static_graph_notebook",
            implementation="edge-aware message passing graph trainer",
            runtime_compatible=False,
            default_view="boundary_near_boost",
            model_tier="proof",
            limitations=("static graph candidate requires the existing PyG graph-cache runner",),
        ),
        "temporal": CandidateConfig(
            algorithm="temporal",
            runner="temporal_cache",
            implementation="EdgeTemporalPFNet",
            runtime_compatible=True,
            default_view="deployment_screening_combined",
            model_tier="ultimate",
        ),
    }

    @classmethod
    def create(cls, algorithm: str) -> CandidateConfig:
        try:
            return cls._CONFIGS[algorithm]
        except KeyError as exc:
            raise ValueError(f"unknown model candidate: {algorithm}") from exc

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(cls._CONFIGS)


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_clean_view(views_path: Path, view_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    payload = json.loads(views_path.read_text(encoding="utf-8"))
    if payload.get("leakage_detected"):
        raise ValueError("clean training view report contains area leakage")
    records = [row for row in payload.get("records", []) if view_name in row.get("views", [])]
    if not records:
        raise ValueError(f"view {view_name!r} contains no scenarios")
    frame = pd.DataFrame(records)
    required = {"scenario_id", "secondary_area_id", "split", "primary_class", "sample_weight"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"clean view is missing required columns: {missing}")
    area_splits = frame.groupby("secondary_area_id")["split"].nunique()
    if int((area_splits > 1).sum()) > 0:
        raise ValueError("clean view assigns at least one area to multiple splits")
    return payload, frame


def select_temporal_cache(cache_manifest_path: Path, view_frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "sequence_id",
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "cache_path",
        "node_feature_count",
        "edge_feature_count",
        "time_steps",
    ]
    cache = pd.read_csv(cache_manifest_path, usecols=columns)
    selected = cache.merge(
        view_frame[
            [
                "scenario_id",
                "secondary_area_id",
                "split",
                "sample_weight",
                "primary_class",
                "synthetic_stress",
                "physical_extreme",
            ]
        ],
        on=["scenario_id", "secondary_area_id"],
        how="inner",
        validate="one_to_one",
    )
    selected = selected[selected["cache_path"].map(lambda value: Path(str(value)).exists())].copy()
    if selected.empty:
        raise ValueError("no temporal cache rows matched the selected clean view")
    if set(selected["split"]) != {"train", "validation", "calibration", "test"}:
        raise ValueError(f"selected temporal cache does not cover all required splits: {sorted(set(selected['split']))}")
    widths = {
        "node": sorted(selected["node_feature_count"].dropna().astype(int).unique().tolist()),
        "edge": sorted(selected["edge_feature_count"].dropna().astype(int).unique().tolist()),
        "steps": sorted(selected["time_steps"].dropna().astype(int).unique().tolist()),
    }
    if widths != {"node": [31], "edge": [26], "steps": [48]}:
        raise ValueError(f"temporal cache schema mismatch: {widths}")
    return selected.sort_values(["split", "secondary_area_id", "scenario_id"]).reset_index(drop=True)


def split_integrity(frame: pd.DataFrame) -> dict[str, Any]:
    groups = {
        split: set(part["secondary_area_id"].astype(str))
        for split, part in frame.groupby("split")
    }
    overlaps = {
        f"{left}_{right}": sorted(groups[left] & groups[right])[:20]
        for index, left in enumerate(groups)
        for right in list(groups)[index + 1 :]
        if groups[left] & groups[right]
    }
    return {
        "strategy": "area_held_out",
        "passed": not overlaps,
        "leakage_detected": bool(overlaps),
        "leaking_area_examples": overlaps,
        "area_count": int(frame["secondary_area_id"].nunique()),
        "split_area_counts": frame.groupby("split")["secondary_area_id"].nunique().astype(int).to_dict(),
        "split_sequence_counts": frame["split"].value_counts().astype(int).to_dict(),
    }


def _load_checkpoint_model(checkpoint_path: Path, sample_path: Path, model_name: str, device: str):
    import torch

    sample = load_sequence(sample_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = torch_model_factory(
        model_name,
        input_dim=int(sample["injection_summary"].shape[-1]),
        node_dim=int(sample["x"].shape[-1]),
        edge_dim=int(sample["edge_attr"].shape[-1]),
        hidden_dim=int(checkpoint.get("hidden_dim") or 64),
    ).to(torch.device(device))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


def _binary_safe_accuracy(predictions: pd.DataFrame) -> float:
    truth = predictions["primary_class"].astype(str).eq("SAFE")
    predicted = predictions["predicted_primary_class"].astype(str).eq("SAFE")
    return float((truth == predicted).mean())


def _risk_logits(frame: pd.DataFrame) -> np.ndarray:
    v = frame["graph_v_min_pu_pred"].to_numpy(dtype=float)
    line = frame["graph_max_line_loading_percent_pred"].to_numpy(dtype=float)
    trafo = frame["graph_max_trafo_loading_percent_pred"].to_numpy(dtype=float)
    severity = np.maximum.reduce([(0.95 - v) / 0.01, (line - 100.0) / 10.0, (trafo - 100.0) / 10.0])
    safe = 1.0 - severity
    near = 1.0 - np.abs(severity)
    violation = severity
    return np.stack([safe, near, violation], axis=1)


def _temperature_scale(frame: pd.DataFrame) -> dict[str, Any]:
    logits = _risk_logits(frame)
    labels = frame["primary_class"].astype(str).map({name: index for index, name in enumerate(CLASS_ORDER)})
    valid = labels.notna().to_numpy()
    logits = logits[valid]
    y = labels[valid].to_numpy(dtype=int)
    if len(y) < 10:
        return {"available": False, "reason": "not_enough_calibration_rows"}
    candidates = np.linspace(0.25, 5.0, 96)
    best_temperature = 1.0
    best_nll = float("inf")
    for temperature in candidates:
        scaled = logits / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        probabilities = np.exp(scaled)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        nll = float(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-9, 1.0)).mean())
        if nll < best_nll:
            best_nll = nll
            best_temperature = float(temperature)
    return {
        "available": True,
        "method": "temperature_scaling_on_derived_risk_logits",
        "temperature": best_temperature,
        "nll": best_nll,
        "row_count": int(len(y)),
    }


def build_calibration(calibration_predictions: pd.DataFrame) -> dict[str, Any]:
    voltage_residual = (
        calibration_predictions["graph_v_min_pu_true"] - calibration_predictions["graph_v_min_pu_pred"]
    ).abs()
    loading_residual = pd.concat(
        [
            (
                calibration_predictions["graph_max_line_loading_percent_true"]
                - calibration_predictions["graph_max_line_loading_percent_pred"]
            ).abs(),
            (
                calibration_predictions["graph_max_trafo_loading_percent_true"]
                - calibration_predictions["graph_max_trafo_loading_percent_pred"]
            ).abs(),
        ],
        ignore_index=True,
    )
    return {
        "method": "area_held_out_split_conformal",
        "uq_method": "area_held_out_split_conformal",
        "quantile": 0.95,
        "voltage_q": float(voltage_residual.quantile(0.95)),
        "loading_q": float(loading_residual.quantile(0.95)),
        "row_count": int(len(calibration_predictions)),
        "area_count": int(calibration_predictions["secondary_area_id"].nunique()),
        "temperature_scaling": _temperature_scale(calibration_predictions),
    }


def build_ood_support(train_rows: pd.DataFrame, *, max_samples: int = 256, seed: int = 20260618) -> dict[str, Any]:
    sampled = train_rows.sample(n=min(len(train_rows), max_samples), random_state=seed)
    vectors: list[np.ndarray] = []
    for cache_path in sampled["cache_path"]:
        sample = load_sequence(cache_path)
        vectors.append(sample["injection_summary"].numpy().mean(axis=0).astype(np.float64))
    matrix = np.stack(vectors)
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    distances = np.linalg.norm((matrix - center) / scale, axis=1)
    return {
        "method": "standardized_injection_embedding_distance",
        "ood_method": "standardized_injection_embedding_distance",
        "feature_count": int(matrix.shape[1]),
        "sample_count": int(matrix.shape[0]),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "distance_threshold": float(np.quantile(distances, 0.99)),
        "distance_quantile": 0.99,
        "area_count": int(train_rows["secondary_area_id"].nunique()),
        "area_ids_sha256": hashlib.sha256(
            "\n".join(sorted(train_rows["secondary_area_id"].astype(str).unique())).encode("utf-8")
        ).hexdigest(),
    }


def immutable_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise RuntimeError(f"immutable_artifact_conflict:{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def execute_temporal_training(
    *,
    views_path: Path,
    cache_manifest_path: Path,
    view_name: str,
    mode: Literal["cpu_smoke", "gpu_full"],
    seed: int,
    output_root: Path,
    epochs: int | None = None,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    views_payload, view_frame = load_clean_view(views_path, view_name)
    selected = select_temporal_cache(cache_manifest_path, view_frame)
    integrity = split_integrity(selected)
    if not integrity["passed"]:
        raise ValueError("selected temporal cache contains area leakage")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"final_advisory_{mode}_temporal_{stamp}"
    run_root = output_root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    selected.to_csv(run_root / "selected_temporal_cache_manifest.csv", index=False)

    smoke = mode == "cpu_smoke"
    train_epochs = int(epochs or (1 if smoke else 30))
    max_train = 16 if smoke else None
    max_eval = 8 if smoke else None
    device = "cpu" if smoke else None
    training_contract = {
        "schema_version": "final_twin.final_advisory_training_contract.v1",
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "temporal",
        "implementation": "EdgeTemporalPFNet",
        "mode": mode,
        "seed": seed,
        "view": view_name,
        "view_records_hash": views_payload.get("records_hash"),
        "views_report_hash": sha256_file(views_path),
        "cache_manifest_hash": sha256_file(cache_manifest_path),
        "epochs": train_epochs,
        "max_train_sequences_per_epoch": max_train,
        "max_eval_sequences": max_eval,
        "device_request": device or "auto_gpu",
        "split_integrity": integrity,
        "script_hash": sha256_file(Path(__file__)),
    }
    immutable_write_json(run_root / "training_contract.json", training_contract)

    metrics_frame, test_predictions, skipped = train_torch_temporal_models(
        selected,
        run_root,
        model_names=["edge_temporal_pfnet"],
        epochs=train_epochs,
        hidden_dim=64,
        learning_rate=3e-4,
        device=device,
        max_train_sequences_per_epoch=max_train,
        max_eval_sequences=max_eval,
        checkpoint_every_epochs=1 if smoke else 5,
        resume_from_checkpoint=False,
        use_progress_bar=False,
        run_state_path=run_root / "run_state.json",
    )
    if skipped or metrics_frame.empty:
        raise RuntimeError(f"temporal training did not complete: {skipped}")
    checkpoint = run_root / "checkpoints/edge_temporal_pfnet_best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    calibration_rows = selected[selected["split"].eq("calibration")]
    calibration_rows = calibration_rows.sample(n=min(len(calibration_rows), 8 if smoke else len(calibration_rows)), random_state=seed)
    model = _load_checkpoint_model(
        checkpoint,
        Path(str(calibration_rows.iloc[0]["cache_path"])),
        "edge_temporal_pfnet",
        "cpu" if smoke else ("cuda" if _cuda_available() else "cpu"),
    )
    _calibration_metrics, calibration_predictions = evaluate_torch_temporal_model(
        model,
        calibration_rows,
        _torch_device("cpu" if smoke else None),
    )
    calibration_predictions.to_csv(run_root / "calibration_predictions.csv", index=False)
    calibration = build_calibration(calibration_predictions)
    ood_support = build_ood_support(selected[selected["split"].eq("train")], max_samples=32 if smoke else 512, seed=seed)
    calibration["ood_method"] = ood_support["method"]
    immutable_write_json(run_root / "uq_calibration.json", calibration)
    immutable_write_json(run_root / "ood_calibration.json", ood_support)

    metrics = {
        key: float(value)
        for key, value in metrics_frame.iloc[0].to_dict().items()
        if isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))
    }
    metrics["binary_safe_non_safe_accuracy"] = _binary_safe_accuracy(test_predictions)
    metrics["split_strategy"] = "area_held_out"
    metrics["evaluation_mode"] = mode
    immutable_write_json(run_root / "metrics.json", metrics)

    model_id = f"edge_temporal_pfnet_plan4_{'smoke' if smoke else 'ultimate'}_{stamp.lower()}"
    model_tier = "proof" if smoke else "ultimate"
    manifest = {
        "model_id": model_id,
        "adapter_kind": "temporal_checkpoint",
        "acceptance_status": "unaccepted",
        "model_role": "primary_pf",
        "promotion_status": "candidate",
        "feature_schema_hash": SchemaRegistry.active_schema().schema_hash,
        "data_manifest_id": f"final_model_views:{views_payload.get('records_hash')}",
        "artifact_uri": f"checkpoints/{checkpoint.name}",
        "artifact_hash": sha256_file(checkpoint),
        "calibration_uri": "uq_calibration.json",
        "calibration_hash": sha256_file(run_root / "uq_calibration.json"),
        "ood_support_uri": "ood_calibration.json",
        "ood_support_hash": sha256_file(run_root / "ood_calibration.json"),
        "false_safe_threshold": 0.05 if model_tier == "ultimate" else 0.35,
        "calibration": {
            "method": calibration["method"],
            "uq_method": calibration["uq_method"],
            "ood_method": ood_support["method"],
            "voltage_q": calibration["voltage_q"],
            "loading_q": calibration["loading_q"],
            "temperature": calibration["temperature_scaling"].get("temperature"),
        },
        "metrics": metrics,
        "split_integrity": integrity,
        "model_tier": model_tier,
        "source_kind": "surrogate",
        "ood_method": ood_support["method"],
        "training_contract": training_contract,
        "runtime_compatible": True,
        "limitations": (
            [
                "CPU smoke model proves the executable pipeline only.",
                "Smoke metrics are based on deliberately small split samples and are not promotion evidence.",
            ]
            if smoke
            else [
                "Ultimate promotion remains conditional on the final evaluation and OPF/fallback validation report."
            ]
        ),
    }
    immutable_write_json(run_root / "manifest.json", manifest)
    experiment = {
        "experiment_id": run_id,
        "status": "completed",
        "params": training_contract,
        "metrics": metrics,
        "artifacts": {
            "checkpoint": str(checkpoint),
            "manifest": str(run_root / "manifest.json"),
            "calibration": str(run_root / "uq_calibration.json"),
            "ood_support": str(run_root / "ood_calibration.json"),
        },
    }
    immutable_write_json(run_root / "experiment.json", experiment)
    return {
        "status": "completed",
        "run_id": run_id,
        "run_root": str(run_root),
        "model_id": model_id,
        "model_tier": model_tier,
        "metrics": metrics,
        "split_integrity": integrity,
    }


def write_non_temporal_request(
    config: CandidateConfig,
    *,
    views_path: Path,
    view_name: str,
    mode: str,
    seed: int,
    output_root: Path,
) -> dict[str, Any]:
    views_payload, view_frame = load_clean_view(views_path, view_name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    request_root = output_root / "training_requests" / f"{config.algorithm}_{stamp}"
    request = {
        "schema_version": "final_twin.advisory_training_request.v2",
        "status": "ready_to_execute" if config.runner == "temporal_cache" else "runner_required",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "candidate": asdict(config),
        "mode": mode,
        "seed": seed,
        "view": view_name,
        "scenario_count": int(len(view_frame)),
        "views_report_hash": sha256_file(views_path),
        "records_hash": views_payload.get("records_hash"),
        "required_runner": config.runner,
    }
    immutable_write_json(request_root / "training_request.json", request)
    return request


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    true_non_safe = y_true != "SAFE"
    predicted_safe = y_pred == "SAFE"
    false_safe = float((true_non_safe & predicted_safe).sum() / max(int(true_non_safe.sum()), 1))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(CLASS_ORDER), average="macro", zero_division=0)),
        "near_f1": float(f1_score(y_true, y_pred, labels=["NEAR"], average="macro", zero_division=0)),
        "violation_recall": float(
            recall_score(y_true, y_pred, labels=["VIOLATION"], average="macro", zero_division=0)
        ),
        "false_safe_rate": false_safe,
        "binary_safe_non_safe_accuracy": float(((y_true == "SAFE") == (y_pred == "SAFE")).mean()),
    }


def execute_margin_training(
    *,
    views_path: Path,
    view_name: str,
    mode: Literal["cpu_smoke", "gpu_full"],
    seed: int,
    output_root: Path,
) -> dict[str, Any]:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    set_reproducible_seed(seed)
    views_payload, frame = load_clean_view(views_path, view_name)
    x = pd.get_dummies(
        frame[
            [
                "ev_station_count",
                "synthetic_stress",
                "production_proxy",
                "family_type",
            ]
        ],
        columns=["family_type"],
        dtype=float,
    ).astype(float)
    feature_columns = x.columns.tolist()
    y = frame["primary_class"].astype(str)
    train_mask = frame["split"].eq("train")
    validation_mask = frame["split"].eq("validation")
    test_mask = frame["split"].eq("test")
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("margin-first view is missing a required area-held-out split")
    if mode == "cpu_smoke":
        train_indices = frame[train_mask].sample(n=min(2000, int(train_mask.sum())), random_state=seed).index
        validation_indices = frame[validation_mask].sample(
            n=min(500, int(validation_mask.sum())), random_state=seed
        ).index
        test_indices = frame[test_mask].sample(n=min(500, int(test_mask.sum())), random_state=seed).index
    else:
        train_indices = frame[train_mask].index
        validation_indices = frame[validation_mask].index
        test_indices = frame[test_mask].index

    stage1 = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=160 if mode == "gpu_full" else 60,
        max_leaf_nodes=31,
        random_state=seed,
    )
    stage1.fit(
        x.loc[train_indices],
        (y.loc[train_indices] != "SAFE").astype(int),
        sample_weight=frame.loc[train_indices, "sample_weight"].astype(float),
    )
    non_safe_train = train_indices[y.loc[train_indices] != "SAFE"]
    stage2 = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=160 if mode == "gpu_full" else 60,
        max_leaf_nodes=31,
        random_state=seed + 1,
    )
    stage2.fit(
        x.loc[non_safe_train],
        (y.loc[non_safe_train] == "VIOLATION").astype(int),
        sample_weight=frame.loc[non_safe_train, "sample_weight"].astype(float),
    )

    def predict(indices: pd.Index) -> tuple[np.ndarray, np.ndarray]:
        non_safe_probability = stage1.predict_proba(x.loc[indices])[:, 1]
        violation_given_non_safe = stage2.predict_proba(x.loc[indices])[:, 1]
        safe_probability = 1.0 - non_safe_probability
        violation_probability = non_safe_probability * violation_given_non_safe
        near_probability = non_safe_probability * (1.0 - violation_given_non_safe)
        probabilities = np.stack([safe_probability, near_probability, violation_probability], axis=1)
        return np.asarray(CLASS_ORDER)[probabilities.argmax(axis=1)], probabilities

    validation_pred, validation_prob = predict(validation_indices)
    test_pred, test_prob = predict(test_indices)
    metrics = _classification_metrics(y.loc[test_indices].to_numpy(), test_pred)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"final_advisory_{mode}_margin_first_{stamp}"
    run_root = output_root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    artifact = run_root / "margin_first.joblib"
    joblib.dump(
        {
            "stage1": stage1,
            "stage2": stage2,
            "feature_columns": feature_columns,
            "class_order": CLASS_ORDER,
            "seed": seed,
        },
        artifact,
    )
    validation_frame = pd.DataFrame(
        {
            "primary_class": y.loc[validation_indices].to_numpy(),
            "predicted_primary_class": validation_pred,
            "safe_probability": validation_prob[:, 0],
            "near_probability": validation_prob[:, 1],
            "violation_probability": validation_prob[:, 2],
        }
    )
    validation_frame.to_csv(run_root / "validation_predictions.csv", index=False)
    test_frame = pd.DataFrame(
        {
            "primary_class": y.loc[test_indices].to_numpy(),
            "predicted_primary_class": test_pred,
            "safe_probability": test_prob[:, 0],
            "near_probability": test_prob[:, 1],
            "violation_probability": test_prob[:, 2],
        }
    )
    test_frame.to_csv(run_root / "test_predictions.csv", index=False)
    train_matrix = x.loc[train_indices].to_numpy(dtype=float)
    center = train_matrix.mean(axis=0)
    scale = np.where(train_matrix.std(axis=0) < 1e-6, 1.0, train_matrix.std(axis=0))
    distances = np.linalg.norm((train_matrix - center) / scale, axis=1)
    calibration = {
        "method": "probability_temperature_identity_smoke",
        "uq_method": "held_out_probability_margin",
        "temperature": 1.0,
        "validation_rows": int(len(validation_indices)),
        "mean_confidence": float(validation_prob.max(axis=1).mean()),
    }
    ood_support = {
        "method": "standardized_summary_feature_distance",
        "ood_method": "standardized_summary_feature_distance",
        "feature_columns": feature_columns,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "distance_threshold": float(np.quantile(distances, 0.99)),
        "area_count": int(frame.loc[train_indices, "secondary_area_id"].nunique()),
    }
    immutable_write_json(run_root / "metrics.json", metrics)
    immutable_write_json(run_root / "uq_calibration.json", calibration)
    immutable_write_json(run_root / "ood_calibration.json", ood_support)
    model_id = f"margin_first_plan4_{mode}_{stamp.lower()}"
    manifest = {
        "model_id": model_id,
        "adapter_kind": "evidence_only",
        "acceptance_status": "unaccepted",
        "model_role": "primary_pf",
        "promotion_status": "candidate",
        "feature_schema_hash": "final_model_summary_features_v1",
        "data_manifest_id": f"final_model_views:{views_payload.get('records_hash')}",
        "metrics": metrics,
        "calibration": {
            "method": calibration["method"],
            "uq_method": calibration["uq_method"],
            "ood_method": ood_support["method"],
        },
        "split_integrity": {
            "strategy": "area_held_out",
            "passed": True,
            "leakage_detected": False,
            "split_area_counts": frame.groupby("split")["secondary_area_id"].nunique().astype(int).to_dict(),
        },
        "model_tier": "proof",
        "source_kind": "surrogate",
        "ood_method": ood_support["method"],
        "training_contract": {
            "algorithm": "margin_first",
            "mode": mode,
            "seed": seed,
            "view": view_name,
            "views_report_hash": sha256_file(views_path),
        },
        "runtime_compatible": False,
        "limitations": [
            "Classification-only hierarchical baseline; it uses scenario metadata and does not produce voltage/loading heads.",
            "Evidence-only package; it cannot be selected as the runtime PF surrogate.",
        ],
        "evidence_artifact": str(artifact),
        "evidence_artifact_hash": sha256_file(artifact),
    }
    immutable_write_json(run_root / "manifest.json", manifest)
    immutable_write_json(
        run_root / "experiment.json",
        {
            "experiment_id": run_id,
            "status": "completed",
            "params": manifest["training_contract"],
            "metrics": metrics,
            "artifacts": {"model": str(artifact), "manifest": str(run_root / "manifest.json")},
        },
    )
    return {
        "status": "completed",
        "run_id": run_id,
        "run_root": str(run_root),
        "model_id": model_id,
        "model_tier": "proof",
        "metrics": metrics,
    }


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _torch_device(device: str | None):
    import torch

    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", type=Path, default=DEFAULT_VIEWS)
    parser.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--view")
    parser.add_argument("--algorithm", choices=ModelCandidateFactory.names(), default="temporal")
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--mode", choices=["cpu_smoke", "gpu_full"], default="cpu_smoke")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    config = ModelCandidateFactory.create(args.algorithm)
    view_name = args.view or config.default_view
    if args.plan_only:
        result = write_non_temporal_request(
            config,
            views_path=args.views,
            view_name=view_name,
            mode=args.mode,
            seed=args.seed,
            output_root=args.output_root,
        )
        print(json.dumps(result, indent=2))
        return 0
    if config.runner == "summary_margin":
        result = execute_margin_training(
            views_path=args.views,
            view_name=view_name,
            mode=args.mode,
            seed=args.seed,
            output_root=args.output_root,
        )
        print(json.dumps(result, indent=2))
        return 0
    if config.runner != "temporal_cache":
        result = write_non_temporal_request(
            config,
            views_path=args.views,
            view_name=view_name,
            mode=args.mode,
            seed=args.seed,
            output_root=args.output_root,
        )
        print(json.dumps(result, indent=2))
        return 2
    result = execute_temporal_training(
        views_path=args.views,
        cache_manifest_path=args.cache_manifest,
        view_name=view_name,
        mode=args.mode,
        seed=args.seed,
        output_root=args.output_root,
        epochs=args.epochs,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
