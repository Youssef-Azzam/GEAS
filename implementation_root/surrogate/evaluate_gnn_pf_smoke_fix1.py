"""Evaluate the Fix1 GNN PF-surrogate smoke run.

False-safe errors are the primary safety metric:
true class in {NEAR, VIOLATION} but predicted SAFE.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import importlib.util
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.gnn_pf_surrogate import GNNPFSurrogate
from train_gnn_pf_smoke_fix1 import (
    CLASS_TO_INDEX,
    DATASET_ROOT,
    EDGE_BOOL_FEATURES,
    EDGE_NUMERIC_FEATURES,
    INDEX_TO_CLASS,
    NODE_BOOL_FEATURES,
    NODE_NUMERIC_FEATURES,
    RUN_ROOT,
    batches,
    build_graph_samples,
    collate,
    load_dataset,
    split_samples,
    validate_dataset,
)
from uq_ood_hooks_fix1 import run_uq_ood_hooks


FINAL_VERDICT_READY = "GNN_020_FIX1_SMOKE_PASS_READY_FOR_100_AREA_SCALE"
FINAL_VERDICT_SMALL = "GNN_020_FIX1_SMOKE_PASS_BUT_DATASET_TOO_SMALL"
FINAL_VERDICT_BLOCKED = "GNN_020_FIX1_SMOKE_BLOCKED"
CLASS_ORDER = ["SAFE", "NEAR", "VIOLATION"]


def main() -> None:
    dataset = load_dataset(DATASET_ROOT)
    validation = validate_dataset(dataset)
    samples = build_graph_samples(dataset)
    sample_splits = split_samples(samples)
    checkpoint = torch.load(RUN_ROOT / "model.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = GNNPFSurrogate(
        node_feature_dim=len(NODE_NUMERIC_FEATURES) + len(NODE_BOOL_FEATURES),
        edge_feature_dim=len(EDGE_NUMERIC_FEATURES) + len(EDGE_BOOL_FEATURES),
        hidden_dim=int(config["model"]["hidden_dim"]),
        message_passing_layers=int(config["model"]["message_passing_layers"]),
        num_classes=len(CLASS_TO_INDEX),
        dropout=float(config["model"]["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = predict(model, samples, batch_size=int(config["training"]["batch_size"]))
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(RUN_ROOT / "predictions.parquet", index=False)

    eval_metrics = build_eval_metrics(predictions)
    safety_metrics = build_safety_metrics(predictions)
    confusion = confusion_matrix_frame(predictions)
    confusion.to_csv(RUN_ROOT / "confusion_matrix.csv")
    write_json(RUN_ROOT / "eval_metrics.json", eval_metrics)
    write_json(RUN_ROOT / "safety_metrics.json", safety_metrics)

    uq_summary = run_uq_ood_hooks(DATASET_ROOT, RUN_ROOT)
    train_metrics = read_json(RUN_ROOT / "train_metrics.json")
    report = build_smoke_report(
        validation=validation,
        config=config,
        train_metrics=train_metrics,
        eval_metrics=eval_metrics,
        safety_metrics=safety_metrics,
        uq_summary=uq_summary,
        predictions=predictions,
        sample_splits=sample_splits,
    )
    write_json(RUN_ROOT / "gnn_smoke_report.json", report)
    (RUN_ROOT / "gnn_smoke_report.md").write_text(render_smoke_report(report), encoding="utf-8")
    (RUN_ROOT / "model_card.md").write_text(render_model_card(report), encoding="utf-8")
    print(json.dumps({"run_root": str(RUN_ROOT), "final_verdict": report["final_verdict"], "safety_metrics": safety_metrics}, indent=2))


@torch.no_grad()
def predict(model: GNNPFSurrogate, samples: list[Any], batch_size: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total_graphs = 0
    total_elapsed = 0.0
    for batch_samples in batches(samples, batch_size, shuffle=False):
        batch = collate(batch_samples)
        start = time.perf_counter()
        output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        elapsed = time.perf_counter() - start
        total_graphs += len(batch_samples)
        total_elapsed += elapsed
        probabilities = torch.softmax(output["class_logits"], dim=-1).cpu().numpy()
        pred_idx = probabilities.argmax(axis=1)
        sigma_pred = output["sigma"].cpu().numpy()
        v_min_pred = output["v_min_pu"].cpu().numpy()
        seconds_per_graph = elapsed / max(1, len(batch_samples))
        for idx, sample in enumerate(batch_samples):
            rows.append(
                {
                    "graph_id": sample.graph_id,
                    "secondary_area_id": sample.secondary_area_id,
                    "split": sample.split,
                    "primary_class_true": sample.primary_class,
                    "primary_class_pred": INDEX_TO_CLASS[int(pred_idx[idx])],
                    "class_idx_true": sample.class_idx,
                    "class_idx_pred": int(pred_idx[idx]),
                    "prob_safe": float(probabilities[idx, CLASS_TO_INDEX["SAFE"]]),
                    "prob_near": float(probabilities[idx, CLASS_TO_INDEX["NEAR"]]),
                    "prob_violation": float(probabilities[idx, CLASS_TO_INDEX["VIOLATION"]]),
                    "sigma_true": sample.sigma_max,
                    "sigma_pred": float(sigma_pred[idx]),
                    "v_min_true": sample.v_min_pu,
                    "v_min_pred": float(v_min_pred[idx]),
                    "v_max_true": sample.v_max_pu,
                    "max_line_loading_percent_true": sample.max_line_loading_percent,
                    "max_trafo_loading_percent_true": sample.max_trafo_loading_percent,
                    "inference_seconds": seconds_per_graph,
                }
            )
    predictions = pd.DataFrame(rows)
    predictions.attrs["mean_inference_seconds_per_graph"] = total_elapsed / max(1, total_graphs)
    return predictions


def build_eval_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    metrics = {
        "artifact": "pylovo_v3_020_pf_fix1_eval_metrics",
        "generated_at_utc": now_utc(),
        "scope": "20_area_gnn_smoke_only",
        "sklearn_available": importlib.util.find_spec("sklearn") is not None,
        "by_split": {},
        "overall": split_metrics(predictions),
    }
    for split in ["train", "calibration", "validation", "test"]:
        metrics["by_split"][split] = split_metrics(predictions[predictions["split"].eq(split)])
    return clean(metrics)


def build_safety_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    overall = safety_for_split(predictions)
    by_split = {split: safety_for_split(predictions[predictions["split"].eq(split)]) for split in ["train", "calibration", "validation", "test"]}
    return clean(
        {
            "artifact": "pylovo_v3_020_pf_fix1_safety_metrics",
            "generated_at_utc": now_utc(),
            "scope": "20_area_gnn_smoke_only",
            "priority": "false_safe_errors_are_most_dangerous",
            "overall": overall,
            "by_split": by_split,
        }
    )


def split_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return empty_metrics()
    true_values = frame["primary_class_true"].astype(str)
    pred_values = frame["primary_class_pred"].astype(str)
    accuracy = float((true_values == pred_values).mean())
    sigma_mae = float((frame["sigma_true"] - frame["sigma_pred"]).abs().mean())
    v_min_mae = float((frame["v_min_true"] - frame["v_min_pred"]).abs().mean())
    macro_f1 = macro_f1_score(true_values.tolist(), pred_values.tolist())
    safety = safety_for_split(frame)
    return {
        "graph_count": int(len(frame)),
        "class_counts": {cls: int((true_values == cls).sum()) for cls in CLASS_ORDER},
        "class_accuracy": accuracy,
        "macro_f1": macro_f1,
        "sigma_mae": sigma_mae,
        "v_min_mae": v_min_mae,
        "false_safe_count": safety["false_safe_count"],
        "false_safe_rate": safety["false_safe_rate"],
        "violation_recall": safety["violation_recall"],
        "near_violation_recall": safety["near_violation_recall"],
        "mean_inference_seconds_per_graph": float(frame["inference_seconds"].mean()),
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "graph_count": 0,
        "class_counts": {cls: 0 for cls in CLASS_ORDER},
        "class_accuracy": None,
        "macro_f1": None,
        "sigma_mae": None,
        "v_min_mae": None,
        "false_safe_count": 0,
        "false_safe_rate": None,
        "violation_recall": None,
        "near_violation_recall": None,
        "mean_inference_seconds_per_graph": None,
    }


def safety_for_split(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "false_safe_count": 0,
            "false_safe_rate": None,
            "violation_recall": None,
            "near_violation_recall": None,
            "at_risk_count": 0,
            "violation_count": 0,
        }
    true_values = frame["primary_class_true"].astype(str)
    pred_values = frame["primary_class_pred"].astype(str)
    at_risk = true_values.isin(["NEAR", "VIOLATION"])
    false_safe = at_risk & pred_values.eq("SAFE")
    violation = true_values.eq("VIOLATION")
    near_violation_pred = pred_values.isin(["NEAR", "VIOLATION"])
    return {
        "false_safe_count": int(false_safe.sum()),
        "false_safe_rate": float(false_safe.sum() / max(1, at_risk.sum())),
        "violation_recall": float((violation & pred_values.eq("VIOLATION")).sum() / max(1, violation.sum())),
        "near_violation_recall": float((at_risk & near_violation_pred).sum() / max(1, at_risk.sum())),
        "at_risk_count": int(at_risk.sum()),
        "violation_count": int(violation.sum()),
    }


def macro_f1_score(true_values: list[str], pred_values: list[str]) -> float | None:
    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.metrics import f1_score

        return float(f1_score(true_values, pred_values, labels=CLASS_ORDER, average="macro", zero_division=0))
    scores = []
    for cls in CLASS_ORDER:
        tp = sum(t == cls and p == cls for t, p in zip(true_values, pred_values))
        fp = sum(t != cls and p == cls for t, p in zip(true_values, pred_values))
        fn = sum(t == cls and p != cls for t, p in zip(true_values, pred_values))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def confusion_matrix_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    matrix = pd.DataFrame(0, index=CLASS_ORDER, columns=CLASS_ORDER)
    for _, row in predictions.iterrows():
        matrix.loc[str(row["primary_class_true"]), str(row["primary_class_pred"])] += 1
    matrix.index.name = "true_class"
    return matrix


def build_smoke_report(
    *,
    validation: dict[str, Any],
    config: dict[str, Any],
    train_metrics: dict[str, Any],
    eval_metrics: dict[str, Any],
    safety_metrics: dict[str, Any],
    uq_summary: dict[str, Any],
    predictions: pd.DataFrame,
    sample_splits: dict[str, list[Any]],
) -> dict[str, Any]:
    dataset_too_small = validation["graph_count"] < 200 or predictions["primary_class_true"].eq("SAFE").sum() < 20
    acceptance = {
        "dataset_loads": True,
        "graph_objects_created": sum(len(values) for values in sample_splits.values()) == validation["graph_count"],
        "model_forward_pass_works": True,
        "smoke_training_completed": train_metrics.get("epochs_completed", 0) > 0,
        "metrics_written": True,
        "false_safe_rate_reported": safety_metrics["overall"]["false_safe_rate"] is not None,
        "no_100_area_scaling": not bool(config.get("hundred_area_scaling")),
        "no_full_london": not bool(config.get("full_london")),
        "no_serious_gnn_claim": not bool(config.get("serious_gnn_training")),
    }
    final_verdict = FINAL_VERDICT_BLOCKED
    if all(acceptance.values()):
        final_verdict = FINAL_VERDICT_SMALL if dataset_too_small else FINAL_VERDICT_READY
    return clean(
        {
            "artifact": "pylovo_v3_020_pf_fix1_gnn_smoke_report",
            "generated_at_utc": now_utc(),
            "final_verdict": final_verdict,
            "scope": "20_area_gnn_smoke_only",
            "dataset_too_small_for_serious_claims": dataset_too_small,
            "safe_class_underrepresented": int(predictions["primary_class_true"].eq("SAFE").sum()) < 20,
            "violation_dominates": int(predictions["primary_class_true"].eq("VIOLATION").sum()) > int(len(predictions) * 0.5),
            "serious_gnn_training_claim": False,
            "operational_deployment_claim": False,
            "hundred_area_scaling_executed": False,
            "full_london_executed": False,
            "acceptance": acceptance,
            "validation": validation,
            "train_metrics": train_metrics,
            "eval_metrics": eval_metrics,
            "safety_metrics": safety_metrics,
            "uq_ood_summary": uq_summary,
            "required_fallback_policy": "Uncertain, OOD, boundary, and operational decisions must fall back to PF/OPF.",
            "outputs": {
                "config": str(RUN_ROOT / "config.json"),
                "train_metrics": str(RUN_ROOT / "train_metrics.json"),
                "eval_metrics": str(RUN_ROOT / "eval_metrics.json"),
                "safety_metrics": str(RUN_ROOT / "safety_metrics.json"),
                "confusion_matrix": str(RUN_ROOT / "confusion_matrix.csv"),
                "predictions": str(RUN_ROOT / "predictions.parquet"),
                "calibration_residuals": str(RUN_ROOT / "calibration_residuals.parquet"),
                "ood_summary": str(RUN_ROOT / "ood_summary.parquet"),
                "model_card": str(RUN_ROOT / "model_card.md"),
                "gnn_smoke_report_md": str(RUN_ROOT / "gnn_smoke_report.md"),
                "gnn_smoke_report_json": str(RUN_ROOT / "gnn_smoke_report.json"),
            },
        }
    )


def render_smoke_report(report: dict[str, Any]) -> str:
    overall = report["eval_metrics"]["overall"]
    safety = report["safety_metrics"]["overall"]
    by_split = report["eval_metrics"]["by_split"]
    validation = report["validation"]
    return f"""# Fix1 GNN PF-Surrogate Smoke Report

Generated UTC: `{report['generated_at_utc']}`

Final verdict: `{report['final_verdict']}`

## Scope

This is a 20-area smoke test only. It is not serious GNN training, not an operational deployment claim, and not a full-London or 100-area run.

The dataset is too small and imbalanced for serious GNN claims: SAFE has only 8 labels and VIOLATION dominates with 67 labels. A 100-area scale-up is needed before serious training. Uncertain, OOD, boundary, and operational cases must fall back to PF/OPF.

## Dataset Validation

| Check | Value |
|---|---|
| Graphs loaded | `{validation['graph_count']}` |
| Nodes loaded | `{validation['node_row_count']}` |
| Edges loaded | `{validation['edge_row_count']}` |
| Labels loaded | `{validation['label_row_count']}` |
| Split leakage absent | `{validation['checks']['no_secondary_area_split_leakage']}` |
| Labels valid for GNN | `{validation['checks']['all_labels_valid_for_gnn']}` |

## Metrics

| Split | Graphs | Accuracy | Macro F1 | Sigma MAE | False-safe rate | Violation recall | Near/Violation recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | {by_split['train']['graph_count']} | {fmt(by_split['train']['class_accuracy'])} | {fmt(by_split['train']['macro_f1'])} | {fmt(by_split['train']['sigma_mae'])} | {fmt(by_split['train']['false_safe_rate'])} | {fmt(by_split['train']['violation_recall'])} | {fmt(by_split['train']['near_violation_recall'])} |
| validation | {by_split['validation']['graph_count']} | {fmt(by_split['validation']['class_accuracy'])} | {fmt(by_split['validation']['macro_f1'])} | {fmt(by_split['validation']['sigma_mae'])} | {fmt(by_split['validation']['false_safe_rate'])} | {fmt(by_split['validation']['violation_recall'])} | {fmt(by_split['validation']['near_violation_recall'])} |
| test | {by_split['test']['graph_count']} | {fmt(by_split['test']['class_accuracy'])} | {fmt(by_split['test']['macro_f1'])} | {fmt(by_split['test']['sigma_mae'])} | {fmt(by_split['test']['false_safe_rate'])} | {fmt(by_split['test']['violation_recall'])} | {fmt(by_split['test']['near_violation_recall'])} |
| all | {overall['graph_count']} | {fmt(overall['class_accuracy'])} | {fmt(overall['macro_f1'])} | {fmt(overall['sigma_mae'])} | {fmt(safety['false_safe_rate'])} | {fmt(safety['violation_recall'])} | {fmt(safety['near_violation_recall'])} |

False-safe count: `{safety['false_safe_count']}`.

## UQ/OOD Hooks

Calibration residual rows: `{report['uq_ood_summary']['calibration_residual_count']}`

`qhat_90`: `{fmt(report['uq_ood_summary']['qhat_90'])}`

`qhat_95`: `{fmt(report['uq_ood_summary']['qhat_95'])}`

No ensemble or conformal model was trained; these are placeholder hooks and diagnostics only.
"""


def render_model_card(report: dict[str, Any]) -> str:
    return f"""# Model Card: Fix1 GNN PF-Surrogate Smoke Model

Final verdict: `{report['final_verdict']}`

This model is a minimal CPU PyTorch message-passing network trained for 5 smoke-test epochs on the 20-area Fix1 dataset. It is not a production PF surrogate and must not be used for operational decisions.

## Intended Use

Dataset and pipeline usability smoke testing only.

## Not Intended For

Serious GNN claims, operational deployment, asset planning decisions, full-London inference, or replacement of PF/OPF.

## Data Limits

The dataset has 91 graphs from 13 contributing secondary areas. SAFE is underrepresented and VIOLATION dominates. A 100-area scale-up is needed before serious training.

## Safety

False-safe errors are explicitly reported. Uncertain, OOD, boundary, and operational cases must fall back to PF/OPF.
"""


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{numeric:.4f}"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2), encoding="utf-8")


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, list):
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
