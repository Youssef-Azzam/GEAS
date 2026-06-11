from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return {f"{prefix}mae": float("nan"), f"{prefix}rmse": float("nan"), f"{prefix}r2": float("nan")}
    true = y_true[mask]
    pred = y_pred[mask]
    r2 = float(r2_score(true, pred)) if len(true) > 1 and np.nanstd(true) > 0 else float("nan")
    return {
        f"{prefix}mae": float(mean_absolute_error(true, pred)),
        f"{prefix}rmse": float(np.sqrt(mean_squared_error(true, pred))),
        f"{prefix}r2": r2,
    }


def classification_metrics(y_true: list[Any] | np.ndarray, y_pred: list[Any] | np.ndarray, prefix: str = "") -> dict[str, float]:
    true = pd.Series(y_true).astype("string").fillna("<NA>")
    pred = pd.Series(y_pred).astype("string").fillna("<NA>")
    if true.empty:
        return {f"{prefix}accuracy": float("nan"), f"{prefix}macro_f1": float("nan")}
    return {
        f"{prefix}accuracy": float(accuracy_score(true, pred)),
        f"{prefix}macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
    }


def opf_safety_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    """Compute OPF-specific safety metrics from prediction rows."""

    metrics: dict[str, float] = {}
    if {"optimized_ev_p_kw_true", "optimized_ev_p_kw_pred"}.issubset(predictions.columns):
        true = predictions["optimized_ev_p_kw_true"].to_numpy(float)
        pred = predictions["optimized_ev_p_kw_pred"].to_numpy(float)
        metrics.update(regression_metrics(true, pred, prefix="optimized_ev_p_kw_"))
        abs_error = np.abs(pred - true)
        metrics["optimized_ev_p_kw_p95_abs_error"] = float(np.nanpercentile(abs_error, 95)) if len(abs_error) else float("nan")
        metrics["within_0_1kw_rate"] = float(np.mean(abs_error <= 0.1)) if len(abs_error) else float("nan")
        metrics["within_1kw_rate"] = float(np.mean(abs_error <= 1.0)) if len(abs_error) else float("nan")
        over = pred > np.maximum(true, 0) + 1e-6
        metrics["over_serve_rate"] = float(np.mean(over)) if len(over) else float("nan")
        if "original_ev_p_kw" in predictions.columns:
            original = predictions["original_ev_p_kw"].to_numpy(float)
            noop_error = np.abs(original - true)
            opf_delta = np.abs(true - original)
            metrics["noop_baseline_mae"] = float(np.nanmean(noop_error)) if len(noop_error) else float("nan")
            model_mae = metrics.get("optimized_ev_p_kw_mae", float("nan"))
            noop_mae = metrics["noop_baseline_mae"]
            metrics["mae_improvement_vs_noop"] = float(1.0 - model_mae / noop_mae) if np.isfinite(noop_mae) and noop_mae > 0 else float("nan")
            metrics["model_beats_noop_rate"] = float(np.mean(abs_error < noop_error)) if len(abs_error) else float("nan")
            metrics.update(_subset_regression_metrics(true, pred, original, opf_delta))
        if {"changed_flag_true", "changed_flag_pred"}.issubset(predictions.columns):
            metrics.update(
                classification_metrics(
                    predictions["changed_flag_true"].astype(bool),
                    predictions["changed_flag_pred"].astype(bool),
                    prefix="changed_flag_",
                )
            )
            true_changed = predictions["changed_flag_true"].astype(bool).to_numpy()
            pred_changed = predictions["changed_flag_pred"].astype(bool).to_numpy()
            metrics["changed_flag_recall"] = float(np.sum(pred_changed & true_changed) / max(int(np.sum(true_changed)), 1))
            metrics["changed_flag_precision"] = float(np.sum(pred_changed & true_changed) / max(int(np.sum(pred_changed)), 1))
        if {"changed_flag_1kw_true", "changed_flag_1kw_pred"}.issubset(predictions.columns):
            metrics.update(
                classification_metrics(
                    predictions["changed_flag_1kw_true"].astype(bool),
                    predictions["changed_flag_1kw_pred"].astype(bool),
                    prefix="changed_flag_1kw_",
                )
            )
    if {"post_control_class_true", "post_control_class_pred"}.issubset(predictions.columns):
        metrics.update(
            classification_metrics(
                predictions["post_control_class_true"],
                predictions["post_control_class_pred"],
                prefix="post_control_class_",
            )
        )
        true = predictions["post_control_class_true"].astype("string")
        pred = predictions["post_control_class_pred"].astype("string")
        non_safe = true.ne("SAFE")
        metrics["false_feasible_rate"] = float((pred.eq("SAFE") & non_safe).sum() / max(int(non_safe.sum()), 1))
        violation = true.eq("VIOLATION")
        metrics["post_control_violation_recall"] = float((pred.eq("VIOLATION") & violation).sum() / max(int(violation.sum()), 1))
    return metrics


def _subset_regression_metrics(true: np.ndarray, pred: np.ndarray, original: np.ndarray, opf_delta: np.ndarray) -> dict[str, float]:
    metrics: dict[str, float] = {}
    subsets = {
        "nonzero_original": np.abs(original) > 1e-6,
        "original_gt_10kw": original > 10.0,
        "original_gt_50kw": original > 50.0,
        "opf_changed_gt_1e_4kw": opf_delta > 1e-4,
        "opf_changed_gt_1e_2kw": opf_delta > 1e-2,
        "opf_changed_gt_1kw": opf_delta > 1.0,
        "opf_changed_gt_5kw": opf_delta > 5.0,
    }
    for name, mask in subsets.items():
        count = int(np.sum(mask))
        metrics[f"{name}_count"] = count
        if count:
            subset_error = np.abs(pred[mask] - true[mask])
            noop_error = np.abs(original[mask] - true[mask])
            metrics[f"{name}_mae"] = float(np.mean(subset_error))
            metrics[f"{name}_rmse"] = float(np.sqrt(np.mean((pred[mask] - true[mask]) ** 2)))
            metrics[f"{name}_r2"] = (
                float(r2_score(true[mask], pred[mask]))
                if count > 1 and np.nanstd(true[mask]) > 0
                else float("nan")
            )
            metrics[f"{name}_within_1kw_rate"] = float(np.mean(subset_error <= 1.0))
            metrics[f"{name}_over_serve_rate"] = float(np.mean(pred[mask] > np.maximum(true[mask], 0) + 1e-6))
            metrics[f"{name}_noop_mae"] = float(np.mean(noop_error))
            metrics[f"{name}_model_beats_noop_rate"] = float(np.mean(subset_error < noop_error))
        else:
            metrics[f"{name}_mae"] = float("nan")
            metrics[f"{name}_rmse"] = float("nan")
            metrics[f"{name}_r2"] = float("nan")
            metrics[f"{name}_within_1kw_rate"] = float("nan")
            metrics[f"{name}_over_serve_rate"] = float("nan")
            metrics[f"{name}_noop_mae"] = float("nan")
            metrics[f"{name}_model_beats_noop_rate"] = float("nan")
    weights = 1.0 + 3.0 * subsets["nonzero_original"].astype(float) + 20.0 * subsets["opf_changed_gt_1e_4kw"].astype(float) + 100.0 * subsets["opf_changed_gt_1e_2kw"].astype(float)
    metrics["informative_weighted_mae"] = float(np.average(np.abs(pred - true), weights=weights)) if len(true) else float("nan")
    metrics["informative_weight_mean"] = float(np.mean(weights)) if len(weights) else float("nan")
    return metrics


def metrics_by_slice(predictions: pd.DataFrame, slice_cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in slice_cols:
        if col not in predictions.columns:
            continue
        for value, part in predictions.groupby(col, dropna=False):
            row = {"slice_column": col, "slice_value": value, "row_count": len(part)}
            row.update(opf_safety_metrics(part))
            rows.append(row)
    return pd.DataFrame(rows)
