from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .class_policy import classes_from_pf_targets
from .metrics import classification_metrics, regression_metrics


TEMPORAL_GRAPH_TARGETS = [
    "v_min_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "stress_score",
]


def class_from_pf_targets(
    v_min_pu: np.ndarray,
    max_line_loading_percent: np.ndarray,
    max_trafo_loading_percent: np.ndarray,
) -> np.ndarray:
    """Convert continuous PF targets to the safety classes used by the surrogate."""
    return classes_from_pf_targets(v_min_pu, max_line_loading_percent, max_trafo_loading_percent)


def temporal_graph_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    prefix: str = "graph",
) -> dict[str, float]:
    """Report graph-level sequence regression and derived safety metrics."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    metrics: dict[str, float] = {}
    if true.ndim == 3:
        true = true.reshape(-1, true.shape[-1])
    if pred.ndim == 3:
        pred = pred.reshape(-1, pred.shape[-1])
    if true.size == 0 or pred.size == 0:
        return metrics
    for idx, name in enumerate(TEMPORAL_GRAPH_TARGETS[: min(true.shape[-1], pred.shape[-1])]):
        metrics.update(regression_metrics(true[:, idx], pred[:, idx], f"{prefix}_{name}"))
    if true.shape[-1] >= 3 and pred.shape[-1] >= 3:
        true_class = class_from_pf_targets(true[:, 0], true[:, 1], true[:, 2])
        pred_class = class_from_pf_targets(pred[:, 0], pred[:, 1], pred[:, 2])
        class_metrics = classification_metrics(true_class, pred_class)
        if prefix == "graph":
            metrics.update(class_metrics)
        else:
            metrics.update({f"{prefix}_{key}": value for key, value in class_metrics.items()})
    return metrics


def horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizons: tuple[int, ...] = (1, 6, 12, 48),
) -> dict[str, float]:
    """Evaluate selected 1-based horizon positions from a temporal prediction."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    out: dict[str, float] = {}
    if true.ndim != 3 or pred.ndim != 3:
        return out
    steps = min(true.shape[1], pred.shape[1])
    for horizon in horizons:
        idx = min(max(int(horizon), 1), steps) - 1
        metrics = temporal_graph_metrics(true[:, idx : idx + 1, :], pred[:, idx : idx + 1, :], prefix=f"h{horizon}")
        out.update(metrics)
    return out


def prediction_rows_from_sequences(
    records: list[dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    for seq_idx, record in enumerate(records):
        if seq_idx >= true.shape[0] or seq_idx >= pred.shape[0]:
            break
        steps = min(true.shape[1], pred.shape[1])
        true_class = class_from_pf_targets(true[seq_idx, :steps, 0], true[seq_idx, :steps, 1], true[seq_idx, :steps, 2])
        pred_class = class_from_pf_targets(pred[seq_idx, :steps, 0], pred[seq_idx, :steps, 1], pred[seq_idx, :steps, 2])
        for time_idx in range(steps):
            rows.append(
                {
                    "sequence_id": record.get("sequence_id"),
                    "scenario_id": record.get("scenario_id"),
                    "secondary_area_id": record.get("secondary_area_id"),
                    "split": record.get("split"),
                    "scenario_family": record.get("scenario_family"),
                    "time_index": time_idx,
                    "primary_class": true_class[time_idx],
                    "predicted_primary_class": pred_class[time_idx],
                    "graph_v_min_pu_true": float(true[seq_idx, time_idx, 0]),
                    "graph_v_min_pu_pred": float(pred[seq_idx, time_idx, 0]),
                    "graph_max_line_loading_percent_true": float(true[seq_idx, time_idx, 1]),
                    "graph_max_line_loading_percent_pred": float(pred[seq_idx, time_idx, 1]),
                    "graph_max_trafo_loading_percent_true": float(true[seq_idx, time_idx, 2]),
                    "graph_max_trafo_loading_percent_pred": float(pred[seq_idx, time_idx, 2]),
                }
            )
    return pd.DataFrame(rows)
