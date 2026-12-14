from __future__ import annotations

import numpy as np
import pandas as pd


CLASS_ORDER = ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"]

PF_MVP_THRESHOLDS = {
    "macro_f1": 0.90,
    "false_safe_rate": 0.01,
    "violation_recall": 0.99,
    "near_f1": 0.90,
}

OPF_PROXY_STATUS_ORDER = [
    "already_safe",
    "optimal_ev_scale_found",
    "no_controllable_ev",
    "infeasible_even_without_controllable_ev",
]


def compute_operator_severity(
    v_min_pu: float | np.ndarray,
    max_line_loading_percent: float | np.ndarray,
    max_trafo_loading_percent: float | np.ndarray,
) -> float | np.ndarray:
    """Bounded 0-100 operator severity score (D17 in Research-Backed Decision Register).

    The score combines voltage headroom and thermal headroom into a single
    interpretable severity value. 0 means fully safe, 100 means worst observed
    severity. Values are clipped to [0, 100] so that extreme generator failures
    do not produce unbounded stress scores.

    Conservative thresholds:
        - Voltage: 0.95 to 1.05 p.u. is the conservative training band (D03)
        - Thermal: 100% loading is the nominal limit
    """
    v_min = np.asarray(v_min_pu, dtype=float)
    line_load = np.asarray(max_line_loading_percent, dtype=float)
    trafo_load = np.asarray(max_trafo_loading_percent, dtype=float)

    # Voltage severity: 0 when v_min >= 0.95, rises linearly to 50 at v_min = 0.80
    voltage_severity = np.clip((0.95 - v_min) / (0.95 - 0.80) * 50.0, 0.0, 50.0)

    # Thermal severity: 0 when max_loading <= 100%, rises linearly to 50 at 500%
    max_thermal = np.maximum(line_load, trafo_load)
    thermal_severity = np.clip((max_thermal - 100.0) / (500.0 - 100.0) * 50.0, 0.0, 50.0)

    severity = np.clip(voltage_severity + thermal_severity, 0.0, 100.0)
    return float(severity) if severity.ndim == 0 else severity


def operator_severity_error(
    y_true_severity: np.ndarray,
    y_pred_severity: np.ndarray,
) -> dict[str, float]:
    """MAE and RMSE for the bounded operator severity score."""
    true = np.asarray(y_true_severity, dtype=float)
    pred = np.asarray(y_pred_severity, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    if not mask.any():
        return {"operator_severity_mae": np.nan, "operator_severity_rmse": np.nan}
    err = pred[mask] - true[mask]
    return {
        "operator_severity_mae": float(np.mean(np.abs(err))),
        "operator_severity_rmse": float(np.sqrt(np.mean(err ** 2))),
    }


def safe_class_series(series: pd.Series) -> pd.Series:
    return series.astype(str).where(series.astype(str).isin(CLASS_ORDER), "VIOLATION")


def _metric_value(row: dict[str, float], key: str, default: float) -> float:
    try:
        value = float(row.get(key, default))
    except Exception:
        return default
    return value if np.isfinite(value) else default


def classification_metrics(y_true: list[str] | np.ndarray, y_pred: list[str] | np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, recall_score

    true = np.asarray(y_true, dtype=str)
    pred = np.asarray(y_pred, dtype=str)
    non_safe_true = true != "SAFE"
    false_safe = float(((pred == "SAFE") & non_safe_true).sum() / max(non_safe_true.sum(), 1))
    precision, recall, f1, support = precision_recall_fscore_support(true, pred, labels=CLASS_ORDER, zero_division=0)
    unique_true = np.unique(true)
    balanced_accuracy = (
        float(recall_score(true, pred, labels=unique_true, average="macro", zero_division=0))
        if len(unique_true) < 2
        else float(balanced_accuracy_score(true, pred))
    )
    out = {
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": float(f1_score(true, pred, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "near_f1": float(f1_score(true == "NEAR", pred == "NEAR", zero_division=0)),
        "violation_recall": float(recall_score(non_safe_true, pred != "SAFE", zero_division=0)),
        "false_safe_rate": false_safe,
    }
    present_labels = [class_name for class_name, class_support in zip(CLASS_ORDER, support) if int(class_support) > 0]
    out["class_coverage_count"] = int(len(present_labels))
    out["missing_class_count"] = int(len(CLASS_ORDER) - len(present_labels))
    out["macro_f1_present_classes"] = (
        float(f1_score(true, pred, labels=present_labels, average="macro", zero_division=0)) if present_labels else 0.0
    )
    for class_name, class_precision, class_recall, class_f1, class_support in zip(CLASS_ORDER, precision, recall, f1, support):
        key = class_name.lower()
        out[f"{key}_precision"] = float(class_precision)
        out[f"{key}_recall"] = float(class_recall)
        out[f"{key}_f1"] = float(class_f1)
        out[f"{key}_support"] = int(class_support)
    return out


def pf_mvp_gate_report(metrics: dict[str, float] | pd.Series) -> dict[str, object]:
    """Evaluate the hard PF MVP acceptance gate for one model row."""
    if isinstance(metrics, pd.Series):
        row = metrics.to_dict()
    else:
        row = dict(metrics)
    checks = {
        "macro_f1": _metric_value(row, "macro_f1", 0.0) >= PF_MVP_THRESHOLDS["macro_f1"],
        "false_safe_rate": _metric_value(row, "false_safe_rate", 1.0) <= PF_MVP_THRESHOLDS["false_safe_rate"],
        "violation_recall": _metric_value(row, "violation_recall", 0.0) >= PF_MVP_THRESHOLDS["violation_recall"],
        "near_f1": _metric_value(row, "near_f1", 0.0) >= PF_MVP_THRESHOLDS["near_f1"],
    }
    margins = {
        "macro_f1_margin": _metric_value(row, "macro_f1", 0.0) - PF_MVP_THRESHOLDS["macro_f1"],
        "false_safe_rate_margin": PF_MVP_THRESHOLDS["false_safe_rate"] - _metric_value(row, "false_safe_rate", 1.0),
        "violation_recall_margin": _metric_value(row, "violation_recall", 0.0) - PF_MVP_THRESHOLDS["violation_recall"],
        "near_f1_margin": _metric_value(row, "near_f1", 0.0) - PF_MVP_THRESHOLDS["near_f1"],
    }
    return {
        "accepted": bool(all(checks.values())),
        "thresholds": dict(PF_MVP_THRESHOLDS),
        "checks": checks,
        "margins": margins,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> dict[str, float]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    if not mask.any():
        return {f"{prefix}_mae": np.nan, f"{prefix}_rmse": np.nan, f"{prefix}_max_error": np.nan}
    err = pred[mask] - true[mask]
    return {
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_rmse": float(np.sqrt(np.mean(err**2))),
        f"{prefix}_max_error": float(np.max(np.abs(err))),
    }


def opf_proxy_metrics(
    y_graph_true: np.ndarray,
    y_graph_pred: np.ndarray,
    *,
    y_status_true: np.ndarray | None = None,
    y_status_pred: np.ndarray | None = None,
    y_constraints_true: np.ndarray | None = None,
    y_constraints_pred: np.ndarray | None = None,
) -> dict[str, float]:
    """Metrics for the first OPF proxy stage: served fraction and curtailment."""
    metrics: dict[str, float] = {}
    true = np.asarray(y_graph_true, dtype=float)
    pred = np.asarray(y_graph_pred, dtype=float)
    if true.size and pred.size:
        metrics.update(regression_metrics(true[:, 0], pred[:, 0], "opf_served_fraction"))
        metrics.update(regression_metrics(true[:, 1], pred[:, 1], "opf_curtailment_fraction"))
        metrics.update(regression_metrics(true[:, 2], pred[:, 2], "opf_curtailed_ev_kw"))
        metrics["opf_over_serve_rate"] = float(np.mean(pred[:, 0] > true[:, 0] + 1e-6))
    if y_constraints_true is not None and y_constraints_pred is not None:
        ct = np.asarray(y_constraints_true, dtype=float)
        cp = np.asarray(y_constraints_pred, dtype=float)
        feasible_true = (ct >= 0.5).all(axis=1)
        feasible_pred = (cp >= 0.5).all(axis=1)
        infeasible_true = ~feasible_true
        metrics["opf_constraint_false_feasible_rate"] = float(
            np.mean(feasible_pred[infeasible_true])
        ) if infeasible_true.any() else 0.0
        metrics["opf_constraint_feasibility_accuracy"] = float(np.mean(feasible_true == feasible_pred))
    if y_status_true is not None and y_status_pred is not None:
        from sklearn.metrics import f1_score

        st = np.asarray(y_status_true, dtype=int)
        sp = np.asarray(y_status_pred, dtype=int)
        metrics["opf_status_macro_f1"] = float(
            f1_score(st, sp, labels=list(range(len(OPF_PROXY_STATUS_ORDER))), average="macro", zero_division=0)
        )
    return metrics


def prediction_error_slices(
    predictions: pd.DataFrame,
    slice_cols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Aggregate PF classification error slices from detailed prediction rows."""
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    required = {"primary_class", "predicted_primary_class"}
    if not required.issubset(predictions.columns):
        return pd.DataFrame()
    work = predictions.copy()
    work["prediction_correct"] = work["primary_class"].astype(str).eq(work["predicted_primary_class"].astype(str))
    work["false_safe"] = work["predicted_primary_class"].astype(str).eq("SAFE") & ~work["primary_class"].astype(str).eq("SAFE")
    if "graph_v_min_pu_true" in work:
        v_min = pd.to_numeric(work["graph_v_min_pu_true"], errors="coerce")
        work["voltage_severity_band"] = pd.cut(
            v_min,
            bins=[-np.inf, 0.90, 0.95, np.inf],
            labels=["severe_low_voltage", "near_low_voltage", "voltage_safe"],
        ).astype(str)
    if {"graph_max_line_loading_percent_true", "graph_max_trafo_loading_percent_true"}.issubset(work.columns):
        line = pd.to_numeric(work["graph_max_line_loading_percent_true"], errors="coerce")
        trafo = pd.to_numeric(work["graph_max_trafo_loading_percent_true"], errors="coerce")
        thermal = np.maximum(line.to_numpy(dtype=float), trafo.to_numpy(dtype=float))
        work["thermal_severity_band"] = pd.cut(
            thermal,
            bins=[-np.inf, 100.0, 150.0, np.inf],
            labels=["thermal_safe", "thermal_near_or_mild", "thermal_severe"],
        ).astype(str)
    default_cols = [
        "model_name",
        "primary_class",
        "source_version",
        "scenario_family",
        "source_root",
        "secondary_area_id",
        "voltage_severity_band",
        "thermal_severity_band",
        "has_public_ev_topology",
    ]
    requested = list(slice_cols) if slice_cols is not None else default_cols
    rows: list[dict[str, object]] = []
    non_safe = ~work["primary_class"].astype(str).eq("SAFE")
    for col in requested:
        if col not in work:
            continue
        grouped = work.groupby(work[col].astype(str), dropna=False)
        for value, part in grouped:
            part_non_safe = non_safe.loc[part.index]
            rows.append(
                {
                    "slice_column": col,
                    "slice_value": str(value),
                    "row_count": int(len(part)),
                    "accuracy": float(part["prediction_correct"].mean()),
                    "false_safe_rate": float(part.loc[part_non_safe, "false_safe"].mean()) if bool(part_non_safe.any()) else 0.0,
                    "safe_predictions": int(part["predicted_primary_class"].astype(str).eq("SAFE").sum()),
                    "non_safe_truth_rows": int(part_non_safe.sum()),
                }
            )
    return pd.DataFrame(rows)


def safety_weighted_score(row: dict[str, float]) -> float:
    macro_f1 = _metric_value(row, "macro_f1", 0.0)
    violation_recall = _metric_value(row, "violation_recall", 0.0)
    false_safe = _metric_value(row, "false_safe_rate", 1.0)
    voltage_mae = _metric_value(row, "graph_v_min_pu_mae", _metric_value(row, "v_min_pu_mae", 0.0))
    loading_mae = _metric_value(
        row,
        "graph_max_line_loading_percent_mae",
        _metric_value(row, "max_line_loading_percent_mae", 0.0),
    )
    voltage_penalty = min(voltage_mae / 0.01, 1.0)
    loading_penalty = min(loading_mae / 10.0, 1.0)
    return float(macro_f1 + violation_recall - 2.0 * false_safe - voltage_penalty - loading_penalty)
