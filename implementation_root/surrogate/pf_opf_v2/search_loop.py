from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .metrics import pf_mvp_gate_report, prediction_error_slices


CONTROLLED_SEARCH_AXES = [
    "data_cleaning_thresholds",
    "class_sampling_strategy",
    "loss_weights",
    "target_transforms",
    "architecture",
    "hidden_dimension_layers",
    "learning_rate_weight_decay",
    "batch_size_epochs",
]


def _best_message_passing_row(metrics: pd.DataFrame) -> dict[str, Any] | None:
    if metrics is None or metrics.empty:
        return None
    work = metrics.copy()
    if "uses_message_passing" in work:
        work = work[work["uses_message_passing"].fillna(False).astype(bool)].copy()
    if work.empty:
        return None
    sort_col = "safety_weighted_score" if "safety_weighted_score" in work else "macro_f1"
    return work.sort_values(sort_col, ascending=False).iloc[0].to_dict()


def write_search_iteration_report(
    run_root: str | Path,
    *,
    iteration_id: str,
    controlled_axis: str,
    run_config: dict[str, Any],
    metrics: pd.DataFrame,
    predictions: pd.DataFrame | None = None,
    previous_best_macro_f1: float | None = None,
    min_delta: float = 0.005,
) -> dict[str, Any]:
    """Write one evidence trail entry for the PF target search loop."""
    if controlled_axis not in CONTROLLED_SEARCH_AXES:
        raise ValueError(f"controlled_axis must be one of {CONTROLLED_SEARCH_AXES}; got {controlled_axis!r}")
    out_dir = Path(run_root) / "search_iterations" / iteration_id
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = metrics.copy() if metrics is not None else pd.DataFrame()
    best = _best_message_passing_row(metrics)
    gate = pf_mvp_gate_report(best or {})
    best_macro_f1 = float((best or {}).get("macro_f1", 0.0) or 0.0)
    improvement = None if previous_best_macro_f1 is None else best_macro_f1 - float(previous_best_macro_f1)
    accepted_change = bool(gate["accepted"] or (improvement is not None and improvement >= min_delta))
    decision = {
        "iteration_id": iteration_id,
        "controlled_axis": controlled_axis,
        "accepted_change": accepted_change,
        "decision_reason": "pf_mvp_gate_reached"
        if gate["accepted"]
        else "metric_improved"
        if accepted_change
        else "metric_did_not_improve_enough",
        "previous_best_macro_f1": previous_best_macro_f1,
        "best_macro_f1": best_macro_f1,
        "macro_f1_improvement": improvement,
        "min_delta": float(min_delta),
        "pf_mvp_gate": gate,
        "best_model_row": best,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    (out_dir / "decision_report.json").write_text(json.dumps(decision, indent=2, default=str), encoding="utf-8")
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.json", orient="records", indent=2)
    if predictions is not None and not predictions.empty:
        predictions.to_parquet(out_dir / "predictions.parquet", index=False)
        slices = prediction_error_slices(predictions)
        if not slices.empty:
            slices.to_csv(out_dir / "error_slices.csv", index=False)
            slices.to_json(out_dir / "error_slices.json", orient="records", indent=2)
    return decision


def plateau_report(
    search_history: pd.DataFrame,
    *,
    metric_col: str = "macro_f1",
    patience: int = 3,
    min_delta: float = 0.005,
) -> dict[str, Any]:
    """Detect whether recent search iterations have stopped improving."""
    if search_history is None or search_history.empty or metric_col not in search_history:
        return {"plateau": False, "reason": "no search history"}
    values = pd.to_numeric(search_history[metric_col], errors="coerce").dropna().tolist()
    if len(values) <= patience:
        return {"plateau": False, "reason": "not enough iterations", "iteration_count": len(values)}
    best_before = max(values[:-patience])
    best_recent = max(values[-patience:])
    improvement = float(best_recent - best_before)
    return {
        "plateau": bool(improvement < min_delta),
        "metric_col": metric_col,
        "patience": int(patience),
        "min_delta": float(min_delta),
        "best_before_recent_window": float(best_before),
        "best_recent": float(best_recent),
        "recent_improvement": improvement,
    }
