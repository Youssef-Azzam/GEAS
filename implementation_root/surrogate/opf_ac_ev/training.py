from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import safe_feature_columns, write_json
from .metrics import metrics_by_slice, opf_safety_metrics


SCENARIO_FEATURE_CANDIDATES = [
    "scenario_family",
    "availability_model",
    "expected_steps",
    "time_step_hours",
    "timesteps_attempted",
    "pre_control_primary_class_canonical",
    "pre_control_primary_subclass",
    "pre_control_v_min_pu",
    "pre_control_v_max_pu",
    "pre_control_max_line_loading_percent",
    "pre_control_max_trafo_loading_percent",
    "total_original_ev_kwh",
    "terminal_count",
    "terminal_time_step_count",
    "terminal_original_ev_kw_sum",
    "terminal_ev_cap_kw_sum",
    "terminal_availability_active_rate",
]

SCENARIO_TARGETS = [
    "total_optimized_ev_kwh",
    "total_served_ev_kwh",
    "total_unserved_ev_kwh",
    "post_control_v_min_pu",
    "post_control_max_line_loading_percent",
    "post_control_max_trafo_loading_percent",
]

TERMINAL_FEATURE_CANDIDATES = [
    "scenario_family",
    "availability_model",
    "terminal_id_hash_bucket",
    "time_index",
    "original_ev_p_kw",
    "ev_cap_kw",
    "availability_window_active",
    "session_window_enforced",
    "pre_control_primary_class_canonical",
    "pre_control_primary_subclass",
    "pre_control_v_min_pu",
    "pre_control_v_max_pu",
    "pre_control_max_line_loading_percent",
    "pre_control_max_trafo_loading_percent",
    "total_original_ev_kwh",
    # Engineered features (computed from input-only columns, no target leakage)
    "time_index_sin",
    "time_index_cos",
    "ev_utilization_ratio",
    "is_peak_hours",
    "original_ev_nonzero",
    "log1p_original_ev_kw",
    "log1p_total_ev_kwh",
]

TERMINAL_TARGET = "optimized_ev_p_kw"
TERMINAL_TARGET_MODE_ABSOLUTE = "optimized_absolute"
TERMINAL_TARGET_MODE_DELTA = "delta_from_original"

DEFAULT_MODEL_NAMES = [
    "noop_original_schedule",
    "time_family_mean",
    "ridge_multioutput",
    "extra_trees",
    "hist_gradient_boosting",
    "quantile_delta_p10",
    "mlp_flattened_sequence",
    "temporal_cnn_tcn",
    "gconv_gru_tgcn_style",
    "opf_hgnn_style",
    "edge_temporal_opfnet",
]

MODEL_RESEARCH_TABLE = pd.DataFrame(
    [
        {
            "model_name": "noop_original_schedule",
            "family": "baseline",
            "research_basis": "Operational no-action comparator; validates that learned repair beats original proposal.",
        },
        {
            "model_name": "time_family_mean",
            "family": "baseline",
            "research_basis": "Mean profile sanity baseline used in time-series benchmarking.",
        },
        {
            "model_name": "ridge_multioutput",
            "family": "baseline",
            "research_basis": "Linear multi-output OPF mapping baseline and leakage check.",
        },
        {
            "model_name": "extra_trees",
            "family": "baseline",
            "research_basis": "Nonlinear tabular ensemble baseline for mixed categorical/numeric OPF features.",
        },
        {
            "model_name": "hist_gradient_boosting",
            "family": "baseline",
            "research_basis": "Strong tabular boosting baseline; XGBoost-compatible slot.",
        },
        {
            "model_name": "quantile_delta_p10",
            "family": "baseline",
            "research_basis": "Conservative lower-quantile repair baseline to reduce risky over-serving.",
        },
        {
            "model_name": "mlp_flattened_sequence",
            "family": "advanced",
            "research_basis": "DeepOPF/DC3-style feed-forward approximate solver baseline.",
        },
        {
            "model_name": "temporal_cnn_tcn",
            "family": "advanced",
            "research_basis": "Temporal convolution comparator inspired by STGCN/Graph WaveNet/MTGNN long-horizon processing.",
        },
        {
            "model_name": "gconv_gru_tgcn_style",
            "family": "advanced",
            "research_basis": "Graph recurrent OPF/STGNN family: DCRNN, T-GCN, GConvGRU.",
        },
        {
            "model_name": "opf_hgnn_style",
            "family": "advanced",
            "research_basis": "Heterogeneous OPF-GNN idea with typed component features and constraint-aware losses.",
        },
        {
            "model_name": "edge_temporal_opfnet",
            "family": "advanced",
            "research_basis": "Project-specific OPF surrogate with schedule, feasibility, and DC3-inspired correction penalties.",
        },
    ]
)


def split_area_held_out(
    scenario_table: pd.DataFrame,
    terminal_table: pd.DataFrame,
    *,
    seed: int = 20260615,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    scenario = scenario_table.copy()
    terminal = terminal_table.copy()
    if scenario.empty:
        scenario["split"] = []
        terminal["split"] = []
        return scenario, terminal, {"area_count": 0, "leakage_free": True}
    areas = scenario["secondary_area_id"].astype(str).fillna("<NA>").drop_duplicates().to_numpy()
    if len(areas) < 4:
        area_splits = {area: "train" for area in areas}
    else:
        train_area, temp_area = train_test_split(areas, test_size=0.30, random_state=seed)
        validation_area, test_area = train_test_split(temp_area, test_size=0.50, random_state=seed + 1)
        area_splits = {area: "train" for area in train_area}
        area_splits.update({area: "validation" for area in validation_area})
        area_splits.update({area: "test" for area in test_area})
    scenario["split"] = scenario["secondary_area_id"].astype(str).map(area_splits).fillna("train")
    terminal["split"] = terminal["secondary_area_id"].astype(str).map(area_splits).fillna("train") if not terminal.empty else []
    report = {
        "area_count": int(len(areas)),
        "split_counts": scenario["split"].value_counts().to_dict(),
        "terminal_split_counts": terminal["split"].value_counts().to_dict() if not terminal.empty else {},
        "leakage_free": _split_is_area_disjoint(scenario),
    }
    return scenario, terminal, report


def _split_is_area_disjoint(frame: pd.DataFrame) -> bool:
    areas_by_split = {
        split: set(part["secondary_area_id"].astype(str))
        for split, part in frame.groupby("split")
    }
    splits = list(areas_by_split)
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            if areas_by_split[left] & areas_by_split[right]:
                return False
    return True


def _preprocessor(frame: pd.DataFrame, feature_cols: list[str]) -> ColumnTransformer:
    categorical = [c for c in feature_cols if frame[c].dtype == "object" or str(frame[c].dtype).startswith("string") or frame[c].dtype == "bool"]
    numeric = [c for c in feature_cols if c not in categorical]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def _scenario_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    eligible = frame[frame.get("regression_eligible", False).fillna(False).astype(bool)].copy()
    target_cols = [c for c in SCENARIO_TARGETS if c in eligible.columns]
    feature_cols = safe_feature_columns(eligible, [c for c in SCENARIO_FEATURE_CANDIDATES if c in eligible.columns])
    eligible = eligible.dropna(subset=target_cols)
    return eligible[feature_cols], eligible[target_cols], feature_cols, target_cols


def _terminal_xy(frame: pd.DataFrame, max_rows: int | None = None, seed: int = 20260615) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    eligible = frame[
        _bool_column(frame, "regression_eligible", False)
        & _bool_column(frame, "terminal_numeric_ok", True)
    ].copy()
    if max_rows is not None and len(eligible) > int(max_rows):
        eligible = eligible.sample(n=int(max_rows), random_state=seed)
    feature_cols = safe_feature_columns(eligible, [c for c in TERMINAL_FEATURE_CANDIDATES if c in eligible.columns])
    eligible = eligible.dropna(subset=[TERMINAL_TARGET])
    return eligible[feature_cols], eligible[TERMINAL_TARGET].astype(float), feature_cols


def _terminal_training_metadata(frame: pd.DataFrame, max_rows: int | None = None, seed: int = 20260615) -> tuple[list[str], int]:
    if frame.empty or TERMINAL_TARGET not in frame.columns:
        return [], 0
    mask = (
        _bool_column(frame, "regression_eligible", False)
        & _bool_column(frame, "terminal_numeric_ok", True)
        & frame[TERMINAL_TARGET].notna()
    )
    eligible = frame.loc[mask]
    if eligible.empty:
        return [], 0
    sample_rows = min(len(eligible), int(max_rows or len(eligible)), 25_000)
    sample = eligible.sample(n=sample_rows, random_state=seed) if len(eligible) > sample_rows else eligible
    feature_cols = safe_feature_columns(sample, [c for c in TERMINAL_FEATURE_CANDIDATES if c in sample.columns])
    return feature_cols, int(len(eligible))


def _model_pipeline(name: str, frame: pd.DataFrame, feature_cols: list[str], random_state: int) -> Any:
    if name == "ridge_multioutput":
        estimator: Any = Ridge(alpha=1.0)
    elif name == "extra_trees":
        estimator = ExtraTreesRegressor(n_estimators=80, random_state=random_state, n_jobs=-1, min_samples_leaf=2)
    elif name == "hist_gradient_boosting":
        estimator = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=80, random_state=random_state, learning_rate=0.08))
    else:
        estimator = Ridge(alpha=1.0)
    return Pipeline([("preprocess", _preprocessor(frame, feature_cols)), ("model", estimator)])


def train_opf_ac_ev_surrogate_models(
    scenario_table: pd.DataFrame,
    terminal_table: pd.DataFrame,
    run_root: str | Path,
    *,
    model_names: list[str] | None = None,
    max_terminal_rows: int | None = None,
    neural_epochs: int = 1,
    torch_batch_size: int = 4096,
    torch_eval_batch_size: int = 16384,
    tensorboard_log_dir: str | Path | None = None,
    run_context: str = "unknown",
    terminal_target_mode: str = TERMINAL_TARGET_MODE_DELTA,
    loss_weight_mode: str = "repair_aware",
    changed_threshold_kw: float = 1.0,
    change_probability_thresholds: list[float] | tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50),
    changed_positive_weight_max: float = 500.0,
    over_serve_penalty_weight: float = 10.0,
    changed_head_loss_weight: float = 2.0,
    early_stopping_patience: int | None = 8,
    min_train_batches_per_epoch: int = 8,
    torch_learning_rate: float = 3e-4,
    torch_dropout: float = 0.10,
    lr_scheduler_factor: float = 0.5,
    lr_scheduler_patience: int = 5,
    lr_scheduler_min_lr: float = 1e-5,
    use_cosine_schedule: bool = False,
    cosine_t0: int = 20,
    cosine_t_mult: int = 2,
    stratified_batch_sampling: bool = False,
    use_logcosh_loss: bool = False,
    diagnostic_prediction_max_rows: int | None = 25_000,
    torch_checkpoint_every_epochs: int | None = 5,
    resume_torch_from_checkpoint: bool = True,
    random_state: int = 20260615,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Train OPF AC-EV surrogate benchmark models.

    The first implementation trains leakage-safe scenario and terminal/time
    regressors. Neural-style candidates are implemented through lightweight
    PyTorch regressors when torch is available; otherwise they are skipped with
    explicit reasons.
    """

    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    eta_progress_path = run_root / "eta_progress.jsonl"
    if eta_progress_path.exists():
        eta_progress_path.unlink()
    model_names = model_names or DEFAULT_MODEL_NAMES
    eta_history = _load_eta_history(run_root, run_context)
    suite_eta = _EtaTracker(
        total=len(model_names),
        historical_seconds=eta_history.get("suite_model_seconds"),
    )
    suite_start = time.perf_counter()
    scenario, terminal, split_report = split_area_held_out(scenario_table, terminal_table, seed=random_state)
    terminal = _add_terminal_hash_features(terminal)
    terminal = _add_engineered_features(terminal)
    write_json(run_root / "split_report.json", split_report)
    metrics_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    skipped: list[dict[str, Any]] = []
    scenario_x, scenario_y, scenario_features, scenario_targets = _scenario_xy(scenario)
    terminal_features, terminal_eligible_rows = _terminal_training_metadata(terminal, max_rows=max_terminal_rows, seed=random_state)
    if scenario_x.empty or not terminal_features or terminal_eligible_rows <= 0:
        skipped.append({"section": "training", "reason": "empty scenario or terminal training table after cleaning"})
        return pd.DataFrame(metrics_rows), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), skipped

    research = MODEL_RESEARCH_TABLE[MODEL_RESEARCH_TABLE["model_name"].isin(model_names)].copy()
    research.to_csv(run_root / "model_research_table.csv", index=False)

    for model_name in model_names:
        model_start = time.perf_counter()
        print(
            f"OPF AC-EV training [{run_context}] model {len(metrics_rows) + len(skipped) + 1}/{len(model_names)} "
            f"starting: {model_name}; whole-loop ETA={_format_duration(suite_eta.eta_seconds())}",
            flush=True,
        )
        try:
            if model_name == "noop_original_schedule":
                row, pred = _evaluate_noop(terminal, model_name, diagnostic_prediction_max_rows=diagnostic_prediction_max_rows)
            elif model_name == "time_family_mean":
                row, pred = _train_time_family_mean(
                    terminal,
                    model_name,
                    max_rows=max_terminal_rows,
                    random_state=random_state,
                    terminal_target_mode=terminal_target_mode,
                    diagnostic_prediction_max_rows=diagnostic_prediction_max_rows,
                )
            elif model_name in {"ridge_multioutput", "extra_trees", "hist_gradient_boosting", "quantile_delta_p10"}:
                row, pred = _train_sklearn_model(
                    scenario,
                    terminal,
                    model_name,
                    scenario_features,
                    terminal_features,
                    max_terminal_rows=max_terminal_rows,
                    random_state=random_state,
                    run_root=run_root,
                    terminal_target_mode=terminal_target_mode,
                    loss_weight_mode=loss_weight_mode,
                    diagnostic_prediction_max_rows=diagnostic_prediction_max_rows,
                )
            else:
                row, pred = _train_torch_terminal_model(
                    terminal,
                    model_name,
                    terminal_features,
                    run_root,
                    max_rows=max_terminal_rows,
                    epochs=neural_epochs,
                    batch_size=torch_batch_size,
                    eval_batch_size=torch_eval_batch_size,
                    tensorboard_log_dir=tensorboard_log_dir,
                    run_context=run_context,
                    terminal_target_mode=terminal_target_mode,
                    loss_weight_mode=loss_weight_mode,
                    changed_threshold_kw=changed_threshold_kw,
                    change_probability_thresholds=change_probability_thresholds,
                    changed_positive_weight_max=changed_positive_weight_max,
                    over_serve_penalty_weight=over_serve_penalty_weight,
                    changed_head_loss_weight=changed_head_loss_weight,
                    early_stopping_patience=early_stopping_patience,
                    min_train_batches_per_epoch=min_train_batches_per_epoch,
                    torch_learning_rate=torch_learning_rate,
                    torch_dropout=torch_dropout,
                    lr_scheduler_factor=lr_scheduler_factor,
                    lr_scheduler_patience=lr_scheduler_patience,
                    lr_scheduler_min_lr=lr_scheduler_min_lr,
                    use_cosine_schedule=use_cosine_schedule,
                    cosine_t0=cosine_t0,
                    cosine_t_mult=cosine_t_mult,
                    stratified_batch_sampling=stratified_batch_sampling,
                    use_logcosh_loss=use_logcosh_loss,
                    diagnostic_prediction_max_rows=diagnostic_prediction_max_rows,
                    checkpoint_every_epochs=torch_checkpoint_every_epochs,
                    resume_from_checkpoint=resume_torch_from_checkpoint,
                    historical_epoch_seconds=eta_history.get("epoch_seconds_by_model", {}).get(model_name),
                    progress_callback=lambda event: _append_eta_event(eta_progress_path, event),
                    random_state=random_state,
                )
            model_elapsed = time.perf_counter() - model_start
            row["model_runtime_seconds"] = float(model_elapsed)
            metrics_rows.append(row)
            if not pred.empty:
                predictions.append(pred)
            suite_snapshot = suite_eta.update(model_elapsed)
            _append_eta_event(
                eta_progress_path,
                {
                    "event": "model_complete",
                    "run_context": run_context,
                    "model_name": model_name,
                    "model_index": len(metrics_rows) + len(skipped),
                    "model_count": len(model_names),
                    "model_runtime_seconds": float(model_elapsed),
                    **suite_snapshot,
                },
            )
            print(
                f"OPF AC-EV training [{run_context}] model {len(metrics_rows) + len(skipped)}/{len(model_names)} complete: "
                f"{model_name}; last={_format_duration(model_elapsed)}, "
                f"avg={suite_snapshot['avg_seconds']:.2f}s/model, "
                f"weighted={suite_snapshot['weighted_avg_seconds']:.2f}s/model, "
                f"elapsed={_format_duration(suite_snapshot['elapsed_seconds'])}, "
                f"whole-loop ETA={_format_duration(suite_snapshot['eta_seconds'])}, "
                f"est_total={_format_duration(suite_snapshot['estimated_total_seconds'])}",
                flush=True,
            )
        except Exception as exc:
            model_elapsed = time.perf_counter() - model_start
            skipped.append({"model_name": model_name, "reason": f"{type(exc).__name__}: {exc}"})
            suite_snapshot = suite_eta.update(model_elapsed)
            _append_eta_event(
                eta_progress_path,
                {
                    "event": "model_failed",
                    "run_context": run_context,
                    "model_name": model_name,
                    "model_index": len(metrics_rows) + len(skipped),
                    "model_count": len(model_names),
                    "model_runtime_seconds": float(model_elapsed),
                    "error": f"{type(exc).__name__}: {exc}",
                    **suite_snapshot,
                },
            )

    metrics = pd.DataFrame(metrics_rows)
    prediction_frame = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    metrics.to_csv(run_root / "opf_ac_ev_model_metrics.csv", index=False)
    prediction_frame.to_csv(run_root / "opf_ac_ev_prediction_sample.csv", index=False)
    metrics_by_slice(prediction_frame, ["model_name", "scenario_family", "solver_status_detail"]).to_csv(run_root / "opf_ac_ev_error_slices.csv", index=False)
    eta_summary = _write_eta_summary(
        run_root,
        run_context=run_context,
        suite_runtime_seconds=time.perf_counter() - suite_start,
        metrics=metrics,
    )
    write_json(
        run_root / "model_output_manifest.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_count": int(len(metrics)),
            "prediction_rows": int(len(prediction_frame)),
            "skipped": skipped,
            "scenario_features": scenario_features,
            "scenario_targets": scenario_targets,
            "terminal_features": terminal_features,
            "terminal_eligible_rows": terminal_eligible_rows,
            "max_terminal_rows": max_terminal_rows,
            "neural_epochs": neural_epochs,
            "torch_batch_size": torch_batch_size,
            "torch_eval_batch_size": torch_eval_batch_size,
            "tensorboard_log_dir": str(tensorboard_log_dir) if tensorboard_log_dir is not None else None,
            "run_context": run_context,
            "terminal_target_mode": terminal_target_mode,
            "loss_weight_mode": loss_weight_mode,
            "changed_threshold_kw": float(changed_threshold_kw),
            "change_probability_thresholds": [float(value) for value in change_probability_thresholds],
            "changed_positive_weight_max": float(changed_positive_weight_max),
            "over_serve_penalty_weight": float(over_serve_penalty_weight),
            "changed_head_loss_weight": float(changed_head_loss_weight),
            "early_stopping_patience": early_stopping_patience,
            "min_train_batches_per_epoch": int(min_train_batches_per_epoch),
            "torch_learning_rate": float(torch_learning_rate),
            "torch_dropout": float(torch_dropout),
            "lr_scheduler_factor": float(lr_scheduler_factor),
            "lr_scheduler_patience": int(lr_scheduler_patience),
            "lr_scheduler_min_lr": float(lr_scheduler_min_lr),
            "use_cosine_schedule": use_cosine_schedule,
            "cosine_t0": int(cosine_t0),
            "cosine_t_mult": int(cosine_t_mult),
            "stratified_batch_sampling": stratified_batch_sampling,
            "use_logcosh_loss": use_logcosh_loss,
            "diagnostic_prediction_max_rows": diagnostic_prediction_max_rows,
            "torch_checkpoint_every_epochs": torch_checkpoint_every_epochs,
            "resume_torch_from_checkpoint": resume_torch_from_checkpoint,
            "eta_summary_path": str(run_root / "eta_summary.json"),
            "eta_progress_path": str(eta_progress_path),
            "eta_summary": eta_summary,
        },
    )
    _write_model_card(run_root, metrics, skipped)
    return metrics, prediction_frame, skipped


def _add_terminal_hash_features(frame: pd.DataFrame, buckets: int = 4096) -> pd.DataFrame:
    terminal = frame.copy()
    if "terminal_id_hash_bucket" not in terminal.columns and "controllable_terminal_id" in terminal.columns:
        hashed = pd.util.hash_pandas_object(terminal["controllable_terminal_id"].astype("string").fillna("<NA>"), index=False)
        terminal["terminal_id_hash_bucket"] = (hashed % int(buckets)).astype("int32")
    return terminal


def _add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features derived from input-only columns (no target leakage).

    All features are computed from original schedule, topology, and time information
    that would be available at inference time.
    """
    out = frame.copy()
    # Cyclical time encoding for the 48-step schedule
    if "time_index" in out.columns:
        ti = pd.to_numeric(out["time_index"], errors="coerce").fillna(0.0)
        out["time_index_sin"] = np.sin(2.0 * np.pi * ti / 48.0).astype("float32")
        out["time_index_cos"] = np.cos(2.0 * np.pi * ti / 48.0).astype("float32")
        out["is_peak_hours"] = ((ti >= 32) & (ti <= 43)).astype("float32")
    # EV utilization ratio
    if "original_ev_p_kw" in out.columns and "ev_cap_kw" in out.columns:
        original = pd.to_numeric(out["original_ev_p_kw"], errors="coerce").fillna(0.0)
        cap = pd.to_numeric(out["ev_cap_kw"], errors="coerce").fillna(0.0)
        out["ev_utilization_ratio"] = (original / cap.clip(lower=1e-6)).clip(-10.0, 10.0).astype("float32")
        out["original_ev_nonzero"] = (original.abs() > 1e-6).astype("float32")
        out["log1p_original_ev_kw"] = np.log1p(original.abs()).astype("float32")
    # Log-compressed scenario total
    if "total_original_ev_kwh" in out.columns:
        total = pd.to_numeric(out["total_original_ev_kwh"], errors="coerce").fillna(0.0)
        out["log1p_total_ev_kwh"] = np.log1p(total.abs()).astype("float32")
    return out


def _bool_column(frame: pd.DataFrame, column: str, default: bool) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=bool)
    return frame[column].fillna(default).astype(bool)


def _terminal_train_test(frame: pd.DataFrame, max_rows: int | None, random_state: int) -> pd.DataFrame:
    eligible = frame[
        _bool_column(frame, "regression_eligible", False)
        & _bool_column(frame, "terminal_numeric_ok", True)
    ].copy()
    if max_rows is not None and len(eligible) > int(max_rows):
        eligible = _repair_aware_terminal_sample(eligible, int(max_rows), random_state=random_state)
    if "split" not in eligible.columns:
        eligible["split"] = "train"
    if eligible["split"].eq("validation").sum() == 0 and eligible["split"].eq("train").sum() > 4:
        train_index = eligible[eligible["split"].eq("train")].sample(frac=0.15, random_state=random_state + 7).index
        eligible.loc[train_index, "split"] = "validation"
    if eligible["split"].eq("test").sum() == 0:
        eligible.loc[eligible.sample(frac=0.2, random_state=random_state).index, "split"] = "test"
    return eligible


def _repair_aware_terminal_sample(frame: pd.DataFrame, max_rows: int, *, random_state: int) -> pd.DataFrame:
    if frame.empty or len(frame) <= max_rows:
        return frame.copy()
    rng = np.random.default_rng(random_state)
    true = pd.to_numeric(frame.get("optimized_ev_p_kw"), errors="coerce")
    original = pd.to_numeric(frame.get("original_ev_p_kw"), errors="coerce")
    time_index = pd.to_numeric(frame.get("time_index"), errors="coerce")
    delta = (true - original).abs()
    high_ev_threshold = max(1.0, float(original.quantile(0.85))) if original.notna().any() else 1.0
    chunks: list[pd.DataFrame] = []

    def add(mask: pd.Series | np.ndarray, count: int, reason: str) -> None:
        part = frame.loc[pd.Series(mask, index=frame.index).fillna(False)]
        if part.empty or count <= 0:
            return
        if len(part) > count:
            chosen = rng.choice(part.index.to_numpy(), size=count, replace=False)
            part = part.loc[chosen]
        sampled = part.copy()
        sampled["training_sample_group"] = reason
        chunks.append(sampled)

    add(delta > 1.0, int(max_rows * 0.40), "changed_gt_1kw")
    add((delta > 0.01) & (delta <= 1.0), int(max_rows * 0.15), "changed_0_01_to_1kw")
    add((delta <= 0.01) & (original >= high_ev_threshold), int(max_rows * 0.20), "high_ev_no_change")
    add((delta <= 0.01) & time_index.ge(36), int(max_rows * 0.10), "late_day_no_change")
    combined = pd.concat(chunks, axis=0) if chunks else pd.DataFrame(columns=frame.columns)
    if not combined.empty:
        combined = combined.loc[~combined.index.duplicated(keep="first")]
    remaining = max_rows - len(combined)
    if remaining > 0:
        available = frame.drop(index=combined.index, errors="ignore")
        if len(available) > remaining:
            chosen = rng.choice(available.index.to_numpy(), size=remaining, replace=False)
            available = available.loc[chosen]
        available = available.copy()
        available["training_sample_group"] = available.get("training_sample_group", "ordinary_fill")
        combined = pd.concat([combined, available], axis=0)
    return combined.head(max_rows).sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def _terminal_target_values(frame: pd.DataFrame, terminal_target_mode: str) -> pd.Series:
    optimized = pd.to_numeric(frame[TERMINAL_TARGET], errors="coerce").astype(float)
    if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA:
        original = pd.to_numeric(frame["original_ev_p_kw"], errors="coerce").astype(float)
        return optimized - original
    if terminal_target_mode == TERMINAL_TARGET_MODE_ABSOLUTE:
        return optimized
    raise ValueError(f"Unknown terminal_target_mode={terminal_target_mode!r}")


def _reconstruct_optimized_ev_prediction(frame: pd.DataFrame, raw_prediction: np.ndarray, terminal_target_mode: str) -> np.ndarray:
    raw = np.asarray(raw_prediction, dtype=float).reshape(-1)
    if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA:
        original = pd.to_numeric(frame["original_ev_p_kw"], errors="coerce").to_numpy(float)
        pred = original + raw
    elif terminal_target_mode == TERMINAL_TARGET_MODE_ABSOLUTE:
        pred = raw
    else:
        raise ValueError(f"Unknown terminal_target_mode={terminal_target_mode!r}")
    if "ev_cap_kw" in frame.columns:
        cap = pd.to_numeric(frame["ev_cap_kw"], errors="coerce").to_numpy(float)
        upper = np.where(np.isfinite(cap), np.maximum(cap, 0.0), np.inf)
        pred = np.minimum(pred, upper)
    return np.maximum(pred, 0.0)


def _add_repair_prediction_columns(pred: pd.DataFrame, raw_prediction: np.ndarray, terminal_target_mode: str) -> None:
    true_delta = pred["optimized_ev_p_kw_true"].astype(float) - pred["original_ev_p_kw"].astype(float)
    if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA:
        pred_delta = np.asarray(raw_prediction, dtype=float).reshape(-1)
    else:
        pred_delta = pred["optimized_ev_p_kw_pred"].astype(float) - pred["original_ev_p_kw"].astype(float)
    pred["delta_kw_true"] = true_delta
    pred["delta_kw_pred"] = pred_delta
    pred["changed_flag_001kw_true"] = true_delta.abs().gt(0.01)
    pred["changed_flag_1kw_true"] = true_delta.abs().gt(1.0)
    pred["changed_flag_5kw_true"] = true_delta.abs().gt(5.0)


def _changed_positive_weight(labels: pd.Series | np.ndarray, *, max_weight: float) -> float:
    values = np.asarray(labels, dtype=bool).reshape(-1)
    positive_count = int(values.sum())
    negative_count = int(len(values) - positive_count)
    if positive_count <= 0 or negative_count <= 0:
        return 1.0
    return float(np.clip(negative_count / positive_count, 1.0, max(float(max_weight), 1.0)))


def _apply_change_probability_gate(
    frame: pd.DataFrame,
    raw_prediction: np.ndarray,
    changed_probability: np.ndarray,
    *,
    threshold: float,
    terminal_target_mode: str,
) -> np.ndarray:
    raw = np.asarray(raw_prediction, dtype=float).reshape(-1)
    probability = np.asarray(changed_probability, dtype=float).reshape(-1)
    changed = probability >= float(threshold)
    if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA:
        return np.where(changed, raw, 0.0)
    if terminal_target_mode == TERMINAL_TARGET_MODE_ABSOLUTE:
        original = pd.to_numeric(frame["original_ev_p_kw"], errors="coerce").to_numpy(float)
        return np.where(changed, raw, original)
    raise ValueError(f"Unknown terminal_target_mode={terminal_target_mode!r}")


def _select_change_probability_threshold(
    validation: pd.DataFrame,
    raw_prediction: np.ndarray,
    changed_probability: np.ndarray,
    *,
    terminal_target_mode: str,
    changed_threshold_kw: float,
    threshold_candidates: list[float] | tuple[float, ...],
) -> tuple[float, dict[str, Any]]:
    candidates = sorted({float(value) for value in threshold_candidates if 0.0 < float(value) < 1.0})
    if not candidates:
        candidates = [0.5]
    true_optimized = pd.to_numeric(validation[TERMINAL_TARGET], errors="coerce").to_numpy(float)
    original = pd.to_numeric(validation["original_ev_p_kw"], errors="coerce").to_numpy(float)
    true_changed = np.abs(true_optimized - original) > float(changed_threshold_kw)
    noop_mae = float(np.mean(np.abs(original[true_changed] - true_optimized[true_changed]))) if true_changed.any() else 0.0
    rows: list[dict[str, float]] = []
    for threshold in candidates:
        gated_raw = _apply_change_probability_gate(
            validation,
            raw_prediction,
            changed_probability,
            threshold=threshold,
            terminal_target_mode=terminal_target_mode,
        )
        predicted_optimized = _reconstruct_optimized_ev_prediction(validation, gated_raw, terminal_target_mode)
        predicted_changed = np.asarray(changed_probability, dtype=float).reshape(-1) >= threshold
        true_positive = int(np.sum(predicted_changed & true_changed))
        predicted_positive = int(np.sum(predicted_changed))
        actual_positive = int(np.sum(true_changed))
        recall = float(true_positive / max(actual_positive, 1))
        precision = float(true_positive / max(predicted_positive, 1))
        changed_mae = (
            float(np.mean(np.abs(predicted_optimized[true_changed] - true_optimized[true_changed])))
            if actual_positive
            else 0.0
        )
        changed_over_serve = (
            float(np.mean(predicted_optimized[true_changed] > np.maximum(true_optimized[true_changed], 0.0) + 1e-6))
            if actual_positive
            else 0.0
        )
        changed_mae_ratio = changed_mae / noop_mae if noop_mae > 0 else changed_mae
        false_positive_rate = float(np.mean(predicted_changed[~true_changed])) if (~true_changed).any() else 0.0
        selection_score = (
            2.0 * recall
            + precision
            - 0.5 * changed_mae_ratio
            - 1.5 * changed_over_serve
            - 0.25 * false_positive_rate
        )
        rows.append(
            {
                "threshold": threshold,
                "changed_recall": recall,
                "changed_precision": precision,
                "changed_mae": changed_mae,
                "changed_noop_mae": noop_mae,
                "changed_mae_ratio_vs_noop": changed_mae_ratio,
                "changed_over_serve_rate": changed_over_serve,
                "false_positive_rate": false_positive_rate,
                "selection_score": float(selection_score),
            }
        )
    selected = max(rows, key=lambda row: (row["selection_score"], row["changed_recall"], row["threshold"]))
    report: dict[str, Any] = {
        "selected_threshold": float(selected["threshold"]),
        "selection_objective": "maximize 2*changed_recall + changed_precision - 0.5*changed_mae_ratio_vs_noop - 1.5*changed_over_serve_rate - 0.25*false_positive_rate",
        "selected_changed_recall": float(selected["changed_recall"]),
        "selected_changed_precision": float(selected["changed_precision"]),
        "selected_changed_mae": float(selected["changed_mae"]),
        "selected_changed_mae_ratio_vs_noop": float(selected["changed_mae_ratio_vs_noop"]),
        "selected_changed_over_serve_rate": float(selected["changed_over_serve_rate"]),
        "selected_false_positive_rate": float(selected["false_positive_rate"]),
        "candidates": rows,
    }
    return float(selected["threshold"]), report


def _repair_importance_weight(frame: pd.DataFrame, *, mode: str) -> np.ndarray:
    if mode in {"none", "uniform", ""}:
        return np.ones(len(frame), dtype=np.float32)
    original = _numeric_column(frame, "original_ev_p_kw", 0.0)
    optimized = _numeric_column(frame, "optimized_ev_p_kw", 0.0)
    delta = np.abs(optimized - original)
    time_index = _numeric_column(frame, "time_index", -1.0)
    weights = np.ones(len(frame), dtype=np.float32)
    weights += 3.0 * (np.abs(original) > 1e-6)
    weights += 20.0 * (delta > 1e-4)
    weights += 80.0 * (delta > 1e-2)
    weights += 120.0 * (delta > 1.0)
    weights += 2.0 * (time_index >= 36)
    if "pre_control_primary_class_canonical" in frame.columns:
        cls = frame["pre_control_primary_class_canonical"].astype("string").fillna("")
        weights += 4.0 * cls.isin(["NEAR", "VIOLATION"]).to_numpy(dtype=float)
    return np.clip(weights, 1.0, 250.0).astype(np.float32)


def _numeric_column(frame: pd.DataFrame, column: str, default: float) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), float(default), dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default).to_numpy(float)


def _evaluate_noop(
    terminal: pd.DataFrame,
    model_name: str,
    *,
    diagnostic_prediction_max_rows: int | None = 25_000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = terminal[_bool_column(terminal, "regression_eligible", False)].copy()
    test = frame[frame.get("split", "test").eq("test")].copy() if "split" in frame.columns else frame
    if test.empty:
        test = frame
    pred = _prediction_base_frame(test)
    pred["model_name"] = model_name
    pred["optimized_ev_p_kw_true"] = pred["optimized_ev_p_kw"].astype(float)
    pred["optimized_ev_p_kw_pred"] = pred["original_ev_p_kw"].astype(float)
    row = {"model_name": model_name, "task": "terminal_time_regression", "row_count": int(len(test)), **opf_safety_metrics(pred)}
    return row, _diagnostic_prediction_sample(pred, max_rows=diagnostic_prediction_max_rows)


def _train_time_family_mean(
    terminal: pd.DataFrame,
    model_name: str,
    *,
    max_rows: int | None,
    random_state: int,
    terminal_target_mode: str = TERMINAL_TARGET_MODE_DELTA,
    diagnostic_prediction_max_rows: int | None = 25_000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = _terminal_train_test(terminal, max_rows, random_state)
    train = frame[~frame["split"].eq("test")]
    test = frame[frame["split"].eq("test")]
    keys = [c for c in ["scenario_family", "time_index"] if c in frame.columns]
    train_target = _terminal_target_values(train, terminal_target_mode)
    target_frame = train.assign(_target=train_target)
    means = target_frame.groupby(keys)["_target"].mean() if keys else pd.Series(dtype=float)
    global_mean = float(train_target.mean())
    def predict(row: pd.Series) -> float:
        if keys:
            key = tuple(row[k] for k in keys)
            if len(keys) == 1:
                key = key[0]
            return float(means.get(key, global_mean))
        return global_mean
    pred = _prediction_base_frame(test)
    raw_pred = test.apply(predict, axis=1).to_numpy(dtype=float)
    pred["model_name"] = model_name
    pred["optimized_ev_p_kw_true"] = pred["optimized_ev_p_kw"].astype(float)
    pred["optimized_ev_p_kw_pred"] = _reconstruct_optimized_ev_prediction(test, raw_pred, terminal_target_mode)
    _add_repair_prediction_columns(pred, raw_pred, terminal_target_mode)
    row = {"model_name": model_name, "task": "terminal_time_regression", "row_count": int(len(test)), **opf_safety_metrics(pred)}
    return row, _diagnostic_prediction_sample(pred, max_rows=diagnostic_prediction_max_rows)


def _train_sklearn_model(
    scenario: pd.DataFrame,
    terminal: pd.DataFrame,
    model_name: str,
    scenario_features: list[str],
    terminal_features: list[str],
    *,
    max_terminal_rows: int | None,
    random_state: int,
    run_root: Path,
    terminal_target_mode: str,
    loss_weight_mode: str,
    diagnostic_prediction_max_rows: int | None = 25_000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    frame = _terminal_train_test(terminal, max_terminal_rows, random_state)
    train = frame[~frame["split"].eq("test")]
    test = frame[frame["split"].eq("test")]
    model = _terminal_pipeline(model_name, frame, terminal_features, random_state)
    y_train = _terminal_target_values(train, terminal_target_mode)
    sample_weight = _repair_importance_weight(train, mode=loss_weight_mode)
    try:
        model.fit(train[terminal_features], y_train, model__sample_weight=sample_weight)
    except TypeError:
        model.fit(train[terminal_features], y_train)
    raw_pred = np.asarray(model.predict(test[terminal_features]), dtype=float)
    y_pred = _reconstruct_optimized_ev_prediction(test, raw_pred, terminal_target_mode)
    pred = _prediction_base_frame(test)
    pred["model_name"] = model_name
    pred["optimized_ev_p_kw_true"] = pred["optimized_ev_p_kw"].astype(float)
    pred["optimized_ev_p_kw_pred"] = y_pred
    _add_repair_prediction_columns(pred, raw_pred, terminal_target_mode)
    row = {"model_name": model_name, "task": "terminal_time_regression", "row_count": int(len(test)), **opf_safety_metrics(pred)}
    _save_sklearn_model(run_root / "checkpoints" / f"{model_name}.joblib", model)
    return row, _diagnostic_prediction_sample(pred, max_rows=diagnostic_prediction_max_rows)


def _terminal_pipeline(name: str, frame: pd.DataFrame, feature_cols: list[str], random_state: int) -> Pipeline:
    if name == "extra_trees":
        estimator: Any = ExtraTreesRegressor(n_estimators=80, random_state=random_state, n_jobs=-1, min_samples_leaf=2)
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(max_iter=100, random_state=random_state, learning_rate=0.08)
    elif name == "quantile_delta_p10":
        estimator = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=300, random_state=random_state, learning_rate=0.05)
    else:
        estimator = ElasticNet(alpha=0.0005, l1_ratio=0.1, random_state=random_state, max_iter=5000)
    return Pipeline([("preprocess", _preprocessor(frame, feature_cols)), ("model", estimator)])


def _save_sklearn_model(path: Path, model: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import joblib

        joblib.dump(model, path)
    except Exception:
        path.with_suffix(".txt").write_text("joblib unavailable; model not serialized", encoding="utf-8")


def scan_opf_training_resume_candidates(
    runs_root: str | Path,
    *,
    total_epochs: int = 300,
    model_names: list[str] | tuple[str, ...] | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find OPF torch checkpoints that can be resumed from a notebook."""

    root = Path(runs_root)
    if root.name != "runs":
        root = root / "runs"
    if not root.exists():
        return []
    wanted = set(model_names or [])
    candidates: list[dict[str, Any]] = []
    for run_root in sorted(root.glob("opf_ac_ev_surrogate_*"), key=lambda path: path.stat().st_mtime, reverse=True):
        checkpoint_dir = run_root / "checkpoints"
        if not checkpoint_dir.exists():
            continue
        checkpoint_files = sorted(
            list(checkpoint_dir.glob("*_latest.pt")) + list(checkpoint_dir.glob("*_epoch_*.pt")) + list(checkpoint_dir.glob("*_interrupted_epoch_*.pt")),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        seen_models: set[str] = set()
        for checkpoint_path in checkpoint_files:
            model_name = _model_name_from_opf_checkpoint_path(checkpoint_path)
            if not model_name or model_name in seen_models:
                continue
            if wanted and model_name not in wanted:
                continue
            seen_models.add(model_name)
            payload = _load_opf_checkpoint_metadata(checkpoint_path)
            epoch = int(payload.get("epoch") or _epoch_from_opf_checkpoint_name(checkpoint_path.name) or 0)
            target = int(payload.get("epochs") or total_epochs)
            if epoch >= target:
                reason = "checkpoint already reached target epochs"
            else:
                reason = "resumable unfinished torch checkpoint"
            candidates.append(
                {
                    "run_name": run_root.name,
                    "run_root": str(run_root),
                    "model_name": model_name,
                    "checkpoint_epoch": epoch,
                    "target_epochs": target,
                    "latest_checkpoint": str(checkpoint_path),
                    "latest_checkpoint_name": checkpoint_path.name,
                    "checkpoint_mtime_utc": datetime.fromtimestamp(checkpoint_path.stat().st_mtime, tz=timezone.utc).isoformat(),
                    "reason": reason,
                }
            )
            if len(candidates) >= int(limit):
                return candidates
    return candidates


def _model_name_from_opf_checkpoint_path(path: Path) -> str:
    name = path.name
    for suffix in ("_latest.pt", ".pt"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = re.sub(r"_interrupted_epoch_\d+$", "", name)
    name = re.sub(r"_epoch_\d+$", "", name)
    return name


def _epoch_from_opf_checkpoint_name(name: str) -> int | None:
    match = re.search(r"_epoch_(\d+)|_interrupted_epoch_(\d+)", name)
    if not match:
        return None
    value = match.group(1) or match.group(2)
    return int(value) if value else None


def _load_opf_checkpoint_metadata(path: Path) -> dict[str, Any]:
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return {}
    return {
        "model_name": payload.get("model_name"),
        "epoch": payload.get("epoch"),
        "epochs": payload.get("epochs"),
        "best_epoch": payload.get("best_epoch"),
        "best_score": payload.get("best_score"),
    }


def _latest_opf_torch_checkpoint(checkpoint_dir: Path, model_name: str) -> Path | None:
    latest = checkpoint_dir / f"{model_name}_latest.pt"
    if latest.exists():
        return latest
    candidates = sorted(
        list(checkpoint_dir.glob(f"{model_name}_epoch_*.pt")) + list(checkpoint_dir.glob(f"{model_name}_interrupted_epoch_*.pt")),
        key=lambda path: (_epoch_from_opf_checkpoint_name(path.name) or -1, path.stat().st_mtime),
        reverse=True,
    )
    return candidates[0] if candidates else None


def _save_opf_torch_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any,
    lr_scheduler: Any,
    epoch: int,
    epochs: int,
    model_name: str,
    model_architecture: str,
    model_parameter_count: int,
    input_dim: int,
    feature_cols: list[str],
    history: list[dict[str, Any]],
    best_state: dict[str, Any] | None,
    best_score: float,
    best_epoch: int,
    checkpoint_context: dict[str, Any],
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    best_state_cpu = None
    if best_state is not None:
        best_state_cpu = {key: value.detach().cpu().clone() for key, value in best_state.items()}
    torch.save(
        {
            "checkpoint_version": "opf_ac_ev_torch_resumable_v1",
            "model_name": model_name,
            "model_architecture": model_architecture,
            "model_parameter_count": int(model_parameter_count),
            "epoch": int(epoch),
            "epochs": int(epochs),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None and hasattr(lr_scheduler, "state_dict") else None,
            "best_state_dict": best_state_cpu,
            "best_score": float(best_score),
            "best_epoch": int(best_epoch),
            "feature_count": int(input_dim),
            "feature_cols": list(feature_cols),
            "history": list(history),
            "checkpoint_context": dict(checkpoint_context),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        path,
    )


def _load_opf_torch_checkpoint(path: Path, *, model: Any, optimizer: Any, lr_scheduler: Any, device: Any) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if lr_scheduler is not None and payload.get("lr_scheduler_state_dict") is not None and hasattr(lr_scheduler, "load_state_dict"):
        try:
            lr_scheduler.load_state_dict(payload["lr_scheduler_state_dict"])
        except Exception:
            pass
    return payload


def _train_torch_terminal_model(
    terminal: pd.DataFrame,
    model_name: str,
    feature_cols: list[str],
    run_root: Path,
    *,
    max_rows: int | None,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    tensorboard_log_dir: str | Path | None,
    run_context: str,
    terminal_target_mode: str,
    loss_weight_mode: str,
    changed_threshold_kw: float,
    change_probability_thresholds: list[float] | tuple[float, ...],
    changed_positive_weight_max: float,
    over_serve_penalty_weight: float,
    changed_head_loss_weight: float,
    early_stopping_patience: int | None,
    min_train_batches_per_epoch: int,
    torch_learning_rate: float,
    torch_dropout: float,
    lr_scheduler_factor: float,
    lr_scheduler_patience: int,
    lr_scheduler_min_lr: float,
    use_cosine_schedule: bool = False,
    cosine_t0: int = 20,
    cosine_t_mult: int = 2,
    stratified_batch_sampling: bool = False,
    use_logcosh_loss: bool = False,
    diagnostic_prediction_max_rows: int | None = 25_000,
    checkpoint_every_epochs: int | None = 5,
    resume_from_checkpoint: bool = True,
    historical_epoch_seconds: float | None = None,
    progress_callback: Any | None = None,
    random_state: int = 20260615,
) -> tuple[dict[str, Any], pd.DataFrame]:
    try:
        import torch
        from torch import nn
    except Exception as exc:
        raise RuntimeError(f"torch unavailable for {model_name}: {exc}") from exc

    frame = _terminal_train_test(terminal, max_rows, random_state)
    train = frame[frame["split"].eq("train")].copy()
    validation = frame[frame["split"].eq("validation")].copy()
    if validation.empty and len(train) > 4:
        validation = train.sample(frac=0.15, random_state=random_state + 17)
        train = train.drop(index=validation.index)
    test = frame[frame["split"].eq("test")]
    if train.empty or test.empty:
        raise ValueError(f"{model_name} has empty train or test split after filtering")
    pre = _preprocessor(frame, feature_cols)
    pre.fit(train[feature_cols])
    input_dim = int(_as_float32_array(pre.transform(train[feature_cols].head(1))).shape[1])
    torch.manual_seed(random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden = {
        "mlp_flattened_sequence": 64,
        "temporal_cnn_tcn": 96,
        "gconv_gru_tgcn_style": 96,
        "opf_hgnn_style": 128,
        "edge_temporal_opfnet": 256,
    }.get(model_name, 64)

    class _ResidualBlock(nn.Module):
        def __init__(self, dim: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        def forward(self, x: Any) -> Any:
            return x + self.net(x)

    class _PredictionHeads(nn.Module):
        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.delta_head = nn.Linear(hidden_dim, 1)
            self.changed_head = nn.Linear(hidden_dim, 1)

        def forward(self, h: Any) -> tuple[Any, Any]:
            return self.delta_head(h), self.changed_head(h)

    class RepairAwareMlpNet(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.res_block1 = _ResidualBlock(hidden_dim, dropout)
            self.res_block2 = _ResidualBlock(hidden_dim, dropout)
            self.down_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.bottleneck = nn.Sequential(
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.GELU(),
            )
            self.heads = _PredictionHeads(hidden_dim // 4)

        def forward(self, x: Any) -> tuple[Any, Any]:
            h = self.input_proj(x)
            h = self.res_block1(h)
            h = self.res_block2(h)
            h = self.down_proj(h)
            h = self.bottleneck(h)
            return self.heads(h)

    class TemporalConvRepairNet(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, dropout: float, pseudo_steps: int = 8) -> None:
            super().__init__()
            self.pseudo_steps = int(pseudo_steps)
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim * self.pseudo_steps),
                nn.LayerNorm(hidden_dim * self.pseudo_steps),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.conv = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
                nn.GELU(),
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.heads = _PredictionHeads(hidden_dim)

        def forward(self, x: Any) -> tuple[Any, Any]:
            h = self.input_proj(x).view(x.shape[0], self.pseudo_steps, -1).transpose(1, 2)
            h = self.conv(h).mean(dim=-1)
            return self.heads(self.norm(h))

    class GraphRecurrentStyleRepairNet(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, dropout: float, pseudo_steps: int = 8) -> None:
            super().__init__()
            self.pseudo_steps = int(pseudo_steps)
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim * self.pseudo_steps),
                nn.LayerNorm(hidden_dim * self.pseudo_steps),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.recurrent = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
            self.graph_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
            self.norm = nn.LayerNorm(hidden_dim)
            self.heads = _PredictionHeads(hidden_dim)

        def forward(self, x: Any) -> tuple[Any, Any]:
            seq = self.input_proj(x).view(x.shape[0], self.pseudo_steps, -1)
            h, _state = self.recurrent(seq)
            pooled = h[:, -1, :]
            gated = pooled * self.graph_gate(h.mean(dim=1))
            return self.heads(self.norm(gated))

    class HeterogeneousOPFRepairNet(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
            super().__init__()
            branch_dim = max(hidden_dim // 2, 16)
            self.schedule_branch = nn.Sequential(
                nn.Linear(in_dim, branch_dim),
                nn.LayerNorm(branch_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                _ResidualBlock(branch_dim, dropout),
            )
            self.stress_branch = nn.Sequential(
                nn.Linear(in_dim, branch_dim),
                nn.LayerNorm(branch_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                _ResidualBlock(branch_dim, dropout),
            )
            self.gate = nn.Sequential(nn.Linear(in_dim, branch_dim), nn.Sigmoid())
            self.fuse = nn.Sequential(
                nn.Linear(branch_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                _ResidualBlock(hidden_dim, dropout),
            )
            self.heads = _PredictionHeads(hidden_dim)

        def forward(self, x: Any) -> tuple[Any, Any]:
            gate = self.gate(x)
            schedule_h = self.schedule_branch(x) * gate
            stress_h = self.stress_branch(x) * (1.0 - gate)
            return self.heads(self.fuse(torch.cat([schedule_h, stress_h], dim=1)))

    class EdgeTemporalOPFRepairNet(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.blocks = nn.Sequential(
                _ResidualBlock(hidden_dim, dropout),
                _ResidualBlock(hidden_dim, dropout),
                _ResidualBlock(hidden_dim, dropout),
            )
            self.edge_gate = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.down_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.LayerNorm(hidden_dim // 4),
                nn.GELU(),
            )
            self.heads = _PredictionHeads(hidden_dim // 4)

        def forward(self, x: Any) -> tuple[Any, Any]:
            h = self.input_proj(x)
            h = self.blocks(h)
            h = h * self.edge_gate(h)
            return self.heads(self.down_proj(h))

    def _make_torch_terminal_model(name: str) -> nn.Module:
        if name == "temporal_cnn_tcn":
            return TemporalConvRepairNet(input_dim, hidden, float(torch_dropout))
        if name == "gconv_gru_tgcn_style":
            return GraphRecurrentStyleRepairNet(input_dim, hidden, float(torch_dropout))
        if name == "opf_hgnn_style":
            return HeterogeneousOPFRepairNet(input_dim, hidden, float(torch_dropout))
        if name == "edge_temporal_opfnet":
            # The June 18 best OPF checkpoint used the conservative repair-aware
            # feed-forward head under this model slot. Keep the model name stable
            # for reports/checkpoints while avoiding the weaker June 27 edge-gated
            # architecture as the default final-run candidate.
            return RepairAwareMlpNet(input_dim, hidden, float(torch_dropout))
        return RepairAwareMlpNet(input_dim, hidden, float(torch_dropout))

    model = _make_torch_terminal_model(model_name).to(device)
    model_architecture = model.__class__.__name__
    model_parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=float(torch_learning_rate), weight_decay=1e-4)
    if use_cosine_schedule:
        lr_scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt,
            T_0=max(1, int(cosine_t0)),
            T_mult=max(1, int(cosine_t_mult)),
            eta_min=float(lr_scheduler_min_lr),
        )
    else:
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            factor=float(lr_scheduler_factor),
            patience=max(0, int(lr_scheduler_patience)),
            min_lr=float(lr_scheduler_min_lr),
        )

    def _logcosh_loss(pred: Any, target: Any) -> Any:
        """Log-cosh loss: smooth transition from quadratic to linear."""
        diff = pred - target
        return torch.log(torch.cosh(diff.clamp(-20.0, 20.0)))

    if use_logcosh_loss:
        loss_fn = _logcosh_loss
    else:
        loss_fn = nn.SmoothL1Loss(reduction="none")
    writer = _tensorboard_writer(tensorboard_log_dir, model_name)
    history = []
    requested_batch_size = max(1, int(batch_size))
    min_batches_per_epoch = max(1, int(min_train_batches_per_epoch))
    max_batch_for_optimizer_steps = max(1, int(math.ceil(len(train) / min_batches_per_epoch)))
    batch_size = min(requested_batch_size, max_batch_for_optimizer_steps)
    eval_batch_size = max(1, int(eval_batch_size))
    train_changed = _terminal_target_values(train, TERMINAL_TARGET_MODE_DELTA).abs() > float(changed_threshold_kw)
    changed_positive_weight = _changed_positive_weight(train_changed, max_weight=changed_positive_weight_max)
    positive_weight_t = torch.tensor([changed_positive_weight], dtype=torch.float32, device=device)
    print(
        f"[{model_name} | {run_context}] batch configuration: requested={requested_batch_size}, "
        f"effective={batch_size}, train_rows={len(train)}, min_batches_per_epoch={min_batches_per_epoch}; "
        f"changed_threshold_kw={changed_threshold_kw:g}, changed_positive_weight={changed_positive_weight:.3f}",
        flush=True,
    )
    checkpoint_dir = run_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_every = int(checkpoint_every_epochs or 0)
    checkpoint_context = {
        "run_context": run_context,
        "terminal_target_mode": terminal_target_mode,
        "loss_weight_mode": loss_weight_mode,
        "changed_threshold_kw": float(changed_threshold_kw),
        "change_probability_thresholds": [float(value) for value in change_probability_thresholds],
        "changed_positive_weight": float(changed_positive_weight),
        "changed_positive_weight_max": float(changed_positive_weight_max),
        "over_serve_penalty_weight": float(over_serve_penalty_weight),
        "changed_head_loss_weight": float(changed_head_loss_weight),
        "torch_learning_rate": float(torch_learning_rate),
        "torch_dropout": float(torch_dropout),
        "use_cosine_schedule": bool(use_cosine_schedule),
        "stratified_batch_sampling": bool(stratified_batch_sampling),
        "use_logcosh_loss": bool(use_logcosh_loss),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "batch_size": int(batch_size),
        "requested_batch_size": int(requested_batch_size),
        "eval_batch_size": int(eval_batch_size),
        "min_train_batches_per_epoch": int(min_batches_per_epoch),
    }
    best_score = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    start_epoch = 1
    resume_path = _latest_opf_torch_checkpoint(checkpoint_dir, model_name) if resume_from_checkpoint else None
    if resume_path is not None:
        try:
            checkpoint_payload = _load_opf_torch_checkpoint(
                resume_path,
                model=model,
                optimizer=opt,
                lr_scheduler=lr_scheduler,
                device=device,
            )
            start_epoch = int(checkpoint_payload.get("epoch", 0)) + 1
            history = list(checkpoint_payload.get("history", []))
            best_score = float(checkpoint_payload.get("best_score", best_score))
            best_epoch = int(checkpoint_payload.get("best_epoch", best_epoch))
            checkpoint_best_state = checkpoint_payload.get("best_state_dict")
            if checkpoint_best_state:
                best_state = {key: value.detach().cpu().clone() for key, value in checkpoint_best_state.items()}
            print(
                f"[{model_name} | {run_context}] resumed from {resume_path.name} "
                f"at epoch {start_epoch}/{int(epochs)}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[{model_name} | {run_context}] checkpoint resume failed "
                f"({type(exc).__name__}: {exc}); starting from epoch 1",
                flush=True,
            )
            start_epoch = 1
            history = []
            best_score = float("inf")
            best_epoch = 0
            best_state = None
    epoch_eta = _EtaTracker(total=max(int(epochs) - start_epoch + 1, 0), historical_seconds=historical_epoch_seconds)
    for epoch in range(start_epoch, int(epochs) + 1):
        epoch_start = time.perf_counter()
        epoch_learning_rate = float(opt.param_groups[0]["lr"])
        model.train()
        train_losses = []
        batch_iter = (
            _iter_stratified_frame_batches(
                train, batch_size=batch_size, changed_threshold_kw=changed_threshold_kw,
                random_state=random_state + epoch,
            )
            if stratified_batch_sampling
            else _iter_frame_batches(train, batch_size=batch_size, random_state=random_state + epoch)
        )
        for batch in batch_iter:
            x_batch = _as_float32_array(pre.transform(batch[feature_cols]))
            y_batch = _terminal_target_values(batch, terminal_target_mode).astype("float32").to_numpy().reshape(-1, 1)
            x_t = torch.from_numpy(x_batch).to(device)
            y_t = torch.from_numpy(y_batch).to(device)
            original_t = torch.from_numpy(batch["original_ev_p_kw"].astype("float32").to_numpy().reshape(-1, 1)).to(device)
            true_opt_t = torch.from_numpy(batch[TERMINAL_TARGET].astype("float32").to_numpy().reshape(-1, 1)).to(device)
            weight_t = torch.from_numpy(_repair_importance_weight(batch, mode=loss_weight_mode).reshape(-1, 1)).to(device)
            changed_t = torch.from_numpy(
                (_terminal_target_values(batch, TERMINAL_TARGET_MODE_DELTA).abs() > float(changed_threshold_kw)).astype("float32").to_numpy().reshape(-1, 1)
            ).to(device)
            opt.zero_grad(set_to_none=True)
            pred_target, changed_logit = model(x_t)
            pred_opt = original_t + pred_target if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA else pred_target
            reg_loss = loss_fn(pred_target, y_t)
            reg_loss = (reg_loss * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            over_loss = (torch.relu(pred_opt - true_opt_t).pow(2) * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            # Conservative bonus: gently reward under-prediction on changed rows
            conservative_bonus = (torch.relu(true_opt_t - pred_opt) * changed_t * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                changed_logit,
                changed_t,
                reduction="none",
                pos_weight=positive_weight_t,
            )
            pt = torch.exp(-bce)
            focal_bce = ((1.0 - pt).pow(2.0) * bce * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            loss = reg_loss + float(over_serve_penalty_weight) * over_loss + float(changed_head_loss_weight) * focal_bce - 2.0 * conservative_bonus
            if "ev_cap_kw" in batch.columns:
                cap = torch.from_numpy(batch["ev_cap_kw"].astype("float32").to_numpy().reshape(-1, 1)).to(device)
                loss = loss + 0.01 * torch.relu(pred_opt - cap).mean() + 0.01 * torch.relu(-pred_opt).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))
            del x_t, y_t, original_t, true_opt_t, weight_t, changed_t, pred_target, changed_logit, pred_opt, loss
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = (
            _torch_eval_loss(
                model,
                pre,
                validation,
                feature_cols,
                loss_fn,
                device,
                eval_batch_size,
                terminal_target_mode=terminal_target_mode,
                loss_weight_mode=loss_weight_mode,
                changed_threshold_kw=changed_threshold_kw,
                changed_positive_weight=changed_positive_weight,
                over_serve_penalty_weight=over_serve_penalty_weight,
                changed_head_loss_weight=changed_head_loss_weight,
            )
            if not validation.empty
            else float("nan")
        )
        score = val_loss if np.isfinite(val_loss) else train_loss
        if np.isfinite(score) and score < best_score:
            best_score = float(score)
            best_epoch = int(epoch)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if use_cosine_schedule:
            lr_scheduler.step(epoch)
        elif np.isfinite(score):
            lr_scheduler.step(float(score))
        next_learning_rate = float(opt.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_start
        eta_snapshot = epoch_eta.update(epoch_seconds)
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "batch_size": int(batch_size),
            "device": str(device),
            "learning_rate": epoch_learning_rate,
            "next_learning_rate": next_learning_rate,
            "best_epoch_so_far": int(best_epoch),
            "best_validation_loss_so_far": float(best_score),
            "epoch_seconds": float(epoch_seconds),
            "avg_epoch_seconds": eta_snapshot["avg_seconds"],
            "weighted_avg_epoch_seconds": eta_snapshot["weighted_avg_seconds"],
            "model_eta_seconds": eta_snapshot["eta_seconds"],
            "model_estimated_total_seconds": eta_snapshot["estimated_total_seconds"],
        }
        history.append(history_row)
        pd.DataFrame(history).to_csv(run_root / f"{model_name}_history.csv", index=False)
        event = {
            "event": "epoch_complete",
            "run_context": run_context,
            "model_name": model_name,
            "epoch": int(epoch),
            "epochs": int(epochs),
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": epoch_learning_rate,
            "next_learning_rate": next_learning_rate,
            **eta_snapshot,
        }
        if progress_callback is not None:
            progress_callback(event)
        print(
            f"[{model_name} | {run_context}] epoch {epoch}/{int(epochs)} complete: "
            f"loss={train_loss:.6g}, val_loss={val_loss:.6g}, "
            f"lr={epoch_learning_rate:.3g}->{next_learning_rate:.3g}, "
            f"last={_format_duration(epoch_seconds)}, "
            f"avg={eta_snapshot['avg_seconds']:.2f}s/epoch, "
            f"weighted={eta_snapshot['weighted_avg_seconds']:.2f}s/epoch, "
            f"model ETA={_format_duration(eta_snapshot['eta_seconds'])}, "
            f"est_total={_format_duration(eta_snapshot['estimated_total_seconds'])}",
            flush=True,
        )
        if writer is not None:
            writer.add_scalar(f"{model_name}/train_loss", train_loss, epoch)
            if not math.isnan(val_loss):
                writer.add_scalar(f"{model_name}/validation_loss", val_loss, epoch)
            writer.add_scalar(f"{model_name}/learning_rate", next_learning_rate, epoch)
            writer.flush()
        if checkpoint_every > 0 and (epoch % checkpoint_every == 0 or epoch == int(epochs)):
            numbered_checkpoint = checkpoint_dir / f"{model_name}_epoch_{epoch:04d}.pt"
            _save_opf_torch_checkpoint(
                numbered_checkpoint,
                model=model,
                optimizer=opt,
                lr_scheduler=lr_scheduler,
                epoch=epoch,
                epochs=int(epochs),
                model_name=model_name,
                model_architecture=model_architecture,
                model_parameter_count=model_parameter_count,
                input_dim=input_dim,
                feature_cols=feature_cols,
                history=history,
                best_state=best_state,
                best_score=best_score,
                best_epoch=best_epoch,
                checkpoint_context=checkpoint_context,
            )
            _save_opf_torch_checkpoint(
                checkpoint_dir / f"{model_name}_latest.pt",
                model=model,
                optimizer=opt,
                lr_scheduler=lr_scheduler,
                epoch=epoch,
                epochs=int(epochs),
                model_name=model_name,
                model_architecture=model_architecture,
                model_parameter_count=model_parameter_count,
                input_dim=input_dim,
                feature_cols=feature_cols,
                history=history,
                best_state=best_state,
                best_score=best_score,
                best_epoch=best_epoch,
                checkpoint_context=checkpoint_context,
            )
        if early_stopping_patience is not None and best_epoch > 0 and epoch - best_epoch >= int(early_stopping_patience):
            if checkpoint_every > 0:
                _save_opf_torch_checkpoint(
                    checkpoint_dir / f"{model_name}_latest.pt",
                    model=model,
                    optimizer=opt,
                    lr_scheduler=lr_scheduler,
                    epoch=epoch,
                    epochs=int(epochs),
                    model_name=model_name,
                    model_architecture=model_architecture,
                    model_parameter_count=model_parameter_count,
                    input_dim=input_dim,
                    feature_cols=feature_cols,
                    history=history,
                    best_state=best_state,
                    best_score=best_score,
                    best_epoch=best_epoch,
                    checkpoint_context=checkpoint_context,
                )
            print(
                f"[{model_name} | {run_context}] early stopping at epoch {epoch}; "
                f"best_epoch={best_epoch}, best_validation_loss={best_score:.6g}",
                flush=True,
            )
            break
    if writer is not None:
        writer.close()
    if best_state is not None:
        model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
    checkpoint_dir = run_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "feature_count": input_dim,
        "model_name": model_name,
        "model_architecture": model_architecture,
        "model_parameter_count": model_parameter_count,
        "feature_cols": feature_cols,
        "batch_size": int(batch_size),
        "requested_batch_size": int(requested_batch_size),
        "min_train_batches_per_epoch": int(min_batches_per_epoch),
        "device": str(device),
        "terminal_target_mode": terminal_target_mode,
        "loss_weight_mode": loss_weight_mode,
        "changed_threshold_kw": float(changed_threshold_kw),
        "change_probability_thresholds": [float(value) for value in change_probability_thresholds],
        "changed_positive_weight": float(changed_positive_weight),
        "changed_positive_weight_max": float(changed_positive_weight_max),
        "over_serve_penalty_weight": float(over_serve_penalty_weight),
        "changed_head_loss_weight": float(changed_head_loss_weight),
        "torch_learning_rate": float(torch_learning_rate),
        "torch_dropout": float(torch_dropout),
        "lr_scheduler_factor": float(lr_scheduler_factor),
        "lr_scheduler_patience": int(lr_scheduler_patience),
        "lr_scheduler_min_lr": float(lr_scheduler_min_lr),
        "final_learning_rate": float(opt.param_groups[0]["lr"]),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_score),
    }
    pd.DataFrame(history).to_csv(run_root / f"{model_name}_history.csv", index=False)
    model.eval()
    if validation.empty:
        selected_change_threshold = 0.5
        threshold_report: dict[str, Any] = {
            "selected_threshold": selected_change_threshold,
            "reason": "validation split empty; defaulted to 0.5",
            "candidates": [],
        }
    else:
        validation_raw_pred, validation_changed_prob = _torch_predict(
            model,
            pre,
            validation,
            feature_cols,
            device,
            eval_batch_size,
        )
        selected_change_threshold, threshold_report = _select_change_probability_threshold(
            validation,
            validation_raw_pred,
            validation_changed_prob,
            terminal_target_mode=terminal_target_mode,
            changed_threshold_kw=changed_threshold_kw,
            threshold_candidates=change_probability_thresholds,
        )
    threshold_rows = pd.DataFrame(threshold_report.get("candidates", []))
    threshold_rows.to_csv(run_root / f"{model_name}_change_threshold_search.csv", index=False)
    write_json(run_root / f"{model_name}_change_threshold_selection.json", threshold_report)
    checkpoint_payload["selected_change_probability_threshold"] = float(selected_change_threshold)
    checkpoint_payload["change_threshold_selection"] = threshold_report
    torch.save(checkpoint_payload, checkpoint_dir / f"{model_name}.pt")

    raw_pred_ungated, changed_prob = _torch_predict(model, pre, test, feature_cols, device, eval_batch_size)
    raw_pred = _apply_change_probability_gate(
        test,
        raw_pred_ungated,
        changed_prob,
        threshold=selected_change_threshold,
        terminal_target_mode=terminal_target_mode,
    )
    y_pred = _reconstruct_optimized_ev_prediction(test, raw_pred, terminal_target_mode)
    pred_frame = _prediction_base_frame(test)
    pred_frame["model_name"] = model_name
    pred_frame["optimized_ev_p_kw_true"] = pred_frame["optimized_ev_p_kw"].astype(float)
    pred_frame["optimized_ev_p_kw_pred"] = y_pred
    _add_repair_prediction_columns(pred_frame, raw_pred, terminal_target_mode)
    if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA:
        pred_frame["delta_kw_pred_ungated"] = raw_pred_ungated
    pred_frame["changed_probability_pred"] = changed_prob
    pred_frame["changed_probability_threshold"] = float(selected_change_threshold)
    pred_frame["changed_flag_true"] = (
        pred_frame["optimized_ev_p_kw_true"].astype(float) - pred_frame["original_ev_p_kw"].astype(float)
    ).abs().gt(float(changed_threshold_kw))
    pred_frame["changed_flag_pred"] = changed_prob >= float(selected_change_threshold)
    row = {"model_name": model_name, "task": "terminal_time_regression", "row_count": int(len(test)), **opf_safety_metrics(pred_frame)}
    row["model_architecture"] = model_architecture
    row["model_parameter_count"] = model_parameter_count
    row["changed_probability_threshold"] = float(selected_change_threshold)
    row["changed_positive_weight"] = float(changed_positive_weight)
    row["requested_batch_size"] = int(requested_batch_size)
    row["effective_batch_size"] = int(batch_size)
    history_frame = pd.DataFrame(history)
    if not history_frame.empty and "epoch_seconds" in history_frame.columns:
        row["avg_epoch_seconds"] = float(history_frame["epoch_seconds"].mean())
        row["total_epoch_seconds"] = float(history_frame["epoch_seconds"].sum())
        row["best_epoch"] = int(best_epoch)
        row["best_validation_loss"] = float(best_score)
    return row, _diagnostic_prediction_sample(pred_frame, max_rows=diagnostic_prediction_max_rows)


def _prediction_base_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "solver_status_detail",
        "split",
        "time_index",
        "original_ev_p_kw",
        "optimized_ev_p_kw",
        "ev_cap_kw",
        "pre_control_primary_class_canonical",
        "pre_control_primary_subclass",
    ]
    return frame[[col for col in cols if col in frame.columns]].copy()


def _diagnostic_prediction_sample(
    predictions: pd.DataFrame,
    max_rows: int | None = 25_000,
    random_state: int = 20260617,
) -> pd.DataFrame:
    """Return a bounded sample that still contains hard OPF-action rows.

    A plain ``head()`` sample is misleading for OPF labels because most terminal
    rows have optimized EV power almost equal to the original proposal. The
    diagnostic sample intentionally keeps changed rows, high-EV rows, late-day
    rows, and high-error rows before filling the rest randomly.
    """

    if predictions.empty:
        return predictions
    frame = predictions.copy()
    if max_rows is None:
        frame["diagnostic_sample_reason"] = "all_rows_unbounded_export"
        return frame.reset_index(drop=True)
    max_rows = int(max_rows)
    if max_rows <= 0:
        frame["diagnostic_sample_reason"] = "all_rows_nonpositive_cap"
        return frame.reset_index(drop=True)
    if len(frame) <= max_rows:
        frame["diagnostic_sample_reason"] = "all_rows"
        return frame

    rng = np.random.default_rng(random_state)
    true = pd.to_numeric(frame.get("optimized_ev_p_kw_true"), errors="coerce")
    pred = pd.to_numeric(frame.get("optimized_ev_p_kw_pred"), errors="coerce")
    original = pd.to_numeric(frame.get("original_ev_p_kw"), errors="coerce")
    time_index = pd.to_numeric(frame.get("time_index"), errors="coerce")
    delta = (true - original).abs()
    abs_error = (pred - true).abs()

    chunks: list[pd.DataFrame] = []

    def add_chunk(mask: pd.Series | np.ndarray, count: int, reason: str, *, largest_by: pd.Series | None = None) -> None:
        part = frame.loc[pd.Series(mask, index=frame.index).fillna(False)]
        if part.empty or count <= 0:
            return
        if largest_by is not None:
            order = largest_by.loc[part.index].sort_values(ascending=False).index[:count]
            sample = part.loc[order].copy()
        elif len(part) > count:
            chosen = rng.choice(part.index.to_numpy(), size=count, replace=False)
            sample = part.loc[chosen].copy()
        else:
            sample = part.copy()
        sample["diagnostic_sample_reason"] = reason
        chunks.append(sample)

    add_chunk(delta > 1e-2, int(max_rows * 0.25), "opf_changed_gt_0_01kw", largest_by=delta)
    add_chunk(delta > 1e-4, int(max_rows * 0.20), "opf_changed_gt_0_0001kw", largest_by=delta)
    add_chunk(abs_error.notna(), int(max_rows * 0.20), "largest_abs_error", largest_by=abs_error)
    if original.notna().any():
        high_ev_threshold = max(1.0, float(original.quantile(0.90)))
        add_chunk(original >= high_ev_threshold, int(max_rows * 0.15), "high_original_ev_power", largest_by=original)
    add_chunk(time_index >= 36, int(max_rows * 0.10), "late_day_time_index")

    combined = pd.concat(chunks, axis=0) if chunks else pd.DataFrame(columns=frame.columns)
    if not combined.empty:
        combined = combined.loc[~combined.index.duplicated(keep="first")]
    remaining = max_rows - len(combined)
    if remaining > 0:
        available = frame.drop(index=combined.index, errors="ignore")
        if len(available) > remaining:
            chosen = rng.choice(available.index.to_numpy(), size=remaining, replace=False)
            available = available.loc[chosen]
        available = available.copy()
        available["diagnostic_sample_reason"] = "random_fill"
        combined = pd.concat([combined, available], axis=0)
    return combined.head(max_rows).reset_index(drop=True)


def _as_float32_array(value: Any) -> np.ndarray:
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.asarray(value, dtype=np.float32)


def _iter_frame_batches(frame: pd.DataFrame, *, batch_size: int, random_state: int):
    if frame.empty:
        return
    order = np.random.default_rng(random_state).permutation(len(frame))
    for start in range(0, len(order), int(batch_size)):
        yield frame.iloc[order[start : start + int(batch_size)]]


def _iter_stratified_frame_batches(
    frame: pd.DataFrame,
    *,
    batch_size: int,
    changed_threshold_kw: float = 1e-4,
    random_state: int,
):
    """Yield mini-batches with guaranteed changed-row representation.

    Each batch is composed of:
      - 40% rows with |delta| > changed_threshold_kw (changed rows)
      - 20% rows with high original_ev_p_kw but no change (hard negatives)
      - 15% rows from NEAR/VIOLATION scenarios (stressed controls)
      - 25% random fill from all remaining rows

    If a stratum has fewer rows than its quota, the remainder is filled randomly.
    """
    if frame.empty:
        return
    rng = np.random.default_rng(random_state)
    bs = max(1, int(batch_size))

    # Pre-compute stratum masks
    original = pd.to_numeric(frame.get("original_ev_p_kw"), errors="coerce").fillna(0.0)
    optimized = pd.to_numeric(frame.get("optimized_ev_p_kw"), errors="coerce").fillna(0.0)
    delta = (optimized - original).abs()
    changed_mask = delta > float(changed_threshold_kw)

    high_ev_threshold = float(original.quantile(0.85)) if len(original) > 10 else 1.0
    high_ev_mask = (original > max(high_ev_threshold, 0.1)) & ~changed_mask

    stressed_mask = pd.Series(False, index=frame.index)
    if "pre_control_primary_class_canonical" in frame.columns:
        cls = frame["pre_control_primary_class_canonical"].astype(str)
        stressed_mask = cls.isin({"NEAR", "VIOLATION"}) & ~changed_mask & ~high_ev_mask

    # Index arrays for each stratum
    changed_idx = frame.index[changed_mask].to_numpy()
    high_ev_idx = frame.index[high_ev_mask].to_numpy()
    stressed_idx = frame.index[stressed_mask].to_numpy()
    all_idx = frame.index.to_numpy()

    # Quotas per batch
    n_changed = max(1, int(bs * 0.40))
    n_high_ev = max(1, int(bs * 0.20))
    n_stressed = max(1, int(bs * 0.15))

    # Number of batches based on total rows
    n_batches = max(1, int(np.ceil(len(frame) / bs)))

    for b in range(n_batches):
        batch_indices = []
        used: set = set()

        # Sample from each stratum with replacement if needed
        for pool, quota in [(changed_idx, n_changed), (high_ev_idx, n_high_ev), (stressed_idx, n_stressed)]:
            if len(pool) == 0:
                continue
            take = min(quota, len(pool))
            chosen = rng.choice(pool, size=take, replace=len(pool) < take)
            for idx in chosen:
                if idx not in used:
                    batch_indices.append(idx)
                    used.add(idx)

        # Fill remaining slots randomly
        remaining = bs - len(batch_indices)
        if remaining > 0:
            available = np.setdiff1d(all_idx, np.array(list(used), dtype=all_idx.dtype))
            if len(available) == 0:
                available = all_idx
            take = min(remaining, len(available))
            chosen = rng.choice(available, size=take, replace=len(available) < take)
            batch_indices.extend(chosen.tolist())

        if batch_indices:
            yield frame.loc[batch_indices]


def _tensorboard_writer(tensorboard_log_dir: str | Path | None, model_name: str):
    if tensorboard_log_dir is None:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return None
    log_dir = Path(tensorboard_log_dir) / model_name
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))


def _torch_eval_loss(
    model: Any,
    pre: Any,
    frame: pd.DataFrame,
    feature_cols: list[str],
    loss_fn: Any,
    device: Any,
    batch_size: int,
    *,
    terminal_target_mode: str,
    loss_weight_mode: str,
    changed_threshold_kw: float,
    changed_positive_weight: float,
    over_serve_penalty_weight: float,
    changed_head_loss_weight: float,
) -> float:
    if frame.empty:
        return float("nan")
    try:
        import torch
    except Exception:
        return float("nan")
    losses = []
    positive_weight_t = torch.tensor([float(changed_positive_weight)], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(frame), int(batch_size)):
            batch = frame.iloc[start : start + int(batch_size)]
            x_batch = _as_float32_array(pre.transform(batch[feature_cols]))
            y_batch = _terminal_target_values(batch, terminal_target_mode).astype("float32").to_numpy().reshape(-1, 1)
            x_t = torch.from_numpy(x_batch).to(device)
            y_t = torch.from_numpy(y_batch).to(device)
            original_t = torch.from_numpy(batch["original_ev_p_kw"].astype("float32").to_numpy().reshape(-1, 1)).to(device)
            true_opt_t = torch.from_numpy(batch[TERMINAL_TARGET].astype("float32").to_numpy().reshape(-1, 1)).to(device)
            weight_t = torch.from_numpy(_repair_importance_weight(batch, mode=loss_weight_mode).reshape(-1, 1)).to(device)
            changed_t = torch.from_numpy(
                (_terminal_target_values(batch, TERMINAL_TARGET_MODE_DELTA).abs() > float(changed_threshold_kw)).astype("float32").to_numpy().reshape(-1, 1)
            ).to(device)
            pred_target, changed_logit = model(x_t)
            pred_opt = original_t + pred_target if terminal_target_mode == TERMINAL_TARGET_MODE_DELTA else pred_target
            reg_loss = (loss_fn(pred_target, y_t) * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            over_loss = (torch.relu(pred_opt - true_opt_t).pow(2) * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                changed_logit,
                changed_t,
                reduction="none",
                pos_weight=positive_weight_t,
            )
            pt = torch.exp(-bce)
            focal_bce = ((1.0 - pt).pow(2.0) * bce * weight_t).sum() / weight_t.sum().clamp_min(1.0)
            loss = reg_loss + float(over_serve_penalty_weight) * over_loss + float(changed_head_loss_weight) * focal_bce
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _torch_predict(model: Any, pre: Any, frame: pd.DataFrame, feature_cols: list[str], device: Any, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"torch unavailable during prediction: {exc}") from exc
    preds = []
    changed_probs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(frame), int(batch_size)):
            batch = frame.iloc[start : start + int(batch_size)]
            x_batch = _as_float32_array(pre.transform(batch[feature_cols]))
            pred, changed_logit = model(torch.from_numpy(x_batch).to(device))
            preds.append(pred.detach().cpu().numpy().reshape(-1))
            changed_probs.append(torch.sigmoid(changed_logit).detach().cpu().numpy().reshape(-1))
    if not preds:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    return np.concatenate(preds), np.concatenate(changed_probs)


class _EtaTracker:
    def __init__(self, total: int, historical_seconds: float | None = None) -> None:
        self.total = max(int(total), 0)
        self.historical_seconds = float(historical_seconds) if historical_seconds is not None and np.isfinite(historical_seconds) and historical_seconds > 0 else None
        self.durations: list[float] = []
        self.started_at = time.perf_counter()

    def update(self, duration_seconds: float) -> dict[str, float]:
        self.durations.append(float(max(duration_seconds, 0.0)))
        return self.snapshot()

    def current_seconds_per_item(self) -> float | None:
        if self.durations:
            weights = np.arange(1, len(self.durations) + 1, dtype=float)
            return float(np.average(np.asarray(self.durations, dtype=float), weights=weights))
        return self.historical_seconds

    def eta_seconds(self) -> float:
        per_item = self.current_seconds_per_item()
        if per_item is None:
            return float("nan")
        return float(per_item * max(self.total - len(self.durations), 0))

    def snapshot(self) -> dict[str, float]:
        completed = len(self.durations)
        elapsed = time.perf_counter() - self.started_at
        if self.durations:
            avg = float(np.mean(self.durations))
            weights = np.arange(1, completed + 1, dtype=float)
            weighted = float(np.average(np.asarray(self.durations, dtype=float), weights=weights))
            last = float(self.durations[-1])
        else:
            avg = float(self.historical_seconds) if self.historical_seconds is not None else float("nan")
            weighted = avg
            last = float("nan")
        remaining = max(self.total - completed, 0)
        eta = weighted * remaining if np.isfinite(weighted) else float("nan")
        estimated_total = elapsed + eta if np.isfinite(eta) else float("nan")
        return {
            "completed": float(completed),
            "total": float(self.total),
            "remaining": float(remaining),
            "last_seconds": last,
            "avg_seconds": avg,
            "weighted_avg_seconds": weighted,
            "elapsed_seconds": float(elapsed),
            "eta_seconds": float(eta),
            "estimated_total_seconds": float(estimated_total),
        }


def _format_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "unknown"
    try:
        value = float(seconds)
    except Exception:
        return "unknown"
    if not np.isfinite(value):
        return "unknown"
    value = max(value, 0.0)
    if value < 60:
        return f"{value:.1f}s"
    minutes, sec = divmod(int(round(value)), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {sec:02d}s"


def _append_eta_event(path: Path, event: dict[str, Any]) -> None:
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def _load_eta_history(run_root: Path, run_context: str) -> dict[str, Any]:
    parent = run_root.parent
    summaries: list[dict[str, Any]] = []
    if parent.exists():
        for path in sorted(parent.glob("*/eta_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            if path.parent == run_root:
                continue
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(summary.get("run_context", "")) == str(run_context):
                summaries.append(summary)
            if len(summaries) >= 10:
                break
    model_seconds: list[float] = []
    epoch_seconds_by_model: dict[str, list[float]] = {}
    for summary in summaries:
        for value in summary.get("model_runtime_seconds", {}).values():
            try:
                if float(value) > 0:
                    model_seconds.append(float(value))
            except Exception:
                pass
        for model_name, value in summary.get("avg_epoch_seconds_by_model", {}).items():
            try:
                if float(value) > 0:
                    epoch_seconds_by_model.setdefault(str(model_name), []).append(float(value))
            except Exception:
                pass
    return {
        "suite_model_seconds": float(np.median(model_seconds)) if model_seconds else None,
        "epoch_seconds_by_model": {
            model_name: float(np.median(values))
            for model_name, values in epoch_seconds_by_model.items()
            if values
        },
        "source_summary_count": len(summaries),
    }


def _write_eta_summary(run_root: Path, *, run_context: str, suite_runtime_seconds: float, metrics: pd.DataFrame) -> dict[str, Any]:
    model_runtime_seconds: dict[str, float] = {}
    avg_epoch_seconds_by_model: dict[str, float] = {}
    if not metrics.empty and "model_name" in metrics.columns:
        for row in metrics.to_dict(orient="records"):
            model_name = str(row.get("model_name", ""))
            if not model_name:
                continue
            runtime = row.get("model_runtime_seconds")
            avg_epoch = row.get("avg_epoch_seconds")
            try:
                if runtime is not None and np.isfinite(float(runtime)):
                    model_runtime_seconds[model_name] = float(runtime)
            except Exception:
                pass
            try:
                if avg_epoch is not None and np.isfinite(float(avg_epoch)):
                    avg_epoch_seconds_by_model[model_name] = float(avg_epoch)
            except Exception:
                pass
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_context": run_context,
        "suite_runtime_seconds": float(suite_runtime_seconds),
        "model_runtime_seconds": model_runtime_seconds,
        "avg_model_runtime_seconds": float(np.mean(list(model_runtime_seconds.values()))) if model_runtime_seconds else None,
        "weighted_avg_model_runtime_seconds": _weighted_average(list(model_runtime_seconds.values())),
        "avg_epoch_seconds_by_model": avg_epoch_seconds_by_model,
    }
    write_json(run_root / "eta_summary.json", summary)
    return summary


def _weighted_average(values: list[float]) -> float | None:
    if not values:
        return None
    weights = np.arange(1, len(values) + 1, dtype=float)
    return float(np.average(np.asarray(values, dtype=float), weights=weights))


def _write_model_card(run_root: Path, metrics: pd.DataFrame, skipped: list[dict[str, Any]]) -> None:
    best_line = ""
    if not metrics.empty and "optimized_ev_p_kw_mae" in metrics.columns:
        best = metrics.sort_values("optimized_ev_p_kw_mae", na_position="last").head(1)
        if not best.empty:
            best_line = f"Best optimized EV kW MAE: `{best.iloc[0]['model_name']}` = `{best.iloc[0]['optimized_ev_p_kw_mae']}`."
    lines = [
        "# OPF AC-EV Surrogate Model Card",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "This run trains surrogate models from solver-backed `opf_ac_ev` labels.",
        "The labels come from radial branch-flow SOCP EV schedule optimization with nonlinear AC-PF validation.",
        "",
        best_line,
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False) if not metrics.empty else "No metrics written.",
        "",
        "## Skipped",
        "",
        pd.DataFrame(skipped).to_markdown(index=False) if skipped else "None.",
    ]
    (run_root / "opf_ac_ev_model_card.md").write_text("\n".join(lines), encoding="utf-8")
