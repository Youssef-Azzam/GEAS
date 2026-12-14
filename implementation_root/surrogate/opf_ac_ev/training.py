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
