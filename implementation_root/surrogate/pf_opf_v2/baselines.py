from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from .metrics import classification_metrics, regression_metrics, safety_weighted_score


GRAPH_REG_TARGETS = ["v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent"]


def _optional_import(name: str):
    import importlib

    try:
        return importlib.import_module(name), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"


def _prepare_xy(df: pd.DataFrame, feature_cols: list[str], split: str) -> tuple[np.ndarray, pd.DataFrame]:
    part = df[df["split"].eq(split)].copy()
    x = part[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    return x, part


def train_tabular_baselines(summary: pd.DataFrame, feature_cols: list[str], canary: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    skipped: list[dict[str, str]] = []
    if canary:
        train_areas = summary[summary["split"].eq("train")]["secondary_area_id"].drop_duplicates().head(30)
        keep = summary["split"].ne("train") | summary["secondary_area_id"].isin(train_areas)
        summary = summary[keep].copy()

    x_train, train = _prepare_xy(summary, feature_cols, "train")
    x_val, val = _prepare_xy(summary, feature_cols, "validation")
    x_test, test = _prepare_xy(summary, feature_cols, "test")
    if len(test) == 0:
        x_test, test = _prepare_xy(summary, feature_cols, "calibration")
    if len(train) == 0 or len(test) == 0:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "tabular_baselines", "reason": "empty train or test split"}]

    y_train = train["primary_class"].astype(str).to_numpy()
    y_test = test["primary_class"].astype(str).to_numpy()
    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    classifiers: list[tuple[str, Any]] = [
        ("DummyMajority", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))),
        ("RandomForest", RandomForestClassifier(n_estimators=80 if canary else 240, random_state=7, class_weight="balanced_subsample", n_jobs=-1)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=7, max_iter=50 if canary else 200)),
    ]
    xgb, reason = _optional_import("xgboost")
    if xgb is not None:
        classifiers.append(("XGBoost", xgb.XGBClassifier(n_estimators=50 if canary else 200, max_depth=4, learning_rate=0.08, eval_metric="mlogloss")))
    else:
        skipped.append({"section": "xgboost", "reason": reason or "not installed"})
    lgb, reason = _optional_import("lightgbm")
    if lgb is not None:
        classifiers.append(("LightGBM", lgb.LGBMClassifier(n_estimators=50 if canary else 200, class_weight="balanced")))
    else:
        skipped.append({"section": "lightgbm", "reason": reason or "not installed"})
    catboost, reason = _optional_import("catboost")
    if catboost is not None:
        classifiers.append(("CatBoost", catboost.CatBoostClassifier(iterations=50 if canary else 200, verbose=False, auto_class_weights="Balanced")))
    else:
        skipped.append({"section": "catboost", "reason": reason or "not installed"})

    for name, model in classifiers:
        start = time.perf_counter()
        try:
            if name == "XGBoost":
                from sklearn.preprocessing import LabelEncoder

                encoder = LabelEncoder()
                y_train_fit = encoder.fit_transform(y_train)
                model.fit(x_train, y_train_fit)
                pred = encoder.inverse_transform(model.predict(x_test).astype(int)).astype(str)
            else:
                model.fit(x_train, y_train)
                pred = model.predict(x_test).astype(str)
            row = {"model_name": name, "task": "primary_class", "training_time_seconds": time.perf_counter() - start}
            row.update(classification_metrics(y_test, pred))
            row["safety_weighted_score"] = safety_weighted_score(row)
            row["parameters"] = getattr(model, "n_features_in_", len(feature_cols))
            metrics_rows.append(row)
            prediction_frames.append(
                test[["graph_id", "secondary_area_id", "split", "primary_class"]]
                .assign(model_name=name, predicted_primary_class=pred)
            )
        except Exception as exc:
            skipped.append({"section": f"tabular_{name}", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})

    regressors: list[tuple[str, Any]] = [
        ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        ("RandomForestRegressor", RandomForestRegressor(n_estimators=60 if canary else 200, random_state=7, n_jobs=-1)),
        ("HistGradientBoostingRegressor", HistGradientBoostingRegressor(random_state=7, max_iter=50 if canary else 200)),
    ]
    for target in GRAPH_REG_TARGETS:
        if target not in train.columns or target not in test.columns:
            continue
        y_train_reg = pd.to_numeric(train[target], errors="coerce").fillna(0.0).to_numpy()
        y_test_reg = pd.to_numeric(test[target], errors="coerce").to_numpy()
        for name, model in regressors:
            start = time.perf_counter()
            try:
                model.fit(x_train, y_train_reg)
                pred = model.predict(x_test)
                row = {"model_name": name, "task": target, "training_time_seconds": time.perf_counter() - start}
                row.update(regression_metrics(y_test_reg, pred, target))
                row.setdefault("accuracy", np.nan)
                row.setdefault("balanced_accuracy", np.nan)
                row.setdefault("macro_f1", np.nan)
                row.setdefault("near_f1", np.nan)
                row.setdefault("violation_recall", np.nan)
                row.setdefault("false_safe_rate", np.nan)
                row["safety_weighted_score"] = safety_weighted_score(row)
                metrics_rows.append(row)
                prediction_frames.append(
                    test[["graph_id", "secondary_area_id", "split"]]
                    .assign(model_name=name, target=target, y_true=y_test_reg, y_pred=pred)
                )
            except Exception as exc:
                skipped.append({"section": f"regression_{name}_{target}", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})

    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.concat(prediction_frames, ignore_index=True, sort=False) if prediction_frames else pd.DataFrame()
    if not metrics_df.empty:
        suspicious = metrics_df[(metrics_df["task"].eq("primary_class")) & (metrics_df["accuracy"].fillna(0) > 0.99)]
        if not suspicious.empty:
            skipped.append({"section": "leakage_warning", "reason": "tabular area-held-out accuracy exceeded 0.99; inspect feature policy and split."})
    return metrics_df, predictions_df, skipped
