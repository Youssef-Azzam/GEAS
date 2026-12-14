from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


CLASS_ORDER = ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"]
PALETTE = {
    "navy": "#14213d",
    "blue": "#247ba0",
    "cyan": "#70c1b3",
    "green": "#2a9d8f",
    "amber": "#f4a261",
    "orange": "#f77f00",
    "red": "#d62828",
    "grey": "#6c757d",
    "light": "#f6f8fb",
}


def set_publication_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def project_root_from(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "implementation_root").exists() and (candidate / "data").exists():
            return candidate
    raise FileNotFoundError("Could not locate DigitalTwin.2.0 project root")


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> Path:
    output = output_dir / f"{name}.png"
    fig.savefig(output, facecolor="white")
    return output


def render_table(
    frame: pd.DataFrame,
    title: str,
    *,
    column_widths: Sequence[float] | None = None,
    font_size: int = 10,
    row_height: float = 0.42,
) -> plt.Figure:
    display = frame.copy()
    rows, cols = display.shape
    width = max(10.0, 2.0 * cols)
    height = max(2.4, 1.3 + row_height * (rows + 1))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=16, pad=18)
    table = ax.table(
        cellText=display.astype(str).values,
        colLabels=display.columns,
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=column_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.45)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(PALETTE["navy"])
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#eef3f8")
        else:
            cell.set_facecolor("white")
        cell.set_edgecolor("#d9e2ec")
    fig.tight_layout()
    return fig


def regression_metrics(
    truth: Iterable[float],
    prediction: Iterable[float],
) -> dict[str, float]:
    true = np.asarray(truth, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    mask = np.isfinite(true) & np.isfinite(pred)
    true = true[mask]
    pred = pred[mask]
    if not len(true):
        return {key: np.nan for key in ["n", "mae", "rmse", "median_ae", "p95_ae", "p99_ae", "max_ae", "r2"]}
    residual = pred - true
    absolute = np.abs(residual)
    denominator = float(np.sum((true - true.mean()) ** 2))
    return {
        "n": int(len(true)),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "median_ae": float(np.median(absolute)),
        "p95_ae": float(np.quantile(absolute, 0.95)),
        "p99_ae": float(np.quantile(absolute, 0.99)),
        "max_ae": float(absolute.max()),
        "r2": float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else np.nan,
    }


def cluster_bootstrap_mae_difference(
    frame: pd.DataFrame,
    *,
    true_col: str,
    model_col: str,
    baseline_col: str,
    cluster_col: str,
    iterations: int = 1000,
    seed: int = 20260620,
) -> dict[str, float]:
    work = frame[[true_col, model_col, baseline_col, cluster_col]].copy()
    for column in [true_col, model_col, baseline_col]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna()
    grouped = (
        work.assign(
            model_abs=lambda x: (x[model_col] - x[true_col]).abs(),
            baseline_abs=lambda x: (x[baseline_col] - x[true_col]).abs(),
        )
        .groupby(cluster_col, observed=True)[["model_abs", "baseline_abs"]]
        .agg(["sum", "count"])
    )
    if grouped.empty:
        return {"difference": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_model_better": np.nan}
    model_sum = grouped[("model_abs", "sum")].to_numpy(float)
    baseline_sum = grouped[("baseline_abs", "sum")].to_numpy(float)
    counts = grouped[("model_abs", "count")].to_numpy(float)
    observed = float(model_sum.sum() / counts.sum() - baseline_sum.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    samples = np.empty(iterations, dtype=float)
    cluster_count = len(grouped)
    for index in range(iterations):
        selected = rng.integers(0, cluster_count, cluster_count)
        denominator = counts[selected].sum()
        samples[index] = (
            model_sum[selected].sum() / denominator
            - baseline_sum[selected].sum() / denominator
        )
    return {
        "difference": observed,
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "p_model_better": float(np.mean(samples < 0)),
    }


def cluster_bootstrap_mae(
    frame: pd.DataFrame,
    *,
    true_col: str,
    prediction_col: str,
    cluster_col: str,
    iterations: int = 1000,
    seed: int = 20260620,
) -> dict[str, float]:
    work = frame[[true_col, prediction_col, cluster_col]].copy()
    work[true_col] = pd.to_numeric(work[true_col], errors="coerce")
    work[prediction_col] = pd.to_numeric(work[prediction_col], errors="coerce")
    work = work.dropna()
    grouped = (
        work.assign(absolute_error=lambda x: (x[prediction_col] - x[true_col]).abs())
        .groupby(cluster_col, observed=True)["absolute_error"]
        .agg(["sum", "count"])
    )
    if grouped.empty:
        return {"mae": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    error_sum = grouped["sum"].to_numpy(float)
    counts = grouped["count"].to_numpy(float)
    observed = float(error_sum.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    samples = np.empty(iterations, dtype=float)
    cluster_count = len(grouped)
    for index in range(iterations):
        selected = rng.integers(0, cluster_count, cluster_count)
        samples[index] = error_sum[selected].sum() / counts[selected].sum()
    return {
        "mae": observed,
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
    }


def multiclass_summary(
    truth: Sequence[str],
    prediction: Sequence[str],
    labels: Sequence[str] = CLASS_ORDER,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
    true = np.asarray(truth, dtype=str)
    pred = np.asarray(prediction, dtype=str)
    present = [label for label in labels if np.any(true == label) or np.any(pred == label)]
    precision, recall, f1, support = precision_recall_fscore_support(
        true,
        pred,
        labels=present,
        zero_division=0,
    )
    metrics = pd.DataFrame(
        {
            "class": present,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )
    non_safe = true != "SAFE"
    overall = {
        "accuracy": float(np.mean(true == pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "macro_f1_present": float(f1_score(true, pred, labels=present, average="macro", zero_division=0)),
        "false_safe_rate": float(np.mean(pred[non_safe] == "SAFE")) if non_safe.any() else np.nan,
        "non_safe_recall": float(np.mean(pred[non_safe] != "SAFE")) if non_safe.any() else np.nan,
    }
    return metrics, confusion_matrix(true, pred, labels=present), overall


def binary_curve_summary(
    truth: Iterable[bool | int],
    score: Iterable[float],
) -> dict[str, object]:
    y = np.asarray(truth, dtype=int)
    s = np.asarray(score, dtype=float)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    if len(np.unique(y)) < 2:
        return {
            "roc_auc": np.nan,
            "average_precision": np.nan,
            "fpr": np.array([]),
            "tpr": np.array([]),
            "precision": np.array([]),
            "recall": np.array([]),
            "thresholds": np.array([]),
        }
    fpr, tpr, _roc_thresholds = roc_curve(y, s)
    precision, recall, thresholds = precision_recall_curve(y, s)
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall,
        "thresholds": thresholds,
    }


def reliability_summary(
    truth: Iterable[bool | int],
    probability: Iterable[float],
    bins: int = 10,
) -> tuple[pd.DataFrame, float]:
    y = np.asarray(truth, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    mask = np.isfinite(p)
    y = y[mask]
    p = p[mask]
    if len(np.unique(y)) < 2:
        return pd.DataFrame(columns=["mean_predicted", "fraction_positive"]), np.nan
    fraction_positive, mean_predicted = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return (
        pd.DataFrame(
            {
                "mean_predicted": mean_predicted,
                "fraction_positive": fraction_positive,
            }
        ),
        float(brier_score_loss(y, p)),
    )


def risk_score_from_pf_predictions(frame: pd.DataFrame) -> np.ndarray:
    voltage = pd.to_numeric(frame["graph_v_min_pu_pred"], errors="coerce").to_numpy(float)
    line = pd.to_numeric(frame["graph_max_line_loading_percent_pred"], errors="coerce").to_numpy(float)
    trafo = pd.to_numeric(frame["graph_max_trafo_loading_percent_pred"], errors="coerce").to_numpy(float)
    voltage_risk = np.maximum(0.0, (0.95 - voltage) / 0.05)
    thermal_risk = np.maximum(0.0, (np.maximum(line, trafo) - 85.0) / 15.0)
    return np.maximum(voltage_risk, thermal_risk)


def q1_readiness_frame(rows: Sequence[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    status_map = {"pass": 2, "partial": 1, "fail": 0, "missing": -1}
    frame["score"] = frame["status"].map(status_map).fillna(-1).astype(int)
    return frame


def plot_readiness_matrix(frame: pd.DataFrame, title: str) -> plt.Figure:
    work = frame.copy()
    status_colors = {
        "pass": PALETTE["green"],
        "partial": PALETTE["amber"],
        "fail": PALETTE["red"],
        "missing": "#8d99ae",
    }
    fig, ax = plt.subplots(figsize=(18, max(6, 0.58 * len(work))))
    positions = np.arange(len(work))
    colors = [status_colors.get(str(status).lower(), "#8d99ae") for status in work["status"]]
    ax.barh(positions, np.ones(len(work)), color=colors, edgecolor="white", height=0.92)
    ax.set_xlim(0, 1)
    ax.set_yticks(positions, work["criterion"])
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    for row_index, row in work.reset_index(drop=True).iterrows():
        ax.text(
            0.025,
            row_index,
            f"{str(row['status']).upper()}  |  {row['evidence']}",
            va="center",
            ha="left",
            fontsize=9.5,
            color="#111827",
            weight="semibold",
        )
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", labelsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig
