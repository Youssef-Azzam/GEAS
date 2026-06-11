from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def generate_opf_training_diagnostics(run_root: str | Path, *, max_scatter_rows: int = 20_000) -> dict[str, Any]:
    """Generate post-training diagnostic plots for Notebook 45 runs."""

    run_root = Path(run_root)
    figure_root = run_root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    figures: list[dict[str, Any]] = []
    metrics = _read_csv(run_root / "opf_ac_ev_model_metrics.csv")
    predictions = _read_csv(run_root / "opf_ac_ev_prediction_sample.csv")
    histories = {path.stem.replace("_history", ""): _read_csv(path) for path in sorted(run_root.glob("*_history.csv"))}
    threshold_searches = {
        path.stem.replace("_change_threshold_search", ""): _read_csv(path)
        for path in sorted(run_root.glob("*_change_threshold_search.csv"))
    }

    if not metrics.empty:
        _plot_metric_bar(
            metrics,
            "optimized_ev_p_kw_mae",
            figure_root / "01_model_mae.png",
            "Optimized EV Power MAE by Model",
            "MAE (kW)",
            figures,
        )
        _plot_metric_bar(
            metrics,
            "optimized_ev_p_kw_rmse",
            figure_root / "02_model_rmse.png",
            "Optimized EV Power RMSE by Model",
            "RMSE (kW)",
            figures,
        )
        _plot_metric_bar(
            metrics,
            "over_serve_rate",
            figure_root / "03_over_serve_rate.png",
            "Over-Serve Rate by Model",
            "Rate",
            figures,
        )
        _plot_metric_bar(
            metrics,
            "informative_weighted_mae",
            figure_root / "04_informative_weighted_mae.png",
            "Informative Weighted MAE by Model",
            "Weighted MAE (kW)",
            figures,
        )
        _plot_metric_bar(
            metrics,
            "mae_improvement_vs_noop",
            figure_root / "05_mae_improvement_vs_noop.png",
            "MAE Improvement vs No-Op Baseline",
            "1 - model MAE / no-op MAE",
            figures,
        )
        _plot_metric_bar(
            metrics,
            "model_beats_noop_rate",
            figure_root / "06_model_beats_noop_rate.png",
            "Rows Where Model Beats No-Op",
            "Rate",
            figures,
        )
    if histories:
        _plot_loss_histories(histories, figure_root / "07_training_validation_loss.png", figures)
    if threshold_searches:
        _plot_change_threshold_search(threshold_searches, figure_root / "16_change_threshold_sensitivity.png", figures)
    if _has_prediction_columns(predictions):
        predictions = predictions.copy()
        predictions["residual_kw"] = predictions["optimized_ev_p_kw_pred"].astype(float) - predictions["optimized_ev_p_kw_true"].astype(float)
        predictions["abs_error_kw"] = predictions["residual_kw"].abs()
        if {"optimized_ev_p_kw_true", "original_ev_p_kw"}.issubset(predictions.columns):
            predictions["opf_delta_abs_kw"] = (
                predictions["optimized_ev_p_kw_true"].astype(float) - predictions["original_ev_p_kw"].astype(float)
            ).abs()
        _plot_true_vs_pred(predictions, figure_root / "08_true_vs_pred.png", figures, max_rows=max_scatter_rows)
        _plot_residual_histogram(predictions, figure_root / "09_residual_histogram.png", figures)
        _plot_residual_vs_original(predictions, figure_root / "10_error_vs_original_ev.png", figures, max_rows=max_scatter_rows)
        _plot_time_index_mae(predictions, figure_root / "11_mae_by_time_index.png", figures)
        _plot_family_mae(predictions, figure_root / "12_mae_by_scenario_family.png", figures)
        _plot_original_vs_optimized_distribution(predictions, figure_root / "13_original_vs_optimized_distribution.png", figures)
        _plot_sample_reason_counts(predictions, figure_root / "14_diagnostic_sample_reason_counts.png", figures)
        _plot_changed_only_error(predictions, figure_root / "15_changed_rows_error.png", figures)

    report = {
        "run_root": str(run_root),
        "figure_root": str(figure_root),
        "figure_count": len(figures),
        "figures": figures,
        "metrics_rows": int(len(metrics)),
        "prediction_rows": int(len(predictions)),
        "history_files": sorted(histories.keys()),
        "threshold_search_files": sorted(threshold_searches.keys()),
    }
    (run_root / "opf_ac_ev_training_diagnostics.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _write_markdown_report(run_root, report)
    return report


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _has_prediction_columns(frame: pd.DataFrame) -> bool:
    return {"optimized_ev_p_kw_true", "optimized_ev_p_kw_pred"}.issubset(frame.columns)


def _save_figure(fig: Any, path: Path, title: str, figures: list[dict[str, Any]]) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    figures.append({"title": title, "path": str(path)})
    try:
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception:
        pass


def _plot_metric_bar(metrics: pd.DataFrame, column: str, path: Path, title: str, ylabel: str, figures: list[dict[str, Any]]) -> None:
    if column not in metrics.columns or "model_name" not in metrics.columns:
        return
    import matplotlib.pyplot as plt

    frame = metrics[["model_name", column]].copy()
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=[column]).sort_values(column)
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(11, max(4, 0.45 * len(frame))))
    ax.barh(frame["model_name"], frame[column], color="#377eb8")
    ax.set_title(title)
    ax.set_xlabel(ylabel)
    ax.grid(axis="x", alpha=0.25)
    _save_figure(fig, path, title, figures)


def _plot_loss_histories(histories: dict[str, pd.DataFrame], path: Path, figures: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6))
    plotted = False
    for model_name, history in histories.items():
        if history.empty or "epoch" not in history.columns:
            continue
        if "train_loss" in history.columns:
            ax.plot(history["epoch"], history["train_loss"], label=f"{model_name} train")
            plotted = True
        if "validation_loss" in history.columns and pd.to_numeric(history["validation_loss"], errors="coerce").notna().any():
            ax.plot(history["epoch"], history["validation_loss"], linestyle="--", label=f"{model_name} validation")
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Smooth L1 loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save_figure(fig, path, "Training and Validation Loss", figures)


def _prediction_sample(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(frame) <= max_rows:
        return frame
    return frame.sample(n=max_rows, random_state=20260617)


def _plot_true_vs_pred(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]], *, max_rows: int) -> None:
    import matplotlib.pyplot as plt

    sample = _prediction_sample(predictions, max_rows)
    fig, ax = plt.subplots(figsize=(7, 7))
    for model_name, part in sample.groupby("model_name", dropna=False):
        ax.scatter(part["optimized_ev_p_kw_true"], part["optimized_ev_p_kw_pred"], s=6, alpha=0.35, label=str(model_name))
    limit = float(np.nanmax([sample["optimized_ev_p_kw_true"].max(), sample["optimized_ev_p_kw_pred"].max(), 1.0]))
    ax.plot([0, limit], [0, limit], color="black", linewidth=1, linestyle="--")
    ax.set_title("Predicted vs True Optimized EV Power")
    ax.set_xlabel("True optimized EV p (kW)")
    ax.set_ylabel("Predicted optimized EV p (kW)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    _save_figure(fig, path, "Predicted vs True Optimized EV Power", figures)


def _plot_residual_histogram(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6))
    for model_name, part in predictions.groupby("model_name", dropna=False):
        residual = pd.to_numeric(part["residual_kw"], errors="coerce").dropna()
        if residual.empty:
            continue
        clipped = residual.clip(lower=residual.quantile(0.01), upper=residual.quantile(0.99))
        ax.hist(clipped, bins=60, alpha=0.35, label=str(model_name))
    ax.set_title("Residual Distribution, Clipped to 1st-99th Percentile")
    ax.set_xlabel("Prediction residual (kW)")
    ax.set_ylabel("Rows")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    _save_figure(fig, path, "Residual Distribution", figures)


def _plot_residual_vs_original(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]], *, max_rows: int) -> None:
    if "original_ev_p_kw" not in predictions.columns:
        return
    import matplotlib.pyplot as plt

    sample = _prediction_sample(predictions, max_rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name, part in sample.groupby("model_name", dropna=False):
        ax.scatter(part["original_ev_p_kw"], part["abs_error_kw"], s=6, alpha=0.35, label=str(model_name))
    ax.set_title("Absolute Error vs Original EV Power")
    ax.set_xlabel("Original EV p (kW)")
    ax.set_ylabel("Absolute error (kW)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    _save_figure(fig, path, "Absolute Error vs Original EV Power", figures)


def _plot_time_index_mae(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]]) -> None:
    if "time_index" not in predictions.columns:
        return
    import matplotlib.pyplot as plt

    frame = predictions.dropna(subset=["time_index"]).copy()
    if frame.empty:
        return
    frame["time_index"] = pd.to_numeric(frame["time_index"], errors="coerce")
    grouped = frame.groupby(["model_name", "time_index"], dropna=False)["abs_error_kw"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    for model_name, part in grouped.groupby("model_name", dropna=False):
        ax.plot(part["time_index"], part["abs_error_kw"], marker="o", linewidth=1, markersize=3, label=str(model_name))
    ax.set_title("MAE by 48-Step Time Index")
    ax.set_xlabel("Time index")
    ax.set_ylabel("MAE (kW)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    _save_figure(fig, path, "MAE by Time Index", figures)


def _plot_family_mae(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]]) -> None:
    if "scenario_family" not in predictions.columns:
        return
    import matplotlib.pyplot as plt

    grouped = predictions.groupby(["model_name", "scenario_family"], dropna=False)["abs_error_kw"].mean().reset_index()
    if grouped.empty:
        return
    top_families = predictions["scenario_family"].value_counts(dropna=False).head(12).index
    grouped = grouped[grouped["scenario_family"].isin(top_families)]
    pivot = grouped.pivot_table(index="scenario_family", columns="model_name", values="abs_error_kw", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(12, max(5, 0.45 * len(pivot))))
    pivot.plot(kind="barh", ax=ax)
    ax.set_title("MAE by Scenario Family")
    ax.set_xlabel("MAE (kW)")
    ax.grid(axis="x", alpha=0.25)
    _save_figure(fig, path, "MAE by Scenario Family", figures)


def _plot_original_vs_optimized_distribution(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]]) -> None:
    if not {"original_ev_p_kw", "optimized_ev_p_kw_true"}.issubset(predictions.columns):
        return
    import matplotlib.pyplot as plt

    frame = predictions[["original_ev_p_kw", "optimized_ev_p_kw_true"]].copy()
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    if frame.empty:
        return
    upper = float(np.nanpercentile(np.r_[frame["original_ev_p_kw"].to_numpy(), frame["optimized_ev_p_kw_true"].to_numpy()], 99))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(frame["original_ev_p_kw"].clip(upper=upper), bins=70, alpha=0.45, label="original")
    ax.hist(frame["optimized_ev_p_kw_true"].clip(upper=upper), bins=70, alpha=0.45, label="optimized true")
    ax.set_title("Original vs Optimized EV Power Distribution")
    ax.set_xlabel("EV p (kW), clipped at p99")
    ax.set_ylabel("Rows")
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, path, "Original vs Optimized EV Power Distribution", figures)


def _plot_sample_reason_counts(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]]) -> None:
    if "diagnostic_sample_reason" not in predictions.columns:
        return
    import matplotlib.pyplot as plt

    grouped = predictions.groupby(["model_name", "diagnostic_sample_reason"], dropna=False).size().reset_index(name="rows")
    if grouped.empty:
        return
    pivot = grouped.pivot_table(index="diagnostic_sample_reason", columns="model_name", values="rows", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(11, max(4, 0.45 * len(pivot))))
    pivot.plot(kind="barh", ax=ax)
    ax.set_title("Diagnostic Prediction Sample Composition")
    ax.set_xlabel("Rows")
    ax.grid(axis="x", alpha=0.25)
    _save_figure(fig, path, "Diagnostic Prediction Sample Composition", figures)


def _plot_changed_only_error(predictions: pd.DataFrame, path: Path, figures: list[dict[str, Any]]) -> None:
    if "opf_delta_abs_kw" not in predictions.columns:
        return
    import matplotlib.pyplot as plt

    frame = predictions[predictions["opf_delta_abs_kw"] > 1e-4].copy()
    if frame.empty:
        return
    grouped = frame.groupby("model_name", dropna=False).agg(
        mae=("abs_error_kw", "mean"),
        noop_mae=("opf_delta_abs_kw", "mean"),
        rows=("abs_error_kw", "size"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(grouped))))
    y = np.arange(len(grouped))
    ax.barh(y - 0.18, grouped["mae"], height=0.35, label="model MAE")
    ax.barh(y + 0.18, grouped["noop_mae"], height=0.35, label="no-op MAE")
    ax.set_yticks(y, grouped["model_name"].astype(str))
    ax.set_title("Changed Rows Only: Model Error vs No-Op Delta")
    ax.set_xlabel("kW")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)
    _save_figure(fig, path, "Changed Rows Only Error", figures)


def _plot_change_threshold_search(threshold_searches: dict[str, pd.DataFrame], path: Path, figures: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    metric_columns = [
        ("changed_recall", "Changed Recall"),
        ("changed_precision", "Changed Precision"),
        ("changed_over_serve_rate", "Over-Serve Rate"),
        ("false_positive_rate", "False Positive Rate"),
        ("selection_score", "Selection Score"),
    ]
    usable = {
        model_name: frame.copy()
        for model_name, frame in threshold_searches.items()
        if not frame.empty and "threshold" in frame.columns
    }
    if not usable:
        return
    fig, axes = plt.subplots(len(metric_columns), 1, figsize=(11, 13), sharex=True)
    for ax, (column, label) in zip(axes, metric_columns):
        plotted = False
        for model_name, frame in usable.items():
            if column not in frame.columns:
                continue
            work = frame[["threshold", column]].copy()
            work["threshold"] = pd.to_numeric(work["threshold"], errors="coerce")
            work[column] = pd.to_numeric(work[column], errors="coerce")
            work = work.dropna().sort_values("threshold")
            if work.empty:
                continue
            ax.plot(work["threshold"], work[column], marker="o", linewidth=1.2, markersize=3, label=str(model_name))
            plotted = True
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        if not plotted:
            ax.set_visible(False)
    axes[-1].set_xlabel("Changed-probability threshold")
    axes[0].set_title("Change-Gate Threshold Sensitivity")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=8)
        fig.subplots_adjust(top=0.90)
    _save_figure(fig, path, "Change-Gate Threshold Sensitivity", figures)


def _write_markdown_report(run_root: Path, report: dict[str, Any]) -> None:
    lines = [
        "# OPF AC-EV Training Diagnostics",
        "",
        f"Run root: `{report['run_root']}`",
        f"Figures: `{report['figure_count']}`",
        f"Prediction rows: `{report['prediction_rows']}`",
        f"History files: `{', '.join(report['history_files']) if report['history_files'] else 'none'}`",
        f"Threshold search files: `{', '.join(report.get('threshold_search_files', [])) if report.get('threshold_search_files') else 'none'}`",
        "",
        "## Figures",
        "",
    ]
    for figure in report["figures"]:
        lines.append(f"- [{figure['title']}](figures/{Path(figure['path']).name})")
    (run_root / "opf_ac_ev_training_diagnostics.md").write_text("\n".join(lines), encoding="utf-8")
