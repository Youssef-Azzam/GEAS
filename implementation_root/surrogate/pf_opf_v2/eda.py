from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _sample(df: pd.DataFrame, max_rows: int = 60000) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(max_rows, random_state=20260513)


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _numeric_columns(df: pd.DataFrame, preferred: list[str] | None = None, limit: int = 36) -> list[str]:
    if df.empty:
        return []
    if preferred:
        cols = [col for col in preferred if col in df.columns and len(_numeric_series(df, col)) > 0]
        if cols:
            return cols[:limit]
    cols = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            vals = _numeric_series(df, col)
            if len(vals) and vals.nunique() > 1:
                cols.append(col)
    return cols[:limit]


def _save_bar(series: pd.Series, path: Path, title: str, xlabel: str = "", ylabel: str = "count") -> None:
    import matplotlib.pyplot as plt

    if series.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    series.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_hist(values: pd.Series, path: Path, title: str, xlabel: str) -> None:
    import matplotlib.pyplot as plt

    vals = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(vals, bins=50)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_bell_hist(values: pd.Series, path: Path, title: str, xlabel: str) -> None:
    import matplotlib.pyplot as plt

    vals = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return
    vals = vals.clip(vals.quantile(0.001), vals.quantile(0.999)) if len(vals) > 100 else vals
    mean = float(vals.mean())
    std = float(vals.std(ddof=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(vals, bins=60, density=True, alpha=0.7, label="observed")
    if np.isfinite(std) and std > 0:
        x = np.linspace(float(vals.min()), float(vals.max()), 300)
        normal = (1.0 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)
        ax.plot(x, normal, color="black", linewidth=1.4, label="normal fit")
    ax.axvline(mean, color="tab:red", linewidth=1.0, label="mean")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_box(values: pd.Series, path: Path, title: str, ylabel: str) -> None:
    import matplotlib.pyplot as plt

    vals = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return
    vals = vals.clip(vals.quantile(0.001), vals.quantile(0.999)) if len(vals) > 100 else vals
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.boxplot(vals, vert=True, showfliers=True)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks([1])
    ax.set_xticklabels([ylabel])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_scatter(df: pd.DataFrame, x: str, y: str, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    if x not in df.columns or y not in df.columns:
        return
    work = df[[x, y]].copy()
    work[x] = pd.to_numeric(work[x], errors="coerce")
    work[y] = pd.to_numeric(work[y], errors="coerce")
    work = _sample(work.dropna(), 50000)
    if work.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(work[x], work[y], s=7, alpha=0.28)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_corr_heatmap(df: pd.DataFrame, cols: list[str], path: Path, title: str) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    if len(cols) < 2:
        return {"skipped": "fewer than two numeric columns"}
    work = _sample(df[cols].copy(), 60000)
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    corr = work.corr(numeric_only=True)
    if corr.empty:
        return {"skipped": "empty correlation matrix"}
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(corr.columns)), max(6, 0.38 * len(corr.columns))))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.78)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(key=lambda s: s.abs(), ascending=False)
    return {
        "columns": list(corr.columns),
        "top_absolute_correlations": [
            {"feature_a": a, "feature_b": b, "corr": float(value)}
            for (a, b), value in upper.head(20).items()
        ],
    }


def _save_scatter_matrix(df: pd.DataFrame, cols: list[str], path: Path, title: str) -> None:
    if len(cols) < 2:
        return
    import matplotlib.pyplot as plt
    from pandas.plotting import scatter_matrix

    work = _sample(df[cols].copy(), 8000)
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna()
    if work.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = scatter_matrix(work, figsize=(10, 10), diagonal="hist", alpha=0.2, s=6)
    for ax in np.ravel(axes):
        ax.tick_params(axis="both", labelsize=7)
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _outlier_summary(df: pd.DataFrame, table: str, cols: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for col in cols:
        vals = _numeric_series(df, col)
        if vals.empty:
            continue
        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mean = float(vals.mean())
        std = float(vals.std(ddof=0))
        median = float(vals.median())
        mad = float((vals - median).abs().median())
        z_outliers = int(((vals - mean).abs() > 3 * std).sum()) if std > 0 else 0
        mad_outliers = int(((vals - median).abs() > 3.5 * 1.4826 * mad).sum()) if mad > 0 else 0
        rows.append(
            {
                "table": table,
                "column": col,
                "count": int(len(vals)),
                "mean": mean,
                "std": std,
                "min": float(vals.min()),
                "p01": float(vals.quantile(0.01)),
                "p05": float(vals.quantile(0.05)),
                "median": median,
                "p95": float(vals.quantile(0.95)),
                "p99": float(vals.quantile(0.99)),
                "max": float(vals.max()),
                "skew": float(vals.skew()),
                "iqr_outliers": int(((vals < lower) | (vals > upper)).sum()),
                "zscore_outliers": z_outliers,
                "mad_outliers": mad_outliers,
            }
        )
    return rows


def _graph_structure_eda(nodes: pd.DataFrame, edges: pd.DataFrame, figures_dir: Path) -> tuple[dict[str, Any], list[str]]:
    report: dict[str, Any] = {}
    figures: list[str] = []
    if nodes.empty or "graph_id" not in nodes.columns:
        return report, figures
    node_counts = nodes.groupby("graph_id").size().rename("node_count")
    edge_counts = edges.groupby("graph_id").size().rename("edge_count") if "graph_id" in edges else pd.Series(dtype=float)
    structure = pd.concat([node_counts, edge_counts], axis=1).fillna(0)
    structure["edge_node_ratio"] = structure["edge_count"] / structure["node_count"].replace(0, np.nan)
    for col in ("node_count", "edge_count", "edge_node_ratio"):
        path = figures_dir / f"graph_structure_{col}_bell_hist.png"
        _save_bell_hist(structure[col], path, f"Graph Structure {col}", col)
        if path.exists():
            figures.append(str(path))
    report["graph_structure_summary"] = structure.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict()
    if {"from_node_id", "to_node_id"}.issubset(edges.columns):
        endpoints = pd.concat(
            [
                edges[["graph_id", "from_node_id"]].rename(columns={"from_node_id": "node_id"}),
                edges[["graph_id", "to_node_id"]].rename(columns={"to_node_id": "node_id"}),
            ],
            ignore_index=True,
        )
        degree = endpoints.groupby(["graph_id", "node_id"]).size().rename("degree").reset_index()
        path = figures_dir / "graph_sample_node_degree_distribution.png"
        _save_bell_hist(degree["degree"], path, "Sample Node Degree Distribution", "degree")
        if path.exists():
            figures.append(str(path))
        report["degree_summary"] = degree["degree"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_dict()
    return report, figures


def create_eda(
    labels: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    ladder: pd.DataFrame,
    splits: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Any]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "label_rows": int(len(labels)),
        "node_rows_for_eda": int(len(nodes)),
        "edge_rows_for_eda": int(len(edges)),
        "area_count": int(labels["secondary_area_id"].nunique()) if "secondary_area_id" in labels else 0,
        "figures": [],
        "tables": {},
        "notes": [
            "Node and edge EDA may use a sample when the full campaign is too large for RAM.",
            "Critical-mode data supports critical-state/stress-boundary EDA, not full time-slice PF claims.",
        ],
    }

    if "primary_class" in labels:
        class_counts = labels["primary_class"].astype(str).value_counts()
        report["tables"]["primary_class_counts"] = class_counts.to_dict()
        report["tables"]["primary_class_percent"] = (class_counts / max(int(class_counts.sum()), 1)).round(6).to_dict()
        path = figures_dir / "class_distribution_overall.png"
        _save_bar(class_counts, path, "Class Distribution Overall")
        if path.exists():
            report["figures"].append(str(path))
    if "primary_subclass" in labels:
        subclass_counts = labels["primary_subclass"].fillna("UNKNOWN").astype(str).value_counts()
        report["tables"]["primary_subclass_counts"] = subclass_counts.to_dict()
        report["tables"]["primary_subclass_percent"] = (subclass_counts / max(int(subclass_counts.sum()), 1)).round(6).to_dict()
        path = figures_dir / "subclass_distribution_overall.png"
        _save_bar(subclass_counts, path, "Subclass Distribution Overall")
        if path.exists():
            report["figures"].append(str(path))
    if "split" in labels and "primary_class" in labels:
        split_counts = labels.groupby(["split", "primary_class"]).size().unstack(fill_value=0)
        path = figures_dir / "class_distribution_by_split.png"
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4))
        split_counts.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Class Distribution by Area-Held-Out Split")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        report["figures"].append(str(path))
        report["tables"]["class_by_split"] = split_counts.to_dict()
    if "split" in labels and "primary_subclass" in labels:
        subclass_split_counts = labels.groupby(["split", "primary_subclass"]).size().unstack(fill_value=0)
        report["tables"]["subclass_by_split"] = subclass_split_counts.to_dict()
    if "scenario_family" in labels and "primary_class" in labels:
        fam_counts = labels.groupby(["scenario_family", "primary_class"]).size().unstack(fill_value=0)
        path = figures_dir / "class_distribution_by_scenario_family.png"
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5))
        fam_counts.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Class Distribution by Scenario Family")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        report["figures"].append(str(path))
        report["tables"]["class_by_scenario_family"] = fam_counts.to_dict()
    if "scenario_family" in labels and "primary_subclass" in labels:
        subclass_fam_counts = labels.groupby(["scenario_family", "primary_subclass"]).size().unstack(fill_value=0)
        report["tables"]["subclass_by_scenario_family"] = subclass_fam_counts.to_dict()
    for col in ("production_proxy", "stress_training", "synthetic_stress"):
        if col in labels:
            report["tables"][f"{col}_counts"] = labels[col].fillna(False).astype(bool).value_counts().to_dict()

    target_cols = [
        "v_min_pu",
        "v_max_pu",
        "max_line_loading_percent",
        "max_trafo_loading_percent",
        "voltage_margin",
        "thermal_margin",
        "stress_score",
    ]
    target_cols = [col for col in target_cols if col in labels.columns]
    for col in target_cols:
        for suffix, func in (("bell_hist", _save_bell_hist), ("boxplot", _save_box)):
            path = figures_dir / f"label_{col}_{suffix}.png"
            if suffix == "boxplot":
                func(labels[col], path, f"Label {col} Boxplot", col)
            else:
                func(labels[col], path, f"Label {col} Distribution With Normal Fit", col)
            if path.exists():
                report["figures"].append(str(path))

    if "graph_id" in nodes:
        path = figures_dir / "node_rows_per_graph.png"
        _save_hist(nodes.groupby("graph_id").size(), path, "Node Rows per Graph Sample", "node rows")
        if path.exists():
            report["figures"].append(str(path))
    if "graph_id" in edges:
        path = figures_dir / "edge_rows_per_graph.png"
        _save_hist(edges.groupby("graph_id").size(), path, "Edge Rows per Graph Sample", "edge rows")
        if path.exists():
            report["figures"].append(str(path))
    if "vm_pu" in nodes:
        for suffix, func in (("bell_hist", _save_bell_hist), ("boxplot", _save_box)):
            path = figures_dir / f"node_voltage_vm_pu_{suffix}.png"
            if suffix == "boxplot":
                func(nodes["vm_pu"], path, "Node Voltage Target Boxplot", "vm_pu")
            else:
                func(nodes["vm_pu"], path, "Node Voltage Target Distribution With Normal Fit", "vm_pu")
            if path.exists():
                report["figures"].append(str(path))
    if "loading_percent" in edges:
        for col_name, values in (
            ("edge_loading_percent", edges["loading_percent"]),
            ("edge_loading_percent_log1p", np.log1p(pd.to_numeric(edges["loading_percent"], errors="coerce").clip(lower=0))),
        ):
            path = figures_dir / f"{col_name}_bell_hist.png"
            _save_bell_hist(values, path, f"{col_name} Distribution With Normal Fit", col_name)
            if path.exists():
                report["figures"].append(str(path))
            path = figures_dir / f"{col_name}_boxplot.png"
            _save_box(values, path, f"{col_name} Boxplot", col_name)
            if path.exists():
                report["figures"].append(str(path))

    scatter_pairs = [
        ("v_min_pu", "max_line_loading_percent", "V min vs Max Line Loading"),
        ("v_min_pu", "max_trafo_loading_percent", "V min vs Max Transformer Loading"),
        ("stress_score", "max_line_loading_percent", "Stress Score vs Max Line Loading"),
        ("voltage_margin", "thermal_margin", "Voltage Margin vs Thermal Margin"),
    ]
    for x, y, title in scatter_pairs:
        path = figures_dir / f"{x}_vs_{y}.png"
        _save_scatter(labels, x, y, path, title)
        if path.exists():
            report["figures"].append(str(path))

    corr_report = _save_corr_heatmap(
        labels,
        _numeric_columns(labels, target_cols + ["production_proxy", "stress_training", "synthetic_stress"], limit=24),
        figures_dir / "label_numeric_correlation_heatmap.png",
        "Label Numeric Correlation Heatmap",
    )
    report["tables"]["label_numeric_correlations"] = corr_report
    if (figures_dir / "label_numeric_correlation_heatmap.png").exists():
        report["figures"].append(str(figures_dir / "label_numeric_correlation_heatmap.png"))
    _save_scatter_matrix(
        labels,
        [col for col in ["v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent", "voltage_margin", "thermal_margin"] if col in labels.columns],
        figures_dir / "label_target_scatter_matrix.png",
        "Label Target Scatter Matrix",
    )
    if (figures_dir / "label_target_scatter_matrix.png").exists():
        report["figures"].append(str(figures_dir / "label_target_scatter_matrix.png"))

    node_feature_cols = _numeric_columns(
        nodes,
        ["base_p_kw", "ev_p_kw", "total_p_kw", "customer_count", "depth_to_root", "path_r_ohm_to_root", "path_x_ohm_to_root", "vm_pu"],
        limit=18,
    )
    node_corr = _save_corr_heatmap(nodes, node_feature_cols, figures_dir / "node_sample_feature_correlation_heatmap.png", "Node Sample Feature Correlation Heatmap")
    report["tables"]["node_sample_feature_correlations"] = node_corr
    if (figures_dir / "node_sample_feature_correlation_heatmap.png").exists():
        report["figures"].append(str(figures_dir / "node_sample_feature_correlation_heatmap.png"))

    edge_feature_cols = _numeric_columns(
        edges,
        ["length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka", "loading_percent", "p_from_kw", "q_from_kvar", "p_to_kw", "q_to_kvar"],
        limit=18,
    )
    edge_corr = _save_corr_heatmap(edges, edge_feature_cols, figures_dir / "edge_sample_feature_correlation_heatmap.png", "Edge Sample Feature Correlation Heatmap")
    report["tables"]["edge_sample_feature_correlations"] = edge_corr
    if (figures_dir / "edge_sample_feature_correlation_heatmap.png").exists():
        report["figures"].append(str(figures_dir / "edge_sample_feature_correlation_heatmap.png"))

    graph_report, graph_figures = _graph_structure_eda(nodes, edges, figures_dir)
    report["tables"].update(graph_report)
    report["figures"].extend(graph_figures)

    if not ladder.empty:
        for col in ("first_near_or_worse_class", "first_violation_class"):
            if col in ladder:
                report["tables"][f"boundary_{col}_counts"] = ladder[col].astype(str).value_counts().to_dict()

    missing_table = []
    for name, df in {"labels": labels, "nodes_sample": nodes, "edges_sample": edges, "ladder": ladder}.items():
        missing = df.isna().sum()
        top = missing[missing > 0].sort_values(ascending=False).head(30)
        for col, count in top.items():
            missing_table.append({"table": name, "column": col, "missing_count": int(count)})
    report["missing_value_audit"] = missing_table
    report["outlier_skew_audit"] = (
        _outlier_summary(labels, "labels", target_cols)
        + _outlier_summary(nodes, "nodes_sample", node_feature_cols)
        + _outlier_summary(edges, "edges_sample", edge_feature_cols)
    )
    report["split_counts"] = splits["split"].value_counts().to_dict() if "split" in splits else {}
    return report
