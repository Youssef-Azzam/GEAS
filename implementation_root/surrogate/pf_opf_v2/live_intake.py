from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .reporting import save_dataframe_all_formats, write_json, write_markdown


def _bool_series(df: pd.DataFrame, column: str, default: bool) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index)
    return df[column].fillna(False).astype(bool)


DEFAULT_PF_CLEANING_POLICY: dict[str, Any] = {
    "business_context": (
        "Representative UKPN/LPN synthetic LV PF surrogate training. Keep credible solved "
        "safe/near/violation boundary cases; remove physically non-actionable generator "
        "failures such as multi-MW public EV loads attached to tiny service laterals."
    ),
    "require_label_valid_for_gnn": True,
    "require_graph_id": True,
    "require_pf_converged": True,
    "max_thermal_loading_percent": 500.0,
    "max_raw_stress_score": 5000.0,
    "min_voltage_pu": 0.80,
    "max_voltage_pu": 1.15,
    "negative_loading_allowed": False,
    "action_for_hard_outliers": "remove_from_default_training_and_dashboard_views",
    "action_for_soft_outliers": "retain_with_reported_warning",
}


def _numeric_series(df: pd.DataFrame, column: str, default: float | None = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _append_reason(reasons: pd.Series, mask: pd.Series, reason: str) -> None:
    if not bool(mask.any()):
        return
    current = reasons.loc[mask].astype(str)
    reasons.loc[mask] = np.where(current.eq(""), reason, current + ";" + reason)


def pf_label_quality_masks(
    labels: pd.DataFrame,
    *,
    policy: dict[str, Any] | None = None,
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    """Return keep mask, drop reasons, and data-quality metrics for PF labels.

    This combines generic data-quality checks with domain plausibility checks.
    The hard thresholds are intentionally conservative: they remove values that
    are not credible as LV operator/training states rather than clipping them.
    """

    policy = {**DEFAULT_PF_CLEANING_POLICY, **(policy or {})}
    keep = pd.Series(True, index=labels.index)
    reasons = pd.Series("", index=labels.index, dtype="object")

    if policy.get("require_label_valid_for_gnn", True):
        valid = _bool_series(labels, "label_valid_for_gnn", True)
        mask = ~valid
        keep &= ~mask
        _append_reason(reasons, mask, "label_invalid_for_gnn")

    if policy.get("require_graph_id", True) and "graph_id" in labels.columns:
        mask = labels["graph_id"].isna() | labels["graph_id"].astype(str).str.strip().eq("")
        keep &= ~mask
        _append_reason(reasons, mask, "missing_graph_id")

    if policy.get("require_pf_converged", True) and "pf_converged" in labels.columns:
        converged = _bool_series(labels, "pf_converged", True)
        mask = ~converged
        keep &= ~mask
        _append_reason(reasons, mask, "pf_not_converged")

    line_loading = _numeric_series(labels, "max_line_loading_percent", 0.0)
    trafo_loading = _numeric_series(labels, "max_trafo_loading_percent", 0.0)
    max_loading = pd.concat([line_loading, trafo_loading], axis=1).max(axis=1)
    stress = _numeric_series(labels, "stress_score")
    v_min = _numeric_series(labels, "v_min_pu")
    v_max = _numeric_series(labels, "v_max_pu")

    if not policy.get("negative_loading_allowed", False):
        mask = (line_loading < 0) | (trafo_loading < 0)
        keep &= ~mask
        _append_reason(reasons, mask, "negative_loading")

    max_thermal = float(policy["max_thermal_loading_percent"])
    mask = max_loading > max_thermal
    keep &= ~mask
    _append_reason(reasons, mask, f"extreme_thermal_loading_gt_{max_thermal:g}_percent")

    max_stress = float(policy["max_raw_stress_score"])
    mask = stress > max_stress
    keep &= ~mask
    _append_reason(reasons, mask, f"raw_stress_score_gt_{max_stress:g}")

    min_v = float(policy["min_voltage_pu"])
    max_v = float(policy["max_voltage_pu"])
    mask = v_min.notna() & (v_min < min_v)
    keep &= ~mask
    _append_reason(reasons, mask, f"v_min_pu_lt_{min_v:g}")
    mask = v_max.notna() & (v_max > max_v)
    keep &= ~mask
    _append_reason(reasons, mask, f"v_max_pu_gt_{max_v:g}")

    thresholds = [150, 500, 1000, 5000, 10000, 20000]
    quality_report = {
        "cleaning_policy": policy,
        "raw_label_rows": int(len(labels)),
        "kept_label_rows": int(keep.sum()),
        "removed_label_rows": int((~keep).sum()),
        "removed_reason_counts": reasons.loc[~keep].str.split(";").explode().value_counts().to_dict(),
        "thermal_loading_threshold_counts": {f"gt_{t}_percent": int((max_loading > t).sum()) for t in thresholds},
        "raw_stress_gt_1000": int((stress > 1000).sum()),
        "max_loading_peak_percent": float(max_loading.max()) if len(max_loading) else None,
        "raw_stress_peak": float(stress.max()) if len(stress.dropna()) else None,
        "v_min_observed": float(v_min.min()) if len(v_min.dropna()) else None,
        "v_max_observed": float(v_max.max()) if len(v_max.dropna()) else None,
    }
    return keep, reasons, quality_report


def _json_class_counts(series: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in series.dropna():
        try:
            payload = json.loads(str(value))
        except Exception:
            continue
        for key, count in payload.items():
            counts[str(key)] = counts.get(str(key), 0) + int(count)
    return counts


def load_area_source_policy(path: Path | str | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    policy_path = Path(path)
    if not policy_path.exists() or policy_path.stat().st_size <= 0:
        return pd.DataFrame()
    policy = pd.read_csv(policy_path)
    needed = {"secondary_area_id", "keep_root"}
    if not needed.issubset(policy.columns):
        raise ValueError(f"Area source policy missing columns: {sorted(needed - set(policy.columns))}")
    policy = policy[list(dict.fromkeys(["secondary_area_id", "keep_root", *policy.columns.tolist()]))].copy()
    policy["secondary_area_id"] = policy["secondary_area_id"].astype(str)
    policy["keep_root"] = policy["keep_root"].astype(str)
    return policy


def _portable_root_name(value: Path | str) -> str:
    """Read the last component of a manifest path on either Windows or POSIX."""
    return str(value).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def filter_labels_to_area_source_policy(labels: pd.DataFrame, policy: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if labels.empty or policy.empty or "source_root" not in labels.columns or "secondary_area_id" not in labels.columns:
        return labels, {"area_source_policy_applied": False, "reason": "missing policy or required columns"}
    work = labels.copy()
    work["secondary_area_id"] = work["secondary_area_id"].astype(str)
    work["source_root"] = work["source_root"].astype(str)
    policy_work = policy.copy()
    policy_work["secondary_area_id"] = policy_work["secondary_area_id"].astype(str)
    policy_work["keep_root"] = policy_work["keep_root"].astype(str)
    if "keep_root_name" not in policy_work.columns:
        policy_work["keep_root_name"] = policy_work["keep_root"].map(_portable_root_name)
    policy_cols = ["secondary_area_id", "keep_root", "keep_root_name"]
    merged = work.merge(
        policy_work[policy_cols],
        on="secondary_area_id",
        how="left",
    )
    source_root_name = merged["source_root"].map(_portable_root_name)
    keep_mask = (
        merged["keep_root"].isna()
        | merged["source_root"].eq(merged["keep_root"])
        | source_root_name.eq(merged["keep_root_name"].astype(str))
    )
    filtered = merged.loc[keep_mask, work.columns].copy()
    return filtered, {
        "area_source_policy_applied": True,
        "raw_rows": int(len(labels)),
        "kept_rows": int(len(filtered)),
        "dropped_duplicate_source_rows": int(len(labels) - len(filtered)),
        "policy_area_count": int(policy["secondary_area_id"].nunique()),
    }


def allowed_areas_for_root(policy: pd.DataFrame, root: Path | str) -> set[str] | None:
    if policy.empty:
        return None
    root_text = str(root)
    root_name = _portable_root_name(root_text)
    selected = policy[policy["keep_root"].astype(str).eq(root_text)]
    if selected.empty and "keep_root_name" in policy.columns:
        selected = policy[policy["keep_root_name"].astype(str).eq(root_name)]
    if selected.empty and "keep_root" in policy.columns:
        keep_root_names = policy["keep_root"].map(_portable_root_name)
        selected = policy[keep_root_names.eq(root_name)]
    if selected.empty:
        return None
    return set(selected["secondary_area_id"].astype(str).tolist())


def load_graph_allowlist(path: Path | str | None) -> pd.DataFrame:
    """Load a `(source_root, graph_id)` manifest used to pin a training dataset."""

    if not path:
        return pd.DataFrame()
    allowlist_path = Path(path)
    if not allowlist_path.exists() or allowlist_path.stat().st_size <= 0:
        return pd.DataFrame()
    if allowlist_path.suffix.lower() == ".parquet":
        allowlist = pd.read_parquet(allowlist_path)
    else:
        allowlist = pd.read_csv(allowlist_path)
    if "root_path" in allowlist.columns and "source_root" not in allowlist.columns:
        allowlist = allowlist.rename(columns={"root_path": "source_root"})
    needed = {"source_root", "graph_id"}
    if not needed.issubset(allowlist.columns):
        raise ValueError(f"Graph allowlist missing columns: {sorted(needed - set(allowlist.columns))}")
    allowlist = allowlist.copy()
    allowlist["source_root"] = allowlist["source_root"].astype(str)
    allowlist["graph_id"] = allowlist["graph_id"].astype(str)
    allowlist["source_root_name"] = allowlist["source_root"].map(_portable_root_name)
    return allowlist


def allowed_graphs_for_root(allowlist: pd.DataFrame, root: Path | str) -> set[str] | None:
    """Return selected graph IDs for a root, or None when no allowlist applies."""

    if allowlist.empty:
        return None
    root_text = str(root)
    root_name = _portable_root_name(root_text)
    selected = allowlist[allowlist["source_root"].astype(str).eq(root_text)]
    if selected.empty and "source_root_name" in allowlist.columns:
        selected = allowlist[allowlist["source_root_name"].astype(str).eq(root_name)]
    if selected.empty:
        return set()
    return set(selected["graph_id"].astype(str).tolist())


def load_hf_coverage_tables(project_root: Path) -> dict[str, pd.DataFrame]:
    """Load optional HF download coverage artifacts created by the downloader cell."""

    base = project_root / "data" / "digital_twin_outputs" / "hf_downloads"
    if not base.exists():
        base = project_root / "implementation_root" / "reports" / "hf_downloads"
    files = {
        "downloaded_batch_inventory": base / "hf_downloaded_batch_inventory.csv",
        "plan_coverage_summary": base / "hf_plan_coverage_summary.csv",
        "plan_worker_coverage": base / "hf_plan_worker_coverage.csv",
        "plan_missing_ranges": base / "hf_plan_missing_ranges.csv",
    }
    tables: dict[str, pd.DataFrame] = {}
    for name, path in files.items():
        if path.exists() and path.stat().st_size > 0:
            tables[name] = pd.read_csv(path)
    return tables


def summarize_registry(registry: pd.DataFrame) -> dict[str, Any]:
    if registry.empty:
        return {
            "discovered_roots": 0,
            "eligible_roots": 0,
            "quarantined_roots": 0,
            "eligible_label_rows": 0,
            "eligible_node_rows": 0,
            "eligible_edge_rows": 0,
        }

    eligible = registry[registry["status"].eq("eligible")].copy()
    full6700 = eligible[eligible["root_path"].astype(str).str.contains("full6700_b50", case=False, na=False)].copy()
    return {
        "discovered_roots": int(len(registry)),
        "eligible_roots": int(len(eligible)),
        "quarantined_roots": int(len(registry) - len(eligible)),
        "eligible_label_rows": int(pd.to_numeric(eligible.get("actual_label_count", 0), errors="coerce").fillna(0).sum()),
        "eligible_node_rows": int(pd.to_numeric(eligible.get("node_label_row_count", 0), errors="coerce").fillna(0).sum()),
        "eligible_edge_rows": int(pd.to_numeric(eligible.get("edge_label_row_count", 0), errors="coerce").fillna(0).sum()),
        "full6700_roots": int(len(full6700)),
        "full6700_label_rows": int(pd.to_numeric(full6700.get("actual_label_count", 0), errors="coerce").fillna(0).sum()),
        "full6700_node_rows": int(pd.to_numeric(full6700.get("node_label_row_count", 0), errors="coerce").fillna(0).sum()),
        "full6700_edge_rows": int(pd.to_numeric(full6700.get("edge_label_row_count", 0), errors="coerce").fillna(0).sum()),
        "scenario_suites": eligible.get("scenario_suite", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "pf_detail_modes": eligible.get("pf_detail_mode", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "workers": eligible.get("worker_id", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "class_distribution_from_registry": _json_class_counts(eligible.get("class_distribution", pd.Series(dtype=str))),
    }


def write_intake_registry_report(registry: pd.DataFrame, project_root: Path, run_root: Path) -> dict[str, Any]:
    """Write registry summary, optional HF coverage comparison, and first-pass plots."""

    run_root.mkdir(parents=True, exist_ok=True)
    figures_dir = run_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_registry(registry)
    coverage_tables = load_hf_coverage_tables(project_root)
    for name, table in coverage_tables.items():
        save_dataframe_all_formats(table, run_root / f"hf_{name}")

    figures: list[str] = []
    eligible = registry[registry["status"].eq("eligible")].copy() if not registry.empty else pd.DataFrame()
    if not eligible.empty and {"area_offset", "actual_area_count"}.issubset(eligible.columns):
        import matplotlib.pyplot as plt

        work = eligible.copy()
        work["area_offset"] = pd.to_numeric(work["area_offset"], errors="coerce")
        work["actual_area_count"] = pd.to_numeric(work["actual_area_count"], errors="coerce")
        work = work.dropna(subset=["area_offset", "actual_area_count"]).sort_values("area_offset")
        if not work.empty:
            fig, ax = plt.subplots(figsize=(12, 3.5))
            colors = np.where(work["root_path"].astype(str).str.contains("full6700_b50", case=False, na=False), "#2077b4", "#9a9a9a")
            ax.barh(
                y=np.arange(len(work)),
                width=work["actual_area_count"],
                left=work["area_offset"],
                height=0.75,
                color=colors,
            )
            ax.set_title("Eligible PF Surrogate Roots by Area Offset")
            ax.set_xlabel("area index")
            ax.set_yticks([])
            fig.tight_layout()
            path = figures_dir / "live_intake_area_coverage_by_offset.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            figures.append(str(path))

    if "plan_coverage_summary" in coverage_tables and not coverage_tables["plan_coverage_summary"].empty:
        coverage_summary = coverage_tables["plan_coverage_summary"].to_dict(orient="records")
    else:
        coverage_summary = []

    report = {
        **summary,
        "hf_coverage_tables_present": sorted(coverage_tables),
        "hf_plan_coverage_summary": coverage_summary,
        "figures": figures,
    }
    write_json(run_root / "live_dataset_intake_report.json", report)

    lines = [
        "# Live Dataset Intake Report",
        "",
        f"- Discovered roots: `{report['discovered_roots']}`",
        f"- Eligible roots: `{report['eligible_roots']}`",
        f"- Quarantined roots: `{report['quarantined_roots']}`",
        f"- Eligible labels/nodes/edges: `{report['eligible_label_rows']}` / `{report['eligible_node_rows']}` / `{report['eligible_edge_rows']}`",
        f"- Full6700 labels/nodes/edges: `{report.get('full6700_label_rows', 0)}` / `{report.get('full6700_node_rows', 0)}` / `{report.get('full6700_edge_rows', 0)}`",
        f"- Scenario suites: `{report.get('scenario_suites', {})}`",
        f"- PF detail modes: `{report.get('pf_detail_modes', {})}`",
        "",
        "## HF Plan Coverage",
        "",
    ]
    if coverage_summary:
        lines.append(pd.DataFrame(coverage_summary).to_markdown(index=False))
    else:
        lines.append("No HF plan coverage CSV was found for this run.")
    lines.extend(["", "## Figures", ""])
    lines.extend(f"- `{path}`" for path in figures)
    write_markdown(run_root / "live_dataset_intake_report.md", lines)
    return report


def clean_pf_training_tables(
    labels: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    per_step: pd.DataFrame | None = None,
    margins: pd.DataFrame | None = None,
    ladder: pd.DataFrame | None = None,
    filter_large_tables: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Create the default valid-only PF training tables.

    Gate-stopped batches may still contain many good labels. The default
    training view keeps only rows whose graph label is valid for GNN training.

    The node and edge tables can be several million rows. By default they are
    retained without a full-table copy; downstream graph builders select rows
    by valid graph id. Set ``filter_large_tables=True`` only for smaller runs
    where an exact clean node/edge table is worth the extra memory.
    """

    per_step = per_step if per_step is not None else pd.DataFrame()
    margins = margins if margins is not None else pd.DataFrame()
    ladder = ladder if ladder is not None else pd.DataFrame()

    if labels.empty:
        empty = {
            "labels": labels.copy(),
            "nodes": nodes.iloc[0:0].copy(),
            "edges": edges.iloc[0:0].copy(),
            "per_step": per_step.iloc[0:0].copy(),
            "margins": margins.iloc[0:0].copy(),
            "ladder": ladder.iloc[0:0].copy(),
        }
        return empty, {"raw_label_rows": 0, "clean_label_rows": 0, "dropped_label_rows": 0}

    valid_mask = _bool_series(labels, "label_valid_for_gnn", True)
    if "graph_id" in labels.columns:
        valid_mask &= labels["graph_id"].notna()
    clean_labels = labels[valid_mask].copy()
    valid_graph_ids = set(clean_labels["graph_id"].astype(str)) if "graph_id" in clean_labels.columns else set()

    def filter_graph_table(df: pd.DataFrame, *, copy_result: bool) -> pd.DataFrame:
        if df.empty or "graph_id" not in df.columns or not valid_graph_ids:
            return df.iloc[0:0].copy() if valid_graph_ids else df.copy()
        result = df[df["graph_id"].astype(str).isin(valid_graph_ids)]
        return result.copy() if copy_result else result

    if filter_large_tables:
        clean_nodes = filter_graph_table(nodes, copy_result=True)
        clean_edges = filter_graph_table(edges, copy_result=True)
    else:
        clean_nodes = nodes
        clean_edges = edges
    clean_per_step = filter_graph_table(per_step, copy_result=False)
    clean_margins = filter_graph_table(margins, copy_result=False)
    if not ladder.empty and "secondary_area_id" in ladder.columns and "secondary_area_id" in clean_labels.columns:
        valid_areas = set(clean_labels["secondary_area_id"].dropna().astype(str))
        clean_ladder = ladder[ladder["secondary_area_id"].astype(str).isin(valid_areas)].copy()
    else:
        clean_ladder = ladder.copy()

    invalid_reason_counts = {}
    if "invalid_reason" in labels.columns:
        invalid_reason_counts = labels.loc[~valid_mask, "invalid_reason"].fillna("").astype(str).value_counts().to_dict()

    report = {
        "raw_label_rows": int(len(labels)),
        "clean_label_rows": int(len(clean_labels)),
        "dropped_label_rows": int(len(labels) - len(clean_labels)),
        "raw_node_rows": int(len(nodes)),
        "clean_node_rows": int(len(clean_nodes)),
        "raw_edge_rows": int(len(edges)),
        "clean_edge_rows": int(len(clean_edges)),
        "raw_area_count": int(labels["secondary_area_id"].nunique()) if "secondary_area_id" in labels else 0,
        "clean_area_count": int(clean_labels["secondary_area_id"].nunique()) if "secondary_area_id" in clean_labels else 0,
        "raw_class_distribution": labels.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "clean_class_distribution": clean_labels.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "invalid_reason_counts": invalid_reason_counts,
        "filter_large_tables": bool(filter_large_tables),
        "node_edge_filter_policy": (
            "node/edge rows filtered to valid graph ids"
            if filter_large_tables
            else "labels cleaned; node/edge tables retained to avoid large memory copies; model builders select valid graph ids"
        ),
        "pf_converged_raw": _bool_series(labels, "pf_converged", True).value_counts().to_dict()
        if "pf_converged" in labels.columns
        else {},
    }
    return {
        "labels": clean_labels,
        "nodes": clean_nodes,
        "edges": clean_edges,
        "per_step": clean_per_step,
        "margins": clean_margins,
        "ladder": clean_ladder,
    }, report


def write_cleaning_report(
    labels_raw: pd.DataFrame,
    labels_clean: pd.DataFrame,
    nodes_clean: pd.DataFrame,
    edges_clean: pd.DataFrame,
    cleaning_report: dict[str, Any],
    run_root: Path,
) -> dict[str, Any]:
    figures_dir = run_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    import matplotlib.pyplot as plt

    report_warnings = list(cleaning_report.get("warnings", []))

    if "primary_class" in labels_raw.columns:
        comparison = pd.DataFrame(
            {
                "raw": labels_raw["primary_class"].astype(str).value_counts(),
                "clean": labels_clean["primary_class"].astype(str).value_counts(),
            }
        ).fillna(0).astype(int)
        if comparison.empty:
            report_warnings.append("class_distribution_plot_skipped_empty_primary_class_counts")
        else:
            path = figures_dir / "cleaning_class_distribution_raw_vs_clean.png"
            fig, ax = plt.subplots(figsize=(8, 4))
            comparison.plot(kind="bar", ax=ax)
            ax.set_title("Class Distribution Before and After Valid-Label Cleaning")
            ax.set_xlabel("primary_class")
            ax.set_ylabel("label rows")
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
            figures.append(str(path))

    if "invalid_reason_counts" in cleaning_report and cleaning_report["invalid_reason_counts"]:
        invalid = pd.Series(cleaning_report["invalid_reason_counts"]).sort_values(ascending=False).head(20)
        path = figures_dir / "cleaning_invalid_reason_counts.png"
        fig, ax = plt.subplots(figsize=(10, 4))
        invalid.plot(kind="bar", ax=ax)
        ax.set_title("Dropped Label Reasons")
        ax.set_xlabel("invalid_reason")
        ax.set_ylabel("label rows")
        fig.autofmt_xdate(rotation=35, ha="right")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        figures.append(str(path))

    if "cleaning_drop_reason_counts" in cleaning_report and cleaning_report["cleaning_drop_reason_counts"]:
        reasons = pd.Series(cleaning_report["cleaning_drop_reason_counts"]).sort_values(ascending=False).head(25)
        path = figures_dir / "cleaning_drop_reason_counts.png"
        fig, ax = plt.subplots(figsize=(11, 4.5))
        reasons.plot(kind="bar", ax=ax)
        ax.set_title("Dropped Label Reasons After Data-Quality and Physics Plausibility Gates")
        ax.set_xlabel("cleaning_drop_reason")
        ax.set_ylabel("label rows")
        fig.autofmt_xdate(rotation=35, ha="right")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        figures.append(str(path))

    report = {**cleaning_report, "warnings": report_warnings, "figures": figures}
    write_json(run_root / "clean_training_dataset_report.json", report)
    lines = [
        "# Clean Training Dataset Report",
        "",
        f"- Raw labels: `{report['raw_label_rows']}`",
        f"- Clean labels: `{report['clean_label_rows']}`",
        f"- Dropped labels: `{report['dropped_label_rows']}`",
        f"- Clean nodes/edges: `{report.get('clean_node_rows')}` / `{report.get('clean_edge_rows')}`",
        f"- Clean areas: `{report['clean_area_count']}`",
        f"- Node/edge filter policy: `{report.get('node_edge_filter_policy')}`",
        f"- Raw classes: `{report['raw_class_distribution']}`",
        f"- Clean classes: `{report['clean_class_distribution']}`",
        f"- Invalid reasons: `{report['invalid_reason_counts']}`",
        f"- Cleaning drop reasons: `{report.get('cleaning_drop_reason_counts', {})}`",
        f"- Data-quality policy: `{report.get('data_quality_report', {}).get('cleaning_policy', {})}`",
        "",
        "The default PF training view excludes invalid labels and hard physical outliers. Gate-stopped batches are not thrown away when they contain completed valid labels; only invalid or non-actionable graph rows are excluded from default model training.",
        "",
        "## Figures",
        "",
    ]
    lines.extend(f"- `{path}`" for path in figures)
    write_markdown(run_root / "clean_training_dataset_report.md", lines)
    return report


def load_labels_ladder_and_node_edge_samples(
    root_paths: list[str],
    *,
    node_edge_sample_roots: int = 8,
    area_source_policy: pd.DataFrame | None = None,
    graph_allowlist: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Load all graph labels and ladder rows, but only sample node/edge rows.

    Full node/edge tables are too large for the full Kaggle campaign on a
    32-GB workstation. This loader supports EDA, split assignment, and label
    cleaning without materializing every node/edge parquet file.
    """

    labels_parts: list[pd.DataFrame] = []
    ladder_parts: list[pd.DataFrame] = []
    node_parts: list[pd.DataFrame] = []
    edge_parts: list[pd.DataFrame] = []
    for idx, root_text in enumerate(root_paths):
        root = Path(root_text)
        labels = pd.read_parquet(root / "labels.parquet")
        labels["source_root"] = str(root)
        allowed_areas = allowed_areas_for_root(area_source_policy if area_source_policy is not None else pd.DataFrame(), root)
        if allowed_areas is not None:
            labels = labels[labels["secondary_area_id"].astype(str).isin(allowed_areas)].copy()
        allowed_graphs = allowed_graphs_for_root(graph_allowlist if graph_allowlist is not None else pd.DataFrame(), root)
        if allowed_graphs is not None:
            labels = labels[labels["graph_id"].astype(str).isin(allowed_graphs)].copy()
        selected_graph_ids = set(labels["graph_id"].dropna().astype(str)) if "graph_id" in labels.columns else set()
        labels_parts.append(labels)

        ladder_path = root / "boundary_ladder_summary.parquet"
        if ladder_path.exists():
            ladder = pd.read_parquet(ladder_path)
            ladder["source_root"] = str(root)
            if allowed_areas is not None and "secondary_area_id" in ladder.columns:
                ladder = ladder[ladder["secondary_area_id"].astype(str).isin(allowed_areas)].copy()
            ladder_parts.append(ladder)

        if idx < node_edge_sample_roots:
            nodes = pd.read_parquet(root / "pf_node_labels.parquet")
            edges = pd.read_parquet(root / "pf_edge_labels.parquet")
            nodes["source_root"] = str(root)
            edges["source_root"] = str(root)
            if selected_graph_ids:
                nodes = nodes[nodes["graph_id"].astype(str).isin(selected_graph_ids)].copy()
                edges = edges[edges["graph_id"].astype(str).isin(selected_graph_ids)].copy()
            elif allowed_graphs is not None:
                nodes = nodes.iloc[0:0].copy()
                edges = edges.iloc[0:0].copy()
            node_parts.append(nodes)
            edge_parts.append(edges)

    return {
        "labels": pd.concat(labels_parts, ignore_index=True) if labels_parts else pd.DataFrame(),
        "boundary_ladder_summary": pd.concat(ladder_parts, ignore_index=True) if ladder_parts else pd.DataFrame(),
        "pf_node_labels_sample": pd.concat(node_parts, ignore_index=True) if node_parts else pd.DataFrame(),
        "pf_edge_labels_sample": pd.concat(edge_parts, ignore_index=True) if edge_parts else pd.DataFrame(),
    }


def clean_labels_only(labels: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if labels.empty:
        return labels.copy(), {"raw_label_rows": 0, "clean_label_rows": 0, "dropped_label_rows": 0}
    valid_mask, drop_reasons, quality_report = pf_label_quality_masks(labels)
    clean = labels[valid_mask].copy()
    if not clean.empty:
        clean["data_quality_status"] = "clean_training_default"
    labels_with_reasons = labels.copy()
    labels_with_reasons["cleaning_drop_reason"] = drop_reasons
    invalid_reason_counts = {}
    if "invalid_reason" in labels.columns:
        invalid_reason_counts = labels.loc[~valid_mask, "invalid_reason"].fillna("").astype(str).value_counts().to_dict()
    report = {
        "raw_label_rows": int(len(labels)),
        "clean_label_rows": int(len(clean)),
        "dropped_label_rows": int(len(labels) - len(clean)),
        "raw_node_rows": None,
        "clean_node_rows": None,
        "raw_edge_rows": None,
        "clean_edge_rows": None,
        "raw_area_count": int(labels["secondary_area_id"].nunique()) if "secondary_area_id" in labels else 0,
        "clean_area_count": int(clean["secondary_area_id"].nunique()) if "secondary_area_id" in clean else 0,
        "raw_class_distribution": labels.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "clean_class_distribution": clean.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "invalid_reason_counts": invalid_reason_counts,
        "cleaning_drop_reason_counts": labels_with_reasons.loc[~valid_mask, "cleaning_drop_reason"].str.split(";").explode().value_counts().to_dict(),
        "data_quality_report": quality_report,
        "node_edge_filter_policy": "labels cleaned only; node/edge parquet is streamed per root for baselines and graph cache",
        "pf_converged_raw": _bool_series(labels, "pf_converged", True).value_counts().to_dict()
        if "pf_converged" in labels.columns
        else {},
    }
    return clean, report


def clean_labels_for_pf_training(labels: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Named alias used by Notebook 30 and dashboard payload generation."""

    return clean_labels_only(labels)


def build_streaming_graph_summary_from_roots(
    root_paths: list[str],
    splits: pd.DataFrame,
    *,
    max_roots: int | None = None,
    area_source_policy: pd.DataFrame | None = None,
    graph_allowlist: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Build graph-summary features root-by-root to avoid a giant node/edge table."""

    from .features import build_graph_summary
    from .splits import attach_splits

    summaries: list[pd.DataFrame] = []
    feature_cols: list[str] = []
    processed_roots = 0
    for root_text in root_paths[:max_roots] if max_roots else root_paths:
        root = Path(root_text)
        labels = pd.read_parquet(root / "labels.parquet")
        allowed_areas = allowed_areas_for_root(area_source_policy if area_source_policy is not None else pd.DataFrame(), root)
        if allowed_areas is not None:
            labels = labels[labels["secondary_area_id"].astype(str).isin(allowed_areas)].copy()
        allowed_graphs = allowed_graphs_for_root(graph_allowlist if graph_allowlist is not None else pd.DataFrame(), root)
        if allowed_graphs is not None:
            labels = labels[labels["graph_id"].astype(str).isin(allowed_graphs)].copy()
        if labels.empty:
            processed_roots += 1
            continue
        labels, _root_cleaning_report = clean_labels_for_pf_training(labels)
        if labels.empty:
            processed_roots += 1
            continue
        graph_ids = set(labels["graph_id"].dropna().astype(str)) if "graph_id" in labels.columns else set()
        nodes = pd.read_parquet(root / "pf_node_labels.parquet")
        edges = pd.read_parquet(root / "pf_edge_labels.parquet")
        if graph_ids:
            nodes = nodes[nodes["graph_id"].astype(str).isin(graph_ids)].copy()
            edges = edges[edges["graph_id"].astype(str).isin(graph_ids)].copy()
        summary, root_feature_cols = build_graph_summary(labels, nodes, edges)
        summary = attach_splits(summary.drop(columns=["split"], errors="ignore"), splits)
        summaries.append(summary)
        if not feature_cols:
            feature_cols = root_feature_cols
        processed_roots += 1
        del labels, nodes, edges, summary
    combined = pd.concat(summaries, ignore_index=True, sort=False) if summaries else pd.DataFrame()
    if feature_cols:
        combined[feature_cols] = combined[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    report = {
        "processed_roots": processed_roots,
        "summary_rows": int(len(combined)),
        "feature_count": int(len(feature_cols)),
        "mode": "streaming_root_by_root",
        "area_source_policy_applied": bool(area_source_policy is not None and not area_source_policy.empty),
        "graph_allowlist_applied": bool(graph_allowlist is not None and not graph_allowlist.empty),
    }
    return combined, feature_cols, report
