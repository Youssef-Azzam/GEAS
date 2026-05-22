from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .class_policy import PRIMARY_SUBCLASSES, stamp_class_policy
from .config import DEFAULT_ACCEPTED_SUITES
from .discovery import discover_completed_roots
from .live_intake import clean_labels_only
from .splits import split_for_area
from .temporal_dataset import (
    build_temporal_sequence_manifest,
    leakage_report,
    validate_temporal_roots,
)


NON_INFEASIBLE_SUBCLASSES = tuple(cls for cls in PRIMARY_SUBCLASSES if cls != "INFEASIBLE")
NON_INFEASIBLE_PRIMARY_CLASSES = ("SAFE", "NEAR", "VIOLATION")
DEFAULT_PRIMARY_INCLUDE_PATTERN = (
    r"empirical_balanced|empirical_balanced_v2_all48|all48_full4395|balanced_all48"
)
DEFAULT_OLDER_V3_INCLUDE_PATTERN = (
    r"v3b_all48|all48_b50|remaining3446_v3b_all48|eligible4395_v3b_all48|"
    r"remaining510_v3b_all48|pf_surrogate_v3_physical"
)
DEFAULT_EXCLUDE_PATTERN = r"sampled6|critical|canary|smoke|integration20"


@dataclass(frozen=True)
class BalancedDatasetConfig:
    project_root: Path
    dataset_name: str = "v3_empirical_balanced_plus_older_v3"
    output_root: Path | None = None
    random_seed: int = 20260531
    expected_steps: int = 48
    primary_include_pattern: str = DEFAULT_PRIMARY_INCLUDE_PATTERN
    older_v3_include_pattern: str = DEFAULT_OLDER_V3_INCLUDE_PATTERN
    exclude_pattern: str = DEFAULT_EXCLUDE_PATTERN
    max_roots: int | None = None
    max_primary_roots: int | None = None
    max_older_roots: int | None = None
    max_rows_per_bucket: int | None = None
    max_sequences_per_bucket: int | None = None
    min_static_bucket_rows: int = 100
    min_temporal_bucket_sequences: int = 100
    static_balance_column: str = "primary_subclass"
    temporal_balance_column: str = "worst_primary_subclass"
    static_balance_buckets: tuple[str, ...] = NON_INFEASIBLE_SUBCLASSES
    temporal_balance_buckets: tuple[str, ...] = NON_INFEASIBLE_SUBCLASSES
    include_infeasible_classification_manifest: bool = True
    require_all_static_buckets: bool = True
    require_all_temporal_buckets: bool = True
    source_priority: tuple[str, ...] = ("empirical_balanced_primary", "older_v3_balancing_addon")
    accepted_suites: tuple[str, ...] = DEFAULT_ACCEPTED_SUITES
    accepted_detail_modes: tuple[str, ...] = ("all",)
    run_id: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    def resolved_output_root(self) -> Path:
        base = (
            Path(self.output_root)
            if self.output_root is not None
            else Path(self.project_root) / "data" / "digital_twin_outputs" / "training_datasets" / self.dataset_name
        )
        return base.resolve()

    def resolved_run_id(self) -> str:
        return self.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_balanced_training_dataset(config: BalancedDatasetConfig) -> dict[str, Any]:
    """Create static and temporal balanced manifests for Notebooks 30 and 36."""

    project_root = Path(config.project_root).resolve()
    output_base = config.resolved_output_root()
    dataset_root = output_base / config.resolved_run_id()
    dataset_root.mkdir(parents=True, exist_ok=True)

    root_index, root_report = discover_balancing_roots(config)
    _write_frame(root_index, dataset_root / "candidate_root_index")

    label_pool, label_report = build_label_pool(root_index)
    _write_frame(label_pool, dataset_root / "raw_classification_label_pool")

    classification_manifest = build_classification_manifest(label_pool, config)
    _write_frame(classification_manifest, dataset_root / "classification_only_manifest")

    static_manifest, static_report = select_balanced_rows(
        label_pool[label_pool["regression_training_eligible"].astype(bool)].copy(),
        bucket_col=config.static_balance_column,
        buckets=list(config.static_balance_buckets),
        source_priority=list(config.source_priority),
        max_rows_per_bucket=config.max_rows_per_bucket,
        min_available_count_per_bucket=config.min_static_bucket_rows,
        random_seed=config.random_seed,
    )
    static_manifest = _assign_area_splits(static_manifest, seed=config.random_seed)
    static_manifest["manifest_kind"] = "static_graph_regression_classification"
    _write_frame(static_manifest, dataset_root / "balanced_static_graph_manifest")
    _write_frame(_static_allowlist(static_manifest), dataset_root / "balanced_static_graph_allowlist")

    temporal_root_index = root_index[root_index["temporal_candidate"].astype(bool)].copy()
    validated_temporal_roots, temporal_validation_report = validate_temporal_roots(temporal_root_index)
    ready_temporal_roots = validated_temporal_roots[validated_temporal_roots["temporal_ready"].astype(bool)].copy()
    _write_frame(validated_temporal_roots, dataset_root / "temporal_root_manifest")

    if ready_temporal_roots.empty:
        sequence_manifest = pd.DataFrame()
        temporal_manifest = pd.DataFrame()
        sequence_report: dict[str, Any] = {"sequence_count": 0, "valid_sequence_count": 0, "reason": "no temporal-ready roots"}
        temporal_report: dict[str, Any] = {
            "balanced": False,
            "missing_buckets": list(config.temporal_balance_buckets),
            "reason": "no temporal-ready roots",
        }
        leak_report = {"passed": False, "reason": "no temporal-ready roots"}
    else:
        sequence_manifest, sequence_report = build_temporal_sequence_manifest(
            ready_temporal_roots,
            expected_steps=config.expected_steps,
            allow_incomplete=False,
        )
        sequence_manifest = annotate_temporal_subclasses(sequence_manifest, label_pool)
        sequence_manifest = _assign_area_splits(sequence_manifest, seed=config.random_seed)
        _write_frame(sequence_manifest, dataset_root / "temporal_sequence_manifest_all_candidates")
        temporal_pool = sequence_manifest[
            sequence_manifest["sequence_valid_for_training"].astype(bool)
            & sequence_manifest[config.temporal_balance_column].astype(str).isin(config.temporal_balance_buckets)
        ].copy()
        temporal_manifest, temporal_report = select_balanced_rows(
            temporal_pool,
            bucket_col=config.temporal_balance_column,
            buckets=list(config.temporal_balance_buckets),
            source_priority=list(config.source_priority),
            max_rows_per_bucket=config.max_sequences_per_bucket,
            min_available_count_per_bucket=config.min_temporal_bucket_sequences,
            random_seed=config.random_seed + 17,
        )
        temporal_manifest = _assign_area_splits(temporal_manifest, seed=config.random_seed)
        temporal_manifest["manifest_kind"] = "temporal_sequence_regression_classification"
        leak_report = leakage_report(temporal_manifest) if not temporal_manifest.empty else {"passed": False, "reason": "empty temporal manifest"}
    _write_frame(temporal_manifest, dataset_root / "balanced_temporal_sequence_manifest")

    static_distribution = _distribution(static_manifest, config.static_balance_column)
    temporal_distribution = _distribution(temporal_manifest, config.temporal_balance_column)
    static_subclass_distribution = _distribution(static_manifest, "primary_subclass")
    temporal_subclass_distribution = _distribution(temporal_manifest, "worst_primary_subclass")
    primary_distribution = _distribution(static_manifest, "primary_class")
    temporal_primary_distribution = _distribution(temporal_manifest, "worst_primary_class")
    source_mix = _source_mix(static_manifest, temporal_manifest, config)
    _write_frame(static_distribution, dataset_root / "static_balance_distribution")
    _write_frame(temporal_distribution, dataset_root / "temporal_balance_distribution")
    _write_frame(static_subclass_distribution, dataset_root / "static_subclass_distribution")
    _write_frame(temporal_subclass_distribution, dataset_root / "temporal_subclass_distribution")
    _write_frame(primary_distribution, dataset_root / "static_primary_class_distribution")
    _write_frame(temporal_primary_distribution, dataset_root / "temporal_primary_class_distribution")
    _write_frame(source_mix, dataset_root / "source_mix")

    static_missing = list(static_report.get("missing_buckets", []))
    temporal_missing = list(temporal_report.get("missing_buckets", []))
    static_low_support = list(static_report.get("low_support_buckets", []))
    temporal_low_support = list(temporal_report.get("low_support_buckets", []))
    static_excluded_from_training = [
        bucket for bucket in config.static_balance_buckets if bucket not in set(static_manifest.get(config.static_balance_column, []))
    ]
    temporal_excluded_from_training = [
        bucket for bucket in config.temporal_balance_buckets if bucket not in set(temporal_manifest.get(config.temporal_balance_column, []))
    ]
    static_bucket_counts = (
        static_manifest[config.static_balance_column].astype(str).value_counts().reindex(config.static_balance_buckets).fillna(0).astype(int)
        if not static_manifest.empty
        else pd.Series(0, index=list(config.static_balance_buckets), dtype=int)
    )
    temporal_bucket_counts = (
        temporal_manifest[config.temporal_balance_column].astype(str).value_counts().reindex(config.temporal_balance_buckets).fillna(0).astype(int)
        if not temporal_manifest.empty
        else pd.Series(0, index=list(config.temporal_balance_buckets), dtype=int)
    )
    static_perfect = bool(
        not static_manifest.empty
        and not static_missing
        and static_bucket_counts.nunique() == 1
        and int(static_bucket_counts.iloc[0]) > 0
    )
    temporal_perfect = bool(
        not temporal_manifest.empty
        and not temporal_missing
        and temporal_bucket_counts.nunique() == 1
        and int(temporal_bucket_counts.iloc[0]) > 0
    )
    accepted = bool(
        static_perfect
        and temporal_perfect
        and (not config.require_all_static_buckets or not static_missing)
        and (not config.require_all_temporal_buckets or not temporal_missing)
    )
    report = {
        "dataset_name": config.dataset_name,
        "dataset_root": str(dataset_root),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "config": _config_dict(config),
        "root_report": root_report,
        "label_report": label_report,
        "classification_manifest_rows": int(len(classification_manifest)),
        "static_report": static_report,
        "temporal_validation_report": temporal_validation_report,
        "sequence_report": sequence_report,
        "temporal_report": temporal_report,
        "temporal_leakage_report": leak_report,
        "static_rows": int(len(static_manifest)),
        "temporal_sequences": int(len(temporal_manifest)),
        "static_balance_column": config.static_balance_column,
        "temporal_balance_column": config.temporal_balance_column,
        "static_bucket_counts": static_bucket_counts.to_dict(),
        "temporal_bucket_counts": temporal_bucket_counts.to_dict(),
        "static_missing_buckets": static_missing,
        "temporal_missing_buckets": temporal_missing,
        "static_low_support_buckets": static_low_support,
        "temporal_low_support_buckets": temporal_low_support,
        "static_excluded_from_training_buckets": static_excluded_from_training,
        "temporal_excluded_from_training_buckets": temporal_excluded_from_training,
        "static_perfectly_balanced": static_perfect,
        "temporal_perfectly_balanced": temporal_perfect,
        "accepted_for_notebook30": bool(static_perfect or len(static_manifest) > 0),
        "accepted_for_notebook36": bool(temporal_perfect or len(temporal_manifest) > 0),
        "perfect_balance_gate_passed": accepted,
        "artifacts": {
            "balanced_static_graph_manifest": str(dataset_root / "balanced_static_graph_manifest.parquet"),
            "balanced_static_graph_allowlist": str(dataset_root / "balanced_static_graph_allowlist.csv"),
            "balanced_temporal_sequence_manifest": str(dataset_root / "balanced_temporal_sequence_manifest.parquet"),
            "candidate_root_index": str(dataset_root / "candidate_root_index.parquet"),
            "classification_only_manifest": str(dataset_root / "classification_only_manifest.parquet"),
            "report_json": str(dataset_root / "balanced_dataset_report.json"),
            "report_md": str(dataset_root / "balanced_dataset_report.md"),
        },
        "next_action": _next_action(static_missing, temporal_missing, static_low_support, temporal_low_support, accepted),
    }
    _write_json(dataset_root / "balanced_dataset_report.json", report)
    _write_markdown(dataset_root / "balanced_dataset_report.md", _report_markdown(report, static_distribution, temporal_distribution, source_mix))

    pointer = {
        "dataset_name": config.dataset_name,
        "dataset_root": str(dataset_root),
        "created_at_utc": report["created_at_utc"],
        "perfect_balance_gate_passed": accepted,
        "static_perfectly_balanced": static_perfect,
        "temporal_perfectly_balanced": temporal_perfect,
        "accepted_for_notebook30": bool(static_perfect or len(static_manifest) > 0),
        "accepted_for_notebook36": bool(temporal_perfect or len(temporal_manifest) > 0),
        "static_missing_buckets": static_missing,
        "temporal_missing_buckets": temporal_missing,
        "static_low_support_buckets": static_low_support,
        "temporal_low_support_buckets": temporal_low_support,
        "static_excluded_from_training_buckets": static_excluded_from_training,
        "temporal_excluded_from_training_buckets": temporal_excluded_from_training,
        "static_balance_column": config.static_balance_column,
        "temporal_balance_column": config.temporal_balance_column,
        "balanced_static_graph_manifest": str(dataset_root / "balanced_static_graph_manifest.parquet"),
        "balanced_static_graph_allowlist": str(dataset_root / "balanced_static_graph_allowlist.csv"),
        "balanced_temporal_sequence_manifest": str(dataset_root / "balanced_temporal_sequence_manifest.parquet"),
        "candidate_root_index": str(dataset_root / "candidate_root_index.parquet"),
        "report_json": str(dataset_root / "balanced_dataset_report.json"),
        "report_md": str(dataset_root / "balanced_dataset_report.md"),
    }
    _write_json(output_base / "latest_balanced_training_dataset.json", pointer)
    return report


def discover_balancing_roots(config: BalancedDatasetConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    project_root = Path(config.project_root).resolve()
    data_lake = project_root / "data" / "digital_twin_outputs"
    candidate_roots = [
        data_lake / "v3",
        data_lake / "hf_downloads",
        data_lake / "simulation_jobs",
    ]
    registry = discover_completed_roots(
        project_root=project_root,
        candidate_roots=candidate_roots,
        accepted_suites=config.accepted_suites,
        accepted_detail_modes=config.accepted_detail_modes,
    )
    if registry.empty:
        return registry, {"candidate_root_count": 0, "eligible_root_count": 0}
    eligible = registry[registry["status"].eq("eligible")].copy()
    eligible["source_group"] = eligible["root_path"].map(
        lambda value: _source_group(value, config.primary_include_pattern, config.older_v3_include_pattern)
    )
    eligible["temporal_candidate"] = True
    exclude = eligible["root_path"].astype(str).str.contains(config.exclude_pattern, case=False, na=False)
    selected = eligible[eligible["source_group"].notna() & ~exclude].copy()
    primary = selected[selected["source_group"].eq("empirical_balanced_primary")].copy()
    older = selected[selected["source_group"].eq("older_v3_balancing_addon")].copy()
    if config.max_primary_roots is not None:
        primary = primary.head(int(config.max_primary_roots)).copy()
    if config.max_older_roots is not None:
        older = older.head(int(config.max_older_roots)).copy()
    selected = pd.concat([primary, older], ignore_index=True, sort=False)
    if config.max_roots is not None:
        selected = selected.head(int(config.max_roots)).copy()
    selected = selected.sort_values(["source_group", "root_path"]).reset_index(drop=True)
    selected["root_id"] = [f"root_{idx:05d}" for idx in range(len(selected))]
    selected["source_priority_rank"] = selected["source_group"].map(
        {name: idx for idx, name in enumerate(config.source_priority)}
    ).fillna(999).astype(int)
    report = {
        "candidate_root_count": int(len(registry)),
        "eligible_root_count": int(len(eligible)),
        "selected_root_count": int(len(selected)),
        "source_group_counts": selected["source_group"].value_counts().to_dict(),
        "primary_include_pattern": config.primary_include_pattern,
        "older_v3_include_pattern": config.older_v3_include_pattern,
        "exclude_pattern": config.exclude_pattern,
    }
    return selected, report


def build_label_pool(root_index: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    parts: list[pd.DataFrame] = []
    root_reports: list[dict[str, Any]] = []
    for row in root_index.to_dict(orient="records"):
        root = Path(row["root_path"])
        try:
            labels = pd.read_parquet(root / "labels.parquet")
        except Exception as exc:
            root_reports.append({"root_path": str(root), "read_failed": f"{type(exc).__name__}: {str(exc)[:250]}"})
            continue
        labels = stamp_class_policy(labels)
        if "primary_class_canonical" in labels.columns:
            labels["primary_class_original"] = labels.get("primary_class", pd.Series("", index=labels.index)).astype(str)
            labels["primary_class"] = labels["primary_class_canonical"].astype(str)
        labels["source_root"] = str(root)
        labels["source_group"] = row.get("source_group", "unknown")
        labels["root_id"] = row.get("root_id")
        labels["scenario_root_path"] = row.get("scenario_root_path")
        labels["topology_root_path"] = row.get("topology_root_path")
        labels["source_priority_rank"] = int(row.get("source_priority_rank", 999))
        labels["classification_training_eligible"] = _bool_column(labels, "classification_eligible", True)
        clean_labels, clean_report = clean_labels_only(labels)
        clean_ids = set(clean_labels["graph_id"].astype(str)) if "graph_id" in clean_labels.columns else set()
        labels["regression_training_eligible"] = (
            _bool_column(labels, "regression_eligible", True)
            & labels["graph_id"].astype(str).isin(clean_ids)
            & labels["primary_subclass"].astype(str).isin(NON_INFEASIBLE_SUBCLASSES)
        )
        labels["split"] = labels["secondary_area_id"].astype(str).map(lambda value: split_for_area(value))
        keep_cols = [
            "source_root",
            "source_group",
            "root_id",
            "scenario_root_path",
            "topology_root_path",
            "source_priority_rank",
            "graph_id",
            "scenario_id",
            "secondary_area_id",
            "scenario_family",
            "primary_class",
            "primary_class_original",
            "primary_class_canonical",
            "primary_subclass",
            "pf_converged",
            "label_valid_for_gnn",
            "classification_training_eligible",
            "regression_training_eligible",
            "split",
            "v_min_pu",
            "v_max_pu",
            "max_line_loading_percent",
            "max_trafo_loading_percent",
            "stress_score",
        ]
        part = labels[[col for col in keep_cols if col in labels.columns]].copy()
        parts.append(part)
        root_reports.append(
            {
                "root_path": str(root),
                "raw_rows": int(len(labels)),
                "clean_rows": int(clean_report.get("clean_label_rows", 0)),
                "regression_eligible_rows": int(labels["regression_training_eligible"].sum()),
                "classification_eligible_rows": int(labels["classification_training_eligible"].sum()),
                "subclass_counts": labels["primary_subclass"].astype(str).value_counts().to_dict()
                if "primary_subclass" in labels
                else {},
            }
        )
    pool = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    if not pool.empty:
        pool["graph_id"] = pool["graph_id"].astype(str)
        pool["secondary_area_id"] = pool["secondary_area_id"].astype(str)
        pool["source_root"] = pool["source_root"].astype(str)
    report = {
        "root_count": int(len(root_reports)),
        "raw_label_rows": int(len(pool)),
        "regression_eligible_rows": int(pool.get("regression_training_eligible", pd.Series(dtype=bool)).sum()) if not pool.empty else 0,
        "classification_eligible_rows": int(pool.get("classification_training_eligible", pd.Series(dtype=bool)).sum()) if not pool.empty else 0,
        "primary_class_counts": pool.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "primary_subclass_counts": pool.get("primary_subclass", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "source_group_counts": pool.get("source_group", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "root_reports": root_reports[:50],
    }
    return pool, report


def build_classification_manifest(label_pool: pd.DataFrame, config: BalancedDatasetConfig) -> pd.DataFrame:
    if label_pool.empty:
        return label_pool.copy()
    eligible = label_pool[label_pool["classification_training_eligible"].astype(bool)].copy()
    if not config.include_infeasible_classification_manifest:
        eligible = eligible[eligible["primary_subclass"].astype(str).ne("INFEASIBLE")].copy()
    return eligible.sort_values(["source_priority_rank", "primary_subclass", "source_root", "graph_id"]).reset_index(drop=True)


def select_balanced_rows(
    pool: pd.DataFrame,
    *,
    bucket_col: str,
    buckets: list[str],
    source_priority: list[str],
    max_rows_per_bucket: int | None,
    min_available_count_per_bucket: int,
    random_seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if pool.empty:
        return pool.copy(), {"balanced": False, "reason": "empty pool", "missing_buckets": buckets}
    work = pool[pool[bucket_col].astype(str).isin(buckets)].copy()
    counts = work[bucket_col].astype(str).value_counts().reindex(buckets).fillna(0).astype(int)
    missing = [bucket for bucket, count in counts.items() if int(count) <= 0]
    low_support = [
        bucket
        for bucket, count in counts.items()
        if 0 < int(count) < int(min_available_count_per_bucket)
    ]
    usable_buckets = [
        bucket
        for bucket in buckets
        if int(counts.get(bucket, 0)) >= int(min_available_count_per_bucket)
    ]
    usable_counts = counts.reindex(usable_buckets).dropna().astype(int)
    target = int(usable_counts.min()) if not usable_counts.empty else 0
    if max_rows_per_bucket is not None:
        target = min(target, int(max_rows_per_bucket))
    selected_parts: list[pd.DataFrame] = []
    for bucket in usable_buckets:
        if target <= 0:
            break
        group = work[work[bucket_col].astype(str).eq(bucket)].copy()
        if group.empty:
            continue
        bucket_parts: list[pd.DataFrame] = []
        selected_index: set[int] = set()
        need = target
        for priority_idx, source_group in enumerate(source_priority):
            source_part = group[group["source_group"].astype(str).eq(source_group)].copy()
            source_part = source_part[~source_part.index.isin(selected_index)]
            take = min(need, len(source_part))
            if take > 0:
                sampled = (
                    source_part.sample(n=take, random_state=random_seed + priority_idx + len(bucket))
                    if take < len(source_part)
                    else source_part
                )
                bucket_parts.append(sampled)
                selected_index.update(sampled.index.tolist())
                need -= take
            if need <= 0:
                break
        if need > 0:
            remainder = group[~group.index.isin(selected_index)].copy()
            take = min(need, len(remainder))
            if take > 0:
                bucket_parts.append(
                    remainder.sample(n=take, random_state=random_seed + 100 + len(bucket)) if take < len(remainder) else remainder
                )
        selected_parts.append(pd.concat(bucket_parts, ignore_index=False) if bucket_parts else group.iloc[0:0].copy())
    selected = pd.concat(selected_parts, ignore_index=False) if selected_parts else work.iloc[0:0].copy()
    if not selected.empty:
        sort_cols = [
            col
            for col in [
                bucket_col,
                "source_priority_rank",
                "source_root",
                "root_path",
                "graph_id",
                "sequence_id",
                "scenario_id",
            ]
            if col in selected.columns
        ]
        selected = selected.sort_values(sort_cols).reset_index(drop=True)
    selected_counts = selected[bucket_col].astype(str).value_counts().reindex(buckets).fillna(0).astype(int) if not selected.empty else counts * 0
    usable_selected_counts = selected_counts.reindex(usable_buckets).fillna(0).astype(int)
    report = {
        "bucket_col": bucket_col,
        "candidate_rows": int(len(work)),
        "selected_rows": int(len(selected)),
        "candidate_bucket_counts": counts.to_dict(),
        "selected_bucket_counts": selected_counts.to_dict(),
        "target_per_available_bucket": int(target),
        "missing_buckets": missing,
        "low_support_buckets": low_support,
        "usable_buckets": usable_buckets,
        "min_available_count_per_bucket": int(min_available_count_per_bucket),
        "balanced": bool(
            not missing
            and not low_support
            and selected_counts.nunique() == 1
            and int(selected_counts.max()) > 0
        ),
        "usable_balanced": bool(
            len(usable_buckets) > 0
            and usable_selected_counts.nunique() == 1
            and int(usable_selected_counts.max()) > 0
        ),
        "source_priority": source_priority,
        "max_rows_per_bucket": max_rows_per_bucket,
    }
    return selected, report


def annotate_temporal_subclasses(sequence_manifest: pd.DataFrame, label_pool: pd.DataFrame) -> pd.DataFrame:
    if sequence_manifest.empty or label_pool.empty or "scenario_id" not in label_pool.columns:
        out = sequence_manifest.copy()
        out["worst_primary_subclass"] = ""
        return out
    work = label_pool.copy()
    work = work[work["regression_training_eligible"].fillna(False).astype(bool)].copy()
    if work.empty:
        out = sequence_manifest.copy()
        out["worst_primary_subclass"] = ""
        return out
    work["subclass_rank"] = work["primary_subclass"].astype(str).map(_subclass_rank).fillna(-1).astype(int)
    idx = work.groupby(["source_root", "scenario_id"])["subclass_rank"].idxmax()
    worst = work.loc[
        idx,
        [
            "source_root",
            "scenario_id",
            "primary_subclass",
            "primary_class",
            "source_group",
            "source_priority_rank",
        ],
    ].copy()
    worst = worst.rename(
        columns={
            "source_root": "root_path",
            "primary_subclass": "worst_primary_subclass",
            "primary_class": "worst_primary_class_canonical",
        }
    )
    out = sequence_manifest.merge(worst, on=["root_path", "scenario_id"], how="left", suffixes=("", "_balanced"))
    if "source_group_balanced" in out:
        if "source_group" in out:
            out["source_group"] = out["source_group_balanced"].combine_first(out["source_group"])
        else:
            out["source_group"] = out["source_group_balanced"]
        out = out.drop(columns=["source_group_balanced"], errors="ignore")
    if "source_priority_rank_balanced" in out:
        if "source_priority_rank" in out:
            out["source_priority_rank"] = out["source_priority_rank_balanced"].combine_first(out["source_priority_rank"])
        else:
            out["source_priority_rank"] = out["source_priority_rank_balanced"]
        out = out.drop(columns=["source_priority_rank_balanced"], errors="ignore")
    out["worst_primary_subclass"] = out["worst_primary_subclass"].fillna("")
    if "worst_primary_class" in out:
        out["worst_primary_class"] = out["worst_primary_class_canonical"].combine_first(out["worst_primary_class"])
    else:
        out["worst_primary_class"] = out["worst_primary_class_canonical"]
    return out


def _source_group(root_path: Any, primary_pattern: str, older_pattern: str) -> str | None:
    text = str(root_path)
    if re.search(primary_pattern, text, flags=re.IGNORECASE):
        return "empirical_balanced_primary"
    if re.search(older_pattern, text, flags=re.IGNORECASE):
        return "older_v3_balancing_addon"
    return None


def _bool_column(frame: pd.DataFrame, column: str, default: bool) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=bool)
    return frame[column].fillna(False).astype(bool)


def _assign_area_splits(frame: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    if frame.empty or "secondary_area_id" not in frame.columns:
        return frame.copy()
    out = frame.copy()
    out["secondary_area_id"] = out["secondary_area_id"].astype(str)
    out["split"] = out["secondary_area_id"].map(lambda area: split_for_area(area, seed))
    out["split_seed"] = int(seed)
    return out


def _static_allowlist(static_manifest: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "source_root",
        "graph_id",
        "scenario_id",
        "secondary_area_id",
        "split",
        "primary_class",
        "primary_subclass",
        "source_group",
        "scenario_family",
    ]
    return static_manifest[[col for col in cols if col in static_manifest.columns]].drop_duplicates(["source_root", "graph_id"])


def _distribution(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return pd.DataFrame(columns=[column, "count", "percent"])
    dist = frame[column].fillna("UNKNOWN").astype(str).value_counts().rename_axis(column).reset_index(name="count")
    dist["percent"] = dist["count"] / max(int(dist["count"].sum()), 1)
    return dist


def _source_mix(static_manifest: pd.DataFrame, temporal_manifest: pd.DataFrame, config: BalancedDatasetConfig) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    if not static_manifest.empty and "source_group" in static_manifest and config.static_balance_column in static_manifest:
        part = (
            static_manifest.groupby(["source_group", config.static_balance_column]).size().rename("count").reset_index()
        )
        part["manifest"] = "static"
        part = part.rename(columns={config.static_balance_column: "bucket"})
        part["balance_column"] = config.static_balance_column
        rows.append(part)
    if not temporal_manifest.empty and "source_group" in temporal_manifest and config.temporal_balance_column in temporal_manifest:
        part = (
            temporal_manifest.groupby(["source_group", config.temporal_balance_column]).size().rename("count").reset_index()
        )
        part = part.rename(columns={config.temporal_balance_column: "bucket"})
        part["manifest"] = "temporal"
        part["balance_column"] = config.temporal_balance_column
        rows.append(part)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def _subclass_rank(value: Any) -> int:
    text = str(value or "")
    if text == "INFEASIBLE":
        return 999
    primary_order = {"SAFE": 0, "NEAR": 100, "VIOLATION": 200}
    try:
        primary, suffix = text.split("-", 1)
        return primary_order.get(primary, -100) + int(suffix)
    except Exception:
        return -1


def _write_frame(frame: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(stem.with_suffix(".parquet"), index=False)
    frame.to_csv(stem.with_suffix(".csv"), index=False)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _config_dict(config: BalancedDatasetConfig) -> dict[str, Any]:
    return {
        key: (str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value)
        for key, value in config.__dict__.items()
    }


def _next_action(
    static_missing: list[str],
    temporal_missing: list[str],
    static_low_support: list[str],
    temporal_low_support: list[str],
    accepted: bool,
) -> str:
    if accepted:
        return "Use this manifest as the default source for Notebook 30 and Notebook 36."
    missing = sorted(set(static_missing + temporal_missing))
    low_support = sorted(set(static_low_support + temporal_low_support))
    if missing:
        detail = f"missing buckets {missing}"
        if low_support:
            detail += f" and low-support buckets {low_support}"
        return (
            "Perfect balance is blocked by "
            f"{detail}. Generate or recover targeted V3 all48 roots for those subclasses, then rebuild this dataset."
        )
    if low_support:
        return (
            "Perfect balance is blocked by low-support buckets "
            f"{low_support}. The training manifests are balanced across usable buckets, but targeted scenario generation is needed for a strict nine-subclass dataset."
        )
    return "Manifests were written but balance gate did not pass; inspect split/source distribution reports."


def _report_markdown(
    report: dict[str, Any],
    static_distribution: pd.DataFrame,
    temporal_distribution: pd.DataFrame,
    source_mix: pd.DataFrame,
) -> list[str]:
    lines = [
        "# Balanced V3 Training Dataset Report",
        "",
        f"- Dataset root: `{report['dataset_root']}`",
        f"- Perfect balance gate: `{report['perfect_balance_gate_passed']}`",
        f"- Static perfectly balanced: `{report['static_perfectly_balanced']}`",
        f"- Temporal perfectly balanced: `{report['temporal_perfectly_balanced']}`",
        f"- Static rows: `{report['static_rows']}`",
        f"- Temporal sequences: `{report['temporal_sequences']}`",
        f"- Static balance column: `{report.get('static_balance_column', 'primary_subclass')}`",
        f"- Temporal balance column: `{report.get('temporal_balance_column', 'worst_primary_subclass')}`",
        f"- Static missing buckets: `{report['static_missing_buckets']}`",
        f"- Temporal missing buckets: `{report['temporal_missing_buckets']}`",
        f"- Static low-support buckets: `{report.get('static_low_support_buckets', [])}`",
        f"- Temporal low-support buckets: `{report.get('temporal_low_support_buckets', [])}`",
        f"- Static excluded from training buckets: `{report.get('static_excluded_from_training_buckets', [])}`",
        f"- Temporal excluded from training buckets: `{report.get('temporal_excluded_from_training_buckets', [])}`",
        f"- Next action: {report['next_action']}",
        "",
        "## Static Balance Distribution",
        "",
        static_distribution.to_markdown(index=False) if not static_distribution.empty else "No static rows selected.",
        "",
        "## Temporal Balance Distribution",
        "",
        temporal_distribution.to_markdown(index=False) if not temporal_distribution.empty else "No temporal sequences selected.",
        "",
        "## Source Mix",
        "",
        source_mix.to_markdown(index=False) if not source_mix.empty else "No source mix rows.",
        "",
        "## Artifacts",
        "",
    ]
    lines.extend(f"- `{key}`: `{value}`" for key, value in report.get("artifacts", {}).items())
    return lines
