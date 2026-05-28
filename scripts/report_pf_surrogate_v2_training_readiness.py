#!/usr/bin/env python
"""Summarise staged PF surrogate v2 data for notebook 30 readiness.

This script is deliberately lightweight compared with the full notebook audit:
it reads labels, parquet metadata, manifests, and small samples to report
coverage, scenario/class counts, QA indicators, file sizes, and RAM risk.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "implementation_root" / "reports" / "hf_downloads" / "intake_registry"
REQUIRED_FILES = [
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
    "run_manifest.json",
]
ROW_COUNT_FILES = [
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
]
DEFAULT_EXPECTED_TOTAL_AREAS = 6700


@dataclass
class RootSummary:
    root: str
    root_name: str
    status: str
    quarantine_reason: str
    scenario_suite: str | None
    pf_detail_mode: str | None
    snapshot_suffix: str | None
    worker_id: str | None
    shard_id: str | None
    area_offset: int | None
    actual_area_count: int | None
    expected_labels: int | None
    actual_labels: int | None
    node_rows: int | None
    edge_rows: int | None
    per_step_rows: int | None
    margin_rows: int | None
    boundary_rows: int | None
    size_mb_required: float


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def parquet_rows(path: Path) -> int | None:
    try:
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        return None


def parquet_columns(path: Path) -> list[str]:
    try:
        return list(pq.read_schema(path).names)
    except Exception:
        return []


def read_selected_parquet(path: Path, desired_columns: list[str]) -> pd.DataFrame:
    columns = parquet_columns(path)
    selected = [column for column in desired_columns if column in columns]
    if not selected:
        return pd.DataFrame()
    return pd.read_parquet(path, columns=selected)


def folder_size(paths: set[Path]) -> int:
    total = 0
    for path in paths:
        if path.is_file():
            total += path.stat().st_size
        elif path.is_dir():
            for child in path.rglob("*"):
                if child.is_file():
                    total += child.stat().st_size
    return total


def mb(num_bytes: int | float | None) -> float:
    return round(float(num_bytes or 0) / (1024 * 1024), 3)


def parse_name_filter_tokens(name_filter: str) -> list[str]:
    raw = str(name_filter or "").strip()
    if not raw or raw == "*":
        return []
    return [token.strip() for token in re.split(r"[,;|]", raw) if token.strip()]


def root_matches_name_filter(root_name: str, name_filter: str) -> bool:
    tokens = parse_name_filter_tokens(name_filter)
    if not tokens:
        return True
    lower_name = root_name.lower()
    return any(token.lower() in lower_name for token in tokens)


def find_solver_roots(project_root: Path, name_filter: str) -> list[Path]:
    solver_dir = project_root / "implementation_root" / "solver"
    if not solver_dir.exists():
        return []
    roots = []
    for root in sorted(solver_dir.glob("snapshot=*")):
        if not root.is_dir():
            continue
        if not root_matches_name_filter(root.name, name_filter):
            continue
        if (root / "labels.parquet").exists():
            roots.append(root)
    return roots


def suffix_from_solver_root(root: Path) -> str:
    prefix = "snapshot=pylovo_backbone_uprn_simbench_pf_labels_"
    name = root.name
    return name[len(prefix) :] if name.startswith(prefix) else name.replace("snapshot=", "")


def sibling_roots(project_root: Path, suffix: str) -> tuple[Path, Path]:
    topo = project_root / "implementation_root" / "topology" / "phase3_9" / f"snapshot=pylovo_backbone_uprn_simbench_{suffix}"
    scenario = project_root / "implementation_root" / "scenario_factory" / f"snapshot=pylovo_backbone_uprn_simbench_scenarios_{suffix}"
    return topo, scenario


def parse_area_from_name(root_name: str) -> tuple[int | None, int | None]:
    area_count = None
    area_offset = None
    count_match = re.search(r"pf_labels_(\d+)area_", root_name)
    offset_match = re.search(r"_offset(\d+)", root_name)
    if count_match:
        area_count = int(count_match.group(1))
    if offset_match:
        area_offset = int(offset_match.group(1))
    return area_offset, area_count


def find_report_manifest(project_root: Path, suffix: str) -> dict[str, Any]:
    reports = project_root / "implementation_root" / "reports"
    if not reports.exists():
        return {}
    candidates = sorted(reports.glob(f"*{suffix}*batch_manifest.json"))
    if not candidates:
        candidates = sorted(reports.glob(f"*{suffix}*.json"))
    return read_json(candidates[0]) if candidates else {}


def pick_first(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def value_from_nested(data: dict[str, Any], *keys: str) -> Any:
    cursor: Any = data
    for key in keys:
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(key)
    return cursor


def root_summary(project_root: Path, root: Path) -> RootSummary:
    suffix = suffix_from_solver_root(root)
    run_manifest = read_json(root / "run_manifest.json")
    report_manifest = find_report_manifest(project_root, suffix)
    topo_root, scenario_root = sibling_roots(project_root, suffix)
    read_json(topo_root / "run_manifest.json")
    scenario_manifest = read_json(scenario_root / "scenario_manifest.json")
    parsed_offset, parsed_count = parse_area_from_name(root.name)

    scenario_suite = pick_first(
        run_manifest.get("scenario_suite"),
        run_manifest.get("scenario_generation_suite"),
        scenario_manifest.get("scenario_suite"),
        scenario_manifest.get("scenario_generation_suite"),
        value_from_nested(report_manifest, "args", "scenario_suite"),
    )
    pf_detail_mode = pick_first(
        run_manifest.get("pf_detail_mode"),
        value_from_nested(report_manifest, "args", "pf_detail_mode"),
        report_manifest.get("pf_detail_mode"),
    )
    worker_id = pick_first(
        run_manifest.get("worker_id"),
        report_manifest.get("worker_id"),
        value_from_nested(report_manifest, "args", "worker_id"),
        re.search(r"(k\d+w\d+)", root.name).group(1) if re.search(r"(k\d+w\d+)", root.name) else None,
    )
    shard_id = pick_first(
        run_manifest.get("shard_id"),
        report_manifest.get("shard_id"),
        value_from_nested(report_manifest, "args", "shard_id"),
    )
    area_offset = pick_first(
        run_manifest.get("area_offset"),
        run_manifest.get("requested_area_offset"),
        value_from_nested(report_manifest, "args", "area_offset"),
        report_manifest.get("base_offset"),
        parsed_offset,
    )
    actual_area_count = pick_first(
        run_manifest.get("actual_area_count"),
        value_from_nested(report_manifest, "args", "area_count"),
        report_manifest.get("actual_total"),
        parsed_count,
    )
    try:
        area_offset = int(area_offset) if area_offset is not None else None
    except Exception:
        area_offset = parsed_offset
    try:
        actual_area_count = int(actual_area_count) if actual_area_count is not None else None
    except Exception:
        actual_area_count = parsed_count

    row_counts = {name: parquet_rows(root / name) for name in ROW_COUNT_FILES}
    expected_labels = actual_area_count * 22 if actual_area_count is not None else None
    actual_labels = row_counts["labels.parquet"]
    missing = [name for name in REQUIRED_FILES if not (root / name).exists() or (root / name).stat().st_size == 0]
    reasons = []
    if missing:
        reasons.append("missing_required_files=" + "|".join(missing))
    if scenario_suite != "pf_surrogate_v2":
        reasons.append(f"scenario_suite={scenario_suite!r}")
    if pf_detail_mode != "critical":
        reasons.append(f"pf_detail_mode={pf_detail_mode!r}")
    if expected_labels is not None and actual_labels != expected_labels:
        reasons.append(f"label_count={actual_labels}_expected={expected_labels}")
    if not row_counts["pf_node_labels.parquet"]:
        reasons.append("missing_or_empty_node_labels")
    if not row_counts["pf_edge_labels.parquet"]:
        reasons.append("missing_or_empty_edge_labels")

    required_size = sum((root / name).stat().st_size for name in REQUIRED_FILES if (root / name).exists())
    return RootSummary(
        root=str(root),
        root_name=root.name,
        status="eligible" if not reasons else "quarantined",
        quarantine_reason="; ".join(reasons),
        scenario_suite=scenario_suite,
        pf_detail_mode=pf_detail_mode,
        snapshot_suffix=suffix,
        worker_id=worker_id,
        shard_id=shard_id,
        area_offset=area_offset,
        actual_area_count=actual_area_count,
        expected_labels=expected_labels,
        actual_labels=actual_labels,
        node_rows=row_counts["pf_node_labels.parquet"],
        edge_rows=row_counts["pf_edge_labels.parquet"],
        per_step_rows=row_counts["per_step_summary.parquet"],
        margin_rows=row_counts["timeseries_margins.parquet"],
        boundary_rows=row_counts["boundary_ladder_summary.parquet"],
        size_mb_required=mb(required_size),
    )


def build_missing_ranges(intervals: list[tuple[int, int]], total: int) -> list[dict[str, int]]:
    ranges = []
    cursor = 0
    for start, end in sorted(intervals):
        if start > cursor:
            ranges.append({"start": cursor, "end_exclusive": start, "area_count": start - cursor})
        cursor = max(cursor, end)
    if cursor < total:
        ranges.append({"start": cursor, "end_exclusive": total, "area_count": total - cursor})
    return ranges


def build_overlap_ranges(intervals: list[tuple[int, int, str]]) -> list[dict[str, Any]]:
    overlaps = []
    previous_end = -1
    previous_root = None
    for start, end, root_name in sorted(intervals):
        if start < previous_end:
            overlaps.append(
                {
                    "start": start,
                    "end_exclusive": min(end, previous_end),
                    "area_count": max(0, min(end, previous_end) - start),
                    "current_root": root_name,
                    "previous_root": previous_root,
                }
            )
        if end > previous_end:
            previous_end = end
            previous_root = root_name
    return overlaps


def count_labels(roots: list[Path]) -> tuple[dict[str, Counter], pd.DataFrame]:
    counters: dict[str, Counter] = defaultdict(Counter)
    family_class_rows = []
    desired = [
        "primary_class",
        "scenario_family",
        "family",
        "production_proxy",
        "stress_training",
        "synthetic_stress",
        "label_valid_for_gnn",
        "pf_converged",
        "invalid_reason",
        "secondary_area_id",
    ]
    for root in roots:
        labels = read_selected_parquet(root / "labels.parquet", desired)
        if labels.empty:
            continue
        family_col = "scenario_family" if "scenario_family" in labels.columns else "family" if "family" in labels.columns else None
        if "primary_class" in labels.columns:
            counters["primary_class"].update(labels["primary_class"].fillna("<NULL>").astype(str).tolist())
        if family_col:
            counters["scenario_family"].update(labels[family_col].fillna("<NULL>").astype(str).tolist())
        for col in ["production_proxy", "stress_training", "synthetic_stress", "label_valid_for_gnn", "pf_converged"]:
            if col in labels.columns:
                counters[col].update(labels[col].fillna("<NULL>").astype(str).tolist())
        if "invalid_reason" in labels.columns:
            invalid = labels["invalid_reason"].fillna("").astype(str)
            counters["invalid_reason"].update(invalid.tolist())
        if "secondary_area_id" in labels.columns:
            counters["secondary_area_id"].update(labels["secondary_area_id"].fillna("<NULL>").astype(str).tolist())
        if family_col and "primary_class" in labels.columns:
            grouped = (
                labels.assign(
                    scenario_family=labels[family_col].fillna("<NULL>").astype(str),
                    primary_class=labels["primary_class"].fillna("<NULL>").astype(str),
                )
                .groupby(["scenario_family", "primary_class"], dropna=False)
                .size()
                .reset_index(name="label_count")
            )
            grouped["root_name"] = root.name
            family_class_rows.append(grouped)
        del labels
        gc.collect()
    if family_class_rows:
        family_class = pd.concat(family_class_rows, ignore_index=True)
        family_class = family_class.groupby(["scenario_family", "primary_class"], as_index=False)["label_count"].sum()
    else:
        family_class = pd.DataFrame(columns=["scenario_family", "primary_class", "label_count"])
    return counters, family_class


def counter_frame(counter: Counter, key_name: str, total: int | None = None) -> pd.DataFrame:
    rows = [{"value": key, "count": value} for key, value in counter.most_common()]
    df = pd.DataFrame(rows)
    if not df.empty:
        denominator = total if total is not None else int(df["count"].sum())
        df["share"] = df["count"] / denominator if denominator else 0
        df = df.rename(columns={"value": key_name})
    else:
        df = pd.DataFrame(columns=[key_name, "count", "share"])
    return df


def estimate_memory(roots: list[Path], sample_count: int) -> dict[str, Any]:
    samples = roots[:sample_count]
    per_row: dict[str, list[float]] = defaultdict(list)
    sampled_rows: dict[str, int] = defaultdict(int)
    sampled_mem: dict[str, int] = defaultdict(int)
    for root in samples:
        for logical, filename in [
            ("labels", "labels.parquet"),
            ("node_labels", "pf_node_labels.parquet"),
            ("edge_labels", "pf_edge_labels.parquet"),
        ]:
            path = root / filename
            if not path.exists():
                continue
            try:
                df = pd.read_parquet(path)
                rows = len(df)
                mem = int(df.memory_usage(deep=True).sum())
                if rows:
                    per_row[logical].append(mem / rows)
                sampled_rows[logical] += rows
                sampled_mem[logical] += mem
                del df
            except Exception:
                continue
        gc.collect()
    return {
        "sampled_root_count": len(samples),
        "bytes_per_row": {name: (sum(values) / len(values) if values else None) for name, values in per_row.items()},
        "sampled_rows": dict(sampled_rows),
        "sampled_memory_mb": {name: mb(value) for name, value in sampled_mem.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--name-filter",
        default="full6700_b50,recovery39",
        help="Comma/semicolon/pipe-separated root-name tokens. Use '*' for all roots.",
    )
    parser.add_argument("--expected-total-areas", type=int, default=DEFAULT_EXPECTED_TOTAL_AREAS)
    parser.add_argument("--memory-sample-roots", type=int, default=5)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    solver_roots = find_solver_roots(project_root, args.name_filter)
    summaries = [root_summary(project_root, root) for root in solver_roots]
    summary_df = pd.DataFrame([asdict(summary) for summary in summaries])
    summary_df.to_csv(output_dir / "training_ready_root_registry.csv", index=False)

    eligible_df = summary_df[summary_df["status"].eq("eligible")].copy() if not summary_df.empty else pd.DataFrame()
    eligible_roots = [Path(path) for path in eligible_df["root"].tolist()] if not eligible_df.empty else []
    intervals: list[tuple[int, int]] = []
    interval_refs: list[tuple[int, int, str]] = []
    if not eligible_df.empty:
        for row in eligible_df.itertuples(index=False):
            if row.area_offset is None or row.actual_area_count is None:
                continue
            start = int(row.area_offset)
            end = start + int(row.actual_area_count)
            intervals.append((start, end))
            interval_refs.append((start, end, str(row.root_name)))

    missing_ranges = build_missing_ranges(intervals, args.expected_total_areas)
    overlap_ranges = build_overlap_ranges(interval_refs)
    missing_df = pd.DataFrame(missing_ranges)
    overlap_df = pd.DataFrame(overlap_ranges)
    missing_df.to_csv(output_dir / "training_readiness_missing_area_ranges.csv", index=False)
    overlap_df.to_csv(output_dir / "training_readiness_overlap_ranges.csv", index=False)

    counters, family_class = count_labels(eligible_roots)
    total_labels = int(eligible_df["actual_labels"].sum()) if not eligible_df.empty else 0
    total_node_rows = int(eligible_df["node_rows"].sum()) if not eligible_df.empty else 0
    total_edge_rows = int(eligible_df["edge_rows"].sum()) if not eligible_df.empty else 0
    total_per_step_rows = int(eligible_df["per_step_rows"].sum()) if not eligible_df.empty else 0
    total_margin_rows = int(eligible_df["margin_rows"].sum()) if not eligible_df.empty else 0
    total_boundary_rows = int(eligible_df["boundary_rows"].sum()) if not eligible_df.empty else 0

    primary_class_df = counter_frame(counters["primary_class"], "primary_class", total_labels)
    scenario_family_df = counter_frame(counters["scenario_family"], "scenario_family", total_labels)
    invalid_reason_df = counter_frame(counters["invalid_reason"], "invalid_reason", total_labels)
    gnn_valid_df = counter_frame(counters["label_valid_for_gnn"], "label_valid_for_gnn", total_labels)
    pf_converged_df = counter_frame(counters["pf_converged"], "pf_converged", total_labels)
    production_proxy_df = counter_frame(counters["production_proxy"], "production_proxy", total_labels)
    stress_training_df = counter_frame(counters["stress_training"], "stress_training", total_labels)
    synthetic_stress_df = counter_frame(counters["synthetic_stress"], "synthetic_stress", total_labels)

    primary_class_df.to_csv(output_dir / "training_readiness_primary_class_counts.csv", index=False)
    scenario_family_df.to_csv(output_dir / "training_readiness_scenario_family_counts.csv", index=False)
    invalid_reason_df.to_csv(output_dir / "training_readiness_invalid_reason_counts.csv", index=False)
    gnn_valid_df.to_csv(output_dir / "training_readiness_gnn_valid_counts.csv", index=False)
    pf_converged_df.to_csv(output_dir / "training_readiness_pf_converged_counts.csv", index=False)
    production_proxy_df.to_csv(output_dir / "training_readiness_production_proxy_counts.csv", index=False)
    stress_training_df.to_csv(output_dir / "training_readiness_stress_training_counts.csv", index=False)
    synthetic_stress_df.to_csv(output_dir / "training_readiness_synthetic_stress_counts.csv", index=False)
    family_class.to_csv(output_dir / "training_readiness_scenario_family_class_counts.csv", index=False)

    if not eligible_df.empty:
        worker_coverage = (
            eligible_df.groupby("worker_id", dropna=False)
            .agg(
                roots=("root", "count"),
                areas=("actual_area_count", "sum"),
                labels=("actual_labels", "sum"),
                node_rows=("node_rows", "sum"),
                edge_rows=("edge_rows", "sum"),
                first_offset=("area_offset", "min"),
                last_offset=("area_offset", "max"),
            )
            .reset_index()
            .sort_values(["first_offset", "worker_id"], kind="stable")
        )
    else:
        worker_coverage = pd.DataFrame()
    worker_coverage.to_csv(output_dir / "training_readiness_worker_coverage.csv", index=False)

    solver_paths = set(eligible_roots)
    topology_paths = set()
    scenario_paths = set()
    for root in eligible_roots:
        suffix = suffix_from_solver_root(root)
        topo, scenario = sibling_roots(project_root, suffix)
        if topo.exists():
            topology_paths.add(topo)
        if scenario.exists():
            scenario_paths.add(scenario)
    raw_zip_paths = set()
    for folder in [
        project_root / "implementation_root" / "reports" / "hf_downloads" / "raw_zips",
        project_root / "implementation_root" / "reports" / "hf_downloads" / "Manually_downloaded",
    ]:
        if folder.exists():
            raw_zip_paths.update(path for path in folder.rglob("*.zip") if path.is_file())

    size_summary = {
        "eligible_solver_roots_required_files_mb": round(float(eligible_df["size_mb_required"].sum()) if not eligible_df.empty else 0, 3),
        "eligible_solver_roots_all_files_mb": mb(folder_size(solver_paths)),
        "matching_topology_roots_all_files_mb": mb(folder_size(topology_paths)),
        "matching_scenario_roots_all_files_mb": mb(folder_size(scenario_paths)),
        "raw_downloaded_zip_files_mb": mb(folder_size(raw_zip_paths)),
        "raw_zip_count": len(raw_zip_paths),
    }

    memory_estimate = estimate_memory(eligible_roots, args.memory_sample_roots)
    estimated_pandas_mb = {}
    for logical, rows in [
        ("labels", total_labels),
        ("node_labels", total_node_rows),
        ("edge_labels", total_edge_rows),
    ]:
        bpr = memory_estimate["bytes_per_row"].get(logical)
        estimated_pandas_mb[logical] = mb((bpr or 0) * rows)
    memory_estimate["estimated_full_pandas_memory_mb"] = estimated_pandas_mb
    memory_estimate["estimated_full_pandas_memory_mb_total"] = round(sum(estimated_pandas_mb.values()), 3)

    covered_area_ids = set()
    for start, end in intervals:
        covered_area_ids.update(range(max(0, start), min(args.expected_total_areas, end)))
    coverage_summary = {
        "expected_total_areas": args.expected_total_areas,
        "covered_unique_areas": len(covered_area_ids),
        "missing_area_count": max(0, args.expected_total_areas - len(covered_area_ids)),
        "coverage_percent": round((len(covered_area_ids) / args.expected_total_areas * 100) if args.expected_total_areas else 0, 3),
        "eligible_root_count": len(eligible_roots),
        "quarantined_root_count": int(summary_df["status"].eq("quarantined").sum()) if not summary_df.empty else 0,
        "overlap_range_count": len(overlap_ranges),
    }

    qa_summary = {
        "total_labels": total_labels,
        "total_node_rows": total_node_rows,
        "total_edge_rows": total_edge_rows,
        "total_per_step_rows": total_per_step_rows,
        "total_margin_rows": total_margin_rows,
        "total_boundary_rows": total_boundary_rows,
        "gnn_valid_true": int(counters["label_valid_for_gnn"].get("True", 0)),
        "gnn_valid_rate": round((counters["label_valid_for_gnn"].get("True", 0) / total_labels) if total_labels else 0, 6),
        "pf_converged_true": int(counters["pf_converged"].get("True", 0)),
        "pf_converged_rate": round((counters["pf_converged"].get("True", 0) / total_labels) if total_labels else 0, 6),
        "missing_secondary_area_id_rows": int(counters["secondary_area_id"].get("<NULL>", 0)),
        "required_label_count_per_root_ok": bool((eligible_df["actual_labels"] == eligible_df["expected_labels"]).all()) if not eligible_df.empty else False,
        "node_edge_files_present_for_all_eligible": bool(((eligible_df["node_rows"] > 0) & (eligible_df["edge_rows"] > 0)).all()) if not eligible_df.empty else False,
    }

    final_summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "project_root": str(project_root),
        "name_filter": args.name_filter,
        "coverage": coverage_summary,
        "qa": qa_summary,
        "sizes": size_summary,
        "memory_estimate": memory_estimate,
        "top_primary_classes": primary_class_df.head(20).to_dict(orient="records"),
        "top_scenario_families": scenario_family_df.head(40).to_dict(orient="records"),
        "top_invalid_reasons": invalid_reason_df.head(20).to_dict(orient="records"),
        "missing_area_ranges": missing_ranges,
        "overlap_ranges": overlap_ranges[:50],
    }
    (output_dir / "training_readiness_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    report_lines = [
        "# PF Surrogate V2 Training Readiness",
        "",
        f"Generated UTC: `{final_summary['generated_at_utc']}`",
        f"Project root: `{project_root}`",
        f"Root filter: `{args.name_filter}`",
        "",
        "## Coverage",
        "",
        f"- Eligible roots: {coverage_summary['eligible_root_count']}",
        f"- Covered unique areas: {coverage_summary['covered_unique_areas']} / {args.expected_total_areas} ({coverage_summary['coverage_percent']}%)",
        f"- Missing areas: {coverage_summary['missing_area_count']}",
        f"- Quarantined roots: {coverage_summary['quarantined_root_count']}",
        f"- Overlap ranges in eligible roots: {coverage_summary['overlap_range_count']}",
        "",
        "## Rows",
        "",
        f"- Labels: {total_labels:,}",
        f"- Node PF labels: {total_node_rows:,}",
        f"- Edge PF labels: {total_edge_rows:,}",
        f"- Per-step summary rows: {total_per_step_rows:,}",
        f"- Timeseries margin rows: {total_margin_rows:,}",
        f"- Boundary ladder rows: {total_boundary_rows:,}",
        "",
        "## QA",
        "",
        f"- PF converged labels: {qa_summary['pf_converged_true']:,} ({qa_summary['pf_converged_rate']:.2%})",
        f"- GNN-valid labels: {qa_summary['gnn_valid_true']:,} ({qa_summary['gnn_valid_rate']:.2%})",
        f"- Missing secondary_area_id rows: {qa_summary['missing_secondary_area_id_rows']:,}",
        f"- Label count equals area_count x 22 for every eligible root: {qa_summary['required_label_count_per_root_ok']}",
        f"- Node/edge label files present for every eligible root: {qa_summary['node_edge_files_present_for_all_eligible']}",
        "",
        "## Size",
        "",
        f"- Eligible solver required files: {size_summary['eligible_solver_roots_required_files_mb']:,} MB",
        f"- Eligible solver roots, all files: {size_summary['eligible_solver_roots_all_files_mb']:,} MB",
        f"- Matching topology roots, all files: {size_summary['matching_topology_roots_all_files_mb']:,} MB",
        f"- Matching scenario roots, all files: {size_summary['matching_scenario_roots_all_files_mb']:,} MB",
        f"- Raw downloaded ZIPs preserved: {size_summary['raw_downloaded_zip_files_mb']:,} MB across {size_summary['raw_zip_count']} ZIPs",
        "",
        "## RAM Risk",
        "",
        f"- Estimated pandas memory for labels: {estimated_pandas_mb.get('labels', 0):,} MB",
        f"- Estimated pandas memory for node labels: {estimated_pandas_mb.get('node_labels', 0):,} MB",
        f"- Estimated pandas memory for edge labels: {estimated_pandas_mb.get('edge_labels', 0):,} MB",
        f"- Estimated total for labels + node + edge tables only: {memory_estimate['estimated_full_pandas_memory_mb_total']:,} MB",
        "",
        "Notebook 30 should not load every full node/edge table into memory for full training. Use canary limits, area-held-out root batches, or an on-disk graph dataset/DataLoader for the full campaign.",
        "",
        "## Primary Class Counts",
        "",
        primary_class_df.to_markdown(index=False) if not primary_class_df.empty else "_No labels found._",
        "",
        "## Scenario Family Counts",
        "",
        scenario_family_df.to_markdown(index=False) if not scenario_family_df.empty else "_No scenario family column found._",
        "",
        "## Top Invalid Reasons",
        "",
        invalid_reason_df.head(20).to_markdown(index=False) if not invalid_reason_df.empty else "_No invalid reason column found._",
        "",
        "## Missing Area Ranges",
        "",
        missing_df.to_markdown(index=False) if not missing_df.empty else "_No missing ranges within expected area window._",
    ]
    (output_dir / "training_readiness_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(json.dumps(final_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
