"""Canonical data quality reporting for Phase 2 outputs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.canonical.common import TableResult

REQUIRED_TABLES = {
    "sb_node",
    "sb_line",
    "sb_transformer",
    "op_depot",
    "op_chargepoint",
    "op_vehicle",
    "op_building_load_measurement",
    "op_cp_measurement",
    "ukpn_grid_primary_site",
    "ukpn_secondary_site",
    "ukpn_secondary_transformer",
    "ukpn_ltds_circuit",
    "ukpn_ltds_transformer_2w",
    "ukpn_ltds_transformer_3w",
    "ukpn_ltds_true_peak_demand",
    "ukpn_ltds_fault_level_3ph",
    "ukpn_smart_meter_lv_feeder_hh",
    "ukpn_smart_meter_substation_hh",
    "ukpn_grid_transformer_flow_hh",
}

SPOT_CHECK_TABLES = [
    "sb_node",
    "sb_line",
    "sb_transformer",
    "op_depot",
    "op_chargepoint",
    "op_vehicle",
    "op_building_load_measurement",
    "op_cp_measurement",
    "ukpn_grid_primary_site",
    "ukpn_secondary_site",
    "ukpn_secondary_transformer",
    "ukpn_grid_transformer_flow_hh",
]

FULL_SCAN_ROW_THRESHOLD = 1_000_000
DISTINCT_SCAN_BATCH_SIZE = 250_000


def write_quality_reports(results: List[TableResult], output_root: str | Path) -> Dict[str, Any]:
    root = Path(output_root)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_by_name = {result.spec.name: result for result in results}
    dataset_cache: Dict[str, ds.Dataset] = {}
    table_cache: Dict[tuple[str, tuple[str, ...]], pd.DataFrame] = {}
    distinct_cache: Dict[tuple[str, str], set[str]] = {}
    issues: List[Dict[str, Any]] = []
    table_checks: Dict[str, Dict[str, Any]] = {}

    for table_name in sorted(REQUIRED_TABLES):
        if table_name not in results_by_name:
            issues.append(_issue("critical", table_name, "missing_required_table", "Required canonical table was not written."))

    for result in results:
        table_checks[result.spec.name] = _table_quality_summary(
            result=result,
            results_by_name=results_by_name,
            issues=issues,
            dataset_cache=dataset_cache,
            table_cache=table_cache,
            distinct_cache=distinct_cache,
        )

    prerequisites = {
        table_name: (
            table_name in results_by_name
            and results_by_name[table_name].stats.row_count > 0
        )
        for table_name in [
            "op_depot",
            "op_chargepoint",
            "op_vehicle",
            "ukpn_secondary_site",
            "ukpn_secondary_transformer",
            "sb_node",
            "sb_line",
            "sb_transformer",
        ]
    }

    spot_check_rows = _build_spot_check_rows(results_by_name, dataset_cache, sample_limit=50)
    severity_counts = Counter(issue["severity"] for issue in issues)
    overall_status = "pass" if not severity_counts.get("critical") else "fail"

    report_payload = {
        "overall_status": overall_status,
        "table_count": len(results),
        "issues": issues,
        "issue_summary": dict(severity_counts),
        "tables": table_checks,
        "phase3_prerequisites": prerequisites,
        "spot_check_rows": spot_check_rows,
    }

    md_path = reports_dir / "canonical_data_quality_v1.0.md"
    json_path = reports_dir / "canonical_data_quality_v1.0.json"
    _write_markdown_report(md_path, report_payload)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2, default=str)

    return report_payload


def _table_quality_summary(
    result: TableResult,
    results_by_name: Dict[str, TableResult],
    issues: List[Dict[str, Any]],
    dataset_cache: Dict[str, ds.Dataset],
    table_cache: Dict[tuple[str, tuple[str, ...]], pd.DataFrame],
    distinct_cache: Dict[tuple[str, str], set[str]],
) -> Dict[str, Any]:
    spec = result.spec
    stats = result.stats
    summary: Dict[str, Any] = {
        "family": spec.family,
        "row_count": stats.row_count,
        "file_count": stats.file_count,
        "primary_keys": spec.primary_keys,
        "time_columns": spec.time_columns,
        "output_path": result.output_path,
    }
    full_scan_allowed = stats.row_count <= FULL_SCAN_ROW_THRESHOLD
    summary["full_scan_allowed"] = full_scan_allowed

    if spec.name in REQUIRED_TABLES and stats.row_count == 0:
        issues.append(_issue("critical", spec.name, "empty_required_table", "Required canonical table was written with zero rows."))

    pk_null_rows = 0
    pk_duplicate_rows = 0
    if spec.primary_keys and full_scan_allowed:
        pk_frame = _load_table_columns(result.output_path, spec.primary_keys, dataset_cache, table_cache)
        if not pk_frame.empty:
            pk_null_rows = int(pk_frame[spec.primary_keys].isna().any(axis=1).sum())
            pk_duplicate_rows = int(pk_frame.duplicated(subset=spec.primary_keys).sum())
        if pk_null_rows:
            issues.append(_issue("critical", spec.name, "null_primary_key", f"{pk_null_rows} rows have null values in the primary key."))
        if pk_duplicate_rows:
            issues.append(_issue("critical", spec.name, "duplicate_primary_key", f"{pk_duplicate_rows} rows duplicate the declared primary key."))
    elif spec.primary_keys:
        pk_null_rows = None
        pk_duplicate_rows = stats.pk_duplicate_rows

    summary["pk_null_rows"] = pk_null_rows
    summary["pk_duplicate_rows"] = pk_duplicate_rows

    has_lineage = "raw_source_file" in stats.column_dtypes
    summary["has_lineage_column"] = has_lineage
    summary["lineage_null_rows"] = None
    if not has_lineage:
        issues.append(_issue("critical", spec.name, "missing_lineage", "Table is missing the raw_source_file lineage column."))
    else:
        if full_scan_allowed:
            lineage_frame = _load_table_columns(result.output_path, ["raw_source_file"], dataset_cache, table_cache)
            lineage_null_rows = int(lineage_frame["raw_source_file"].isna().sum()) if not lineage_frame.empty else 0
        else:
            lineage_null_rows = stats.null_counts.get("raw_source_file", 0)
        summary["lineage_null_rows"] = lineage_null_rows
        if lineage_null_rows:
            issues.append(_issue("warning", spec.name, "null_lineage", f"{lineage_null_rows} rows have null raw_source_file lineage values."))

    missing_time_columns = []
    for time_column in spec.time_columns:
        if time_column not in stats.column_dtypes:
            missing_time_columns.append(time_column)
    summary["missing_time_columns"] = missing_time_columns
    for time_column in missing_time_columns:
        issues.append(_issue("warning", spec.name, "missing_time_column", f"Declared time column '{time_column}' was not written."))

    fk_checks = []
    for foreign_key in spec.foreign_keys:
        fk_check = {
            "column": foreign_key.column,
            "target_table": foreign_key.target_table,
            "target_column": foreign_key.target_column,
            "validation_mode": "not_checked",
            "unresolved_rows": None,
            "child_distinct_keys": None,
            "unresolved_keys": None,
            "sample_unresolved_keys": [],
        }
        if foreign_key.column not in stats.column_dtypes:
            issues.append(_issue("warning", spec.name, "missing_foreign_key_column", f"Declared foreign key column '{foreign_key.column}' was not written."))
            fk_checks.append(fk_check)
            continue
        if foreign_key.target_table not in results_by_name:
            issues.append(_issue("critical", spec.name, "missing_foreign_key_target", f"Foreign key target table '{foreign_key.target_table}' is missing."))
            fk_checks.append(fk_check)
            continue
        if not full_scan_allowed:
            child_values = _distinct_non_null_values(result.output_path, foreign_key.column, dataset_cache, distinct_cache)
            parent_result = results_by_name[foreign_key.target_table]
            parent_values = _distinct_non_null_values(parent_result.output_path, foreign_key.target_column, dataset_cache, distinct_cache)
            unresolved_keys = child_values - parent_values

            fk_check["validation_mode"] = "distinct_key_scan"
            fk_check["child_distinct_keys"] = len(child_values)
            fk_check["unresolved_keys"] = len(unresolved_keys)
            fk_check["sample_unresolved_keys"] = sorted(unresolved_keys)[:10]

            if unresolved_keys:
                issues.append(
                    _issue(
                        "critical",
                        spec.name,
                        "unresolved_foreign_key",
                        f"{len(unresolved_keys)} distinct keys in '{foreign_key.column}' do not resolve to {foreign_key.target_table}.{foreign_key.target_column}.",
                    )
                )
            fk_checks.append(fk_check)
            continue

        child_frame = _load_table_columns(result.output_path, [foreign_key.column], dataset_cache, table_cache)
        parent_result = results_by_name[foreign_key.target_table]
        parent_frame = _load_table_columns(parent_result.output_path, [foreign_key.target_column], dataset_cache, table_cache)

        child_values = child_frame[foreign_key.column].dropna().astype("string")
        parent_values = set(parent_frame[foreign_key.target_column].dropna().astype("string").tolist())
        unresolved_rows = int((~child_values.isin(parent_values)).sum()) if len(child_values) else 0
        fk_check["validation_mode"] = "full_row_scan"
        fk_check["unresolved_rows"] = unresolved_rows
        if unresolved_rows:
            issues.append(
                _issue(
                    "critical",
                    spec.name,
                    "unresolved_foreign_key",
                    f"{unresolved_rows} rows in '{foreign_key.column}' do not resolve to {foreign_key.target_table}.{foreign_key.target_column}.",
                )
            )
        fk_checks.append(fk_check)
    summary["foreign_keys"] = fk_checks

    return summary


def _load_table_columns(
    output_path: str,
    columns: Iterable[str],
    dataset_cache: Dict[str, ds.Dataset],
    table_cache: Dict[tuple[str, tuple[str, ...]], pd.DataFrame],
) -> pd.DataFrame:
    sorted_columns = tuple(dict.fromkeys(columns))
    cache_key = (output_path, sorted_columns)
    if cache_key in table_cache:
        return table_cache[cache_key]

    dataset = dataset_cache.get(output_path)
    if dataset is None:
        dataset = ds.dataset(output_path, format="parquet")
        dataset_cache[output_path] = dataset

    present_columns = [column for column in sorted_columns if column in dataset.schema.names]
    if not present_columns:
        frame = pd.DataFrame(columns=list(sorted_columns))
    else:
        frame = dataset.to_table(columns=present_columns).to_pandas()
        for column in sorted_columns:
            if column not in frame.columns:
                frame[column] = pd.NA
        frame = frame[list(sorted_columns)]

    table_cache[cache_key] = frame
    return frame


def _distinct_non_null_values(
    output_path: str,
    column: str,
    dataset_cache: Dict[str, ds.Dataset],
    distinct_cache: Dict[tuple[str, str], set[str]],
) -> set[str]:
    cache_key = (output_path, column)
    if cache_key in distinct_cache:
        return distinct_cache[cache_key]

    dataset = dataset_cache.get(output_path)
    if dataset is None:
        dataset = ds.dataset(output_path, format="parquet")
        dataset_cache[output_path] = dataset

    if column not in dataset.schema.names:
        distinct_cache[cache_key] = set()
        return distinct_cache[cache_key]

    values: set[str] = set()
    scanner = dataset.scanner(columns=[column], batch_size=DISTINCT_SCAN_BATCH_SIZE)
    for batch in scanner.to_batches():
        array = batch.column(0)
        if len(array) == 0 or array.null_count == len(array):
            continue
        unique_values = pc.unique(array).to_pylist()
        values.update(str(value) for value in unique_values if value is not None)

    distinct_cache[cache_key] = values
    return values


def _build_spot_check_rows(
    results_by_name: Dict[str, TableResult],
    dataset_cache: Dict[str, ds.Dataset],
    sample_limit: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    per_table = max(1, sample_limit // max(1, len(SPOT_CHECK_TABLES)))

    for table_name in SPOT_CHECK_TABLES:
        if len(rows) >= sample_limit or table_name not in results_by_name:
            continue
        result = results_by_name[table_name]
        dataset = dataset_cache.get(result.output_path)
        if dataset is None:
            dataset = ds.dataset(result.output_path, format="parquet")
            dataset_cache[result.output_path] = dataset
        head_table = dataset.head(per_table)
        sample_frame = head_table.to_pandas()
        for _, row in sample_frame.iterrows():
            record = row.to_dict()
            record["_table"] = table_name
            rows.append(record)
            if len(rows) >= sample_limit:
                break
    return rows[:sample_limit]


def _issue(severity: str, table: str, code: str, message: str) -> Dict[str, Any]:
    return {
        "severity": severity,
        "table": table,
        "code": code,
        "message": message,
    }


def _write_markdown_report(output_path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        "# Canonical Data Quality Report",
        "",
        f"- Overall Status: `{payload['overall_status']}`",
        f"- Tables Checked: `{payload['table_count']}`",
        f"- Critical Issues: `{payload['issue_summary'].get('critical', 0)}`",
        f"- Warning Issues: `{payload['issue_summary'].get('warning', 0)}`",
        "",
        "## Phase 3 Prerequisites",
        "",
    ]

    for table_name, is_ready in payload["phase3_prerequisites"].items():
        lines.append(f"- `{table_name}`: `{'ready' if is_ready else 'missing_or_empty'}`")

    lines.extend(["", "## Findings", ""])
    if payload["issues"]:
        for issue in payload["issues"]:
            lines.append(
                f"- `{issue['severity']}` `{issue['table']}` `{issue['code']}`: {issue['message']}"
            )
    else:
        lines.append("- No critical or warning issues were detected.")

    lines.extend(["", "## Table Summary", ""])
    for table_name, summary in sorted(payload["tables"].items()):
        lines.extend(
            [
                f"### {table_name}",
                "",
                f"- Family: `{summary['family']}`",
                f"- Rows: `{summary['row_count']}`",
                f"- Files: `{summary['file_count']}`",
                f"- PK Null Rows: `{summary['pk_null_rows']}`",
                f"- PK Duplicate Rows: `{summary['pk_duplicate_rows']}`",
                f"- Has Lineage Column: `{summary['has_lineage_column']}`",
                f"- Lineage Null Rows: `{summary['lineage_null_rows']}`",
                f"- Full Scan Allowed: `{summary['full_scan_allowed']}`",
                f"- Missing Time Columns: `{', '.join(summary['missing_time_columns']) if summary['missing_time_columns'] else 'none'}`",
                "",
            ]
        )
        if summary["foreign_keys"]:
            lines.append("Foreign keys:")
            for foreign_key in summary["foreign_keys"]:
                if foreign_key["validation_mode"] == "distinct_key_scan":
                    unresolved_sample = (
                        f", sample unresolved keys: `{foreign_key['sample_unresolved_keys']}`"
                        if foreign_key["sample_unresolved_keys"]
                        else ""
                    )
                    lines.append(
                        f"- `{foreign_key['column']}` -> `{foreign_key['target_table']}.{foreign_key['target_column']}` unresolved keys: `{foreign_key['unresolved_keys']}` "
                        f"(mode: `{foreign_key['validation_mode']}`, distinct child keys: `{foreign_key['child_distinct_keys']}`){unresolved_sample}"
                    )
                else:
                    lines.append(
                        f"- `{foreign_key['column']}` -> `{foreign_key['target_table']}.{foreign_key['target_column']}` unresolved rows: `{foreign_key['unresolved_rows']}` "
                        f"(mode: `{foreign_key['validation_mode']}`)"
                    )
            lines.append("")

    lines.extend(["## Spot Check Sample", ""])
    if payload["spot_check_rows"]:
        lines.append("Generated deterministic first-row samples across the core source families for human review.")
        lines.append("")
        for sample in payload["spot_check_rows"]:
            table_name = sample.pop("_table")
            lines.append(f"- `{table_name}`: `{sample}`")
    else:
        lines.append("- No sample rows were available.")

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
