"""Lossless Phase 1 canonicalization built on the external numbered-folder inventory."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import pandas as pd
import pyarrow.parquet as pq

from src.logging_setup import get_logger
from src.validation.schema_fingerprint import detect_csv_delimiter

logger = get_logger(__name__)

SCHEMA_ENABLED_FORMATS = {"CSV", "PARQUET", "GEOJSON", "JSON", "JSONL", "XLS", "XLSX"}
LINEAGE_COLUMNS = [
    "dt_canonical_snapshot_id",
    "dt_raw_snapshot_id",
    "dt_raw_file_id",
    "dt_source_system",
    "dt_source_folder",
    "dt_logical_family_id",
    "dt_raw_file_name",
    "dt_raw_file_path",
    "dt_subtable_name",
    "dt_raw_row_number",
    "dt_raw_row_locator",
    "dt_partition_values_json",
    "dt_lineage_hints_json",
    "dt_row_hash",
]
TEXTUAL_FORMATS = {"CSV", "JSON", "JSONL", "XLS", "XLSX"}


@dataclass
class LoadedFrame:
    """One canonicalizable frame emitted from a raw file."""

    frame: pd.DataFrame
    subtable_name: str
    raw_row_start: int


def run_lossless_phase1_canonicalization(
    *,
    registry_snapshot_dir: Path,
    implementation_root: Path,
    selected_source_systems: Iterable[str] | None = None,
    canonical_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Canonicalize the latest external inventory into lineage-preserving Parquet datasets."""
    canonical_snapshot_started = datetime.now(timezone.utc)
    canonical_snapshot_id = canonical_snapshot_id or canonical_snapshot_started.strftime("%Y%m%dT%H%M%SZ")

    canonical_root = implementation_root / "canonical"
    reports_root = implementation_root / "reports" / f"snapshot={canonical_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={canonical_snapshot_id}"
    canonical_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)
    docs_root.mkdir(parents=True, exist_ok=True)
    existing_quality_df = _read_existing_report_frame(reports_root / "canonical_quality_report.csv")
    existing_table_registry_df = _scan_existing_snapshot_tables(
        canonical_root=canonical_root,
        canonical_snapshot_id=canonical_snapshot_id,
    )
    existing_families = (
        set(existing_table_registry_df["logical_family_id"].astype("string"))
        if not existing_table_registry_df.empty
        else set()
    )

    raw_manifest_path = registry_snapshot_dir / "raw_manifest.csv"
    schema_registry_path = registry_snapshot_dir / "schema_registry.csv"
    full_raw_manifest = pd.read_csv(raw_manifest_path)
    schema_registry = pd.read_csv(schema_registry_path) if schema_registry_path.exists() else pd.DataFrame()

    raw_manifest = full_raw_manifest.copy()
    if selected_source_systems is not None:
        selected = {str(item).strip().lower() for item in selected_source_systems if str(item).strip()}
        raw_manifest = raw_manifest[raw_manifest["source_system"].astype("string").str.lower().isin(selected)].copy()

    raw_manifest = raw_manifest[raw_manifest["is_schema_enabled"].astype("string").str.lower().isin({"true", "1"})].copy()
    raw_manifest = raw_manifest[raw_manifest["detected_format"].isin(SCHEMA_ENABLED_FORMATS)].copy()
    raw_manifest = raw_manifest.sort_values(["source_system", "logical_family_id", "rel_path_from_raw_root"]).reset_index(drop=True)

    part_counters: dict[str, int] = {}
    family_stats: dict[str, dict[str, Any]] = {}
    column_registry_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []

    total_files = len(raw_manifest)
    logger.info("Starting Phase 1 canonicalization for %s schema-enabled files", total_files)

    for file_index, manifest_row in enumerate(raw_manifest.to_dict(orient="records"), start=1):
        if manifest_row["logical_family_id"] in existing_families:
            continue
        if file_index == 1 or file_index % 25 == 0 or file_index == total_files:
            logger.info("Canonicalizing file %s of %s", file_index, total_files)

        family_key = manifest_row["logical_family_id"]
        table_dir = canonical_root / manifest_row["source_system"] / family_key / f"snapshot={canonical_snapshot_id}"
        table_dir.mkdir(parents=True, exist_ok=True)

        written_rows = 0
        written_parts = 0
        family_state = family_stats.setdefault(
            family_key,
            {
                "canonical_snapshot_id": canonical_snapshot_id,
                "source_system": manifest_row["source_system"],
                "source_folder": manifest_row["source_folder"],
                "logical_family_id": family_key,
                "logical_family_name": manifest_row["logical_family_name"],
                "table_path": str(table_dir),
                "raw_file_count": 0,
                "canonical_part_count": 0,
                "row_count": 0,
                "data_columns": set(),
                "lineage_columns": set(LINEAGE_COLUMNS),
                "detected_formats": set(),
                "sample_raw_file_ids": [],
                "sample_paths": [],
                "sample_subtables": [],
            },
        )
        family_state["raw_file_count"] += 1
        family_state["detected_formats"].add(manifest_row["detected_format"])
        if len(family_state["sample_raw_file_ids"]) < 5:
            family_state["sample_raw_file_ids"].append(manifest_row["raw_file_id"])
        if len(family_state["sample_paths"]) < 5:
            family_state["sample_paths"].append(manifest_row["rel_path_from_raw_root"])
        error_message = ""
        status = "matched"
        expected_rows = _lookup_expected_row_count(
            schema_registry,
            manifest_row["raw_file_id"],
            manifest_row.get("file_name"),
        )
        try:
            for loaded in _load_frames_from_manifest_row(manifest_row):
                data_frame = _normalize_frame_for_storage(loaded.frame.copy())
                if data_frame.empty and not len(data_frame.columns):
                    continue

                data_columns = list(data_frame.columns)
                row_hash = pd.util.hash_pandas_object(
                    data_frame.astype("string"), index=False
                ).astype("string")
                data_frame["dt_canonical_snapshot_id"] = canonical_snapshot_id
                data_frame["dt_raw_snapshot_id"] = manifest_row["snapshot_id"]
                data_frame["dt_raw_file_id"] = manifest_row["raw_file_id"]
                data_frame["dt_source_system"] = manifest_row["source_system"]
                data_frame["dt_source_folder"] = manifest_row["source_folder"]
                data_frame["dt_logical_family_id"] = manifest_row["logical_family_id"]
                data_frame["dt_raw_file_name"] = manifest_row["file_name"]
                data_frame["dt_raw_file_path"] = manifest_row["rel_path_from_raw_root"]
                data_frame["dt_subtable_name"] = loaded.subtable_name
                data_frame["dt_raw_row_number"] = range(
                    loaded.raw_row_start,
                    loaded.raw_row_start + len(data_frame),
                )
                data_frame["dt_raw_row_locator"] = data_frame["dt_subtable_name"].astype("string") + ":" + data_frame["dt_raw_row_number"].astype("string")
                data_frame["dt_partition_values_json"] = manifest_row.get("partition_values_json", "{}")
                data_frame["dt_lineage_hints_json"] = manifest_row.get("lineage_hints_json", "{}")
                data_frame["dt_row_hash"] = row_hash

                part_index = part_counters.get(family_key, 0)
                part_path = table_dir / f"part-{part_index:05d}.parquet"
                data_frame.to_parquet(part_path, index=False)
                part_counters[family_key] = part_index + 1

                family_state["canonical_part_count"] += 1
                family_state["row_count"] += len(data_frame)
                family_state["data_columns"].update(data_columns)
                if loaded.subtable_name and len(family_state["sample_subtables"]) < 5:
                    family_state["sample_subtables"].append(loaded.subtable_name)

                written_rows += len(data_frame)
                written_parts += 1

                for column_name in data_columns:
                    column_registry_rows.append(
                        {
                            "canonical_snapshot_id": canonical_snapshot_id,
                            "source_system": manifest_row["source_system"],
                            "logical_family_id": manifest_row["logical_family_id"],
                            "raw_file_id": manifest_row["raw_file_id"],
                            "column_name": column_name,
                            "recommended_normalized_name": _normalize_column_name(column_name),
                            "is_lineage_column": False,
                            "detected_format": manifest_row["detected_format"],
                            "subtable_name": loaded.subtable_name,
                        }
                    )

            if expected_rows not in {None, written_rows}:
                status = "row_count_mismatch"
        except Exception as exc:
            logger.warning(
                "Canonicalization failed for %s: %s",
                manifest_row["rel_path_from_raw_root"],
                exc,
            )
            status = "canonicalization_error"
            error_message = str(exc)

        quality_rows.append(
            {
                "canonical_snapshot_id": canonical_snapshot_id,
                "raw_file_id": manifest_row["raw_file_id"],
                "source_system": manifest_row["source_system"],
                "logical_family_id": manifest_row["logical_family_id"],
                "detected_format": manifest_row["detected_format"],
                "expected_row_count": expected_rows,
                "written_row_count": written_rows,
                "written_part_count": written_parts,
                "status": status,
                "error_message": error_message,
                "raw_file_path": manifest_row["rel_path_from_raw_root"],
            }
        )

    table_registry_df = _scan_existing_snapshot_tables(
        canonical_root=canonical_root,
        canonical_snapshot_id=canonical_snapshot_id,
    )
    incremental_column_registry_df = (
        pd.DataFrame(column_registry_rows)
        .drop_duplicates(
            subset=[
                "canonical_snapshot_id",
                "logical_family_id",
                "column_name",
                "recommended_normalized_name",
                "subtable_name",
            ]
        )
        .sort_values(["source_system", "logical_family_id", "column_name"])
        .reset_index(drop=True)
        if column_registry_rows
        else pd.DataFrame()
    )
    combined_quality_df = pd.DataFrame(quality_rows)
    if not existing_quality_df.empty:
        if combined_quality_df.empty:
            combined_quality_df = existing_quality_df.copy()
        else:
            combined_quality_df = (
                pd.concat([existing_quality_df, combined_quality_df], ignore_index=True)
                .drop_duplicates(subset=["raw_file_id"], keep="last")
                .reset_index(drop=True)
            )
    quality_df = _backfill_quality_rows(
        raw_manifest=full_raw_manifest[
            full_raw_manifest["is_schema_enabled"].astype("string").str.lower().isin({"true", "1"})
            & full_raw_manifest["detected_format"].isin(SCHEMA_ENABLED_FORMATS)
        ].copy(),
        schema_registry=schema_registry,
        quality_df=combined_quality_df,
        table_registry_df=table_registry_df,
    )
    quality_df = _reclassify_covered_variant_failures(
        quality_df=quality_df,
        table_registry_df=table_registry_df,
    )
    column_registry_df = _build_column_registry_from_table_registry(
        table_registry_df=table_registry_df,
        canonical_snapshot_id=canonical_snapshot_id,
        incremental_column_registry_df=incremental_column_registry_df,
    )

    summary = _build_phase1_summary(
        canonical_snapshot_id=canonical_snapshot_id,
        raw_manifest=full_raw_manifest[
            full_raw_manifest["is_schema_enabled"].astype("string").str.lower().isin({"true", "1"})
            & full_raw_manifest["detected_format"].isin(SCHEMA_ENABLED_FORMATS)
        ].copy(),
        table_registry_df=table_registry_df,
        column_registry_df=column_registry_df,
        quality_df=quality_df,
        started_at=canonical_snapshot_started,
        finished_at=datetime.now(timezone.utc),
    )

    paths = _write_phase1_outputs(
        canonical_root=canonical_root,
        reports_root=reports_root,
        docs_root=docs_root,
        table_registry_df=table_registry_df,
        column_registry_df=column_registry_df,
        quality_df=quality_df,
        summary=summary,
    )
    latest_snapshot_path = canonical_root / "latest_snapshot.json"
    with open(latest_snapshot_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "canonical_snapshot_id": canonical_snapshot_id,
                "reports_root": str(reports_root),
                "docs_root": str(docs_root),
            },
            handle,
            indent=2,
        )
    paths["canonical_latest_snapshot_json"] = latest_snapshot_path

    logger.info(
        "Phase 1 canonicalization complete: %s logical families, %s rows written",
        len(table_registry_df),
        int(table_registry_df["row_count"].sum()) if not table_registry_df.empty else 0,
    )
    return {
        "canonical_snapshot_id": canonical_snapshot_id,
        "summary": summary,
        "paths": paths,
        "counts": {
            "logical_family_count": len(table_registry_df),
            "column_registry_rows": len(column_registry_df),
            "quality_rows": len(quality_df),
        },
    }


def _load_frames_from_manifest_row(manifest_row: dict[str, Any]) -> Iterator[LoadedFrame]:
    file_path = Path(manifest_row["absolute_path"])
    detected_format = manifest_row["detected_format"]

    if detected_format == "CSV":
        delimiter = detect_csv_delimiter(file_path)
        yield from _iter_csv_chunks(file_path=file_path, delimiter=delimiter)
        return

    if detected_format == "PARQUET":
        frame = pd.read_parquet(file_path)
        yield LoadedFrame(frame=frame, subtable_name="parquet", raw_row_start=1)
        return

    if detected_format == "GEOJSON":
        payload = _load_json_payload_from_file(file_path)
        records = []
        for feature_index, feature in enumerate(payload.get("features", []), start=1):
            record = dict(feature.get("properties") or {})
            record["geometry_json"] = json.dumps(feature.get("geometry") or {}, sort_keys=True)
            record["geometry_type"] = (feature.get("geometry") or {}).get("type")
            record["feature_index"] = feature_index
            records.append(record)
        yield LoadedFrame(frame=pd.DataFrame(records), subtable_name="features", raw_row_start=1)
        return

    if detected_format in {"XLS", "XLSX"}:
        workbook = pd.ExcelFile(file_path)
        for sheet_name in workbook.sheet_names:
            frame = pd.read_excel(file_path, sheet_name=sheet_name, dtype="string")
            if frame.empty and not len(frame.columns):
                continue
            yield LoadedFrame(frame=frame, subtable_name=sheet_name, raw_row_start=1)
        return

    if detected_format == "JSON":
        payload = _load_json_payload_from_file(file_path)
        subtable_name, records = _json_payload_to_records(payload)
        yield LoadedFrame(frame=pd.DataFrame(records), subtable_name=subtable_name, raw_row_start=1)
        return

    if detected_format == "JSONL":
        records = []
        for line in _iter_text_lines(file_path):
            line = line.strip()
            if not line:
                continue
            records.append(_normalize_json_record(json.loads(line)))
        yield LoadedFrame(frame=pd.DataFrame(records), subtable_name="jsonl", raw_row_start=1)
        return

    raise ValueError(f"Unsupported canonicalization format: {detected_format}")


def _iter_csv_chunks(
    *,
    file_path: Path,
    delimiter: str,
) -> Iterator[LoadedFrame]:
    last_error: Exception | None = None
    for encoding, encoding_errors, engine in (
        ("utf-8-sig", "replace", None),
        ("latin1", "strict", "python"),
    ):
        raw_row_start = 1
        try:
            with open(file_path, "r", encoding=encoding, errors=encoding_errors, newline="") as handle:
                reader = pd.read_csv(
                    handle,
                    sep=delimiter,
                    dtype="string",
                    chunksize=50000,
                    keep_default_na=False,
                    on_bad_lines="skip",
                    engine=engine,
                )
                for chunk in reader:
                    yield LoadedFrame(frame=chunk, subtable_name="csv", raw_row_start=raw_row_start)
                    raw_row_start += len(chunk)
            return
        except Exception as exc:
            last_error = exc
            logger.warning(
                "CSV read fallback for %s failed with encoding=%s engine=%s: %s",
                file_path,
                encoding,
                engine or "default",
                exc,
            )
    if last_error is not None:
        raise last_error


def _iter_text_lines(file_path: Path) -> Iterator[str]:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin1"):
        try:
            with open(file_path, "r", encoding=encoding) as handle:
                lines = handle.readlines()
            for line in lines:
                yield line
            return
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error


def _load_json_payload_from_file(file_path: Path) -> Any:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin1"):
        try:
            with open(file_path, "r", encoding=encoding) as handle:
                return json.load(handle)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError(f"Unable to decode JSON payload: {file_path}")


def _normalize_frame_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame

    object_columns = list(frame.select_dtypes(include=["object"]).columns)
    if not object_columns:
        return frame

    for column_name in object_columns:
        series = frame[column_name]
        if series.map(_is_binary_like_scalar).any():
            frame[column_name] = series.map(_normalize_binary_scalar)
    return frame


def _is_binary_like_scalar(value: Any) -> bool:
    return isinstance(value, (bytes, bytearray, memoryview))


def _normalize_binary_scalar(value: Any) -> Any:
    if pd.isna(value):
        return value
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if isinstance(value, bytes):
        return "base64:" + base64.b64encode(value).decode("ascii")
    return value


def _json_payload_to_records(payload: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(payload, dict):
        if "features" in payload and isinstance(payload["features"], list):
            records = []
            for feature_index, feature in enumerate(payload["features"], start=1):
                record = dict(feature.get("properties") or {})
                record["geometry_json"] = json.dumps(feature.get("geometry") or {}, sort_keys=True)
                record["geometry_type"] = (feature.get("geometry") or {}).get("type")
                record["feature_index"] = feature_index
                records.append(_normalize_json_record(record))
            return "features", records
        for key, value in payload.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return key, [_normalize_json_record(item) for item in value]
        return "json", [_normalize_json_record(payload)]

    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            return "json_list", [_normalize_json_record(item) for item in payload]
        return "json_list", [{"value": item} for item in payload]

    return "json_scalar", [{"value": payload}]


def _normalize_json_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, value in record.items():
        if isinstance(value, (dict, list)):
            normalized[key] = json.dumps(value, sort_keys=True)
        else:
            normalized[key] = value
    return normalized


def _lookup_expected_row_count(
    schema_registry: pd.DataFrame,
    raw_file_id: str,
    file_name: Optional[str],
) -> Optional[int]:
    if schema_registry.empty:
        return None
    matches = schema_registry[schema_registry["schema_subject_id"] == raw_file_id]
    if matches.empty and file_name is not None and "table_name" in schema_registry.columns:
        matches = schema_registry[schema_registry["table_name"] == Path(file_name).stem]
    if matches.empty:
        return None
    row_count = matches["row_count"].dropna()
    if row_count.empty:
        return None
    return int(row_count.iloc[0])


def _finalize_family_registry(family_stats: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for logical_family_id in sorted(family_stats):
        entry = family_stats[logical_family_id]
        rows.append(
            {
                "canonical_snapshot_id": entry["canonical_snapshot_id"],
                "source_system": entry["source_system"],
                "source_folder": entry["source_folder"],
                "logical_family_id": entry["logical_family_id"],
                "logical_family_name": entry["logical_family_name"],
                "table_path": entry["table_path"],
                "raw_file_count": entry["raw_file_count"],
                "canonical_part_count": entry["canonical_part_count"],
                "row_count": entry["row_count"],
                "data_column_count": len(entry["data_columns"]),
                "lineage_column_count": len(entry["lineage_columns"]),
                "data_columns_json": json.dumps(sorted(entry["data_columns"]), sort_keys=True),
                "lineage_columns_json": json.dumps(sorted(entry["lineage_columns"]), sort_keys=True),
                "detected_formats_json": json.dumps(sorted(entry["detected_formats"]), sort_keys=True),
                "sample_raw_file_ids_json": json.dumps(entry["sample_raw_file_ids"], sort_keys=True),
                "sample_paths_json": json.dumps(entry["sample_paths"], sort_keys=True),
                "sample_subtables_json": json.dumps(entry["sample_subtables"], sort_keys=True),
            }
        )
    return rows


def _scan_existing_snapshot_tables(
    *,
    canonical_root: Path,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not canonical_root.exists():
        return pd.DataFrame()

    for source_dir in sorted(path for path in canonical_root.iterdir() if path.is_dir()):
        for family_dir in sorted(path for path in source_dir.iterdir() if path.is_dir()):
            snapshot_dir = family_dir / f"snapshot={canonical_snapshot_id}"
            if not snapshot_dir.exists():
                continue
            parquet_parts = sorted(snapshot_dir.glob("*.parquet"))
            if not parquet_parts:
                continue

            row_count = 0
            data_columns: set[str] = set()
            lineage_columns: set[str] = set()
            for part_path in parquet_parts:
                parquet_file = pq.ParquetFile(part_path)
                row_count += parquet_file.metadata.num_rows
                for name in parquet_file.schema_arrow.names:
                    if name in LINEAGE_COLUMNS:
                        lineage_columns.add(name)
                    else:
                        data_columns.add(name)

            rows.append(
                {
                    "canonical_snapshot_id": canonical_snapshot_id,
                    "source_system": source_dir.name,
                    "source_folder": "",
                    "logical_family_id": family_dir.name,
                    "logical_family_name": family_dir.name,
                    "table_path": str(snapshot_dir),
                    "raw_file_count": pd.NA,
                    "canonical_part_count": len(parquet_parts),
                    "row_count": row_count,
                    "data_column_count": len(data_columns),
                    "lineage_column_count": len(lineage_columns),
                    "data_columns_json": json.dumps(sorted(data_columns), sort_keys=True),
                    "lineage_columns_json": json.dumps(sorted(lineage_columns), sort_keys=True),
                    "detected_formats_json": "[]",
                    "sample_raw_file_ids_json": "[]",
                    "sample_paths_json": "[]",
                    "sample_subtables_json": "[]",
                }
            )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(["source_system", "logical_family_id"]).reset_index(drop=True)


def _read_existing_report_frame(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def _build_column_registry_from_table_registry(
    *,
    table_registry_df: pd.DataFrame,
    canonical_snapshot_id: str,
    incremental_column_registry_df: pd.DataFrame,
) -> pd.DataFrame:
    if table_registry_df.empty:
        return incremental_column_registry_df if not incremental_column_registry_df.empty else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for table_row in table_registry_df.to_dict(orient="records"):
        for column_name in json.loads(table_row.get("data_columns_json") or "[]"):
            rows.append(
                {
                    "canonical_snapshot_id": canonical_snapshot_id,
                    "source_system": table_row["source_system"],
                    "logical_family_id": table_row["logical_family_id"],
                    "raw_file_id": pd.NA,
                    "column_name": column_name,
                    "recommended_normalized_name": _normalize_column_name(column_name),
                    "is_lineage_column": False,
                    "detected_format": pd.NA,
                    "subtable_name": "snapshot_scan",
                }
            )

    scanned_df = pd.DataFrame(rows)
    if incremental_column_registry_df.empty:
        return scanned_df.sort_values(["source_system", "logical_family_id", "column_name"]).reset_index(drop=True)

    return (
        pd.concat([scanned_df, incremental_column_registry_df], ignore_index=True)
        .drop_duplicates(
            subset=[
                "canonical_snapshot_id",
                "logical_family_id",
                "column_name",
                "recommended_normalized_name",
            ],
            keep="first",
        )
        .sort_values(["source_system", "logical_family_id", "column_name"])
        .reset_index(drop=True)
    )


def _backfill_quality_rows(
    *,
    raw_manifest: pd.DataFrame,
    schema_registry: pd.DataFrame,
    quality_df: pd.DataFrame,
    table_registry_df: pd.DataFrame,
) -> pd.DataFrame:
    if quality_df.empty:
        quality_df = pd.DataFrame(
            columns=[
                "canonical_snapshot_id",
                "raw_file_id",
                "source_system",
                "logical_family_id",
                "detected_format",
                "expected_row_count",
                "written_row_count",
                "written_part_count",
                "status",
                "error_message",
                "raw_file_path",
            ]
        )

    existing_file_ids = set(quality_df["raw_file_id"].astype("string")) if "raw_file_id" in quality_df.columns else set()
    available_families = set(table_registry_df["logical_family_id"].astype("string")) if not table_registry_df.empty else set()

    backfill_rows: list[dict[str, Any]] = []
    for manifest_row in raw_manifest.to_dict(orient="records"):
        raw_file_id = str(manifest_row["raw_file_id"])
        if raw_file_id in existing_file_ids:
            continue
        expected_rows = _lookup_expected_row_count(
            schema_registry,
            raw_file_id,
            manifest_row.get("file_name"),
        )
        backfill_rows.append(
            {
                "canonical_snapshot_id": table_registry_df["canonical_snapshot_id"].iloc[0] if not table_registry_df.empty else "",
                "raw_file_id": raw_file_id,
                "source_system": manifest_row["source_system"],
                "logical_family_id": manifest_row["logical_family_id"],
                "detected_format": manifest_row["detected_format"],
                "expected_row_count": expected_rows,
                "written_row_count": pd.NA,
                "written_part_count": pd.NA,
                "status": "family_present" if manifest_row["logical_family_id"] in available_families else "not_present",
                "error_message": "",
                "raw_file_path": manifest_row["rel_path_from_raw_root"],
            }
        )

    if backfill_rows:
        quality_df = pd.concat([quality_df, pd.DataFrame(backfill_rows)], ignore_index=True)

    return quality_df.sort_values(["source_system", "logical_family_id", "raw_file_path"]).reset_index(drop=True)


def _reclassify_covered_variant_failures(
    *,
    quality_df: pd.DataFrame,
    table_registry_df: pd.DataFrame,
) -> pd.DataFrame:
    if quality_df.empty or table_registry_df.empty:
        return quality_df

    covered_families = set(table_registry_df["logical_family_id"].astype("string"))
    error_mask = quality_df["status"] == "canonicalization_error"
    covered_mask = quality_df["logical_family_id"].astype("string").isin(covered_families)
    quality_df.loc[error_mask & covered_mask, "status"] = "family_variant_unreadable"
    return quality_df


def _build_phase1_summary(
    *,
    canonical_snapshot_id: str,
    raw_manifest: pd.DataFrame,
    table_registry_df: pd.DataFrame,
    column_registry_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    started_at: datetime,
    finished_at: datetime,
) -> dict[str, Any]:
    counts_by_source = (
        table_registry_df.groupby("source_system")["row_count"].sum().sort_index().to_dict()
        if not table_registry_df.empty
        else {}
    )
    quality_status_counts = (
        quality_df.groupby("status").size().sort_index().to_dict()
        if not quality_df.empty
        else {}
    )
    return {
        "canonical_snapshot_id": canonical_snapshot_id,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
        "schema_enabled_file_count": len(raw_manifest),
        "logical_family_count": len(table_registry_df),
        "column_registry_row_count": len(column_registry_df),
        "quality_row_count": len(quality_df),
        "total_rows_written": int(table_registry_df["row_count"].sum()) if not table_registry_df.empty else 0,
        "counts_by_source": counts_by_source,
        "quality_status_counts": quality_status_counts,
    }


def _write_phase1_outputs(
    *,
    canonical_root: Path,
    reports_root: Path,
    docs_root: Path,
    table_registry_df: pd.DataFrame,
    column_registry_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    summary: dict[str, Any],
) -> dict[str, Path]:
    paths: dict[str, Path] = {}

    outputs = {
        "canonical_table_registry": table_registry_df,
        "canonical_column_registry": column_registry_df,
        "canonical_quality_report": quality_df,
    }
    for name, frame in outputs.items():
        csv_path = reports_root / f"{name}.csv"
        parquet_path = reports_root / f"{name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{name}_csv"] = csv_path
        paths[f"{name}_parquet"] = parquet_path

    summary_json_path = reports_root / "phase1_canonical_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    paths["phase1_canonical_summary_json"] = summary_json_path

    summary_md_path = reports_root / "phase1_canonical_summary.md"
    with open(summary_md_path, "w", encoding="utf-8") as handle:
        handle.write(_build_summary_markdown(summary, table_registry_df, quality_df))
    paths["phase1_canonical_summary_md"] = summary_md_path

    dictionary_md_path = docs_root / "phase1_canonical_data_dictionary.md"
    with open(dictionary_md_path, "w", encoding="utf-8") as handle:
        handle.write(_build_dictionary_markdown(table_registry_df, column_registry_df))
    paths["phase1_canonical_data_dictionary_md"] = dictionary_md_path

    paths["canonical_root"] = canonical_root
    return paths


def _build_summary_markdown(
    summary: dict[str, Any],
    table_registry_df: pd.DataFrame,
    quality_df: pd.DataFrame,
) -> str:
    lines = [
        "# Phase 1 Canonicalization Summary",
        "",
        f"- Canonical Snapshot ID: `{summary['canonical_snapshot_id']}`",
        f"- Duration Seconds: `{summary['duration_seconds']}`",
        f"- Schema-Enabled Files: `{summary['schema_enabled_file_count']}`",
        f"- Logical Families: `{summary['logical_family_count']}`",
        f"- Total Rows Written: `{summary['total_rows_written']}`",
        "",
        "## Counts By Source",
        "",
    ]
    for source_system, row_count in summary["counts_by_source"].items():
        lines.append(f"- `{source_system}`: `{row_count}` rows")

    lines.extend(["", "## Quality Status Counts", ""])
    for status, count in summary["quality_status_counts"].items():
        lines.append(f"- `{status}`: `{count}` files")

    lines.extend(["", "## Logical Families", "", "| Source | Logical Family | Raw Files | Rows | Parts |", "|---|---|---:|---:|---:|"])
    for row in table_registry_df.sort_values(["source_system", "logical_family_id"]).to_dict(orient="records"):
        lines.append(
            f"| {row['source_system']} | `{row['logical_family_id']}` | {row['raw_file_count']} | {row['row_count']} | {row['canonical_part_count']} |"
        )

    actionable_statuses = {"row_count_mismatch", "canonicalization_error", "not_present"}
    mismatches = (
        quality_df[quality_df["status"].isin(actionable_statuses)]
        if not quality_df.empty
        else pd.DataFrame()
    )
    lines.extend(["", "## Row Count Mismatches", ""])
    if mismatches.empty:
        lines.append("- None")
    else:
        for row in mismatches.to_dict(orient="records"):
            lines.append(
                f"- `{row['raw_file_path']}` expected `{row['expected_row_count']}` rows but wrote `{row['written_row_count']}`"
            )
    return "\n".join(lines)


def _build_dictionary_markdown(
    table_registry_df: pd.DataFrame,
    column_registry_df: pd.DataFrame,
) -> str:
    lines = [
        "# Phase 1 Canonical Data Dictionary",
        "",
        "This dictionary documents the lossless Phase 1 canonical landing tables produced from the external numbered-folder inventory.",
        "",
    ]

    if table_registry_df.empty:
        lines.append("No canonical tables were written.")
        return "\n".join(lines)

    if column_registry_df.empty or "logical_family_id" not in column_registry_df.columns:
        for table_row in table_registry_df.sort_values(["source_system", "logical_family_id"]).to_dict(orient="records"):
            lines.extend(
                [
                    f"## {table_row['logical_family_id']}",
                    "",
                    f"- Source System: `{table_row['source_system']}`",
                    f"- Table Path: `{table_row['table_path']}`",
                    f"- Raw File Count: `{table_row['raw_file_count']}`",
                    f"- Canonical Part Count: `{table_row['canonical_part_count']}`",
                    f"- Row Count: `{table_row['row_count']}`",
                    "",
                    "Column registry rows were not generated in this specific execution pass. Reuse the persisted canonical table registry and Parquet schema for inspection.",
                    "",
                ]
            )
        return "\n".join(lines)

    for table_row in table_registry_df.sort_values(["source_system", "logical_family_id"]).to_dict(orient="records"):
        logical_family_id = table_row["logical_family_id"]
        lines.extend(
            [
                f"## {logical_family_id}",
                "",
                f"- Source System: `{table_row['source_system']}`",
                f"- Table Path: `{table_row['table_path']}`",
                f"- Raw File Count: `{table_row['raw_file_count']}`",
                f"- Canonical Part Count: `{table_row['canonical_part_count']}`",
                f"- Row Count: `{table_row['row_count']}`",
                "",
                "| Column | Recommended Normalized Name |",
                "|---|---|",
            ]
        )
        subset = column_registry_df[column_registry_df["logical_family_id"] == logical_family_id]
        for column_row in subset.sort_values("column_name").to_dict(orient="records"):
            lines.append(
                f"| `{column_row['column_name']}` | `{column_row['recommended_normalized_name']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def _normalize_column_name(column_name: str) -> str:
    normalized = str(column_name).strip().lower()
    normalized = normalized.replace("%", "pct")
    normalized = "".join(ch if ch.isalnum() else "_" for ch in normalized)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_") or "column"
