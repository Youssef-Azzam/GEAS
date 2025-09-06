"""Phase 0 external raw inventory for the rebuilt implementation root."""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import pandas as pd
import pyarrow.parquet as pq

from src.acquisition.checksums import compute_checksum
from src.logging_setup import get_logger
from src.validation.schema_fingerprint import (
    _extract_column_metadata,
    _hash_columns,
    _read_csv_sample,
    count_csv_rows,
    detect_csv_delimiter,
)

logger = get_logger(__name__)

DEFAULT_NUMBERED_SOURCE_FOLDERS = (
    "1- OptimizePrime",
    "2- SimBench",
    "3- UKPN",
    "5-Dundee",
)
OPTIONAL_NUMBERED_SOURCE_FOLDERS = ("4- ACN-Data-Static-main",)

IGNORED_DIRECTORY_NAMES = {
    ".cache",
    "__pycache__",
    ".git",
    ".ipynb_checkpoints",
}
IGNORED_FILE_PREFIXES = ("~$",)

FORMAT_LABELS = {
    ".csv": "CSV",
    ".geojson": "GEOJSON",
    ".gz": "GZIP",
    ".ipynb": "NOTEBOOK",
    ".json": "JSON",
    ".jsonl": "JSONL",
    ".md": "MARKDOWN",
    ".metadata": "METADATA",
    ".parquet": "PARQUET",
    ".pdf": "PDF",
    ".py": "PYTHON",
    ".txt": "TEXT",
    ".xls": "XLS",
    ".xlsx": "XLSX",
}
SCHEMA_ENABLED_SUFFIXES = {".csv", ".geojson", ".json", ".jsonl", ".parquet", ".xls", ".xlsx"}


@dataclass(frozen=True)
class SourceFolderSpec:
    """External numbered source folder metadata."""

    folder_name: str
    source_system: str
    optional: bool = False


NUMBERED_SOURCE_SPECS: dict[str, SourceFolderSpec] = {
    "1- OptimizePrime": SourceFolderSpec(
        folder_name="1- OptimizePrime",
        source_system="optimise_prime",
    ),
    "2- SimBench": SourceFolderSpec(
        folder_name="2- SimBench",
        source_system="simbench",
    ),
    "3- UKPN": SourceFolderSpec(
        folder_name="3- UKPN",
        source_system="ukpn",
    ),
    "4- ACN-Data-Static-main": SourceFolderSpec(
        folder_name="4- ACN-Data-Static-main",
        source_system="acn",
        optional=True,
    ),
    "5-Dundee": SourceFolderSpec(
        folder_name="5-Dundee",
        source_system="dundee",
    ),
}


def run_external_inventory(
    *,
    raw_root: Path,
    registry_root: Path,
    selected_source_folders: Iterable[str] | None = None,
    include_optional: bool = False,
    compute_checksums_enabled: bool = True,
    sample_rows: int = 1000,
) -> dict[str, Any]:
    """Scan the external raw root and persist registry artifacts under implementation_root."""
    snapshot_started_at = datetime.now(timezone.utc)
    snapshot_id = snapshot_started_at.strftime("%Y%m%dT%H%M%SZ")
    selected_specs = _resolve_source_specs(
        selected_source_folders=selected_source_folders,
        include_optional=include_optional,
    )
    snapshot_dir = registry_root / f"snapshot={snapshot_id}"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting Phase 0 external inventory for %s source folders at %s",
        len(selected_specs),
        raw_root,
    )

    raw_manifest_rows: list[dict[str, Any]] = []
    checksum_rows: list[dict[str, Any]] = []
    schema_rows: list[dict[str, Any]] = []
    migration_audit_rows: list[dict[str, Any]] = []
    logical_family_stats: dict[str, dict[str, Any]] = {}
    ignored_paths: set[str] = set()

    migration_audit_rows.append(
        _build_audit_row(
            audit_id=f"{snapshot_id}-scope",
            audit_type="scope",
            subject_id="phase0_inventory",
            subject_path=str(raw_root),
            action="scan_external_numbered_folders",
            rationale="Phase 0 inventory constrained to configured numbered source folders only.",
            status="active",
            details={
                "selected_source_folders": [spec.folder_name for spec in selected_specs],
                "include_optional": include_optional,
            },
        )
    )
    migration_audit_rows.append(
        _build_audit_row(
            audit_id=f"{snapshot_id}-boundary",
            audit_type="migration_boundary",
            subject_id="current_checkout",
            subject_path=str(registry_root.parent.parent),
            action="document_current_checkout_boundary",
            rationale=(
                "Current checkout contains generated canonical, bridge, scenario, solver, and "
                "dashboard artefacts, but not the authoritative external raw lake."
            ),
            status="active",
            details={"implementation_root": str(registry_root.parent)},
        )
    )

    for spec in selected_specs:
        source_dir = raw_root / spec.folder_name
        if not source_dir.exists():
            status = "optional_missing" if spec.optional else "missing"
            migration_audit_rows.append(
                _build_audit_row(
                    audit_id=f"{snapshot_id}-{_slugify(spec.folder_name)}-missing",
                    audit_type="missing_source_folder",
                    subject_id=spec.source_system,
                    subject_path=str(source_dir),
                    action="verify_source_folder",
                    rationale="Numbered source folder is not present in the configured external raw root.",
                    status=status,
                    details={"optional": spec.optional},
                )
            )
            logger.warning("Skipping missing source folder %s", source_dir)
            continue

        logger.info("Scanning %s", source_dir)
        source_file_count = 0
        for file_path in _iter_source_files(source_dir, ignored_paths):
            source_file_count += 1
            raw_manifest_row, checksum_row, schema_row, family_key = _scan_file(
                file_path=file_path,
                raw_root=raw_root,
                spec=spec,
                snapshot_id=snapshot_id,
                compute_checksums_enabled=compute_checksums_enabled,
                sample_rows=sample_rows,
            )
            raw_manifest_rows.append(raw_manifest_row)
            if checksum_row is not None:
                checksum_rows.append(checksum_row)
            if schema_row is not None:
                schema_rows.append(schema_row)
            _accumulate_logical_family(logical_family_stats, family_key, raw_manifest_row, schema_row)

        migration_audit_rows.append(
            _build_audit_row(
                audit_id=f"{snapshot_id}-{_slugify(spec.folder_name)}-scan",
                audit_type="source_scan",
                subject_id=spec.source_system,
                subject_path=str(source_dir),
                action="scan_source_folder",
                rationale="Source folder scanned read-only for Phase 0 registry generation.",
                status="completed",
                details={"file_count": source_file_count},
            )
        )

    for ignored_rel_path in sorted(ignored_paths):
        migration_audit_rows.append(
            _build_audit_row(
                audit_id=f"{snapshot_id}-ignored-{hashlib.sha1(ignored_rel_path.encode('utf-8')).hexdigest()[:10]}",
                audit_type="ignored_tooling_directory",
                subject_id="ignored_directory",
                subject_path=ignored_rel_path,
                action="skip_tooling_directory",
                rationale="Tooling cache directories are excluded from source inventory scope.",
                status="completed",
                details={"ignored_directory_names": sorted(IGNORED_DIRECTORY_NAMES)},
            )
        )

    checksum_rows = _assign_duplicate_groups(checksum_rows)
    schema_rows = _reclassify_covered_schema_errors(schema_rows)
    logical_family_rows = _finalize_logical_families(logical_family_stats)

    raw_manifest_df = pd.DataFrame(raw_manifest_rows)
    checksum_df = pd.DataFrame(checksum_rows)
    logical_family_df = pd.DataFrame(logical_family_rows)
    schema_df = pd.DataFrame(schema_rows)
    migration_audit_df = pd.DataFrame(migration_audit_rows)

    paths = _write_registry_frames(
        snapshot_dir=snapshot_dir,
        raw_manifest_df=raw_manifest_df,
        checksum_df=checksum_df,
        logical_family_df=logical_family_df,
        schema_df=schema_df,
        migration_audit_df=migration_audit_df,
    )

    snapshot_finished_at = datetime.now(timezone.utc)
    summary = _build_summary(
        snapshot_id=snapshot_id,
        raw_root=raw_root,
        selected_specs=selected_specs,
        raw_manifest_df=raw_manifest_df,
        checksum_df=checksum_df,
        logical_family_df=logical_family_df,
        schema_df=schema_df,
        migration_audit_df=migration_audit_df,
        compute_checksums_enabled=compute_checksums_enabled,
        started_at=snapshot_started_at,
        finished_at=snapshot_finished_at,
        ignored_paths=ignored_paths,
    )

    summary_path = snapshot_dir / "inventory_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    paths["inventory_summary_json"] = summary_path

    latest_path = registry_root / "latest_snapshot.json"
    with open(latest_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "snapshot_id": snapshot_id,
                "snapshot_dir": str(snapshot_dir),
                "inventory_summary_json": str(summary_path),
            },
            handle,
            indent=2,
        )
    paths["latest_snapshot_json"] = latest_path

    logger.info(
        "Phase 0 inventory complete: %s files across %s logical families",
        len(raw_manifest_df),
        len(logical_family_df),
    )
    return {
        "snapshot_id": snapshot_id,
        "summary": summary,
        "paths": paths,
        "counts": {
            "raw_manifest_rows": len(raw_manifest_df),
            "checksum_rows": len(checksum_df),
            "logical_family_rows": len(logical_family_df),
            "schema_rows": len(schema_df),
            "migration_audit_rows": len(migration_audit_df),
        },
    }


def _resolve_source_specs(
    *,
    selected_source_folders: Iterable[str] | None,
    include_optional: bool,
) -> list[SourceFolderSpec]:
    if selected_source_folders is None:
        selected_names = list(DEFAULT_NUMBERED_SOURCE_FOLDERS)
        if include_optional:
            selected_names.extend(OPTIONAL_NUMBERED_SOURCE_FOLDERS)
    else:
        selected_names = []
        for folder_name in selected_source_folders:
            normalized = str(folder_name).strip()
            if normalized and normalized not in selected_names:
                selected_names.append(normalized)

    selected_specs: list[SourceFolderSpec] = []
    for folder_name in selected_names:
        spec = NUMBERED_SOURCE_SPECS.get(folder_name)
        if spec is None:
            raise ValueError(f"Unsupported numbered source folder: {folder_name}")
        if spec.optional and not include_optional and selected_source_folders is None:
            continue
        selected_specs.append(spec)
    return selected_specs


def _iter_source_files(source_dir: Path, ignored_paths: set[str]) -> Iterator[Path]:
    for root, dirnames, filenames in os.walk(source_dir):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for dirname in dirnames:
            if dirname in IGNORED_DIRECTORY_NAMES:
                ignored_paths.add((root_path / dirname).as_posix())
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if filename.startswith(IGNORED_FILE_PREFIXES):
                continue
            yield root_path / filename


def _scan_file(
    *,
    file_path: Path,
    raw_root: Path,
    spec: SourceFolderSpec,
    snapshot_id: str,
    compute_checksums_enabled: bool,
    sample_rows: int,
) -> tuple[dict[str, Any], Optional[dict[str, Any]], Optional[dict[str, Any]], dict[str, Any]]:
    stat_result = file_path.stat()
    rel_from_root = file_path.relative_to(raw_root).as_posix()
    rel_from_source = file_path.relative_to(raw_root / spec.folder_name).as_posix()
    detected_format = FORMAT_LABELS.get(file_path.suffix.lower(), file_path.suffix.lower().replace(".", "").upper() or "UNKNOWN")
    raw_file_id = _build_raw_file_id(rel_from_root, stat_result.st_size, stat_result.st_mtime_ns)
    family_key = _infer_logical_family(spec.source_system, Path(rel_from_source))

    raw_manifest_row = {
        "raw_file_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": spec.source_system,
        "source_folder": spec.folder_name,
        "logical_family_id": family_key["logical_family_id"],
        "logical_family_name": family_key["logical_family_name"],
        "absolute_path": str(file_path),
        "rel_path_from_raw_root": rel_from_root,
        "rel_path_from_source_folder": rel_from_source,
        "file_name": file_path.name,
        "file_ext": file_path.suffix.lower(),
        "detected_format": detected_format,
        "file_size_bytes": int(stat_result.st_size),
        "modified_time_utc": _to_utc_iso(stat_result.st_mtime),
        "access_mode": "external_read_only",
        "partition_keys_json": _json_dumps(family_key["partition_keys"]),
        "partition_values_json": _json_dumps(family_key["partition_values"]),
        "lineage_hints_json": _json_dumps(family_key["lineage_hints"]),
        "is_schema_enabled": file_path.suffix.lower() in SCHEMA_ENABLED_SUFFIXES,
    }

    checksum_row: Optional[dict[str, Any]] = None
    checksum_value = ""
    if compute_checksums_enabled:
        checksum_value = compute_checksum(str(file_path))
        checksum_row = {
            "raw_file_id": raw_file_id,
            "snapshot_id": snapshot_id,
            "hash_algo": "sha256",
            "hash_value": checksum_value,
            "hash_time_utc": _utcnow_iso(),
            "duplicate_group_id": "",
            "file_size_bytes": int(stat_result.st_size),
        }

    schema_row = _fingerprint_file(
        file_path=file_path,
        raw_file_id=raw_file_id,
        snapshot_id=snapshot_id,
        source_system=spec.source_system,
        logical_family_id=family_key["logical_family_id"],
        sample_rows=sample_rows,
        checksum_value=checksum_value,
    )
    return raw_manifest_row, checksum_row, schema_row, family_key


def _fingerprint_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    sample_rows: int,
    checksum_value: str,
) -> Optional[dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if suffix not in SCHEMA_ENABLED_SUFFIXES:
        return {
            "schema_subject_id": raw_file_id,
            "snapshot_id": snapshot_id,
            "source_system": source_system,
            "logical_family_id": logical_family_id,
            "schema_status": "unsupported_format",
            "table_name": file_path.stem,
            "sheet_name": "",
            "detected_format": FORMAT_LABELS.get(suffix, suffix.replace(".", "").upper()),
            "row_count": None,
            "column_count": None,
            "schema_fingerprint": "",
            "columns_json": "[]",
            "parser_used": "",
            "error_message": "",
            "checksum": checksum_value,
        }

    try:
        if suffix == ".csv":
            return _fingerprint_csv_file(
                file_path=file_path,
                raw_file_id=raw_file_id,
                snapshot_id=snapshot_id,
                source_system=source_system,
                logical_family_id=logical_family_id,
                sample_rows=sample_rows,
                checksum_value=checksum_value,
            )
        if suffix == ".parquet":
            return _fingerprint_parquet_file(
                file_path=file_path,
                raw_file_id=raw_file_id,
                snapshot_id=snapshot_id,
                source_system=source_system,
                logical_family_id=logical_family_id,
                checksum_value=checksum_value,
            )
        if suffix == ".geojson":
            return _fingerprint_geojson_file(
                file_path=file_path,
                raw_file_id=raw_file_id,
                snapshot_id=snapshot_id,
                source_system=source_system,
                logical_family_id=logical_family_id,
                checksum_value=checksum_value,
            )
        if suffix in {".xlsx", ".xls"}:
            return _fingerprint_excel_file(
                file_path=file_path,
                raw_file_id=raw_file_id,
                snapshot_id=snapshot_id,
                source_system=source_system,
                logical_family_id=logical_family_id,
                sample_rows=sample_rows,
                checksum_value=checksum_value,
            )
        if suffix == ".json":
            return _fingerprint_json_file(
                file_path=file_path,
                raw_file_id=raw_file_id,
                snapshot_id=snapshot_id,
                source_system=source_system,
                logical_family_id=logical_family_id,
                sample_rows=sample_rows,
                checksum_value=checksum_value,
            )
        if suffix == ".jsonl":
            return _fingerprint_jsonl_file(
                file_path=file_path,
                raw_file_id=raw_file_id,
                snapshot_id=snapshot_id,
                source_system=source_system,
                logical_family_id=logical_family_id,
                sample_rows=sample_rows,
                checksum_value=checksum_value,
            )
    except Exception as exc:  # pragma: no cover - defensive path
        logger.warning("Failed to fingerprint %s: %s", file_path, exc)
        return {
            "schema_subject_id": raw_file_id,
            "snapshot_id": snapshot_id,
            "source_system": source_system,
            "logical_family_id": logical_family_id,
            "schema_status": "fingerprint_error",
            "table_name": file_path.stem,
            "sheet_name": "",
            "detected_format": FORMAT_LABELS.get(suffix, suffix.replace(".", "").upper()),
            "row_count": None,
            "column_count": None,
            "schema_fingerprint": "",
            "columns_json": "[]",
            "parser_used": "",
            "error_message": str(exc),
            "checksum": checksum_value,
        }
    return None


def _fingerprint_csv_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    sample_rows: int,
    checksum_value: str,
) -> dict[str, Any]:
    delimiter = detect_csv_delimiter(file_path)
    sample_df = _read_csv_sample(file_path, delimiter=delimiter, sample_size=sample_rows)
    columns = _extract_column_metadata(sample_df)
    return {
        "schema_subject_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": source_system,
        "logical_family_id": logical_family_id,
        "schema_status": "fingerprinted",
        "table_name": file_path.stem,
        "sheet_name": "",
        "detected_format": "CSV",
        "row_count": int(count_csv_rows(file_path)),
        "column_count": len(sample_df.columns),
        "schema_fingerprint": _hash_columns(columns),
        "columns_json": _json_dumps([column.__dict__ for column in columns]),
        "parser_used": "csv.reader",
        "error_message": "",
        "checksum": checksum_value,
    }


def _fingerprint_parquet_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    checksum_value: str,
) -> dict[str, Any]:
    sample_df = pd.read_parquet(file_path).head(1000)
    columns = _extract_column_metadata(sample_df)
    row_count = pq.ParquetFile(file_path).metadata.num_rows
    return {
        "schema_subject_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": source_system,
        "logical_family_id": logical_family_id,
        "schema_status": "fingerprinted",
        "table_name": file_path.stem,
        "sheet_name": "",
        "detected_format": "PARQUET",
        "row_count": int(row_count),
        "column_count": len(sample_df.columns),
        "schema_fingerprint": _hash_columns(columns),
        "columns_json": _json_dumps([column.__dict__ for column in columns]),
        "parser_used": "pandas.read_parquet",
        "error_message": "",
        "checksum": checksum_value,
    }


def _fingerprint_geojson_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    checksum_value: str,
) -> dict[str, Any]:
    payload = _load_json_payload_with_fallbacks(file_path)
    features = payload.get("features", [])
    records: list[dict[str, Any]] = []
    for feature in features[:1000]:
        properties = dict(feature.get("properties") or {})
        geometry = feature.get("geometry") or {}
        properties["geometry_type"] = geometry.get("type")
        records.append(properties)
    sample_df = pd.DataFrame(records)
    columns = _extract_column_metadata(sample_df)
    return {
        "schema_subject_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": source_system,
        "logical_family_id": logical_family_id,
        "schema_status": "fingerprinted",
        "table_name": file_path.stem,
        "sheet_name": "",
        "detected_format": "GEOJSON",
        "row_count": len(features),
        "column_count": len(sample_df.columns),
        "schema_fingerprint": _hash_columns(columns),
        "columns_json": _json_dumps([column.__dict__ for column in columns]),
        "parser_used": "json+properties",
        "error_message": "",
        "checksum": checksum_value,
    }


def _fingerprint_excel_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    sample_rows: int,
    checksum_value: str,
) -> dict[str, Any]:
    workbook = pd.ExcelFile(file_path, engine="openpyxl")
    primary_sheet_name = workbook.sheet_names[0] if workbook.sheet_names else ""
    sample_df = pd.read_excel(file_path, sheet_name=primary_sheet_name, nrows=sample_rows, engine="openpyxl")
    columns = _extract_column_metadata(sample_df)
    row_count = 0
    for sheet_name in workbook.sheet_names:
        sheet_df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
        if sheet_df.empty and not len(sheet_df.columns):
            continue
        row_count += len(sheet_df)
    return {
        "schema_subject_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": source_system,
        "logical_family_id": logical_family_id,
        "schema_status": "fingerprinted",
        "table_name": file_path.stem,
        "sheet_name": primary_sheet_name,
        "detected_format": FORMAT_LABELS.get(file_path.suffix.lower(), "XLSX"),
        "row_count": row_count,
        "column_count": len(sample_df.columns),
        "schema_fingerprint": _hash_columns(columns),
        "columns_json": _json_dumps([column.__dict__ for column in columns]),
        "parser_used": "pandas.read_excel",
        "error_message": "",
        "checksum": checksum_value,
    }


def _fingerprint_json_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    sample_rows: int,
    checksum_value: str,
) -> dict[str, Any]:
    payload = _load_json_payload_with_fallbacks(file_path)
    sample_df, row_count = _json_payload_to_frame(payload, sample_rows)
    columns = _extract_column_metadata(sample_df)
    return {
        "schema_subject_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": source_system,
        "logical_family_id": logical_family_id,
        "schema_status": "fingerprinted",
        "table_name": file_path.stem,
        "sheet_name": "",
        "detected_format": "JSON",
        "row_count": row_count,
        "column_count": len(sample_df.columns),
        "schema_fingerprint": _hash_columns(columns),
        "columns_json": _json_dumps([column.__dict__ for column in columns]),
        "parser_used": "json.load",
        "error_message": "",
        "checksum": checksum_value,
    }


def _fingerprint_jsonl_file(
    *,
    file_path: Path,
    raw_file_id: str,
    snapshot_id: str,
    source_system: str,
    logical_family_id: str,
    sample_rows: int,
    checksum_value: str,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    row_count = 0
    for line in _iter_text_lines_with_fallbacks(file_path):
        line = line.strip()
        if not line:
            continue
        row_count += 1
        if len(records) < sample_rows:
            records.append(json.loads(line))
    sample_df = pd.DataFrame(records)
    columns = _extract_column_metadata(sample_df)
    return {
        "schema_subject_id": raw_file_id,
        "snapshot_id": snapshot_id,
        "source_system": source_system,
        "logical_family_id": logical_family_id,
        "schema_status": "fingerprinted",
        "table_name": file_path.stem,
        "sheet_name": "",
        "detected_format": "JSONL",
        "row_count": row_count,
        "column_count": len(sample_df.columns),
        "schema_fingerprint": _hash_columns(columns),
        "columns_json": _json_dumps([column.__dict__ for column in columns]),
        "parser_used": "line-delimited-json",
        "error_message": "",
        "checksum": checksum_value,
    }


def _json_payload_to_frame(payload: Any, sample_rows: int) -> tuple[pd.DataFrame, int]:
    if isinstance(payload, dict):
        if "features" in payload and isinstance(payload["features"], list):
            records = []
            for feature in payload["features"][:sample_rows]:
                properties = dict(feature.get("properties") or {})
                geometry = feature.get("geometry") or {}
                properties["geometry_type"] = geometry.get("type")
                records.append(properties)
            return pd.DataFrame(records), len(payload["features"])
        for key, value in payload.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return pd.DataFrame(value[:sample_rows]), len(value)
        return pd.DataFrame([payload]), 1
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            return pd.DataFrame(payload[:sample_rows]), len(payload)
        return pd.DataFrame({"value": payload[:sample_rows]}), len(payload)
    return pd.DataFrame({"value": [payload]}), 1


def _load_json_payload_with_fallbacks(file_path: Path) -> Any:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            with open(file_path, "r", encoding=encoding) as handle:
                return json.load(handle, strict=False)
        except UnicodeDecodeError as exc:
            last_error = exc
        except json.JSONDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError(f"Unable to decode JSON payload from {file_path}")


def _iter_text_lines_with_fallbacks(file_path: Path) -> Iterator[str]:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            with open(file_path, "r", encoding=encoding, errors="replace") as handle:
                lines = handle.readlines()
            for line in lines:
                yield line
            return
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError(f"Unable to decode text lines from {file_path}")


def _reclassify_covered_schema_errors(schema_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not schema_rows:
        return schema_rows

    covered_families = {
        str(row.get("logical_family_id"))
        for row in schema_rows
        if row.get("schema_status") == "fingerprinted"
    }
    for row in schema_rows:
        if row.get("schema_status") == "fingerprint_error" and str(row.get("logical_family_id")) in covered_families:
            row["schema_status"] = "family_variant_unreadable"
    return schema_rows


def _infer_logical_family(source_system: str, rel_from_source: Path) -> dict[str, Any]:
    partition_keys: list[str] = []
    partition_values: dict[str, str] = {}
    lineage_hints: dict[str, str] = {}

    if source_system == "optimise_prime":
        workstream = next((part for part in rel_from_source.parts if re.fullmatch(r"WS\d", part, re.IGNORECASE)), "unknown")
        table_dir = rel_from_source.parts[1] if len(rel_from_source.parts) > 1 and workstream != "unknown" else rel_from_source.parent.name
        family_name = _normalize_optimise_prime_table_name(table_dir or rel_from_source.stem)
        month_partition = _extract_month_partition(rel_from_source.stem)
        if month_partition:
            partition_keys.append("as_of_month")
            partition_values["as_of_month"] = month_partition
        lineage_hints["workstream"] = workstream.upper()
        logical_family_id = ".".join(
            item
            for item in ["optimise_prime", _slugify(workstream), family_name]
            if item
        )
        logical_family_name = f"Optimise Prime {workstream.upper()} {family_name}"
    elif source_system == "simbench":
        dataset_folder = rel_from_source.parts[0] if rel_from_source.parts else "dataset"
        logical_family_id = ".".join(
            [
                "simbench",
                _slugify(dataset_folder),
                _slugify(rel_from_source.stem),
            ]
        )
        logical_family_name = f"SimBench {_slugify(dataset_folder)} {_slugify(rel_from_source.stem)}"
        lineage_hints["dataset_folder"] = dataset_folder
    elif source_system == "ukpn":
        category = rel_from_source.parts[0] if rel_from_source.parts else "ukpn"
        logical_family_id = ".".join(
            [
                "ukpn",
                _slugify(category),
                _slugify(rel_from_source.stem),
            ]
        )
        logical_family_name = f"UKPN {category} {rel_from_source.stem}"
        lineage_hints["category"] = category
    elif source_system == "dundee":
        family_name = _classify_dundee_family(rel_from_source.stem)
        month_partition = _extract_year_month_prefix(rel_from_source.stem)
        if month_partition:
            partition_keys.append("year_month")
            partition_values["year_month"] = month_partition
        logical_family_id = ".".join(["dundee", family_name])
        logical_family_name = f"Dundee {family_name}"
    elif source_system == "acn":
        category = rel_from_source.parts[0] if rel_from_source.parts else "acn"
        logical_family_id = ".".join(
            [
                "acn",
                _slugify(category),
                _slugify(rel_from_source.stem),
            ]
        )
        logical_family_name = f"ACN {category} {rel_from_source.stem}"
        lineage_hints["category"] = category
    else:
        logical_family_id = ".".join([_slugify(source_system), _slugify(rel_from_source.stem)])
        logical_family_name = rel_from_source.stem

    return {
        "logical_family_id": logical_family_id,
        "logical_family_name": logical_family_name,
        "partition_keys": partition_keys,
        "partition_values": partition_values,
        "lineage_hints": lineage_hints,
    }


def _normalize_optimise_prime_table_name(table_dir: str) -> str:
    normalized = re.sub(r"^Table\s+\d+[A-Za-z]*\s*[\-\u2013\u2014]\s*", "", table_dir, flags=re.IGNORECASE)
    normalized = normalized.replace(" ", "_")
    return _slugify(normalized)


def _classify_dundee_family(stem: str) -> str:
    normalized = stem.lower()
    if "uptime" in normalized:
        return "uptime_report"
    if "report" in normalized:
        return "sessions_report"
    if "cps" in normalized and "session" in normalized:
        return "cps_sessions"
    if "session" in normalized:
        return "sessions"
    return _slugify(stem)


def _extract_month_partition(stem: str) -> str:
    match = re.search(r"(20\d{4})$", stem)
    if match:
        return match.group(1)
    return ""


def _extract_year_month_prefix(stem: str) -> str:
    match = re.match(r"(20\d{2}-\d{2})", stem)
    if match:
        return match.group(1)
    return ""


def _accumulate_logical_family(
    logical_family_stats: dict[str, dict[str, Any]],
    family_key: dict[str, Any],
    raw_manifest_row: dict[str, Any],
    schema_row: Optional[dict[str, Any]],
) -> None:
    logical_family_id = family_key["logical_family_id"]
    entry = logical_family_stats.setdefault(
        logical_family_id,
        {
            "logical_family_id": logical_family_id,
            "logical_family_name": family_key["logical_family_name"],
            "source_system": raw_manifest_row["source_system"],
            "source_folder": raw_manifest_row["source_folder"],
            "file_count": 0,
            "total_size_bytes": 0,
            "detected_formats": set(),
            "partition_keys": set(family_key["partition_keys"]),
            "sample_raw_file_ids": [],
            "sample_paths": [],
            "row_count_estimate": 0,
            "lineage_hints": family_key["lineage_hints"],
        },
    )
    entry["file_count"] += 1
    entry["total_size_bytes"] += int(raw_manifest_row["file_size_bytes"])
    entry["detected_formats"].add(raw_manifest_row["detected_format"])
    entry["partition_keys"].update(family_key["partition_keys"])
    if len(entry["sample_raw_file_ids"]) < 5:
        entry["sample_raw_file_ids"].append(raw_manifest_row["raw_file_id"])
    if len(entry["sample_paths"]) < 5:
        entry["sample_paths"].append(raw_manifest_row["rel_path_from_raw_root"])
    if schema_row and schema_row.get("row_count") is not None:
        entry["row_count_estimate"] += int(schema_row["row_count"])


def _finalize_logical_families(logical_family_stats: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    finalized_rows: list[dict[str, Any]] = []
    for logical_family_id in sorted(logical_family_stats):
        entry = logical_family_stats[logical_family_id]
        finalized_rows.append(
            {
                "logical_family_id": entry["logical_family_id"],
                "logical_family_name": entry["logical_family_name"],
                "source_system": entry["source_system"],
                "source_folder": entry["source_folder"],
                "file_count": entry["file_count"],
                "total_size_bytes": entry["total_size_bytes"],
                "detected_formats_json": _json_dumps(sorted(entry["detected_formats"])),
                "partition_keys_json": _json_dumps(sorted(entry["partition_keys"])),
                "sample_raw_file_ids_json": _json_dumps(entry["sample_raw_file_ids"]),
                "sample_paths_json": _json_dumps(entry["sample_paths"]),
                "row_count_estimate": entry["row_count_estimate"],
                "lineage_hints_json": _json_dumps(entry["lineage_hints"]),
            }
        )
    return finalized_rows


def _assign_duplicate_groups(checksum_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not checksum_rows:
        return checksum_rows

    hash_groups: dict[str, list[dict[str, Any]]] = {}
    for row in checksum_rows:
        hash_groups.setdefault(row["hash_value"], []).append(row)

    for hash_value, rows in hash_groups.items():
        if len(rows) < 2:
            continue
        duplicate_group_id = f"dup-{hash_value[:12]}"
        for row in rows:
            row["duplicate_group_id"] = duplicate_group_id
    return checksum_rows


def _write_registry_frames(
    *,
    snapshot_dir: Path,
    raw_manifest_df: pd.DataFrame,
    checksum_df: pd.DataFrame,
    logical_family_df: pd.DataFrame,
    schema_df: pd.DataFrame,
    migration_audit_df: pd.DataFrame,
) -> dict[str, Path]:
    outputs = {
        "raw_manifest": raw_manifest_df,
        "checksum_registry": checksum_df,
        "logical_family_registry": logical_family_df,
        "schema_registry": schema_df,
        "migration_audit": migration_audit_df,
    }
    paths: dict[str, Path] = {}
    for name, frame in outputs.items():
        csv_path = snapshot_dir / f"{name}.csv"
        parquet_path = snapshot_dir / f"{name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{name}_csv"] = csv_path
        paths[f"{name}_parquet"] = parquet_path
    return paths


def _build_summary(
    *,
    snapshot_id: str,
    raw_root: Path,
    selected_specs: list[SourceFolderSpec],
    raw_manifest_df: pd.DataFrame,
    checksum_df: pd.DataFrame,
    logical_family_df: pd.DataFrame,
    schema_df: pd.DataFrame,
    migration_audit_df: pd.DataFrame,
    compute_checksums_enabled: bool,
    started_at: datetime,
    finished_at: datetime,
    ignored_paths: set[str],
) -> dict[str, Any]:
    source_counts = {}
    format_counts = {}
    if not raw_manifest_df.empty:
        source_counts = raw_manifest_df.groupby("source_system").size().sort_index().to_dict()
        format_counts = raw_manifest_df.groupby("detected_format").size().sort_index().to_dict()

    return {
        "snapshot_id": snapshot_id,
        "external_raw_root": str(raw_root),
        "selected_source_folders": [spec.folder_name for spec in selected_specs],
        "source_systems": [spec.source_system for spec in selected_specs],
        "compute_checksums_enabled": compute_checksums_enabled,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "duration_seconds": round((finished_at - started_at).total_seconds(), 2),
        "file_counts": {
            "raw_manifest_rows": len(raw_manifest_df),
            "checksum_rows": len(checksum_df),
            "logical_family_rows": len(logical_family_df),
            "schema_rows": len(schema_df),
            "migration_audit_rows": len(migration_audit_df),
        },
        "counts_by_source": source_counts,
        "counts_by_format": format_counts,
        "total_size_bytes": int(raw_manifest_df["file_size_bytes"].sum()) if not raw_manifest_df.empty else 0,
        "duplicate_group_count": int(
            checksum_df["duplicate_group_id"].astype(str).replace("", pd.NA).dropna().nunique()
        ) if not checksum_df.empty else 0,
        "ignored_tooling_directory_count": len(ignored_paths),
    }


def _build_audit_row(
    *,
    audit_id: str,
    audit_type: str,
    subject_id: str,
    subject_path: str,
    action: str,
    rationale: str,
    status: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "audit_id": audit_id,
        "audit_type": audit_type,
        "subject_id": subject_id,
        "subject_path": subject_path,
        "action": action,
        "rationale": rationale,
        "status": status,
        "details_json": _json_dumps(details),
        "created_at_utc": _utcnow_iso(),
    }


def _build_raw_file_id(rel_from_root: str, size_bytes: int, mtime_ns: int) -> str:
    digest = hashlib.sha1(f"{rel_from_root}|{size_bytes}|{mtime_ns}".encode("utf-8")).hexdigest()
    return f"raw_{digest[:16]}"


def _slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unknown"


def _to_utc_iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
