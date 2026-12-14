"""Schema fingerprinting and metadata extraction."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional

import pandas as pd
import pyarrow.parquet as pq

from src.acquisition.checksums import compute_checksum
from src.logging_setup import get_logger

logger = get_logger(__name__)


def _set_max_csv_field_size_limit() -> None:
    """Raise the CSV parser field-size limit as high as the platform allows."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


@dataclass
class ColumnMetadata:
    """Metadata for a single column."""

    name: str
    dtype: str
    example_value: str
    canonical_meaning: str = ""
    unit: Optional[str] = None
    null_count: int = 0
    null_percentage: float = 0.0


@dataclass
class SchemaFingerprint:
    """Complete schema fingerprint for a table-like file."""

    table_name: str
    source: str
    version: str
    download_date: str
    columns: List[ColumnMetadata]
    row_count: int
    checksum: str
    schema_fingerprint: str
    file_path: str
    raw_file_path: str
    file_format: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "table_name": self.table_name,
            "source": self.source,
            "version": self.version,
            "download_date": self.download_date,
            "columns": [asdict(col) for col in self.columns],
            "row_count": self.row_count,
            "checksum": self.checksum,
            "schema_fingerprint": self.schema_fingerprint,
            "file_path": self.file_path,
            "raw_file_path": self.raw_file_path,
            "file_format": self.file_format,
        }


def fingerprint_csv(
    file_path: str,
    raw_lake_path: str,
    source: str = "unknown",
    version: str = "1.0",
    download_date: str = "",
) -> Optional[SchemaFingerprint]:
    """Read CSV and extract schema metadata."""
    try:
        path = Path(file_path)
        delimiter = detect_csv_delimiter(path)
        sample_df = _read_csv_sample(path, delimiter=delimiter, sample_size=1000)
        row_count = count_csv_rows(path)

        columns = _extract_column_metadata(sample_df)
        schema_hash = _hash_columns(columns)

        return SchemaFingerprint(
            table_name=path.stem,
            source=source,
            version=version,
            download_date=download_date,
            columns=columns,
            row_count=row_count,
            checksum=compute_checksum(str(path)),
            schema_fingerprint=schema_hash,
            file_path=str(path),
            raw_file_path=path.relative_to(raw_lake_path).as_posix(),
            file_format="CSV",
        )
    except Exception as exc:
        logger.error("Failed to fingerprint CSV %s: %s", file_path, exc)
        return None


def fingerprint_parquet(
    file_path: str,
    raw_lake_path: str,
    source: str = "unknown",
    version: str = "1.0",
    download_date: str = "",
) -> Optional[SchemaFingerprint]:
    """Read Parquet and extract schema metadata."""
    try:
        path = Path(file_path)
        sample_df = pd.read_parquet(path).head(1000)
        row_count = pq.ParquetFile(path).metadata.num_rows
        columns = _extract_column_metadata(sample_df)
        schema_hash = _hash_columns(columns)

        return SchemaFingerprint(
            table_name=path.stem,
            source=source,
            version=version,
            download_date=download_date,
            columns=columns,
            row_count=row_count,
            checksum=compute_checksum(str(path)),
            schema_fingerprint=schema_hash,
            file_path=str(path),
            raw_file_path=path.relative_to(raw_lake_path).as_posix(),
            file_format="PARQUET",
        )
    except Exception as exc:
        logger.error("Failed to fingerprint Parquet %s: %s", file_path, exc)
        return None


def fingerprint_geojson(
    file_path: str,
    raw_lake_path: str,
    source: str = "unknown",
    version: str = "1.0",
    download_date: str = "",
) -> Optional[SchemaFingerprint]:
    """Read GeoJSON and extract feature-property metadata."""
    try:
        path = Path(file_path)
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        features = payload.get("features", [])
        row_count = len(features)
        records: List[dict[str, Any]] = []
        for feature in features[:1000]:
            properties = dict(feature.get("properties") or {})
            geometry = feature.get("geometry") or {}
            properties["geometry_type"] = geometry.get("type")
            records.append(properties)

        sample_df = pd.DataFrame(records)
        columns = _extract_column_metadata(sample_df)
        schema_hash = _hash_columns(columns)

        return SchemaFingerprint(
            table_name=path.stem,
            source=source,
            version=version,
            download_date=download_date,
            columns=columns,
            row_count=row_count,
            checksum=compute_checksum(str(path)),
            schema_fingerprint=schema_hash,
            file_path=str(path),
            raw_file_path=path.relative_to(raw_lake_path).as_posix(),
            file_format="GEOJSON",
        )
    except Exception as exc:
        logger.error("Failed to fingerprint GeoJSON %s: %s", file_path, exc)
        return None


def detect_csv_delimiter(file_path: str | Path) -> str:
    """Detect the most likely delimiter for a CSV file."""
    path = Path(file_path)
    sample = ""
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            with open(path, "r", encoding=encoding, errors="replace") as handle:
                sample = handle.read(4096)
            break
        except UnicodeDecodeError:
            continue

    if not sample:
        return ","

    first_line = sample.splitlines()[0] if sample.splitlines() else sample
    delimiter_counts = {
        ",": first_line.count(","),
        ";": first_line.count(";"),
        "\t": first_line.count("\t"),
        "|": first_line.count("|"),
    }
    best_delimiter = max(delimiter_counts, key=delimiter_counts.get)
    if delimiter_counts[best_delimiter] > 0:
        return best_delimiter

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def count_csv_rows(file_path: str | Path) -> int:
    """Count data rows in a CSV without loading the full file into memory."""
    _set_max_csv_field_size_limit()
    delimiter = detect_csv_delimiter(file_path)
    with open(file_path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        next(reader, None)
        return sum(1 for _ in reader)


def _read_csv_sample(file_path: Path, delimiter: str, sample_size: int) -> pd.DataFrame:
    _set_max_csv_field_size_limit()
    with open(file_path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        header = next(reader, [])
        rows = []
        for row in reader:
            normalized = list(row[: len(header)])
            if len(normalized) < len(header):
                normalized.extend([""] * (len(header) - len(normalized)))
            rows.append(normalized)
            if len(rows) >= sample_size:
                break

    frame = pd.DataFrame(rows, columns=header)
    return frame


def _extract_column_metadata(df: pd.DataFrame) -> List[ColumnMetadata]:
    columns: List[ColumnMetadata] = []

    for column_index, column_name in enumerate(df.columns):
        series = df.iloc[:, column_index]
        non_null_values = series.dropna()
        example_value = str(non_null_values.iloc[0]) if not non_null_values.empty else ""
        null_count = int(series.isna().sum())
        null_percentage = float((null_count / len(df)) * 100) if len(df) else 0.0

        columns.append(
            ColumnMetadata(
                name=str(column_name),
                dtype=str(series.dtype),
                example_value=example_value,
                null_count=null_count,
                null_percentage=round(null_percentage, 2),
            )
        )

    return columns


def _hash_columns(columns: List[ColumnMetadata]) -> str:
    schema_dict = {
        "columns": [
            {
                "name": column.name,
                "dtype": column.dtype,
            }
            for column in columns
        ]
    }
    schema_json = json.dumps(schema_dict, sort_keys=True)
    return hashlib.sha256(schema_json.encode("utf-8")).hexdigest()
