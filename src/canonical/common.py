"""Common helpers for Phase 2 canonicalization."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class ForeignKeySpec:
    column: str
    target_table: str
    target_column: str


@dataclass
class TableSpec:
    name: str
    family: str
    description: str
    primary_keys: List[str]
    foreign_keys: List[ForeignKeySpec] = field(default_factory=list)
    units: Dict[str, str] = field(default_factory=dict)
    time_columns: List[str] = field(default_factory=list)


@dataclass
class TableStats:
    spec: TableSpec
    row_count: int = 0
    file_count: int = 0
    column_dtypes: Dict[str, str] = field(default_factory=dict)
    null_counts: Dict[str, int] = field(default_factory=dict)
    pk_duplicate_rows: int = 0
    sample_rows: List[Dict[str, Any]] = field(default_factory=list)
    min_timestamps: Dict[str, str] = field(default_factory=dict)
    max_timestamps: Dict[str, str] = field(default_factory=dict)

    def update(self, frame: pd.DataFrame) -> None:
        if frame is None:
            return

        self.row_count += len(frame)
        self.file_count += 1

        for column_name in frame.columns:
            dtype = str(frame[column_name].dtype)
            self.column_dtypes.setdefault(column_name, dtype)
            self.null_counts[column_name] = self.null_counts.get(column_name, 0) + int(frame[column_name].isna().sum())

        if self.spec.primary_keys and all(col in frame.columns for col in self.spec.primary_keys):
            self.pk_duplicate_rows += int(frame.duplicated(subset=self.spec.primary_keys).sum())

        if not self.sample_rows and not frame.empty:
            self.sample_rows = frame.head(2).to_dict(orient="records")

        for column_name in self.spec.time_columns:
            if column_name not in frame.columns:
                continue

            non_null = frame[column_name].dropna()
            if non_null.empty:
                continue

            current_min = str(non_null.min())
            current_max = str(non_null.max())
            existing_min = self.min_timestamps.get(column_name)
            existing_max = self.max_timestamps.get(column_name)

            self.min_timestamps[column_name] = current_min if existing_min is None else min(existing_min, current_min)
            self.max_timestamps[column_name] = current_max if existing_max is None else max(existing_max, current_max)

    def update_arrow(self, table: pa.Table) -> None:
        if table is None:
            return

        self.row_count += table.num_rows
        self.file_count += 1

        for schema_field in table.schema:
            column_name = schema_field.name
            self.column_dtypes.setdefault(column_name, str(schema_field.type))
            null_count = table.column(column_name).null_count
            self.null_counts[column_name] = self.null_counts.get(column_name, 0) + int(null_count)

        if not self.sample_rows and table.num_rows:
            self.sample_rows = table.slice(0, min(2, table.num_rows)).to_pylist()


@dataclass
class TableResult:
    spec: TableSpec
    output_path: str
    stats: TableStats


class CanonicalWriter:
    """Write canonical parquet datasets and accumulate table statistics."""

    def __init__(self, base_path: str | Path):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._part_counters: Dict[str, int] = {}
        self._stats: Dict[str, TableStats] = {}
        self._table_paths: Dict[str, Path] = {}

    def begin_table(self, spec: TableSpec) -> Path:
        table_path = self.base_path / spec.family / spec.name
        if spec.name not in self._stats:
            if table_path.exists():
                shutil.rmtree(table_path)
            table_path.mkdir(parents=True, exist_ok=True)
            self._stats[spec.name] = TableStats(spec=spec)
            self._part_counters[spec.name] = 0
            self._table_paths[spec.name] = table_path
        return table_path

    def append_table(self, spec: TableSpec, frame: pd.DataFrame) -> None:
        table_path = self.begin_table(spec)
        part_index = self._part_counters[spec.name]
        part_path = table_path / f"part-{part_index:05d}.parquet"

        frame.to_parquet(part_path, index=False)
        self._stats[spec.name].update(frame)
        self._part_counters[spec.name] += 1

    def append_arrow_table(self, spec: TableSpec, table: pa.Table) -> None:
        table_path = self.begin_table(spec)
        part_index = self._part_counters[spec.name]
        part_path = table_path / f"part-{part_index:05d}.parquet"

        pq.write_table(table, part_path)
        self._stats[spec.name].update_arrow(table)
        self._part_counters[spec.name] += 1

    def write_table(self, spec: TableSpec, frame: pd.DataFrame) -> None:
        self.begin_table(spec)
        self.append_table(spec, frame)

    def result(self, table_name: str) -> TableResult:
        spec = self._stats[table_name].spec
        return TableResult(
            spec=spec,
            output_path=str(self._table_paths[table_name]),
            stats=self._stats[table_name],
        )

    def results(self) -> List[TableResult]:
        return [self.result(table_name) for table_name in sorted(self._stats)]


def parse_datetime_utc(values: Any) -> Any:
    """Parse timestamp-like values into UTC-aware pandas timestamps."""
    if isinstance(values, pd.Series):
        if pd.api.types.is_numeric_dtype(values):
            return pd.to_datetime(values, unit="ms", utc=True, errors="coerce")
        return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")

    if isinstance(values, (int, float)) and not pd.isna(values):
        return pd.to_datetime(values, unit="ms", utc=True, errors="coerce")
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


def parse_date(values: Any) -> Any:
    parsed = parse_datetime_utc(values)
    if isinstance(parsed, pd.Series):
        return parsed.dt.date
    return parsed.date() if not pd.isna(parsed) else pd.NaT


def coerce_bool(values: Any) -> Any:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }

    if isinstance(values, pd.Series):
        lowered = values.astype("string").str.lower()
        return lowered.map(mapping).astype("boolean")

    if values is None or pd.isna(values):
        return pd.NA
    return mapping.get(str(values).strip().lower(), pd.NA)


def coerce_numeric(values: Any) -> Any:
    return pd.to_numeric(values, errors="coerce")


def parse_percent_number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(match.group(0)) if match else None


def extract_socket_ordinal(value: Any) -> Any:
    match = re.search(r"(\d+)$", str(value or ""))
    return int(match.group(1)) if match else pd.NA


def join_days_of_week(value: Any) -> Any:
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return value


def split_geopoint(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    parts = series.astype("string").str.split(",", n=1, expand=True)
    latitude = pd.to_numeric(parts[0].str.strip(), errors="coerce")
    longitude = pd.to_numeric(parts[1].str.strip(), errors="coerce") if parts.shape[1] > 1 else pd.Series(dtype="float64")
    return latitude, longitude


def latest_by_key(frame: pd.DataFrame, key_column: str, order_columns: List[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    ordered = frame.sort_values(order_columns)
    return ordered.drop_duplicates(subset=[key_column], keep="last").reset_index(drop=True)


def ensure_columns(frame: pd.DataFrame, ordered_columns: List[str]) -> pd.DataFrame:
    result = frame.copy()
    for column_name in ordered_columns:
        if column_name not in result.columns:
            result[column_name] = pd.NA
    return result[ordered_columns]


def stable_positive_int(*values: Any) -> int:
    payload = "|".join("" if value is None else str(value) for value in values)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:15], 16)


def load_json_message(value: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        payload = _decode_json_payload(stripped)
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, list):
            if payload and isinstance(payload[0], dict) and any(
                key in payload[0]
                for key in ("dispatch_power_kw", "dispatch_start_timestamp", "flexibility_unit_uuid")
            ):
                return {"dispatches": payload}
            return {"items": payload}
        return {}
    if pd.isna(value):
        return {}
    payload = _decode_json_payload(str(value))
    return payload if isinstance(payload, dict) else {}


def _decode_json_payload(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        payload, _ = decoder.raw_decode(value)
        return payload


def dtype_to_sql(dtype_name: str) -> str:
    lowered = dtype_name.lower()
    if "datetime" in lowered:
        return "timestamp"
    if lowered in {"bool", "boolean"}:
        return "boolean"
    if "int" in lowered:
        return "bigint"
    if "float" in lowered or "double" in lowered:
        return "double precision"
    return "text"


def dtype_to_dbml(dtype_name: str) -> str:
    lowered = dtype_name.lower()
    if "datetime" in lowered:
        return "timestamp"
    if lowered in {"bool", "boolean"}:
        return "boolean"
    if "int" in lowered:
        return "bigint"
    if "float" in lowered or "double" in lowered:
        return "double"
    return "text"
