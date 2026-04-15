"""Manifest builder and raw-lake scanner."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pyarrow.parquet as pq

from src.acquisition.checksums import compute_checksum
from src.logging_setup import get_logger

logger = get_logger(__name__)

SUPPORTED_FILE_FORMATS = {
    ".csv": "CSV",
    ".parquet": "PARQUET",
    ".geojson": "GEOJSON",
}

PROVENANCE_URLS = {
    "simbench": "https://simbench.de/",
    "optimise_prime": "UKPN trial partnership",
    "ukpn": "https://ukpowernetworks.opendatasoft.com/",
}

ACCESS_METHODS = {
    "simbench": "project_snapshot_copy",
    "optimise_prime": "project_snapshot_copy",
    "ukpn": "project_snapshot_copy",
}


@dataclass
class ManifestEntry:
    """Single entry in the raw data manifest."""

    source_family: str
    dataset_name: str
    file_name: str
    download_date: str
    file_format: str
    checksum: str
    row_count: int = 0
    schema_fingerprint: str = ""
    access_method: str = "project_snapshot_copy"
    status: str = "acquired"
    provenance_url: str = ""
    file_size_bytes: int = 0
    raw_file_path: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for CSV writing."""
        return asdict(self)


def schema_lookup_from_registry(registry: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Build a lookup keyed by raw relative file path."""
    lookup: Dict[str, Dict[str, Any]] = {}

    for table in registry.get("tables", []):
        raw_file_path = (table.get("raw_file_path") or "").replace("\\", "/")
        if raw_file_path:
            lookup[raw_file_path] = table

    return lookup


def scan_raw_lake(
    raw_lake_path: str | Path,
    snapshot_date: str,
    schema_registry: Optional[Dict[str, Any]] = None,
) -> List[ManifestEntry]:
    """Scan the raw lake and generate manifest entries from measured state."""
    raw_path = Path(raw_lake_path)
    schema_lookup = schema_lookup_from_registry(schema_registry or {})

    if not raw_path.exists():
        logger.warning("Raw lake path not found: %s", raw_path)
        return []

    entries_by_path: Dict[str, ManifestEntry] = {}

    for file_path in sorted(_iter_supported_files(raw_path)):
        relative_path = file_path.relative_to(raw_path).as_posix()
        schema_meta = schema_lookup.get(relative_path, {})

        try:
            source_family, dataset_name = _infer_source_metadata(relative_path)
            entry = ManifestEntry(
                source_family=source_family,
                dataset_name=dataset_name,
                file_name=file_path.name,
                download_date=snapshot_date,
                file_format=SUPPORTED_FILE_FORMATS[file_path.suffix.lower()],
                checksum=compute_checksum(str(file_path)),
                row_count=_count_rows(file_path, schema_meta),
                schema_fingerprint=str(schema_meta.get("schema_fingerprint", "")),
                access_method=ACCESS_METHODS.get(source_family, "project_snapshot_copy"),
                status="validated",
                provenance_url=PROVENANCE_URLS.get(source_family, ""),
                file_size_bytes=file_path.stat().st_size,
                raw_file_path=relative_path,
            )
            entries_by_path[relative_path] = entry
        except Exception as exc:  # pragma: no cover - defensive path
            logger.warning("Failed to scan %s: %s", file_path, exc)

    entries = sorted(
        entries_by_path.values(),
        key=lambda item: (item.source_family, item.dataset_name, item.raw_file_path),
    )
    logger.info("Manifest scan complete: %s unique files discovered", len(entries))
    return entries


def write_manifest(entries: List[ManifestEntry], output_path: str | Path) -> None:
    """Write manifest entries to CSV file."""
    path = Path(output_path)
    path.parent.mkdir(exist_ok=True, parents=True)

    with open(path, "w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "source_family",
            "dataset_name",
            "file_name",
            "download_date",
            "file_format",
            "checksum",
            "row_count",
            "schema_fingerprint",
            "access_method",
            "status",
            "provenance_url",
            "file_size_bytes",
            "raw_file_path",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for entry in entries:
            writer.writerow(entry.to_dict())

    logger.info("Manifest written to %s (%s entries)", path, len(entries))


def read_manifest(manifest_path: str | Path) -> List[ManifestEntry]:
    """Read manifest from CSV file."""
    path = Path(manifest_path)

    if not path.exists():
        logger.warning("Manifest not found: %s", path)
        return []

    entries: List[ManifestEntry] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["row_count"] = int(row.get("row_count", 0))
            row["file_size_bytes"] = int(row.get("file_size_bytes", 0))
            entries.append(ManifestEntry(**row))

    logger.info("Manifest loaded from %s (%s entries)", path, len(entries))
    return entries


def _iter_supported_files(raw_path: Path) -> Iterable[Path]:
    for file_path in raw_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_FILE_FORMATS:
            yield file_path


def _infer_source_metadata(relative_path: str) -> tuple[str, str]:
    parts = Path(relative_path).parts
    if len(parts) < 2:
        return "unknown", Path(relative_path).stem

    source_family = parts[0]
    if source_family == "simbench":
        dataset_name = f"simbench::{parts[-1].rsplit('.', 1)[0]}"
    elif source_family == "optimise_prime":
        dataset_name = f"optimise_prime::{parts[-1].rsplit('.', 1)[0]}"
    elif source_family == "ukpn":
        dataset_name = f"ukpn::{parts[1]}::{parts[-1].rsplit('.', 1)[0]}"
    else:
        dataset_name = Path(relative_path).stem

    return source_family, dataset_name


def _count_rows(file_path: Path, schema_meta: Dict[str, Any]) -> int:
    if schema_meta.get("row_count") is not None:
        try:
            return int(schema_meta["row_count"])
        except (TypeError, ValueError):
            pass

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return _count_csv_rows(file_path)
    if suffix == ".parquet":
        return _count_parquet_rows(file_path)
    if suffix == ".geojson":
        return _count_geojson_rows(file_path)
    return 0


def _count_csv_rows(file_path: Path) -> int:
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as handle:
        line_count = sum(1 for _ in handle)
    return max(0, line_count - 1)


def _count_parquet_rows(file_path: Path) -> int:
    return pq.ParquetFile(file_path).metadata.num_rows


def _count_geojson_rows(file_path: Path) -> int:
    with open(file_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return len(payload.get("features", []))
