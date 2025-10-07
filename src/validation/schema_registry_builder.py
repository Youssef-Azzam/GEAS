"""Build schema registry from the raw data lake."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.logging_setup import get_logger
from src.validation.schema_fingerprint import (
    fingerprint_csv,
    fingerprint_geojson,
    fingerprint_parquet,
)

logger = get_logger(__name__)


def build_schema_registry(
    raw_lake_path: str,
    snapshot_date: str = "",
    version: str = "1.0",
) -> Dict[str, Any]:
    """Scan /raw/ and fingerprint all supported table-like files."""
    raw_path = Path(raw_lake_path)

    if not raw_path.exists():
        logger.error("Raw lake path not found: %s", raw_lake_path)
        return {
            "version": version,
            "snapshot_date": snapshot_date,
            "tables": [],
            "errors": [f"Raw lake path not found: {raw_lake_path}"],
        }

    registry: Dict[str, Any] = {
        "version": version,
        "snapshot_date": snapshot_date,
        "tables": [],
        "errors": [],
    }

    for source_dir in sorted(path for path in raw_path.iterdir() if path.is_dir()):
        source = source_dir.name
        logger.info("Fingerprinting %s files...", source)

        registry["tables"].extend(
            _fingerprint_directory(
                directory=source_dir,
                raw_lake_path=raw_path,
                source=source,
                version=version,
                download_date=snapshot_date,
            )
        )

    registry["tables"].sort(key=lambda item: item.get("raw_file_path", ""))
    logger.info(
        "Schema registry complete: %s files fingerprinted",
        len(registry["tables"]),
    )
    return registry


def write_schema_registry(registry: Dict[str, Any], output_path: str | Path) -> None:
    """Write schema registry to JSON file."""
    path = Path(output_path)
    path.parent.mkdir(exist_ok=True, parents=True)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(registry, handle, indent=2, default=str)

    logger.info("Schema registry written to %s", path)


def _fingerprint_directory(
    directory: Path,
    raw_lake_path: Path,
    source: str,
    version: str,
    download_date: str,
) -> List[Dict[str, Any]]:
    fingerprints: List[Dict[str, Any]] = []

    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue

        try:
            suffix = file_path.suffix.lower()
            if suffix == ".csv":
                fingerprint = fingerprint_csv(
                    file_path=str(file_path),
                    raw_lake_path=str(raw_lake_path),
                    source=source,
                    version=version,
                    download_date=download_date,
                )
            elif suffix == ".parquet":
                fingerprint = fingerprint_parquet(
                    file_path=str(file_path),
                    raw_lake_path=str(raw_lake_path),
                    source=source,
                    version=version,
                    download_date=download_date,
                )
            elif suffix == ".geojson":
                fingerprint = fingerprint_geojson(
                    file_path=str(file_path),
                    raw_lake_path=str(raw_lake_path),
                    source=source,
                    version=version,
                    download_date=download_date,
                )
            else:
                continue

            if fingerprint:
                fingerprints.append(fingerprint.to_dict())
        except Exception as exc:  # pragma: no cover - defensive path
            logger.error("Failed to fingerprint %s: %s", file_path, exc)

    return fingerprints
