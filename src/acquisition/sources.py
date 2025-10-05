"""Source-specific data acquisition logic."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List

from src.acquisition.checksums import compute_checksum
from src.acquisition.manifest import ManifestEntry
from src.acquisition.storage import RawLakeStorage
from src.config import get_config
from src.logging_setup import get_logger

logger = get_logger(__name__)

UKPN_FILE_LAYOUT: Dict[str, List[str]] = {
    "grid_and_primary_sites": [
        "ukpn-primary-transformers.csv",
        "ukpn-primary-transformers.parquet",
        "ukpn-primary-transformers.geojson",
    ],
    "secondary_sites": [
        "ukpn-secondary-site-transformers.csv",
        "ukpn-secondary-site-transformers.parquet",
        "ukpn-secondary-site-transformers.geojson",
    ],
    "smart_meter_lv_feeder": [
        "ukpn-smart-meter-consumption-lv-feeder.csv",
        "ukpn-smart-meter-consumption-lv-feeder.parquet",
        "ukpn-smart-meter-consumption-lv-feeder.geojson",
    ],
    "smart_meter_substation": [
        "ukpn-smart-meter-consumption-substation.csv",
        "ukpn-smart-meter-consumption-substation.parquet",
        "ukpn-smart-meter-consumption-substation.geojson",
    ],
    "grid_transformer_flow_hh": [
        "ukpn-grid-transformer-operational-data-half-hourly.csv",
        "ukpn-grid-transformer-operational-data-half-hourly.parquet",
    ],
    "grid_transformer_flow_monthly": [
        "ukpn-grid-transformer-operational-data-monthly.csv",
        "ukpn-grid-transformer-operational-data-monthly.parquet",
    ],
    "ltds_circuit": [
        "ltds-table-1-circuit-data.csv",
        "ltds-table-1-circuit-data.parquet",
    ],
    "ltds_transformer_2w": [
        "ltds-table-2a-transformer-2w.csv",
        "ltds-table-2a-transformer-2w.parquet",
    ],
    "ltds_transformer_3w": [
        "ltds-table-2b-transformer-data-3w.csv",
        "ltds-table-2b-transformer-data-3w.parquet",
    ],
    "ltds_true_peak_demand": [
        "ltds-table-3b-load-data-true.csv",
        "ltds-table-3b-load-data-true.parquet",
    ],
    "ltds_fault_level_3ph": [
        "ltds-table-4a-3ph-fault-level.csv",
        "ltds-table-4a-3ph-fault-level.parquet",
    ],
}

LEGACY_UKPN_RELOCATIONS = {
    "grid_and_primary_sites/ltds-table-1-circuit-data.csv": "ltds_circuit/ltds-table-1-circuit-data.csv",
    "grid_and_primary_sites/ltds-table-1-circuit-data.parquet": "ltds_circuit/ltds-table-1-circuit-data.parquet",
    "secondary_sites/ltds-table-2a-transformer-2w.csv": "ltds_transformer_2w/ltds-table-2a-transformer-2w.csv",
    "secondary_sites/ltds-table-2a-transformer-2w.parquet": "ltds_transformer_2w/ltds-table-2a-transformer-2w.parquet",
}


class SimBenchAcquirer:
    """Acquire SimBench grids from the existing data directory."""

    def __init__(self, config=None):
        self.config = config or get_config()
        self.storage = RawLakeStorage(str(self.config.raw_lake_path))
        self.source_base = Path(self.config.simbench_base_path)

    def acquire_feeders(self, feeder_names: List[str] | None = None) -> Dict[str, str]:
        if feeder_names is None:
            feeder_names = ["1-complete_data-mixed-all-0-sw"]

        results: Dict[str, str] = {}
        for feeder_name in feeder_names:
            source_feeder_path = self.source_base / feeder_name
            if not source_feeder_path.exists():
                logger.warning("SimBench feeder not found: %s", source_feeder_path)
                continue

            dest_name = feeder_name.replace("0-sw", "").strip("-")
            dest_feeder = self.storage.get_simbench_network_path(dest_name)
            self._copy_csv_files(source_feeder_path, dest_feeder)
            results[feeder_name] = str(dest_feeder)

        return results

    def acquire_and_register(self) -> List[ManifestEntry]:
        feeders = self.acquire_feeders()
        entries: List[ManifestEntry] = []

        for feeder_name, dest_path in feeders.items():
            for csv_file in sorted(Path(dest_path).glob("*.csv")):
                entry = self._create_manifest_entry(csv_file, feeder_name)
                if entry:
                    entries.append(entry)

        logger.info("SimBench acquisition registered: %s files", len(entries))
        return entries

    def _copy_csv_files(self, source_dir: Path, dest_dir: Path) -> None:
        for src_file in sorted(source_dir.glob("*.csv")):
            dest_file = dest_dir / src_file.name
            _copy_if_needed(src_file, dest_file)

    def _create_manifest_entry(self, csv_file: Path, feeder_name: str) -> ManifestEntry | None:
        try:
            row_count = _count_text_rows(csv_file)
            return ManifestEntry(
                source_family="simbench",
                dataset_name=f"simbench::{feeder_name}::{csv_file.stem}",
                file_name=csv_file.name,
                download_date=self.config.snapshot_date,
                file_format="CSV",
                checksum=compute_checksum(str(csv_file)),
                row_count=row_count,
                access_method="project_snapshot_copy",
                status="acquired",
                provenance_url="https://simbench.de/",
                file_size_bytes=csv_file.stat().st_size,
                raw_file_path=csv_file.relative_to(self.config.raw_lake_path).as_posix(),
            )
        except Exception as exc:
            logger.error("Failed to create SimBench manifest entry for %s: %s", csv_file, exc)
            return None


class OptimisePrimeAcquirer:
    """Copy Optimise Prime WS2 from the existing data directory."""

    def __init__(self, config=None):
        self.config = config or get_config()
        self.storage = RawLakeStorage(str(self.config.raw_lake_path))
        self.source_base = Path(self.config.optimise_prime_data_path)

    def acquire_ws2_tables(self) -> Dict[str, List[Path]]:
        ws2_source = self.source_base / "1- OptimizePrime" / "WS2"

        if not ws2_source.exists():
            logger.error("Optimise Prime WS2 source not found: %s", ws2_source)
            return {}

        ws2_dest = self.storage.get_optimise_prime_ws2_path()
        copied_files: List[Path] = []

        for src_file in sorted(ws2_source.rglob("*.csv")):
            dest_file = ws2_dest / src_file.name
            _copy_if_needed(src_file, dest_file)
            copied_files.append(dest_file)

        return {"ws2": copied_files}

    def acquire_and_register(self) -> List[ManifestEntry]:
        ws2_files = self.acquire_ws2_tables()
        entries: List[ManifestEntry] = []

        for _, files in ws2_files.items():
            for csv_file in sorted(files):
                entry = self._create_manifest_entry(csv_file)
                if entry:
                    entries.append(entry)

        logger.info("Optimise Prime acquisition registered: %s files", len(entries))
        return entries

    def _create_manifest_entry(self, csv_file: Path) -> ManifestEntry | None:
        try:
            row_count = _count_text_rows(csv_file)
            return ManifestEntry(
                source_family="optimise_prime",
                dataset_name=f"optimise_prime::{csv_file.stem}",
                file_name=csv_file.name,
                download_date=self.config.snapshot_date,
                file_format="CSV",
                checksum=compute_checksum(str(csv_file)),
                row_count=row_count,
                access_method="project_snapshot_copy",
                status="acquired",
                provenance_url="UKPN trial partnership",
                file_size_bytes=csv_file.stat().st_size,
                raw_file_path=csv_file.relative_to(self.config.raw_lake_path).as_posix(),
            )
        except Exception as exc:
            logger.error("Failed to create Optimise Prime manifest entry for %s: %s", csv_file, exc)
            return None


class UKPNAcquirer:
    """Copy UKPN public portal datasets from the local source snapshot."""

    def __init__(self, config=None):
        self.config = config or get_config()
        self.storage = RawLakeStorage(str(self.config.raw_lake_path))
        self.source_base = Path(self.config.ukpn_data_path)

    def acquire_portal_datasets(self) -> Dict[str, List[Path]]:
        if not self.source_base.exists():
            logger.error("UKPN source directory not found: %s", self.source_base)
            return {}

        self._reconcile_legacy_layout()

        copied_by_dataset: Dict[str, List[Path]] = {}
        for dataset_name, file_names in UKPN_FILE_LAYOUT.items():
            dest_path = self.storage.get_ukpn_dataset_path(dataset_name)
            copied_files: List[Path] = []

            for file_name in file_names:
                src_file = self.source_base / file_name
                if not src_file.exists():
                    logger.warning("UKPN source file missing: %s", src_file)
                    continue

                is_complete, reason = is_complete_ukpn_artifact(src_file)
                dest_file = dest_path / src_file.name
                if not is_complete:
                    logger.warning("Skipping incomplete UKPN artifact %s: %s", src_file.name, reason)
                    if dest_file.exists():
                        dest_file.unlink()
                        logger.info("Removed incomplete raw UKPN artifact %s", dest_file)
                    continue

                _copy_if_needed(src_file, dest_file)
                copied_files.append(dest_file)

            copied_by_dataset[dataset_name] = copied_files

        return copied_by_dataset

    def acquire_and_register(self) -> List[ManifestEntry]:
        datasets = self.acquire_portal_datasets()
        entries: List[ManifestEntry] = []

        for dataset_name, files in datasets.items():
            for file_path in sorted(files):
                entry = self._create_manifest_entry(file_path, dataset_name)
                if entry:
                    entries.append(entry)

        logger.info("UKPN acquisition registered: %s files", len(entries))
        return entries

    def _create_manifest_entry(self, file_path: Path, dataset_name: str) -> ManifestEntry | None:
        try:
            return ManifestEntry(
                source_family="ukpn",
                dataset_name=f"ukpn::{dataset_name}::{file_path.stem}",
                file_name=file_path.name,
                download_date=self.config.snapshot_date,
                file_format=file_path.suffix.replace(".", "").upper(),
                checksum=compute_checksum(str(file_path)),
                row_count=_count_generic_rows(file_path),
                access_method="project_snapshot_copy",
                status="acquired",
                provenance_url="https://ukpowernetworks.opendatasoft.com/",
                file_size_bytes=file_path.stat().st_size,
                raw_file_path=file_path.relative_to(self.config.raw_lake_path).as_posix(),
            )
        except Exception as exc:
            logger.error("Failed to create UKPN manifest entry for %s: %s", file_path, exc)
            return None

    def _reconcile_legacy_layout(self) -> None:
        raw_ukpn_root = Path(self.config.ukpn_raw)
        raw_ukpn_root.mkdir(parents=True, exist_ok=True)

        for legacy_rel, canonical_rel in LEGACY_UKPN_RELOCATIONS.items():
            legacy_path = raw_ukpn_root / legacy_rel
            canonical_path = raw_ukpn_root / canonical_rel
            if not legacy_path.exists():
                continue

            canonical_path.parent.mkdir(parents=True, exist_ok=True)
            if not canonical_path.exists():
                shutil.move(str(legacy_path), str(canonical_path))
                logger.info("Moved legacy UKPN file %s -> %s", legacy_path.name, canonical_path.parent.name)
                continue

            if compute_checksum(str(legacy_path)) == compute_checksum(str(canonical_path)):
                legacy_path.unlink()
                logger.info("Removed duplicate legacy UKPN file %s", legacy_path)
            else:
                logger.warning(
                    "Legacy UKPN file %s was not removed because destination differs",
                    legacy_path,
                )


def _copy_if_needed(source_path: Path, destination_path: Path) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    if destination_path.exists():
        return

    shutil.copy2(source_path, destination_path)


def is_complete_ukpn_artifact(file_path: Path) -> tuple[bool, str]:
    if not file_path.exists():
        return False, "source file is missing"
    if file_path.stat().st_size == 0:
        return False, "source file is empty"

    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            pq.ParquetFile(file_path)
            return True, ""
        except Exception as exc:
            return False, f"invalid parquet ({exc})"

    if suffix == ".csv":
        if _contains_nul_byte(file_path):
            return False, "csv contains embedded NUL bytes"
        return True, ""

    if suffix == ".geojson":
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                json.load(handle)
            return True, ""
        except Exception as exc:
            return False, f"invalid geojson ({exc})"

    return True, ""


def _contains_nul_byte(file_path: Path, chunk_size: int = 1024 * 1024) -> bool:
    with open(file_path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return False
            if b"\x00" in chunk:
                return True


def _count_text_rows(file_path: Path) -> int:
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _count_generic_rows(file_path: Path) -> int:
    suffix = file_path.suffix.lower()
    if suffix in {".csv", ".geojson"}:
        if suffix == ".geojson":
            import json

            with open(file_path, "r", encoding="utf-8") as handle:
                return len(json.load(handle).get("features", []))
        return _count_text_rows(file_path)

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.ParquetFile(file_path).metadata.num_rows

    return 0
