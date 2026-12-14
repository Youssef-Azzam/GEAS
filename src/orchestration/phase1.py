"""Reusable Phase 1 orchestration helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from src.acquisition.manifest import scan_raw_lake, write_manifest
from src.acquisition.sources import OptimisePrimeAcquirer, SimBenchAcquirer, UKPNAcquirer
from src.acquisition.storage import RawLakeStorage
from src.config import Config, get_config
from src.logging_setup import get_logger, setup_logging
from src.validation.ingestion_report_builder import build_ingestion_report, write_ingestion_report
from src.validation.phase1_status_builder import write_phase1_status_files
from src.validation.schema_registry_builder import build_schema_registry, write_schema_registry

logger = get_logger(__name__)

DEFAULT_PHASE1_SOURCES = ["simbench", "optimise_prime", "ukpn"]


def run_phase1(
    config: Config | None = None,
    *,
    selected_sources: Iterable[str] | None = None,
    acquire: bool = False,
) -> Dict[str, Any]:
    """Run Phase 1 acquisition if requested, then rebuild validation artifacts."""
    config = config or get_config()
    setup_logging(config)
    config.verify_paths()

    storage = RawLakeStorage(str(config.raw_lake_path))
    storage.ensure_all_layouts()
    config.ensure_output_directories()

    normalized_sources = _normalize_sources(selected_sources)
    if acquire:
        _acquire_sources(config, normalized_sources)

    artifacts = build_phase1_artifacts(config)
    artifacts["selected_sources"] = normalized_sources
    artifacts["acquire_executed"] = acquire
    return artifacts


def build_phase1_artifacts(config: Config | None = None) -> Dict[str, Any]:
    """Regenerate schema registry, manifest, and ingestion reports from the raw lake."""
    config = config or get_config()
    setup_logging(config)

    schema_registry = build_schema_registry(
        raw_lake_path=str(config.raw_lake_path),
        snapshot_date=config.snapshot_date,
        version=config.version,
    )
    schema_registry_path = config.output_path / "schema_registry.json"
    write_schema_registry(schema_registry, schema_registry_path)

    manifest_entries = scan_raw_lake(
        raw_lake_path=config.raw_lake_path,
        snapshot_date=config.snapshot_date,
        schema_registry=schema_registry,
    )
    manifest_path = config.output_path / "raw_data_manifest.csv"
    write_manifest(manifest_entries, manifest_path)

    report = build_ingestion_report(
        raw_lake_path=str(config.raw_lake_path),
        manifest_path=str(manifest_path),
        schema_registry_path=str(schema_registry_path),
    )
    report_path = config.output_path / "ingestion_validation_report.md"
    write_ingestion_report(report, report_path)
    write_phase1_status_files(report, schema_registry, config.output_path)

    return {
        "schema_registry": schema_registry,
        "report": report,
        "paths": {
            "schema_registry": schema_registry_path,
            "manifest": manifest_path,
            "report_markdown": report_path,
            "report_json": config.output_path / "ingestion_validation_report.json",
            "phase_status_markdown": config.output_path / "PHASE_1_IMPLEMENTATION_COMPLETE.md",
            "phase_status_text": config.output_path / "PHASE_1_COMPLETION_SUMMARY.txt",
        },
    }


def load_phase1_inventory(config: Config | None = None) -> Dict[str, Any]:
    """Load the latest Phase 1 JSON artifacts into a notebook-friendly dictionary."""
    config = config or get_config()
    report_path = config.output_path / "ingestion_validation_report.json"
    schema_registry_path = config.output_path / "schema_registry.json"

    report = _load_json(report_path)
    schema_registry = _load_json(schema_registry_path)

    source_rows = []
    for source_name, details in report.get("sources_acquired", {}).items():
        source_rows.append(
            {
                "source": source_name,
                "expected_files": details.get("expected_files_count"),
                "actual_files": details.get("files_count"),
                "size_gb": details.get("data_volume_gb"),
                "row_count": details.get("row_count"),
                "status": details.get("status"),
            }
        )

    return {
        "report": report,
        "schema_registry": schema_registry,
        "source_rows": source_rows,
        "paths": {
            "project_root": config.project_root,
            "raw_lake": config.raw_lake_path,
            "manifest": config.output_path / "raw_data_manifest.csv",
            "schema_registry": schema_registry_path,
            "report_json": report_path,
            "report_markdown": config.output_path / "ingestion_validation_report.md",
        },
    }


def _acquire_sources(config: Config, selected_sources: List[str]) -> None:
    for source_name in selected_sources:
        logger.info("Phase 1 acquisition requested for %s", source_name)
        if source_name == "simbench":
            SimBenchAcquirer(config).acquire_and_register()
        elif source_name == "optimise_prime":
            OptimisePrimeAcquirer(config).acquire_and_register()
        elif source_name == "ukpn":
            UKPNAcquirer(config).acquire_and_register()


def _normalize_sources(selected_sources: Iterable[str] | None) -> List[str]:
    if selected_sources is None:
        return DEFAULT_PHASE1_SOURCES.copy()

    normalized = []
    for item in selected_sources:
        source_name = str(item).strip().lower().replace("-", "_")
        if not source_name:
            continue
        if source_name not in DEFAULT_PHASE1_SOURCES:
            raise ValueError(f"Unsupported Phase 1 source: {item}")
        if source_name not in normalized:
            normalized.append(source_name)
    return normalized or DEFAULT_PHASE1_SOURCES.copy()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
