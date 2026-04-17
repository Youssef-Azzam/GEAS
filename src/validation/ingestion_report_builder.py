"""Build Phase 1 ingestion validation reports."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

from src.acquisition.manifest import read_manifest
from src.acquisition.checksums import verify_checksum
from src.acquisition.sources import UKPN_FILE_LAYOUT, is_complete_ukpn_artifact
from src.config import get_config
from src.logging_setup import get_logger

logger = get_logger(__name__)

SUPPORTED_SUFFIXES = {".csv", ".parquet", ".geojson"}


def build_ingestion_report(
    raw_lake_path: str,
    manifest_path: str,
    schema_registry_path: str,
) -> Dict[str, Any]:
    """Generate a measured Phase 1 validation report."""
    config = get_config()
    raw_path = Path(raw_lake_path)
    manifest_file = Path(manifest_path)
    schema_file = Path(schema_registry_path)
    project_root = config.project_root

    report: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat(),
        "phase": 1,
        "raw_lake_path": str(raw_path),
        "manifest_path": str(manifest_file),
        "schema_registry_path": str(schema_file),
        "acceptance_criteria": {
            "twin_definition_memo": "PENDING",
            "governance_registry": "PENDING",
            "all_required_source_files_ingested": "PENDING",
            "raw_storage_layout_implemented": "PENDING",
            "schema_registry_populated": "PENDING",
            "manifest_unique_and_complete": "PENDING",
            "no_modifications_detected": "PENDING",
            "scripts_reproducible": "PENDING",
            "data_manifest_versioned": "PENDING",
            "checksums_valid": "PENDING",
        },
        "sources_acquired": {},
        "expected_sources": {},
        "required_files_missing": [],
        "data_volume_gb": 0.0,
        "checksums_valid": True,
        "errors": [],
        "warnings": [],
        "totals": {
            "expected_files": 0,
            "raw_files_present": 0,
            "manifest_entries": 0,
            "manifest_unique_paths": 0,
            "schema_registry_entries": 0,
            "files_verified": 0,
            "files_failed": 0,
            "total_size_bytes": 0,
        },
    }

    twin_definition = project_root / "twin_definition_maturity_memo.md"
    governance_registry = project_root / "governance_registry.json"

    if twin_definition.exists():
        report["acceptance_criteria"]["twin_definition_memo"] = "PASS"
    else:
        report["errors"].append("Missing twin_definition_maturity_memo.md")
        report["acceptance_criteria"]["twin_definition_memo"] = "FAIL"

    if governance_registry.exists():
        report["acceptance_criteria"]["governance_registry"] = "PASS"
    else:
        report["errors"].append("Missing governance_registry.json")
        report["acceptance_criteria"]["governance_registry"] = "FAIL"

    actual_raw_files = sorted(_iter_supported_files(raw_path))
    actual_raw_relpaths = {path.relative_to(raw_path).as_posix() for path in actual_raw_files}
    report["totals"]["raw_files_present"] = len(actual_raw_relpaths)
    report["totals"]["total_size_bytes"] = sum(path.stat().st_size for path in actual_raw_files)
    report["data_volume_gb"] = report["totals"]["total_size_bytes"] / (1024**3)

    if not manifest_file.exists():
        report["errors"].append(f"Manifest not found: {manifest_file}")
        report["acceptance_criteria"]["manifest_unique_and_complete"] = "FAIL"
        report["acceptance_criteria"]["data_manifest_versioned"] = "FAIL"
        return report

    manifest_entries = read_manifest(manifest_file)
    manifest_relpaths = [entry.raw_file_path.replace("\\", "/") for entry in manifest_entries]
    manifest_relpath_set = set(manifest_relpaths)
    report["totals"]["manifest_entries"] = len(manifest_entries)
    report["totals"]["manifest_unique_paths"] = len(manifest_relpath_set)

    if len(manifest_entries) == len(manifest_relpath_set) == len(actual_raw_relpaths):
        if manifest_relpath_set == actual_raw_relpaths:
            report["acceptance_criteria"]["manifest_unique_and_complete"] = "PASS"
        else:
            report["acceptance_criteria"]["manifest_unique_and_complete"] = "FAIL"
            report["errors"].append("Manifest paths do not match the raw lake contents")
    else:
        report["acceptance_criteria"]["manifest_unique_and_complete"] = "FAIL"
        report["errors"].append(
            "Manifest row count does not reconcile with unique raw files"
        )

    if _is_git_tracked(project_root, manifest_file.name):
        report["acceptance_criteria"]["data_manifest_versioned"] = "PASS"
    else:
        report["acceptance_criteria"]["data_manifest_versioned"] = "FAIL"
        report["warnings"].append("raw_data_manifest.csv is not currently tracked by git")

    schema_registry = _load_schema_registry(schema_file, report)
    registry_tables = schema_registry.get("tables", [])
    registry_relpath_set = {
        (entry.get("raw_file_path") or "").replace("\\", "/")
        for entry in registry_tables
        if entry.get("raw_file_path")
    }
    report["totals"]["schema_registry_entries"] = len(registry_relpath_set)

    if schema_file.exists() and len(registry_relpath_set) == len(actual_raw_relpaths):
        if registry_relpath_set == actual_raw_relpaths:
            report["acceptance_criteria"]["schema_registry_populated"] = "PASS"
        else:
            report["acceptance_criteria"]["schema_registry_populated"] = "FAIL"
            report["errors"].append("Schema registry paths do not match the raw lake contents")
    else:
        report["acceptance_criteria"]["schema_registry_populated"] = "FAIL"
        if schema_file.exists():
            report["errors"].append(
                "Schema registry entry count does not reconcile with raw files"
            )

    missing_schema_fingerprints = sum(
        1 for entry in manifest_entries if not (entry.schema_fingerprint or "").strip()
    )
    if missing_schema_fingerprints:
        report["errors"].append(
            f"Manifest contains {missing_schema_fingerprints} rows without schema_fingerprint"
        )
        report["acceptance_criteria"]["schema_registry_populated"] = "FAIL"

    verified_count = 0
    failed_count = 0
    by_source: Dict[str, Dict[str, Any]] = {}
    for entry in manifest_entries:
        by_source.setdefault(
            entry.source_family,
            {
                "files_count": 0,
                "total_size_bytes": 0,
                "total_rows": 0,
            },
        )
        by_source[entry.source_family]["files_count"] += 1
        by_source[entry.source_family]["total_size_bytes"] += entry.file_size_bytes
        by_source[entry.source_family]["total_rows"] += entry.row_count

        full_path = raw_path / entry.raw_file_path
        if not full_path.exists():
            failed_count += 1
            report["errors"].append(f"Manifest references a missing raw file: {entry.raw_file_path}")
            report["checksums_valid"] = False
            continue

        try:
            if verify_checksum(str(full_path), entry.checksum):
                verified_count += 1
            else:
                failed_count += 1
                report["checksums_valid"] = False
                report["warnings"].append(f"Checksum mismatch: {entry.raw_file_path}")
        except Exception as exc:
            failed_count += 1
            report["checksums_valid"] = False
            report["errors"].append(f"Checksum verification failed for {entry.raw_file_path}: {exc}")

    report["totals"]["files_verified"] = verified_count
    report["totals"]["files_failed"] = failed_count
    report["acceptance_criteria"]["checksums_valid"] = "PASS" if failed_count == 0 else "FAIL"
    report["acceptance_criteria"]["no_modifications_detected"] = (
        "PASS" if failed_count == 0 else "FAIL"
    )

    expected_sources = _expected_source_inventory(config)
    report["expected_sources"] = expected_sources
    report["totals"]["expected_files"] = sum(item["files_count"] for item in expected_sources.values())

    missing_files = _find_missing_required_files(config, raw_path)
    report["required_files_missing"] = missing_files
    if not missing_files:
        report["acceptance_criteria"]["all_required_source_files_ingested"] = "PASS"
    else:
        report["acceptance_criteria"]["all_required_source_files_ingested"] = "FAIL"
        report["errors"].append(
            f"{len(missing_files)} required source files are missing from the raw lake"
        )

    if all((raw_path / name).exists() for name in ("simbench", "optimise_prime", "ukpn")):
        report["acceptance_criteria"]["raw_storage_layout_implemented"] = "PASS"
    else:
        report["acceptance_criteria"]["raw_storage_layout_implemented"] = "FAIL"
        report["errors"].append("Raw storage layout is incomplete")

    report["acceptance_criteria"]["scripts_reproducible"] = (
        "PASS"
        if (
            report["acceptance_criteria"]["manifest_unique_and_complete"] == "PASS"
            and report["acceptance_criteria"]["schema_registry_populated"] == "PASS"
            and report["acceptance_criteria"]["checksums_valid"] == "PASS"
        )
        else "FAIL"
    )

    for source, info in by_source.items():
        expected_count = expected_sources.get(source, {}).get("files_count", 0)
        report["sources_acquired"][source] = {
            "files_count": info["files_count"],
            "expected_files_count": expected_count,
            "total_size_gb": info["total_size_bytes"] / (1024**3),
            "total_rows": info["total_rows"],
            "status": "PASS" if info["files_count"] == expected_count else "FAIL",
        }

    logger.info("Ingestion report generated")
    return report


def write_ingestion_report(report: Dict[str, Any], output_path: str | Path) -> None:
    """Write JSON and Markdown versions of the ingestion report."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    json_file = output_file.parent / "ingestion_validation_report.json"
    with open(json_file, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    md_file = output_file.parent / "ingestion_validation_report.md"
    _write_markdown_report(report, md_file)

    logger.info("Ingestion reports written to %s and %s", json_file, md_file)


def _write_markdown_report(report: Dict[str, Any], output_path: Path) -> None:
    status_label = "PASS" if not report.get("errors") else "FAIL"
    lines = [
        "# Phase 1 Ingestion Validation Report",
        "",
        f"**Report Date:** {report['timestamp'].split('T')[0]}",
        f"**Status:** {status_label}",
        "",
        "## Acceptance Criteria",
        "",
    ]

    for criterion, status in report.get("acceptance_criteria", {}).items():
        lines.append(f"- `{criterion}`: **{status}**")

    totals = report.get("totals", {})
    lines.extend(
        [
            "",
            "## Inventory Reconciliation",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Expected files | {totals.get('expected_files', 0)} |",
            f"| Raw files present | {totals.get('raw_files_present', 0)} |",
            f"| Manifest entries | {totals.get('manifest_entries', 0)} |",
            f"| Manifest unique paths | {totals.get('manifest_unique_paths', 0)} |",
            f"| Schema registry entries | {totals.get('schema_registry_entries', 0)} |",
            f"| Files verified | {totals.get('files_verified', 0)} |",
            f"| Files failed | {totals.get('files_failed', 0)} |",
            f"| Total data volume (GB) | {report.get('data_volume_gb', 0):.2f} |",
            "",
            "## Source Summary",
            "",
            "| Source | Expected | Actual | Size (GB) | Total Rows | Status |",
            "|--------|----------|--------|-----------|------------|--------|",
        ]
    )

    for source, info in report.get("sources_acquired", {}).items():
        lines.append(
            f"| {source} | {info['expected_files_count']} | {info['files_count']} | "
            f"{info['total_size_gb']:.2f} | {info['total_rows']:,} | {info['status']} |"
        )

    if report.get("required_files_missing"):
        lines.extend(["", "## Missing Required Files", ""])
        lines.extend(f"- {path}" for path in report["required_files_missing"])

    if report.get("errors"):
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {message}" for message in report["errors"])

    if report.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {message}" for message in report["warnings"])

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _expected_source_inventory(config) -> Dict[str, Dict[str, Any]]:
    simbench_source = Path(config.simbench_base_path) / "1-complete_data-mixed-all-0-sw"
    optimise_prime_source = Path(config.optimise_prime_data_path) / "1- OptimizePrime" / "WS2"
    ukpn_source = Path(config.ukpn_data_path)

    return {
        "simbench": {
            "files_count": len(list(simbench_source.glob("*.csv"))) if simbench_source.exists() else 0,
        },
        "optimise_prime": {
            "files_count": len(list(optimise_prime_source.rglob("*.csv"))) if optimise_prime_source.exists() else 0,
        },
        "ukpn": {
            "files_count": sum(
                1
                for file_names in UKPN_FILE_LAYOUT.values()
                for file_name in file_names
                if (ukpn_source / file_name).exists() and is_complete_ukpn_artifact(ukpn_source / file_name)[0]
            ),
        },
    }


def _find_missing_required_files(config, raw_path: Path) -> List[str]:
    missing: List[str] = []
    source_root = Path(config.ukpn_data_path)
    for dataset_name, file_names in UKPN_FILE_LAYOUT.items():
        dataset_dir = raw_path / "ukpn" / dataset_name
        for file_name in file_names:
            source_file = source_root / file_name
            if not source_file.exists() or not is_complete_ukpn_artifact(source_file)[0]:
                continue
            target_file = dataset_dir / file_name
            if not target_file.exists():
                missing.append(f"ukpn/{dataset_name}/{file_name}")
    return missing


def _load_schema_registry(schema_file: Path, report: Dict[str, Any]) -> Dict[str, Any]:
    if not schema_file.exists():
        report["errors"].append(f"Schema registry not found: {schema_file}")
        return {"tables": [], "errors": ["missing schema registry"]}

    with open(schema_file, "r", encoding="utf-8") as handle:
        registry = json.load(handle)

    registry_errors = registry.get("errors", [])
    if registry_errors:
        report["errors"].extend(registry_errors)

    return registry


def _iter_supported_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return (
        file_path
        for file_path in root.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _is_git_tracked(project_root: Path, relative_path: str) -> bool:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative_path],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False
