"""Generate evidence-based Phase 1 status summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.logging_setup import get_logger

logger = get_logger(__name__)


def write_phase1_status_files(
    report: Dict[str, Any],
    schema_registry: Dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Write Markdown and text status summaries from measured report data."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    completion_md = output_path / "PHASE_1_IMPLEMENTATION_COMPLETE.md"
    completion_txt = output_path / "PHASE_1_COMPLETION_SUMMARY.txt"

    _write_markdown_status(report, schema_registry, completion_md)
    _write_text_summary(report, schema_registry, completion_txt)

    logger.info("Phase 1 status files written to %s and %s", completion_md, completion_txt)


def _write_markdown_status(
    report: Dict[str, Any],
    schema_registry: Dict[str, Any],
    output_path: Path,
) -> None:
    status = "COMPLETE" if not report.get("errors") else "REQUIRES ATTENTION"
    totals = report.get("totals", {})
    sources = report.get("sources_acquired", {})
    schema_count = totals.get("schema_registry_entries", len(schema_registry.get("tables", [])))

    lines = [
        "# Phase 1 Implementation Status",
        "",
        "**Project:** SimBench + UKPN + Optimise Prime Digital Twin",
        "**Phase:** 1 - Scope, Governance & Data Ingestion",
        f"**Date:** {report['timestamp'].split('T')[0]}",
        f"**Measured Status:** {status}",
        "",
        "## Executive Summary",
        "",
        "This document is generated from the current raw lake, manifest, schema registry, and validation report.",
        "It reflects measured repository state rather than hand-entered completion claims.",
        "",
        "## Measured Inventory",
        "",
        f"- Expected source files: `{totals.get('expected_files', 0)}`",
        f"- Raw files present: `{totals.get('raw_files_present', 0)}`",
        f"- Manifest entries: `{totals.get('manifest_entries', 0)}`",
        f"- Unique manifest paths: `{totals.get('manifest_unique_paths', 0)}`",
        f"- Schema registry entries: `{schema_count}`",
        f"- Verified checksums: `{totals.get('files_verified', 0)}`",
        f"- Total data volume: `{report.get('data_volume_gb', 0):.2f} GB`",
        "",
        "## Source Breakdown",
        "",
        "| Source | Expected | Actual | Status |",
        "|--------|----------|--------|--------|",
    ]

    for source_name, source_info in sources.items():
        lines.append(
            f"| {source_name} | {source_info['expected_files_count']} | {source_info['files_count']} | {source_info['status']} |"
        )

    lines.extend(["", "## Acceptance Criteria", ""])
    for criterion, criterion_status in report.get("acceptance_criteria", {}).items():
        lines.append(f"- `{criterion}`: **{criterion_status}**")

    if report.get("required_files_missing"):
        lines.extend(["", "## Missing Required Files", ""])
        lines.extend(f"- {item}" for item in report["required_files_missing"])

    if report.get("errors"):
        lines.extend(["", "## Blocking Issues", ""])
        lines.extend(f"- {message}" for message in report["errors"])
    else:
        lines.extend(
            [
                "",
                "## Handoff",
                "",
                "Phase 1 is reconciled and ready to hand off into Phase 2 canonicalization.",
            ]
        )

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _write_text_summary(
    report: Dict[str, Any],
    schema_registry: Dict[str, Any],
    output_path: Path,
) -> None:
    totals = report.get("totals", {})
    status = "PASS" if not report.get("errors") else "FAIL"
    schema_count = totals.get("schema_registry_entries", len(schema_registry.get("tables", [])))

    lines = [
        "PHASE 1 IMPLEMENTATION STATUS",
        "",
        f"Status: {status}",
        f"Date: {report['timestamp']}",
        f"Expected files: {totals.get('expected_files', 0)}",
        f"Raw files present: {totals.get('raw_files_present', 0)}",
        f"Manifest entries: {totals.get('manifest_entries', 0)}",
        f"Unique manifest paths: {totals.get('manifest_unique_paths', 0)}",
        f"Schema registry entries: {schema_count}",
        f"Checksums verified: {totals.get('files_verified', 0)}",
        f"Total data volume (GB): {report.get('data_volume_gb', 0):.2f}",
        "",
        "Acceptance Criteria:",
    ]

    for criterion, criterion_status in report.get("acceptance_criteria", {}).items():
        lines.append(f"- {criterion}: {criterion_status}")

    if report.get("errors"):
        lines.extend(["", "Errors:"])
        lines.extend(f"- {message}" for message in report["errors"])

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
