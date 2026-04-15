#!/usr/bin/env python
"""Phase 1: acquire all source data, then regenerate measured validation artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config
from src.logging_setup import setup_logging
from src.orchestration.phase1 import run_phase1


@click.command()
@click.option("--simbench", is_flag=True, help="Acquire SimBench data")
@click.option("--optimise-prime", is_flag=True, help="Acquire Optimise Prime WS2")
@click.option("--ukpn", is_flag=True, help="Acquire UKPN portal data")
@click.option("--all", "acquire_all", is_flag=True, help="Acquire all sources exactly once")
@click.option("--validate-only", is_flag=True, help="Skip acquisition and rebuild validation artifacts only")
@click.option("--report", is_flag=True, help="Generate manifest, schema registry, and reports from the current raw lake")
def main(simbench: bool, optimise_prime: bool, ukpn: bool, acquire_all: bool, validate_only: bool, report: bool) -> None:
    """Acquire Phase 1 sources and regenerate evidence-based artifacts."""
    config = get_config()
    logger = setup_logging(config)

    try:
        logger.info("=" * 70)
        logger.info("PHASE 1: DATA ACQUISITION & INGESTION")
        logger.info("=" * 70)

        selected_sources = []
        if acquire_all or not any([simbench, optimise_prime, ukpn, validate_only, report]):
            selected_sources = ["simbench", "optimise_prime", "ukpn"]
        else:
            if simbench:
                selected_sources.append("simbench")
            if optimise_prime:
                selected_sources.append("optimise_prime")
            if ukpn:
                selected_sources.append("ukpn")

        outcome = run_phase1(
            config,
            selected_sources=selected_sources,
            acquire=not validate_only and not report,
        )
        ingestion_report = outcome["report"]

        logger.info("=" * 70)
        logger.info("PHASE 1 SUMMARY")
        logger.info("=" * 70)
        logger.info("Expected files: %s", ingestion_report["totals"]["expected_files"])
        logger.info("Raw files present: %s", ingestion_report["totals"]["raw_files_present"])
        logger.info("Manifest entries: %s", ingestion_report["totals"]["manifest_entries"])
        logger.info("Schema entries: %s", ingestion_report["totals"]["schema_registry_entries"])
        logger.info("Files verified: %s", ingestion_report["totals"]["files_verified"])

        if ingestion_report.get("errors"):
            logger.warning("PHASE 1 NOT YET COMPLETE")
            for error in ingestion_report["errors"]:
                logger.warning("  - %s", error)
        else:
            logger.info("PHASE 1 COMPLETE AND READY FOR PHASE 2")

        logger.info("Generated files:")
        logger.info("  - raw_data_manifest.csv")
        logger.info("  - schema_registry.json")
        logger.info("  - ingestion_validation_report.json")
        logger.info("  - ingestion_validation_report.md")
        logger.info("  - PHASE_1_IMPLEMENTATION_COMPLETE.md")
        logger.info("  - PHASE_1_COMPLETION_SUMMARY.txt")
    except Exception as exc:
        logger.error("FATAL ERROR: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
