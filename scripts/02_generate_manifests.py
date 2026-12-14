#!/usr/bin/env python
"""Rebuild Phase 1 manifest, schema registry, and validation reports from the current raw lake."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config
from src.logging_setup import setup_logging
from src.orchestration.phase1 import build_phase1_artifacts


def main() -> None:
    config = get_config()
    logger = setup_logging(config)

    try:
        logger.info("=" * 70)
        logger.info("PHASE 1: MANIFEST & VALIDATION REPORT GENERATION")
        logger.info("=" * 70)

        outcome = build_phase1_artifacts(config)
        report = outcome["report"]

        logger.info("Manifest rows: %s", report["totals"]["manifest_entries"])
        logger.info("Schema entries: %s", report["totals"]["schema_registry_entries"])
        if report.get("errors"):
            logger.warning("Phase 1 validation still has blocking issues")
        else:
            logger.info("Phase 1 validation is clean")
    except Exception as exc:
        logger.error("FATAL ERROR: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
