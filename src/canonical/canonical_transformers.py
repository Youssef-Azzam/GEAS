"""Phase 2 orchestration for canonicalization and companion artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.canonical.artifacts import write_companion_artifacts
from src.canonical.common import CanonicalWriter, TableResult
from src.canonical.optimise_prime import write_optimise_prime_tables
from src.canonical.quality import write_quality_reports
from src.canonical.simbench import write_simbench_tables
from src.canonical.ukpn import write_ukpn_tables
from src.config import Config, get_config


def run_phase2_canonicalization(config: Config | None = None) -> Dict[str, Any]:
    config = config or get_config()
    config.ensure_phase2_output_directories()

    writer = CanonicalWriter(config.canonical_path)
    results: List[TableResult] = []
    results.extend(write_simbench_tables(config, writer))
    results.extend(write_optimise_prime_tables(config, writer))
    results.extend(write_ukpn_tables(config, writer))

    write_companion_artifacts(results, config.project_root)
    quality_report = write_quality_reports(results, config.project_root)
    _write_run_summary(results, quality_report, config.project_root)

    return {
        "results": results,
        "quality_report": quality_report,
    }


def _write_run_summary(results: List[TableResult], quality_report: Dict[str, Any], output_root: str | Path) -> None:
    summary_path = Path(output_root) / "reports" / "canonical_run_summary_v1.0.json"
    payload = {
        "table_count": len(results),
        "tables": [
            {
                "name": result.spec.name,
                "family": result.spec.family,
                "row_count": result.stats.row_count,
                "file_count": result.stats.file_count,
                "output_path": result.output_path,
            }
            for result in results
        ],
        "overall_status": quality_report["overall_status"],
        "issue_summary": quality_report["issue_summary"],
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
