"""User-friendly Phase 2 runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.orchestration.phase2 import load_phase2_summary, run_phase2


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Digital Twin Phase 2 canonicalization.")
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Do not execute canonicalization; only load the latest Phase 2 reports.",
    )
    args = parser.parse_args()

    if not args.skip_run:
        run_phase2()

    summary = load_phase2_summary()
    payload = {
        "phase": "phase_02_canonicalization",
        "quality_status": summary["quality"]["overall_status"],
        "table_count": summary["summary"]["table_count"],
        "family_row_rollup": summary["family_row_rollup"],
        "paths": {name: str(path) for name, path in summary["paths"].items()},
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
