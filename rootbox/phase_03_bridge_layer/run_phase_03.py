"""User-friendly Phase 3 runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.orchestration.phase3 import load_phase3_summary, run_phase3


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Digital Twin Phase 3 bridge-layer generation.")
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Do not execute Phase 3; only load the latest bridge validation artifacts.",
    )
    args = parser.parse_args()

    if not args.skip_run:
        run_phase3()

    summary = load_phase3_summary()
    payload = {
        "phase": "phase_03_bridge_layer",
        "overall_status": summary["validation"]["overall_status"],
        "digital_twin_target": summary["validation"]["digital_twin_target"],
        "bridge_summary": summary["validation"]["summary"],
        "paths": {name: str(path) for name, path in summary["paths"].items()},
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
