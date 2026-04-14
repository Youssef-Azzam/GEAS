"""User-friendly Phase 1 runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.orchestration.phase1 import load_phase1_inventory, run_phase1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or refresh Digital Twin Phase 1.")
    parser.add_argument(
        "--acquire",
        action="store_true",
        help="Re-run source acquisition before rebuilding manifests and validation artifacts.",
    )
    parser.add_argument("--simbench", action="store_true", help="Limit acquisition to SimBench.")
    parser.add_argument("--optimise-prime", action="store_true", help="Limit acquisition to Optimise Prime.")
    parser.add_argument("--ukpn", action="store_true", help="Limit acquisition to UKPN.")
    args = parser.parse_args()

    selected_sources = []
    if args.simbench:
        selected_sources.append("simbench")
    if args.optimise_prime:
        selected_sources.append("optimise_prime")
    if args.ukpn:
        selected_sources.append("ukpn")

    outcome = run_phase1(
        selected_sources=selected_sources or None,
        acquire=args.acquire,
    )
    inventory = load_phase1_inventory()

    payload = {
        "phase": "phase_01_ingestion",
        "acquire_executed": outcome["acquire_executed"],
        "selected_sources": outcome["selected_sources"],
        "status": "pass" if not inventory["report"].get("errors") else "needs_attention",
        "totals": inventory["report"].get("totals", {}),
        "paths": {name: str(path) for name, path in inventory["paths"].items()},
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
