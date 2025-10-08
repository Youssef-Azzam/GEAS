#!/usr/bin/env python
"""Run the rebuilt Phase 2 UKPN observed graph workflow and print a compact summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestration.phase2 import load_phase2_summary, run_phase2


def main() -> None:
    outcome = run_phase2()
    summary = load_phase2_summary()
    payload = {
        "graph_snapshot_id": outcome["graph_snapshot_id"],
        "canonical_snapshot_id": outcome["canonical_snapshot_id"],
        "counts": outcome["counts"],
        "qa_status_counts": summary["summary"]["qa_status_counts"],
        "graph_root": str(summary["paths"]["graph_root"]),
        "reports_root": str(summary["paths"]["reports_root"]),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
