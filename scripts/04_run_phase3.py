"""Run the full Phase 3 bridge-layer pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.orchestration.phase3 import run_phase3


def main() -> int:
    outcome = run_phase3()
    status = outcome["summary"]["overall_status"]
    print(f"Phase 3 bridge and regional completion complete. Validation status: {status}")
    return 0 if status in {"pass", "pass_with_review"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
