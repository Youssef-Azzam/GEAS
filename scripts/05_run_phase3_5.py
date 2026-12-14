"""Convenience runner for Phase 3.5 topology materialization."""

from __future__ import annotations

from src.config import get_config
from src.orchestration.phase3_5 import run_phase3_5


if __name__ == "__main__":
    result = run_phase3_5(get_config())
    print(result["summary"])
