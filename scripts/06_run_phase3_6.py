"""Small runner for Phase 3.6 synthetic underground cable topology."""

from __future__ import annotations

from src.config import get_config
from src.orchestration.phase3_6 import run_phase3_6


if __name__ == "__main__":
    result = run_phase3_6(get_config())
    print(result["summary"])
