"""User-facing orchestration helpers for the phased digital twin workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.orchestration.phase1 import load_phase1_inventory, run_phase1
    from src.orchestration.phase2 import load_phase2_summary, run_phase2

__all__ = [
    "load_phase1_inventory",
    "load_phase2_summary",
    "run_phase1",
    "run_phase2",
]


def __getattr__(name: str):
    """Import orchestration helpers only when they are requested."""
    if name in {"load_phase1_inventory", "run_phase1"}:
        from src.orchestration.phase1 import load_phase1_inventory, run_phase1

        globals()["load_phase1_inventory"] = load_phase1_inventory
        globals()["run_phase1"] = run_phase1
        return globals()[name]

    if name in {"load_phase2_summary", "run_phase2"}:
        from src.orchestration.phase2 import load_phase2_summary, run_phase2

        globals()["load_phase2_summary"] = load_phase2_summary
        globals()["run_phase2"] = run_phase2
        return globals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
