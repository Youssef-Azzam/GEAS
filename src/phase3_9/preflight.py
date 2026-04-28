"""Preflight checks for metadata-only Phase 3.9 skeleton runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.phase3_9.config import DatasetInput, Phase39Config


@dataclass(frozen=True)
class PreflightItem:
    """Single input check result."""

    key: str
    path: Path
    required: bool
    exists: bool
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "path": str(self.path),
            "required": self.required,
            "exists": self.exists,
            "status": self.status,
            "message": self.message,
        }


@dataclass(frozen=True)
class PreflightResult:
    """Aggregated Phase 3.9 preflight outcome."""

    gate: str
    items: tuple[PreflightItem, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return self.gate in {"PASS", "PASS_WITH_CAVEATS"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "passed": self.passed,
            "warnings": list(self.warnings),
            "items": [item.to_dict() for item in self.items],
        }


def run_preflight(config: Phase39Config) -> PreflightResult:
    """Check that required inputs for a skeleton Phase 3.9 run exist."""

    items: list[PreflightItem] = []
    warnings: list[str] = []

    for item in config.all_required_inputs.values():
        items.append(_check_item(item))

    for item in config.optional_inputs.values():
        checked = _check_item(item)
        items.append(checked)
        if not checked.exists:
            warnings.append(f"Optional input missing: {item.key} at {item.path}")

    failures = [item for item in items if item.required and not item.exists]
    if failures:
        gate = "FAIL"
    elif warnings:
        gate = "PASS_WITH_CAVEATS"
    else:
        gate = "PASS"

    return PreflightResult(gate=gate, items=tuple(items), warnings=tuple(warnings))


def _check_item(item: DatasetInput) -> PreflightItem:
    exists = item.path.exists()
    if exists:
        status = "PASS"
        message = item.description
    elif item.required:
        status = "FAIL"
        message = f"Required input missing: {item.description}"
    else:
        status = "MISSING_OPTIONAL"
        message = f"Optional input missing: {item.description}"
    return PreflightItem(
        key=item.key,
        path=item.path,
        required=item.required,
        exists=exists,
        status=status,
        message=message,
    )
