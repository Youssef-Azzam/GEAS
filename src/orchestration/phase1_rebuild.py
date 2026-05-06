"""Phase 1 orchestration for the rebuilt implementation root."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.orchestration.phase0 import run_phase0_inventory
from src.phase1.canonicalize import run_lossless_phase1_canonicalization


def run_phase1_rebuild(
    config: Config | None = None,
    *,
    selected_source_folders: Iterable[str] | None = None,
    include_optional: bool = False,
    compute_checksums_enabled: bool = True,
    rerun_phase0: bool = True,
    canonical_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Run external inventory plus lossless canonicalization for the rebuilt Phase 1."""
    config = config or get_config()
    setup_logging(config)
    config.ensure_phase0_output_directories()

    phase0_result = None
    if rerun_phase0:
        phase0_result = run_phase0_inventory(
            config,
            selected_source_folders=selected_source_folders,
            include_optional=include_optional,
            compute_checksums_enabled=compute_checksums_enabled,
        )

    latest_snapshot_path = config.registry_path / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No Phase 0 snapshot metadata found. Run phase0_inventory.py first or keep rerun_phase0 enabled."
        )
    with open(latest_snapshot_path, "r", encoding="utf-8") as handle:
        latest_snapshot = json.load(handle)

    registry_snapshot_dir = Path(latest_snapshot["snapshot_dir"])
    selected_source_systems = None
    if selected_source_folders is not None:
        selected_source_systems = [
            config.numbered_source_folders[folder_name]["source_system"]
            for folder_name in selected_source_folders
        ]
    elif include_optional:
        selected_source_systems = [
            metadata["source_system"]
            for metadata in config.numbered_source_folders.values()
        ]

    phase1_result = run_lossless_phase1_canonicalization(
        registry_snapshot_dir=registry_snapshot_dir,
        implementation_root=config.implementation_root,
        selected_source_systems=selected_source_systems,
        canonical_snapshot_id=canonical_snapshot_id,
    )

    return {
        "phase0": phase0_result,
        "phase1": phase1_result,
    }
