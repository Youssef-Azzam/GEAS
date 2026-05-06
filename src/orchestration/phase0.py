"""Phase 0 orchestration for external raw inventory."""

from __future__ import annotations

from typing import Any, Iterable

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase0.inventory import run_external_inventory


def run_phase0_inventory(
    config: Config | None = None,
    *,
    selected_source_folders: Iterable[str] | None = None,
    include_optional: bool = False,
    compute_checksums_enabled: bool = True,
    sample_rows: int = 1000,
) -> dict[str, Any]:
    """Run the rebuilt external raw inventory against numbered source folders."""
    config = config or get_config()
    setup_logging(config)
    config.verify_phase0_paths(
        selected_source_folders=selected_source_folders,
        include_optional=include_optional,
    )
    config.ensure_phase0_output_directories()

    return run_external_inventory(
        raw_root=config.external_raw_root,
        registry_root=config.registry_path,
        selected_source_folders=selected_source_folders,
        include_optional=include_optional,
        compute_checksums_enabled=compute_checksums_enabled,
        sample_rows=sample_rows,
    )
