"""Phase 3.9 orchestration for UKPN-anchored London RNM-lite completion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import Config, get_config
from src.logging_setup import setup_logging
from src.phase3_9.config import load_phase39_config
from src.phase3_9.run_phase3_9 import run_phase3_9_london_rnm_lite


def run_phase3_9(
    config: Config | None = None,
    *,
    phase39_config_path: str | Path | None = None,
    snapshot_id: str | None = None,
    pilot_mode: str = "balanced",
    pilot_limit: int = 20,
    secondary_area_ids: list[str] | tuple[str, ...] | None = None,
    full_london: bool = False,
    confirm_full_run: bool = False,
    metadata_only: bool = False,
    command_line_args: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute the Phase 3.9 London RNM-lite workflow."""

    project_config = config or get_config()
    setup_logging(project_config)
    project_config.logs_path.mkdir(parents=True, exist_ok=True)
    phase39_config = load_phase39_config(phase39_config_path, project_root=project_config.project_root)
    return run_phase3_9_london_rnm_lite(
        phase39_config,
        snapshot_id=snapshot_id,
        pilot_mode=pilot_mode,
        pilot_limit=pilot_limit,
        secondary_area_ids=secondary_area_ids,
        full_london=full_london,
        confirm_full_run=confirm_full_run,
        metadata_only=metadata_only,
        command_line_args=command_line_args,
    )
