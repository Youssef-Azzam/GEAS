"""Provenance and metadata helpers for Phase 3.9 snapshots."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.phase3_9.config import Phase39Config
from src.phase3_9.paths import Phase39SnapshotPaths
from src.phase3_9.preflight import PreflightResult


def build_snapshot_metadata(
    config: Phase39Config,
    paths: Phase39SnapshotPaths,
    preflight: PreflightResult,
) -> dict[str, Any]:
    """Build metadata for a metadata-only Phase 3.9 snapshot."""

    return {
        "phase": "3.9",
        "phase_name": config.name,
        "region_name": config.region_name,
        "topology_source": config.topology_source,
        "phase39_snapshot_id": paths.snapshot_id,
        "topology_snapshot_id": paths.snapshot_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_root": str(paths.snapshot_dir),
        "metadata_path": str(paths.metadata_path),
        "config_path": str(config.config_path),
        "route_truth_status": config.route_truth_status,
        "truth_statement": config.truth_statement,
        "physics_rules": [
            "No pandapower line may connect different nominal voltages.",
            "MV/LV transitions require transformers.",
            "LV lines must connect LV buses only.",
            "MV lines must connect MV buses only.",
            "Every synthetic electrical edge needs source_class and route_truth_status.",
            "Roads, buildings, and water are geospatial priors, not cable truth.",
        ],
        "preflight": preflight.to_dict(),
        "input_paths": {
            key: str(item.path)
            for key, item in {
                **config.required_inputs,
                **config.optional_inputs,
                **config.equipment_catalogues,
            }.items()
        },
        "expected_outputs": config.expected_outputs,
        "algorithm_status": "skeleton_only_no_rnm_lite_algorithms_run",
        "non_destructive_scope": {
            "phase3_8_modified": False,
            "phase4_modified": False,
            "os_api_used": False,
            "gnn_training_run": False,
        },
    }
