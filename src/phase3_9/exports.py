"""Export helpers for Phase 3.9 skeleton and later topology artifacts."""

from __future__ import annotations

from src.phase3_9.paths import Phase39SnapshotPaths, write_json, write_latest_snapshot
from src.phase3_9.preflight import PreflightResult


def write_metadata_only_snapshot(
    paths: Phase39SnapshotPaths,
    metadata: dict,
    preflight: PreflightResult,
) -> None:
    """Write a metadata-only snapshot and update latest only after preflight passes."""

    if not preflight.passed:
        raise RuntimeError("Refusing to write Phase 3.9 snapshot because preflight failed.")
    write_json(paths.metadata_path, metadata)
    write_latest_snapshot(paths, metadata)
