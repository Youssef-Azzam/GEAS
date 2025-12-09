"""Snapshot path helpers for Phase 3.9."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


SNAPSHOT_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


@dataclass(frozen=True)
class Phase39SnapshotPaths:
    """Resolved paths for one Phase 3.9 snapshot."""

    snapshot_id: str
    snapshot_dir: Path
    metadata_path: Path
    pandapower_nets_dir: Path
    latest_snapshot_path: Path


def utc_snapshot_id(now: datetime | None = None) -> str:
    """Return a UTC timestamp suitable for `snapshot=<id>` directories."""

    current = now or datetime.now(timezone.utc)
    return current.astimezone(timezone.utc).strftime(SNAPSHOT_TIMESTAMP_FORMAT)


def create_snapshot_layout(
    snapshot_root: Path,
    latest_snapshot_path: Path,
    *,
    snapshot_id: str | None = None,
) -> Phase39SnapshotPaths:
    """Create the metadata-only Phase 3.9 snapshot directory layout."""

    resolved_id = snapshot_id or utc_snapshot_id()
    snapshot_dir = snapshot_root / f"snapshot={resolved_id}"
    pandapower_nets_dir = snapshot_dir / "pandapower_nets"
    pandapower_nets_dir.mkdir(parents=True, exist_ok=False)
    return Phase39SnapshotPaths(
        snapshot_id=resolved_id,
        snapshot_dir=snapshot_dir,
        metadata_path=snapshot_dir / "metadata.json",
        pandapower_nets_dir=pandapower_nets_dir,
        latest_snapshot_path=latest_snapshot_path,
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_latest_snapshot(paths: Phase39SnapshotPaths, metadata: dict[str, Any]) -> None:
    """Point Phase 3.9 latest_snapshot.json at a successful snapshot."""

    latest_payload = {
        "phase39_snapshot_id": paths.snapshot_id,
        "topology_snapshot_id": paths.snapshot_id,
        "topology_source": metadata["topology_source"],
        "topology_root": str(paths.snapshot_dir),
        "metadata_path": str(paths.metadata_path),
        "route_truth_status": metadata["route_truth_status"],
        "preflight_gate": metadata["preflight"]["gate"],
        "created_at_utc": metadata["created_at_utc"],
    }
    write_json(paths.latest_snapshot_path, latest_payload)
