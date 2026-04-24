"""Configuration loading for Phase 3.9 London RNM-lite skeleton runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "phase3_9" / "london_rnm_lite.yaml"


@dataclass(frozen=True)
class DatasetInput:
    """Path and role metadata for one Phase 3.9 input layer."""

    key: str
    path: Path
    description: str
    required: bool = True
    kind: str = "file"


@dataclass(frozen=True)
class Phase39Config:
    """Resolved configuration for a metadata-only Phase 3.9 skeleton run."""

    project_root: Path
    config_path: Path
    name: str
    region_name: str
    topology_source: str
    implementation_root: Path
    snapshot_root: Path
    latest_snapshot_path: Path
    required_inputs: dict[str, DatasetInput] = field(default_factory=dict)
    optional_inputs: dict[str, DatasetInput] = field(default_factory=dict)
    equipment_catalogues: dict[str, DatasetInput] = field(default_factory=dict)
    expected_outputs: list[str] = field(default_factory=list)
    allow_preflight_caveats: bool = True
    route_truth_status: str = "street_constrained_synthetic_not_observed_ukpn_cable"
    truth_statement: str = (
        "Phase 3.9 uses real UKPN anchors and OS geospatial priors to generate "
        "candidate missing LV feeder structure. It is not observed underground "
        "UKPN cable truth."
    )

    @property
    def all_required_inputs(self) -> dict[str, DatasetInput]:
        """Return required datasets including equipment catalogues."""
        return {**self.required_inputs, **self.equipment_catalogues}


def load_phase39_config(
    config_path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
) -> Phase39Config:
    """Load and resolve the Phase 3.9 YAML config."""

    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    path = _resolve_path(config_path or DEFAULT_CONFIG_PATH, root)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    phase = raw.get("phase", {})
    paths = raw.get("paths", {})
    inputs = raw.get("inputs", {})
    equipment = raw.get("equipment_catalogues", {})
    preflight = raw.get("preflight", {})

    implementation_root = _resolve_path(paths.get("implementation_root", "implementation_root"), root)
    snapshot_root = _resolve_path(
        paths.get("snapshot_root", "implementation_root/topology/phase3_9"),
        root,
    )
    latest_snapshot_path = _resolve_path(
        paths.get("latest_snapshot_path", "implementation_root/topology/phase3_9/latest_snapshot.json"),
        root,
    )

    return Phase39Config(
        project_root=root,
        config_path=path,
        name=str(phase.get("name", "Phase 3.9 London RNM-lite")),
        region_name=str(phase.get("region_name", "London")),
        topology_source=str(
            phase.get("topology_source", "phase3_9_ukpn_anchored_london_rnm_lite")
        ),
        implementation_root=implementation_root,
        snapshot_root=snapshot_root,
        latest_snapshot_path=latest_snapshot_path,
        required_inputs=_parse_inputs(inputs.get("required", {}), root, required=True),
        optional_inputs=_parse_inputs(inputs.get("optional", {}), root, required=False),
        equipment_catalogues=_parse_inputs(equipment, root, required=True),
        expected_outputs=list(raw.get("snapshot_contract", {}).get("expected_outputs", [])),
        allow_preflight_caveats=bool(preflight.get("allow_caveats", True)),
        route_truth_status=str(
            phase.get("route_truth_status", "street_constrained_synthetic_not_observed_ukpn_cable")
        ),
        truth_statement=str(
            phase.get(
                "truth_statement",
                "Phase 3.9 uses UKPN anchors and OS geospatial priors; generated "
                "routes are candidates, not observed hidden UKPN cable truth.",
            )
        ),
    )


def _parse_inputs(raw_inputs: dict[str, Any], root: Path, *, required: bool) -> dict[str, DatasetInput]:
    parsed: dict[str, DatasetInput] = {}
    for key, value in raw_inputs.items():
        if isinstance(value, str):
            item = {"path": value}
        else:
            item = dict(value or {})
        parsed[key] = DatasetInput(
            key=key,
            path=_resolve_path(item["path"], root),
            description=str(item.get("description", key.replace("_", " "))),
            required=bool(item.get("required", required)),
            kind=str(item.get("kind", "file")),
        )
    return parsed


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path
