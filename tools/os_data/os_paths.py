from __future__ import annotations

from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path: Path | str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def first_existing(
    candidates: Iterable[Path | str],
    glob_patterns: Iterable[str] = (),
    default: Path | str | None = None,
) -> Path:
    normalized = [project_path(path) for path in candidates]

    for path in normalized:
        if path.exists():
            return path

    for pattern in glob_patterns:
        for match in sorted(PROJECT_ROOT.glob(pattern)):
            if match.is_file():
                return match

    if default is not None:
        return project_path(default)

    if normalized:
        return normalized[0]

    raise ValueError("No path candidates were provided.")


def default_open_roads_path() -> Path:
    return first_existing(
        [
            "data/raw/os/open_roads/oproad_gb.gpkg",
            "data/Data/oproad_gb.gpkg",
        ],
        glob_patterns=[
            "data/**/oproad*.gpkg",
            "data/**/*open*road*.gpkg",
        ],
        default="data/raw/os/open_roads/oproad_gb.gpkg",
    )


def default_openmap_local_path() -> Path:
    return first_existing(
        [
            "data/raw/os/openmap_local/openmap_local.gpkg",
        ],
        glob_patterns=[
            "data/raw/os/openmap_local/*.gpkg",
            "data/**/*openmap*.gpkg",
            "data/**/*open_map*.gpkg",
        ],
        default="data/raw/os/openmap_local/openmap_local.gpkg",
    )


def default_boundary_line_path() -> Path:
    return first_existing(
        [
            "data/raw/os/boundary_line/boundary_line.gpkg",
            "data/raw/os/boundary_line/bdline_gml3_gb/Data/INSPIRE_AdministrativeUnit.gml",
        ],
        glob_patterns=[
            "data/raw/os/boundary_line/**/*.gpkg",
            "data/raw/os/boundary_line/**/*.gml",
            "data/raw/os/boundary_line/**/*.shp",
        ],
        default="data/raw/os/boundary_line/boundary_line.gpkg",
    )


def default_open_uprn_path() -> Path:
    return first_existing(
        [
            "data/raw/os/open_uprn/os_open_uprn.csv",
            "data/raw/os/open_uprn/os_open_uprn.gpkg",
            "data/raw/os/open_uprn/osopenuprn_202604.gpkg",
        ],
        glob_patterns=[
            "data/raw/os/open_uprn/*.csv",
            "data/raw/os/open_uprn/*.gpkg",
            "data/**/OS_OPEN_UPRN*.csv",
            "data/**/OS_OPEN_UPRN*.gpkg",
            "data/**/*uprn*.csv",
            "data/**/*uprn*.gpkg",
        ],
        default="data/raw/os/open_uprn/os_open_uprn.csv",
    )


def processed_os_dir() -> Path:
    return PROJECT_ROOT / "data/processed/os"


def london_os_dir() -> Path:
    return processed_os_dir() / "london"


def sanitize_layer_name(layer_name: str) -> str:
    return "".join(
        ch if ch.isalnum() or ch in "_-" else "_"
        for ch in layer_name.lower()
    )
