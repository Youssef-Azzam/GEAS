from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pyogrio

try:
    from .os_paths import (
        default_boundary_line_path,
        default_open_roads_path,
        default_openmap_local_path,
        project_path,
    )
except ImportError:
    from os_paths import (
        default_boundary_line_path,
        default_open_roads_path,
        default_openmap_local_path,
        project_path,
    )


def default_files() -> list[Path]:
    return [
        default_open_roads_path(),
        default_openmap_local_path(),
        default_boundary_line_path(),
    ]


def inspect_gpkg(path: Path, sample_rows: int) -> None:
    print("\n" + "=" * 100)
    print(f"FILE: {path}")

    if not path.exists():
        print("MISSING")
        return

    layers = pyogrio.list_layers(path)
    print("LAYERS:")
    for layer_name, geom_type in layers:
        print(f"  - {layer_name} | {geom_type}")

    for layer_name, geom_type in layers:
        print("\n" + "-" * 80)
        print(f"SAMPLE LAYER: {layer_name} | {geom_type}")
        try:
            gdf = gpd.read_file(path, layer=layer_name, rows=sample_rows)
            print("CRS:", gdf.crs)
            print("COLUMNS:", list(gdf.columns))
            print(gdf.head(sample_rows))
        except Exception as exc:
            print("FAILED:", repr(exc))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect layers and sample rows from downloaded OS GeoPackage files."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=project_path,
        help="Optional GeoPackage paths. Defaults to known OS download locations.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=5,
        help="Number of sample rows to print per layer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = args.files or default_files()

    for path in files:
        inspect_gpkg(path, args.sample_rows)


if __name__ == "__main__":
    main()
