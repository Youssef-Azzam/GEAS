from __future__ import annotations

import argparse
from pathlib import Path
import re

import geopandas as gpd
import pandas as pd
import pyogrio

try:
    from .os_paths import PROJECT_ROOT, default_boundary_line_path, processed_os_dir, project_path
except ImportError:
    from os_paths import PROJECT_ROOT, default_boundary_line_path, processed_os_dir, project_path


DEFAULT_PATTERN = r"London|Greater London"


def name_like_columns(gdf: gpd.GeoDataFrame) -> list[str]:
    candidates: list[str] = []
    for column in gdf.columns:
        if column == gdf.geometry.name:
            continue

        lower = column.lower()
        if (
            "name" in lower
            or lower.endswith("nm")
            or lower in {"text", "localisedcharacterstring", "localizedcharacterstring"}
            or "label" in lower
            or "title" in lower
            or "descript" in lower
        ):
            candidates.append(column)

    return candidates


def find_london_rows(
    gdf: gpd.GeoDataFrame,
    pattern: str,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    name_cols = name_like_columns(gdf)

    # Boundary-Line INSPIRE encodes the 33 London local authorities as E09 codes.
    # Prefer this exact signal over a broad text search, which would also match
    # places such as London Colney or Londonderry.
    if "nationalCode" in gdf.columns:
        e09_mask = gdf["nationalCode"].astype(str).str.match(r"^E09\d{6}$", na=False)
        if e09_mask.any():
            return gdf.loc[e09_mask].copy(), name_cols

    matches: list[gpd.GeoDataFrame] = []

    for column in name_cols:
        mask = gdf[column].astype(str).str.contains(pattern, case=False, na=False, regex=True)
        if mask.any():
            matches.append(gdf.loc[mask].copy())

    if not matches:
        return gpd.GeoDataFrame(columns=gdf.columns, crs=gdf.crs), name_cols

    return gpd.GeoDataFrame(pd.concat(matches, ignore_index=True), crs=gdf.crs), name_cols


def read_london_from_layer(
    boundary_gpkg: Path,
    layer: str,
    pattern: str,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, list[str]]:
    print("Reading layer:", layer)
    gdf = gpd.read_file(boundary_gpkg, layer=layer)
    print("Rows:", len(gdf))
    print("Columns:", list(gdf.columns))
    print(gdf.head())

    london, name_cols = find_london_rows(gdf, pattern)
    print("Name-like columns:", name_cols)
    print("London matches:", len(london))
    return gdf, london, name_cols


def auto_find_london(
    boundary_gpkg: Path,
    pattern: str,
) -> tuple[str, gpd.GeoDataFrame, gpd.GeoDataFrame, list[str]]:
    layers = pyogrio.list_layers(boundary_gpkg)
    print("Available layers:")
    for layer, geom_type in layers:
        print(layer, geom_type)

    for layer, _geom_type in layers:
        try:
            gdf = gpd.read_file(boundary_gpkg, layer=layer)
        except Exception as exc:
            print(f"Failed to read layer {layer}: {exc!r}")
            continue

        london, name_cols = find_london_rows(gdf, pattern)
        if not london.empty:
            print("Auto-selected layer:", layer)
            print("Name-like columns:", name_cols)
            print("London matches:", len(london))
            print(london.head())
            return str(layer), gdf, london, name_cols

    first_layer = str(layers[0][0]) if len(layers) else "<none>"
    raise RuntimeError(
        "Could not auto-find London boundary. "
        f"Tried pattern {pattern!r}. Inspect layer names/columns and rerun with --layer. "
        f"First layer was: {first_layer}"
    )


def save_boundary_outputs(london: gpd.GeoDataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if london.crs is None:
        london = london.set_crs("EPSG:27700")
    london = london.to_crs("EPSG:27700")
    london = london[london.geometry.notna()].copy()
    london["_geometry_wkb"] = london.geometry.to_wkb()
    london = london.drop_duplicates(subset=["_geometry_wkb"]).drop(columns=["_geometry_wkb"])

    london_union = london.dissolve().reset_index(drop=True)

    london_parts_gpkg = out_dir / "boundary_london_parts.gpkg"
    london_union_gpkg = out_dir / "boundary_london_union.gpkg"
    london_union_parquet = out_dir / "boundary_london_union.parquet"
    london_alias_parquet = out_dir / "boundary_london.parquet"

    for gpkg_path in (london_parts_gpkg, london_union_gpkg):
        for existing_path in (gpkg_path, Path(f"{gpkg_path}-journal")):
            if existing_path.exists():
                existing_path.unlink()

    london.to_file(london_parts_gpkg, driver="GPKG", layer="boundary_london_parts")
    london_union.to_file(london_union_gpkg, driver="GPKG", layer="boundary_london_union")
    london_union.to_parquet(london_union_parquet)
    london_union.to_parquet(london_alias_parquet)

    print("Saved:", london_parts_gpkg)
    print("Saved:", london_union_gpkg)
    print("Saved:", london_union_parquet)
    print("Saved:", london_alias_parquet)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a London boundary from OS Boundary-Line.")
    parser.add_argument(
        "--boundary-gpkg",
        type=project_path,
        default=default_boundary_line_path(),
        help="Boundary-Line GeoPackage path.",
    )
    parser.add_argument(
        "--layer",
        help="Boundary-Line layer to read. If omitted, all layers are searched for London rows.",
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help="Regex used against name-like columns to identify London rows.",
    )
    parser.add_argument(
        "--out-dir",
        type=project_path,
        default=processed_os_dir(),
        help="Directory for processed boundary outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.boundary_gpkg.exists():
        found = sorted(
            path
            for pattern in (
                "data/**/*boundary*.gpkg",
                "data/**/*bdline*.gpkg",
                "data/**/*boundary*.gml",
                "data/**/*bdline*.gml",
                "data/**/*boundary*.shp",
                "data/**/*bdline*.shp",
            )
            for path in PROJECT_ROOT.glob(pattern)
            if path.is_file()
        )
        candidates = "\n".join(f"  - {path}" for path in found[:20]) or "  - none found under data/"
        raise FileNotFoundError(
            "Boundary-Line dataset not found.\n"
            f"Expected default path: {args.boundary_gpkg}\n"
            f"Discovered candidates:\n{candidates}\n\n"
            "Next steps:\n"
            "  1. Download Boundary-Line from OS Downloads API or OS Data Hub.\n"
            "  2. Put the extracted GeoPackage at data/raw/os/boundary_line/boundary_line.gpkg, or\n"
            "  3. Rerun with --boundary-gpkg path/to/your_boundary_line_file.gpkg.\n\n"
            "To list OS download candidates, run:\n"
            "  python tools/os_data/downloads_opendata.py BoundaryLine --format GeoPackage\n"
        )

    re.compile(args.pattern)

    if args.layer:
        _gdf, london, _name_cols = read_london_from_layer(
            args.boundary_gpkg,
            args.layer,
            args.pattern,
        )
        if london.empty:
            raise RuntimeError(
                f"Layer {args.layer!r} did not contain rows matching {args.pattern!r}."
            )
    else:
        _layer, _gdf, london, _name_cols = auto_find_london(args.boundary_gpkg, args.pattern)

    save_boundary_outputs(london, args.out_dir)


if __name__ == "__main__":
    main()
