from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from tqdm import tqdm

try:
    from .os_paths import (
        default_open_roads_path,
        default_open_uprn_path,
        default_openmap_local_path,
        london_os_dir,
        processed_os_dir,
        project_path,
        sanitize_layer_name,
    )
except ImportError:
    from os_paths import (
        default_open_roads_path,
        default_open_uprn_path,
        default_openmap_local_path,
        london_os_dir,
        processed_os_dir,
        project_path,
        sanitize_layer_name,
    )


def load_london_boundary(boundary_path: Path) -> gpd.GeoDataFrame:
    if not boundary_path.exists():
        raise FileNotFoundError(
            f"London boundary not found: {boundary_path}. "
            "Run tools/os_data/extract_london_boundary.py first."
        )

    london = gpd.read_parquet(boundary_path)
    if london.crs is None:
        london = london.set_crs("EPSG:27700")
    return london.to_crs("EPSG:27700")


def is_building_layer(layer_name: str) -> bool:
    normalized = layer_name.lower().replace("_", "").replace("-", "")
    return "building" in normalized


def is_road_layer(layer_name: str, geom_type: str) -> bool:
    normalized = layer_name.lower().replace("_", "").replace("-", "")
    return "road" in normalized and "line" in geom_type.lower()


def normalize_crs(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


def write_alias(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(output_path)
    print("Saved alias:", output_path, "rows:", len(gdf))


def clip_gpkg_layers(
    path: Path,
    prefix: str,
    london: gpd.GeoDataFrame,
    out_dir: Path,
    requested_layers: set[str] | None = None,
) -> list[tuple[str, str, Path]]:
    outputs: list[tuple[str, str, Path]] = []

    if not path.exists():
        print("Missing:", path)
        return outputs

    layers = pyogrio.list_layers(path)
    bbox = tuple(london.total_bounds)

    for layer_name_raw, geom_type_raw in layers:
        layer_name = str(layer_name_raw)
        geom_type = str(geom_type_raw)

        if requested_layers and layer_name not in requested_layers:
            continue

        print(f"\nReading {path.name} layer={layer_name}")

        try:
            gdf = gpd.read_file(path, layer=layer_name, bbox=bbox)
        except Exception as exc:
            print("Failed read:", repr(exc))
            continue

        if gdf.empty:
            print("No rows in bbox")
            continue

        gdf = normalize_crs(gdf)
        gdf = gdf[gdf.geometry.notna()].copy()

        if gdf.empty:
            print("No valid geometries")
            continue

        try:
            clipped = gpd.clip(gdf, london)
        except Exception as exc:
            print("Clip failed:", repr(exc))
            continue

        if clipped.empty:
            print("No rows after clip")
            continue

        safe_layer = sanitize_layer_name(layer_name)
        out = out_dir / f"{prefix}_{safe_layer}.parquet"
        clipped.to_parquet(out)
        print("Saved:", out, "rows:", len(clipped))
        outputs.append((layer_name, geom_type, out))

    return outputs


def combine_layers(paths: list[Path]) -> gpd.GeoDataFrame:
    frames = [gpd.read_parquet(path) for path in paths]
    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:27700")

    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    if combined.crs is None:
        combined = combined.set_crs("EPSG:27700")
    return combined.to_crs("EPSG:27700")


def write_uprn_outputs(result: gpd.GeoDataFrame, out_dir: Path) -> None:
    detailed_out = out_dir / "os_open_uprn_london.parquet"
    alias_out = out_dir / "uprn_london.parquet"
    result.to_parquet(detailed_out)
    result.to_parquet(alias_out)
    print("Saved:", detailed_out, "rows:", len(result))
    print("Saved:", alias_out, "rows:", len(result))


def process_open_uprn_csv(
    open_uprn_csv: Path,
    london: gpd.GeoDataFrame,
    out_dir: Path,
    chunk_size: int,
) -> None:
    if not open_uprn_csv.exists():
        print("Missing:", open_uprn_csv)
        return

    sample = pd.read_csv(open_uprn_csv, nrows=5)
    print("Open UPRN columns:", list(sample.columns))

    cols_lower = {column.lower(): column for column in sample.columns}
    x_col = cols_lower.get("x_coordinate") or cols_lower.get("x") or cols_lower.get("easting")
    y_col = cols_lower.get("y_coordinate") or cols_lower.get("y") or cols_lower.get("northing")

    if not x_col or not y_col:
        raise RuntimeError("Could not find easting/northing columns in Open UPRN CSV.")

    minx, miny, maxx, maxy = london.total_bounds
    parts: list[gpd.GeoDataFrame] = []

    reader = pd.read_csv(open_uprn_csv, chunksize=chunk_size)
    for chunk in tqdm(reader, desc="Clipping Open UPRN chunks"):
        x = pd.to_numeric(chunk[x_col], errors="coerce")
        y = pd.to_numeric(chunk[y_col], errors="coerce")
        bbox_mask = x.between(minx, maxx) & y.between(miny, maxy)

        if not bbox_mask.any():
            continue

        subset = chunk.loc[bbox_mask].copy()
        subset[x_col] = pd.to_numeric(subset[x_col], errors="coerce")
        subset[y_col] = pd.to_numeric(subset[y_col], errors="coerce")
        subset = subset.dropna(subset=[x_col, y_col])

        if subset.empty:
            continue

        gdf = gpd.GeoDataFrame(
            subset,
            geometry=gpd.points_from_xy(subset[x_col], subset[y_col]),
            crs="EPSG:27700",
        )

        clipped = gpd.sjoin(
            gdf,
            london[["geometry"]],
            predicate="within",
            how="inner",
        ).drop(columns=["index_right"], errors="ignore")

        if not clipped.empty:
            parts.append(clipped)

    if parts:
        result = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:27700")
    else:
        result = gpd.GeoDataFrame(sample.iloc[:0].copy(), geometry=[], crs="EPSG:27700")

    write_uprn_outputs(result, out_dir)


def choose_uprn_layer(path: Path) -> str:
    layers = pyogrio.list_layers(path)
    if len(layers) == 0:
        raise RuntimeError(f"No layers found in Open UPRN GeoPackage: {path}")

    for layer_name, geom_type in layers:
        layer_text = str(layer_name).lower()
        geom_text = str(geom_type).lower()
        if "uprn" in layer_text and "point" in geom_text:
            return str(layer_name)

    for layer_name, geom_type in layers:
        if "point" in str(geom_type).lower():
            return str(layer_name)

    return str(layers[0][0])


def process_open_uprn_gpkg(
    open_uprn_gpkg: Path,
    london: gpd.GeoDataFrame,
    out_dir: Path,
) -> None:
    if not open_uprn_gpkg.exists():
        print("Missing:", open_uprn_gpkg)
        return

    layer = choose_uprn_layer(open_uprn_gpkg)
    bbox = tuple(london.total_bounds)
    print("Reading Open UPRN GeoPackage layer:", layer)

    gdf = gpd.read_file(open_uprn_gpkg, layer=layer, bbox=bbox)
    if gdf.empty:
        print("No Open UPRN rows in London bbox")
        write_uprn_outputs(gpd.GeoDataFrame(geometry=[], crs="EPSG:27700"), out_dir)
        return

    gdf = normalize_crs(gdf)
    clipped = gpd.sjoin(
        gdf,
        london[["geometry"]],
        predicate="within",
        how="inner",
    ).drop(columns=["index_right"], errors="ignore")

    write_uprn_outputs(clipped, out_dir)


def process_open_uprn(
    open_uprn_path: Path,
    london: gpd.GeoDataFrame,
    out_dir: Path,
    chunk_size: int,
) -> None:
    suffix = open_uprn_path.suffix.lower()
    if suffix == ".csv":
        process_open_uprn_csv(open_uprn_path, london, out_dir, chunk_size)
    elif suffix == ".gpkg":
        process_open_uprn_gpkg(open_uprn_path, london, out_dir)
    else:
        raise RuntimeError(
            f"Unsupported Open UPRN format: {open_uprn_path}. "
            "Expected .csv or .gpkg."
        )


def parse_layer_list(values: list[str] | None) -> set[str] | None:
    if not values:
        return None

    layers: set[str] = set()
    for value in values:
        layers.update(part.strip() for part in value.split(",") if part.strip())
    return layers or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clip OS Open Roads, OpenMap Local, and Open UPRN to the London boundary."
    )
    parser.add_argument(
        "--london-boundary",
        type=project_path,
        default=processed_os_dir() / "boundary_london_union.parquet",
        help="Processed London boundary parquet.",
    )
    parser.add_argument(
        "--open-roads",
        type=project_path,
        default=default_open_roads_path(),
        help="OS Open Roads GeoPackage.",
    )
    parser.add_argument(
        "--openmap-local",
        type=project_path,
        default=default_openmap_local_path(),
        help="OS OpenMap Local GeoPackage.",
    )
    parser.add_argument(
        "--open-uprn",
        "--open-uprn-csv",
        dest="open_uprn",
        type=project_path,
        default=default_open_uprn_path(),
        help="OS Open UPRN CSV or GeoPackage.",
    )
    parser.add_argument(
        "--out-dir",
        type=project_path,
        default=london_os_dir(),
        help="Directory for London-clipped outputs.",
    )
    parser.add_argument(
        "--roads-layers",
        nargs="*",
        help="Optional Open Roads layer names. Accepts repeated values or comma-separated names.",
    )
    parser.add_argument(
        "--openmap-layers",
        nargs="*",
        help="Optional OpenMap Local layer names. Accepts repeated values or comma-separated names.",
    )
    parser.add_argument(
        "--uprn-chunk-size",
        type=int,
        default=500_000,
        help="Rows per Open UPRN CSV chunk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    london = load_london_boundary(args.london_boundary)
    write_alias(london, args.out_dir / "boundary_london.parquet")

    road_outputs = clip_gpkg_layers(
        args.open_roads,
        "open_roads",
        london,
        args.out_dir,
        parse_layer_list(args.roads_layers),
    )

    road_alias_paths = [
        output_path
        for layer_name, geom_type, output_path in road_outputs
        if is_road_layer(layer_name, geom_type)
    ]
    if not road_alias_paths and len(road_outputs) == 1:
        road_alias_paths = [road_outputs[0][2]]
    if road_alias_paths:
        write_alias(combine_layers(road_alias_paths), args.out_dir / "roads_london.parquet")

    openmap_outputs = clip_gpkg_layers(
        args.openmap_local,
        "openmap_local",
        london,
        args.out_dir,
        parse_layer_list(args.openmap_layers),
    )

    building_paths = [
        output_path
        for layer_name, _geom_type, output_path in openmap_outputs
        if is_building_layer(layer_name)
    ]
    if building_paths:
        write_alias(combine_layers(building_paths), args.out_dir / "buildings_london.parquet")

    process_open_uprn(args.open_uprn, london, args.out_dir, args.uprn_chunk_size)


if __name__ == "__main__":
    main()
