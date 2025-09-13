from __future__ import annotations

import argparse

import geopandas as gpd

try:
    from .os_paths import project_path
except ImportError:
    from os_paths import project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert OS NGD building GeoJSON sample to Parquet/GPKG.")
    parser.add_argument(
        "--src",
        type=project_path,
        default=project_path("data/raw/os_ngd/building_sample/building_sample.geojson"),
        help="Source GeoJSON sample.",
    )
    parser.add_argument(
        "--out-dir",
        type=project_path,
        default=project_path("data/processed/os_ngd"),
        help="Output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.src.exists():
        raise FileNotFoundError(f"Building sample not found: {args.src}")

    gdf = gpd.read_file(args.src)

    print("Rows:", len(gdf))
    print("CRS:", gdf.crs)
    print("Columns:", list(gdf.columns))
    print(gdf.head())

    if gdf.empty:
        print("No features to save.")
        return

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs("EPSG:27700")

    out_parquet = args.out_dir / "building_sample.parquet"
    out_gpkg = args.out_dir / "building_sample.gpkg"

    gdf.to_parquet(out_parquet)
    gdf.to_file(out_gpkg, driver="GPKG", layer="building_sample")

    print("Saved:", out_parquet)
    print("Saved:", out_gpkg)


if __name__ == "__main__":
    main()
