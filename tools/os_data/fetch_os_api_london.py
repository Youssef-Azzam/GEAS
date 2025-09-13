from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv
import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import box

try:
    from .os_paths import project_path
except ImportError:
    from os_paths import project_path


NGD_BASE = "https://api.os.uk/features/ngd/ofa/v1"
PLACES_BASE = "https://api.os.uk/search/places/v1"
EPSG_27700_URI = "http://www.opengis.net/def/crs/EPSG/0/27700"

DEFAULT_NGD_COLLECTIONS = [
    "bld-fts-building-4",
    "bld-fts-buildingpart-2",
    "wtr-fts-water-3",
    "wtr-ntwk-waterlink-2",
    "wtr-fts-waterpoint-1",
    "wtr-fts-intertidalline-1",
    "wtr-fts-tidalboundary-1",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def redacted_url(url: str) -> str:
    parts = urlsplit(url)
    query = [
        (key, "***REDACTED***" if key.lower() == "key" else value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def safe_name(value: str) -> str:
    return value.replace("-", "_").replace(".", "_").lower()


def load_london_boundary(path: Path) -> gpd.GeoDataFrame:
    boundary = gpd.read_parquet(path)
    if boundary.crs is None:
        boundary = boundary.set_crs("EPSG:27700")
    return boundary.to_crs(27700)


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ngd_items(
    api_key: str,
    collection_id: str,
    bbox_27700: str,
    limit: int,
    offset: int,
) -> tuple[dict[str, Any], str, int]:
    url = f"{NGD_BASE}/collections/{collection_id}/items"
    params = {
        "key": api_key,
        "bbox": bbox_27700,
        "bbox-crs": EPSG_27700_URI,
        "crs": EPSG_27700_URI,
        "limit": limit,
        "offset": offset,
    }
    response = requests.get(url, params=params, headers={"Accept": "application/geo+json"}, timeout=90)
    response.raise_for_status()
    return response.json(), redacted_url(response.url), response.status_code


def flush_ngd_part(
    features: list[dict[str, Any]],
    out_dir: Path,
    part_index: int,
    boundary: gpd.GeoDataFrame,
    collection_id: str,
    source_api_url: str,
    fetched_at: str,
) -> tuple[int, int]:
    if not features:
        return part_index, 0

    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:27700")
    if gdf.empty:
        return part_index, 0

    boundary_geom = boundary.geometry.iloc[0]
    gdf = gdf[gdf.geometry.notna()]
    gdf = gdf[gdf.geometry.intersects(boundary_geom)].copy()
    if gdf.empty:
        return part_index, 0

    gdf["dt_source_api"] = "OS NGD API Features"
    gdf["dt_os_collection_id"] = collection_id
    gdf["dt_os_api_url_redacted"] = source_api_url
    gdf["dt_fetched_at_utc"] = fetched_at
    gdf["dt_spatial_scope"] = "London boundary intersection"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"part-{part_index:05d}.parquet"
    gdf.to_parquet(out_path)
    return part_index + 1, len(gdf)


def fetch_ngd_collection(
    api_key: str,
    collection_id: str,
    boundary: gpd.GeoDataFrame,
    out_root: Path,
    limit: int,
    chunk_features: int,
    sleep_seconds: float,
    max_pages: int | None,
    force: bool,
) -> dict[str, Any]:
    fetched_at = utc_now()
    collection_dir = out_root / "ngd_features" / safe_name(collection_id)
    parts_dir = collection_dir / "parts"
    manifest_path = collection_dir / "manifest.json"

    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("complete"):
            print(f"[NGD] {collection_id}: complete manifest exists; skipping.")
            return existing

    if force and parts_dir.exists():
        for old_part in parts_dir.glob("part-*.parquet"):
            old_part.unlink()

    minx, miny, maxx, maxy = boundary.total_bounds
    bbox_27700 = f"{minx:.2f},{miny:.2f},{maxx:.2f},{maxy:.2f}"

    offset = 0
    page_count = 0
    part_index = 0
    api_feature_count = 0
    written_feature_count = 0
    buffer: list[dict[str, Any]] = []
    last_url = ""
    errors: list[str] = []
    complete = False

    print(f"[NGD] {collection_id}: fetching bbox {bbox_27700}")
    while True:
        if max_pages is not None and page_count >= max_pages:
            print(f"[NGD] {collection_id}: stopped at max_pages={max_pages}")
            break

        try:
            data, last_url, status_code = ngd_items(api_key, collection_id, bbox_27700, limit, offset)
        except Exception as exc:
            errors.append(f"offset={offset}: {exc!r}")
            print(f"[NGD] {collection_id}: error at offset {offset}: {exc!r}")
            break

        features = data.get("features", [])
        returned = len(features)
        page_count += 1
        api_feature_count += returned
        buffer.extend(features)

        if page_count == 1 or page_count % 25 == 0:
            print(
                f"[NGD] {collection_id}: pages={page_count} "
                f"api_features={api_feature_count} written={written_feature_count}"
            )

        if len(buffer) >= chunk_features:
            part_index, rows = flush_ngd_part(
                buffer,
                parts_dir,
                part_index,
                boundary,
                collection_id,
                last_url,
                fetched_at,
            )
            written_feature_count += rows
            buffer = []

        if returned < limit:
            complete = True
            break

        offset += limit
        if sleep_seconds:
            time.sleep(sleep_seconds)

    if buffer:
        part_index, rows = flush_ngd_part(
            buffer,
            parts_dir,
            part_index,
            boundary,
            collection_id,
            last_url,
            fetched_at,
        )
        written_feature_count += rows

    manifest = {
        "collection_id": collection_id,
        "source_api": "OS NGD API Features",
        "source_base_url": NGD_BASE,
        "fetched_at_utc": fetched_at,
        "bbox_27700": bbox_27700,
        "limit": limit,
        "pages_requested": page_count,
        "api_features_returned_before_clip": api_feature_count,
        "features_written_after_london_intersection": written_feature_count,
        "part_files": part_index,
        "parts_dir": str(parts_dir),
        "last_url_redacted": last_url,
        "complete": complete and not errors,
        "errors": errors,
    }
    write_manifest(manifest_path, manifest)
    print(
        f"[NGD] {collection_id}: complete={manifest['complete']} "
        f"api_features={api_feature_count} written={written_feature_count}"
    )
    return manifest


def places_bbox(
    api_key: str,
    bbox_27700: str,
    dataset: str,
    maxresults: int,
    offset: int,
) -> tuple[dict[str, Any], str]:
    url = f"{PLACES_BASE}/bbox"
    params = {
        "key": api_key,
        "bbox": bbox_27700,
        "srs": "EPSG:27700",
        "output_srs": "EPSG:27700",
        "maxresults": maxresults,
        "offset": offset,
        "dataset": dataset,
    }
    response = requests.get(url, params=params, timeout=90)
    response.raise_for_status()
    return response.json(), redacted_url(response.url)


def flatten_place_result(result: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for dataset_key in ("DPA", "LPI"):
        payload = result.get(dataset_key)
        if not payload:
            continue
        for key, value in payload.items():
            row[f"{dataset_key.lower()}_{key.lower()}"] = value
    return row


def fetch_places_probe(
    api_key: str,
    boundary: gpd.GeoDataFrame,
    out_root: Path,
    max_tiles: int,
    max_pages_per_tile: int,
    tile_size_m: int,
    sleep_seconds: float,
) -> dict[str, Any]:
    fetched_at = utc_now()
    out_dir = out_root / "places_addressbase_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    boundary_geom = boundary.geometry.iloc[0]
    minx, miny, maxx, maxy = boundary.total_bounds

    rows: list[dict[str, Any]] = []
    tile_count = 0
    page_count = 0
    totalresults_seen: list[int] = []
    errors: list[str] = []

    y = miny
    stop = False
    while y < maxy and not stop:
        x = minx
        while x < maxx and not stop:
            tile = box(x, y, min(x + tile_size_m, maxx), min(y + tile_size_m, maxy))
            x += tile_size_m
            if not tile.intersects(boundary_geom):
                continue
            tile_count += 1
            if tile_count > max_tiles:
                stop = True
                break

            bbox_27700 = f"{tile.bounds[0]:.2f},{tile.bounds[1]:.2f},{tile.bounds[2]:.2f},{tile.bounds[3]:.2f}"
            offset = 0
            for page in range(max_pages_per_tile):
                try:
                    data, redacted = places_bbox(api_key, bbox_27700, "DPA,LPI", 100, offset)
                except Exception as exc:
                    errors.append(f"tile={bbox_27700} offset={offset}: {exc!r}")
                    break
                header = data.get("header", {})
                totalresults_seen.append(int(header.get("totalresults") or 0))
                results = data.get("results", [])
                page_count += 1
                for result in results:
                    row = flatten_place_result(result)
                    row["dt_source_api"] = "OS Places API"
                    row["dt_places_endpoint"] = "bbox"
                    row["dt_places_url_redacted"] = redacted
                    row["dt_bbox_27700"] = bbox_27700
                    row["dt_fetched_at_utc"] = fetched_at
                    rows.append(row)
                if len(results) < 100:
                    break
                offset += 100
                if sleep_seconds:
                    time.sleep(sleep_seconds)
        y += tile_size_m

    df = pd.DataFrame(rows)
    out_parquet = out_dir / "places_addressbase_probe.parquet"
    out_csv = out_dir / "places_addressbase_probe.csv"
    if not df.empty:
        df.to_parquet(out_parquet)
        df.to_csv(out_csv, index=False)

    manifest = {
        "source_api": "OS Places API",
        "source_base_url": PLACES_BASE,
        "fetched_at_utc": fetched_at,
        "scope": "London boundary intersecting 1km BBOX tiles",
        "note": (
            "OS Places BBOX is an AddressBase-backed search endpoint, not a bulk "
            "AddressBase download. BBOX requests are limited to 1 km2 and 100 results per page."
        ),
        "tile_size_m": tile_size_m,
        "tiles_requested": tile_count,
        "max_tiles": max_tiles,
        "pages_requested": page_count,
        "rows_written": len(df),
        "observed_tile_totalresults_min": min(totalresults_seen) if totalresults_seen else None,
        "observed_tile_totalresults_max": max(totalresults_seen) if totalresults_seen else None,
        "output_parquet": str(out_parquet) if out_parquet.exists() else None,
        "output_csv": str(out_csv) if out_csv.exists() else None,
        "complete": False,
        "complete_reason": (
            "Bounded probe only. Full London AddressBase extraction through Places would require "
            "many 1 km2 tiled paginated requests; OS NGD GB Address bulk supply is via OS Select+Build, "
            "not NGD API Features/Tiles."
        ),
        "errors": errors,
    }
    write_manifest(out_dir / "manifest.json", manifest)
    print(f"[PLACES] probe rows={len(df)} tiles={tile_count} pages={page_count}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch London-scoped OS API data with redacted manifests.")
    parser.add_argument(
        "--boundary",
        type=project_path,
        default=project_path("data/processed/os/boundary_london_union.parquet"),
    )
    parser.add_argument(
        "--out-root",
        type=project_path,
        default=project_path("data/processed/os_api/london"),
    )
    parser.add_argument(
        "--collections",
        nargs="*",
        default=DEFAULT_NGD_COLLECTIONS,
        help="OS NGD collection IDs to fetch.",
    )
    parser.add_argument("--skip-ngd", action="store_true")
    parser.add_argument("--skip-places", action="store_true")
    parser.add_argument("--ngd-limit", type=int, default=100)
    parser.add_argument("--ngd-chunk-features", type=int, default=5000)
    parser.add_argument("--ngd-max-pages", type=int)
    parser.add_argument("--sleep-seconds", type=float, default=0.05)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--places-max-tiles", type=int, default=4)
    parser.add_argument("--places-max-pages-per-tile", type=int, default=2)
    parser.add_argument("--places-tile-size-m", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    load_dotenv(project_path(".env"))
    args = parse_args()
    api_key = os.environ.get("OS_API_KEY")
    if not api_key:
        raise RuntimeError("Set OS_API_KEY in .env or the environment.")

    boundary = load_london_boundary(args.boundary)
    args.out_root.mkdir(parents=True, exist_ok=True)

    manifests: dict[str, Any] = {
        "generated_at_utc": utc_now(),
        "boundary": str(args.boundary),
        "out_root": str(args.out_root),
        "ngd": {},
        "places": None,
    }

    if not args.skip_ngd:
        for collection_id in args.collections:
            manifests["ngd"][collection_id] = fetch_ngd_collection(
                api_key=api_key,
                collection_id=collection_id,
                boundary=boundary,
                out_root=args.out_root,
                limit=args.ngd_limit,
                chunk_features=args.ngd_chunk_features,
                sleep_seconds=args.sleep_seconds,
                max_pages=args.ngd_max_pages,
                force=args.force,
            )

    if not args.skip_places:
        manifests["places"] = fetch_places_probe(
            api_key=api_key,
            boundary=boundary,
            out_root=args.out_root,
            max_tiles=args.places_max_tiles,
            max_pages_per_tile=args.places_max_pages_per_tile,
            tile_size_m=args.places_tile_size_m,
            sleep_seconds=args.sleep_seconds,
        )

    write_manifest(args.out_root / "os_api_london_gather_manifest.json", manifests)
    print("Saved manifest:", args.out_root / "os_api_london_gather_manifest.json")


if __name__ == "__main__":
    main()
