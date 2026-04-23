from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv
import requests

try:
    from .os_paths import project_path
except ImportError:
    from os_paths import project_path


BASE = "https://api.os.uk/features/ngd/ofa/v1"
DEFAULT_COLLECTION_ID = "bld-fts-buildingpart-1"
DEFAULT_BBOX = "-0.1450,51.5150,-0.1350,51.5220"


def redacted_url(url: str) -> str:
    parts = urlsplit(url)
    query = [
        (key, "***REDACTED***" if key.lower() == "key" else value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def get_items(
    base_url: str,
    api_key: str,
    collection_id: str,
    bbox: str,
    limit: int,
    offset: int,
) -> dict:
    url = f"{base_url.rstrip('/')}/collections/{collection_id}/items"
    params = {
        "key": api_key,
        "bbox": bbox,
        "limit": limit,
        "offset": offset,
    }
    headers = {"Accept": "application/geo+json"}

    response = requests.get(url, params=params, headers=headers, timeout=60)
    print("Status:", response.status_code, "offset:", offset)
    print("URL:", redacted_url(response.url))
    response.raise_for_status()
    return response.json()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch a small OS NGD building bbox sample.")
    parser.add_argument(
        "--base-url",
        default=BASE,
        help="OS NGD API Features base URL.",
    )
    parser.add_argument(
        "--collection-id",
        default=DEFAULT_COLLECTION_ID,
        help="OS NGD building collection ID.",
    )
    parser.add_argument(
        "--bbox",
        default=DEFAULT_BBOX,
        help="Tiny lon/lat bbox: min_lon,min_lat,max_lon,max_lat.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Features per request.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=500,
        help="Safety cap for this first sample fetch.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.25,
        help="Pause between paginated requests.",
    )
    parser.add_argument(
        "--out-dir",
        type=project_path,
        default=project_path("data/raw/os_ngd/building_sample"),
        help="Output directory for the GeoJSON sample.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    api_key = os.environ.get("OS_API_KEY")
    if not api_key:
        raise RuntimeError("Set OS_API_KEY in your environment or local .env file. Do not hardcode it.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_features: list[dict] = []
    offset = 0

    while len(all_features) < args.max_features:
        data = get_items(
            args.base_url,
            api_key,
            args.collection_id,
            args.bbox,
            args.limit,
            offset,
        )
        features = data.get("features", [])
        print("Features this page:", len(features))
        all_features.extend(features)

        if len(features) < args.limit:
            break

        offset += args.limit
        time.sleep(args.sleep_seconds)

    if len(all_features) > args.max_features:
        all_features = all_features[: args.max_features]
        print("Trimmed to safety cap:", args.max_features)

    out = {
        "type": "FeatureCollection",
        "features": all_features,
    }

    out_path = args.out_dir / "building_sample.geojson"
    out_path.write_text(json.dumps(out), encoding="utf-8")

    print("Saved:", out_path)
    print("Total features:", len(all_features))


if __name__ == "__main__":
    main()
