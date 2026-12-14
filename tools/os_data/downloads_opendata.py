from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import zipfile

from dotenv import load_dotenv
import requests
from tqdm import tqdm

try:
    from .os_paths import project_path
except ImportError:
    from os_paths import project_path


BASE_URL = "https://api.os.uk/downloads/v1"


def fetch_downloads(product_id: str, api_key: str | None = None) -> list[dict]:
    params = {"key": api_key} if api_key else None
    response = requests.get(f"{BASE_URL}/products/{product_id}/downloads", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def matches_filter(value: str | None, needle: str | None) -> bool:
    if not needle:
        return True
    if value is None:
        return False
    return needle.lower() in value.lower()


def filter_downloads(
    downloads: list[dict],
    area: str | None,
    data_format: str | None,
    file_name: str | None,
) -> list[dict]:
    return [
        item
        for item in downloads
        if matches_filter(item.get("area"), area)
        and matches_filter(item.get("format"), data_format)
        and matches_filter(item.get("fileName"), file_name)
    ]


def human_size(size: int | None) -> str:
    if size is None:
        return "unknown"

    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def print_downloads(downloads: list[dict]) -> None:
    if not downloads:
        print("No matching downloads.")
        return

    for index, item in enumerate(downloads, start=1):
        print(
            f"{index:>2}. {item.get('fileName')} | "
            f"area={item.get('area')} | "
            f"format={item.get('format')} | "
            f"subformat={item.get('subformat')} | "
            f"size={human_size(item.get('size'))}"
        )


def stream_download(url: str, output_path: Path) -> None:
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        with output_path.open("wb") as handle:
            progress = tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                desc=output_path.name,
            )
            with progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    progress.update(len(chunk))


def verify_md5(path: Path, expected_md5: str | None) -> None:
    if not expected_md5:
        return

    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    actual = digest.hexdigest()
    if actual.lower() != expected_md5.lower():
        raise RuntimeError(f"MD5 mismatch for {path}: expected {expected_md5}, got {actual}")
    print("MD5 verified:", actual)


def extract_zip(zip_path: Path, extract_dir: Path) -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)
        return [extract_dir / name for name in archive.namelist()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List or download OS OpenData files from the OS Downloads API."
    )
    parser.add_argument(
        "product_id",
        help="OS product ID, for example BoundaryLine, OpenUPRN, OpenMapLocal, OpenRoads.",
    )
    parser.add_argument("--area", help="Optional area filter, for example GB or TQ.")
    parser.add_argument(
        "--format",
        dest="data_format",
        help="Optional format filter, for example GeoPackage, CSV, or GML.",
    )
    parser.add_argument("--file-name", help="Optional file-name substring filter.")
    parser.add_argument(
        "--select",
        type=int,
        default=1,
        help="1-based index to download after filters are applied.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the selected matching file. Without this, only lists matches.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when the selected archive already exists.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract the downloaded zip into --extract-dir.",
    )
    parser.add_argument(
        "--out-dir",
        type=project_path,
        default=project_path("data/raw/os/downloads"),
        help="Directory for downloaded zip files.",
    )
    parser.add_argument(
        "--extract-dir",
        type=project_path,
        help="Directory for extracted zip contents. Defaults under --out-dir.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    api_key = os.environ.get("OS_API_KEY")
    downloads = fetch_downloads(args.product_id, api_key=api_key)
    matches = filter_downloads(downloads, args.area, args.data_format, args.file_name)
    print_downloads(matches)

    if not args.download:
        print("\nListing only. Add --download to fetch one of these files.")
        return

    if not matches:
        raise RuntimeError("No matching downloads to download.")
    if args.select < 1 or args.select > len(matches):
        raise ValueError(f"--select must be between 1 and {len(matches)}.")

    selected = matches[args.select - 1]
    file_name = selected["fileName"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / file_name

    if output_path.exists() and not args.force:
        print("Archive already exists; using local copy:", output_path)
    else:
        print("Downloading:", file_name)
        stream_download(selected["url"], output_path)
    verify_md5(output_path, selected.get("md5"))
    print("Saved:", output_path)

    if args.extract:
        extract_dir = args.extract_dir or (args.out_dir / Path(file_name).stem)
        extracted = extract_zip(output_path, extract_dir)
        print("Extracted to:", extract_dir)
        for path in extracted[:30]:
            print("  -", path)
        if len(extracted) > 30:
            print(f"  ... {len(extracted) - 30} more files")


if __name__ == "__main__":
    main()
