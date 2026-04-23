from __future__ import annotations

import argparse
import os
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv
import requests


BASE = "https://api.os.uk/features/ngd/ofa/v1"


def redacted_url(url: str) -> str:
    parts = urlsplit(url)
    query = [
        (key, "***REDACTED***" if key.lower() == "key" else value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def collection_matches(collection: dict, keywords: tuple[str, ...]) -> bool:
    cid = collection.get("id", "")
    title = collection.get("title", "")
    desc = collection.get("description", "")
    text = f"{cid} {title} {desc}".lower()
    return any(keyword in text for keyword in keywords)


def print_matches(label: str, collections: list[dict], keywords: tuple[str, ...]) -> None:
    print(f"\n{label}:")
    for collection in collections:
        if collection_matches(collection, keywords):
            cid = collection.get("id", "")
            title = collection.get("title", "")
            print(f"- {cid} | {title}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover OS NGD API feature collections.")
    parser.add_argument(
        "--base-url",
        default=BASE,
        help="OS NGD API Features base URL.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    api_key = os.environ.get("OS_API_KEY")
    if not api_key:
        raise RuntimeError("Set OS_API_KEY in your environment or local .env file. Do not hardcode it.")

    url = f"{args.base_url.rstrip('/')}/collections"
    params = {"key": api_key}

    response = requests.get(url, params=params, timeout=60)
    print("Status:", response.status_code)
    print("URL:", redacted_url(response.url))
    response.raise_for_status()

    data = response.json()
    collections = data.get("collections", [])

    print_matches(
        "Building-related collections",
        collections,
        ("building", "bld"),
    )
    print_matches(
        "Transport-related collections",
        collections,
        ("transport", "road", "path", "rail"),
    )
    print_matches(
        "Water-related collections",
        collections,
        ("water", "river"),
    )


if __name__ == "__main__":
    main()
