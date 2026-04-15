#!/usr/bin/env python
"""Create a SHA256 manifest for an archive partition.

Usage:
  python scripts/archive/build_archive_checksum_manifest.py --root <folder> --output <manifest.jsonl>

The output is JSON Lines: one record per file with relative path, byte size, and
SHA256 hash. Use it before and after uploading a cold archive partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Folder or single file to hash.")
    parser.add_argument("--output", required=True, help="Output JSONL manifest path.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of files for smoke testing.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if not root.exists():
        raise FileNotFoundError(root)

    files = [root] if root.is_file() else list(iter_files(root))
    if args.limit and args.limit > 0:
        files = files[: args.limit]

    header = {
        "type": "archive_checksum_manifest_header",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "file_count_planned": len(files),
        "chunk_size": CHUNK_SIZE,
    }

    total_bytes = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(header, sort_keys=True) + "\n")
        for index, path in enumerate(files, start=1):
            size = path.stat().st_size
            total_bytes += size
            rel = path.name if root.is_file() else str(path.relative_to(root)).replace("\\", "/")
            record = {
                "type": "file",
                "index": index,
                "relative_path": rel,
                "bytes": size,
                "sha256": sha256_file(path),
            }
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            if index % 100 == 0:
                print(f"hashed {index}/{len(files)} files")
        footer = {
            "type": "archive_checksum_manifest_footer",
            "file_count": len(files),
            "total_bytes": total_bytes,
        }
        handle.write(json.dumps(footer, sort_keys=True) + "\n")

    print(json.dumps({"output": str(output), "files": len(files), "bytes": total_bytes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
