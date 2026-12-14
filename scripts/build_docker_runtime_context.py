"""Build a small, deterministic Docker context from the deployment source manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_OUTPUT = ROOT / "deploy/digitalocean/source-files.txt"
DEFAULT_DESTINATION = ROOT / ".docker-runtime-context"
DEFAULT_REPORT = ROOT / "deploy/digitalocean/docker-runtime-context-report.json"


def build_context(
    *,
    destination: Path = DEFAULT_DESTINATION,
    source_manifest: Path = DEFAULT_SOURCE_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
) -> dict:
    root = ROOT.resolve()
    destination = destination.resolve()
    if not destination.is_relative_to(root) or destination == root:
        raise ValueError(f"Refusing unsafe Docker context destination: {destination}")

    if not source_manifest.is_file():
        raise FileNotFoundError(
            f"Missing {source_manifest}. Generate it with "
            "scripts/build_digitalocean_runtime_manifest.py before building the Docker context."
        )
    relative_files = [
        line.strip()
        for line in source_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    copied_bytes = 0
    copied_files = 0
    for relative_name in relative_files:
        source = (root / relative_name).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise FileNotFoundError(f"Invalid source manifest entry: {relative_name}")
        target = destination / relative_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied_bytes += source.stat().st_size
        copied_files += 1

    report = {
        "schema_version": "digitaltwin.docker_runtime_context.v1",
        "destination": str(destination),
        "source_manifest": str(source_manifest),
        "file_count": copied_files,
        "bytes": copied_bytes,
        "mib": round(copied_bytes / 1024**2, 3),
        "boundary": (
            "Source-only Docker build context. Runtime datasets, model artifacts, archives, "
            "notebooks, caches, and EV-side research trees are excluded and mounted separately."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    print(
        json.dumps(
            build_context(
                destination=args.destination,
                source_manifest=args.source_manifest,
                report_path=args.report,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
