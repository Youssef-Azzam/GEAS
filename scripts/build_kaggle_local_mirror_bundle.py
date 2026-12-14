"""Build a Kaggle bundle that mirrors the active local LV twin run state.

The old distributed package intentionally kept only a tiny set of files.  This
builder takes the opposite posture: include the local execution inputs, active
PyLoVo prior, local1000 outputs, training notebook assets, worker launcher, and
shard plans so Kaggle runs through the same code/data path as local.

Secrets, caches, previous zip archives, and recursive bundle folders are always
excluded.  Use ``--profile full`` only when you truly want the historical project
tree as well; it is much larger and not needed for the active runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = REPO_ROOT / "kaggle_local_mirror_bundle.zip"
REPORT_JSON = REPO_ROOT / "implementation_root" / "reports" / "kaggle_local_mirror_bundle_manifest.json"
REPORT_MD = REPO_ROOT / "implementation_root" / "reports" / "kaggle_local_mirror_bundle_manifest.md"

EXCLUDED_DIR_NAMES = {
    ".agents",
    ".claude",
    ".git",
    ".pytest_cache",
    ".tmp_compile_check",
    "__pycache__",
    "distributed_kaggle_colab_bundle",
    "kaggle_local_mirror_bundle",
}
EXCLUDED_FILE_NAMES = {
    ".env",
    "distributed_kaggle_colab_bundle.zip",
    "distributed_kaggle_colab_bundle_upload_clean.zip",
    "kaggle_local_mirror_bundle.zip",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp"}
ARCHIVE_SUFFIXES = {".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz", ".tgz"}

LOCAL_RUN_TOP_LEVEL_DIRS = [
    "bridge",
    "canonicalization_lib",
    "config",
    "curriculum-pack",
    "data_dictionary",
    "erds",
    "jobs",
    "latex",
    "logs",
    "memory",
    "notebooks",
    "reports",
    "rootbox",
    "schema",
    "scripts",
    "specs",
    "src",
    "tests",
    "thesis",
    "tools",
]

ACTIVE_INPUT_PATHS = [
    "data/processed",
    "data/pylovo-main",
    "implementation_root/__init__.py",
    "implementation_root/config",
    "implementation_root/docs",
    "implementation_root/tools",
    "implementation_root/validation",
    "implementation_root/visualizations",
    "implementation_root/canonical/simbench",
    "implementation_root/canonical/dundee",
    "implementation_root/canonical/ukpn/ukpn.network_infrastructure.uk_ev_charging_stations",
    "implementation_root/canonical/ukpn/ukpn.network_infrastructure.ukpn_secondary_sites",
    "python_packages",
    "site_packages",
    "implementation_root/topology/__init__.py",
    "implementation_root/topology/phase3_9/__init__.py",
    "implementation_root/topology/phase3_9/*.py",
    "implementation_root/topology/phase3_9/snapshot=phase39_4_high_ev_repair_010",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn",
    "implementation_root/topology/phase3_9/snapshot=pylovo_backbone_uprn_simbench_100area_fix1_sleep1000_batch*",
    "implementation_root/scenario_factory/__init__.py",
    "implementation_root/scenario_factory/*.py",
    "implementation_root/scenario_factory/snapshot=pylovo_backbone_uprn_simbench_scenarios_100area_fix1_sleep1000_batch*",
    "implementation_root/solver/__init__.py",
    "implementation_root/solver/*.py",
    "implementation_root/solver/snapshot=pylovo_backbone_uprn_simbench_pf_labels_100area_fix1_sleep1000_batch*",
    "implementation_root/opf",
    "implementation_root/surrogate",
    "implementation_root/reports",
]

CONFIG_SOURCE = REPO_ROOT / "distributed_kaggle_colab_bundle" / "configs"
CONFIG_DEST_PREFIX = "configs"

KEY_REQUIRED_PATHS = [
    "scripts/run_remote_worker.py",
    "notebooks/kaggle_runtime_used_only_worker.ipynb",
    "notebooks/kaggle_local_mirror_worker.py",
    "notebooks/29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb",
    "python_packages/pandapower/__init__.py",
    "requirements_kaggle_local_mirror.txt",
    "data/processed/os/london/uprn_london.parquet",
    "data/processed/os/london/buildings_london.parquet",
    "data/processed/os/london/roads_london.parquet",
    "implementation_root/topology/phase3_9/pylovo_backbone_uprn_simbench_builder.py",
    "implementation_root/topology/phase3_9/run_pylovo_backbone_uprn_simbench_005.py",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn/electrical_edges.parquet",
    "implementation_root/topology/phase3_9/snapshot=phase39_4_high_ev_repair_010/secondary_area_containers.parquet",
    "implementation_root/scenario_factory/pylovo_backbone_uprn_simbench_scenarios.py",
    "implementation_root/solver/run_pylovo_backbone_uprn_simbench_pf_labels.py",
    "implementation_root/surrogate/datasets/pylovo_backbone_uprn_simbench_local1000_fix1/labels.parquet",
]


@dataclass(frozen=True)
class BundleFile:
    source: Path
    arcname: str
    reason: str


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def should_skip(path: Path, output_zip: Path) -> bool:
    if path == output_zip:
        return True
    if path.name in EXCLUDED_FILE_NAMES:
        return True
    if path.name.upper().startswith("ARCHIVE_"):
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if path.suffix.lower() in ARCHIVE_SUFFIXES:
        return True
    if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
        return True
    return False


def iter_files(path: Path, output_zip: Path) -> Iterable[Path]:
    if not path.exists():
        return
    if path.is_file():
        if not should_skip(path, output_zip):
            yield path
        return
    for child in path.rglob("*"):
        if child.is_file() and not should_skip(child, output_zip):
            yield child


def add_path(files: dict[str, BundleFile], pattern: str, reason: str, output_zip: Path) -> None:
    matches = list(REPO_ROOT.glob(pattern))
    for match in matches:
        for source in iter_files(match, output_zip):
            files.setdefault(rel(source), BundleFile(source=source, arcname=rel(source), reason=reason))


def add_top_level_files(files: dict[str, BundleFile], output_zip: Path) -> None:
    for source in REPO_ROOT.iterdir():
        if source.is_file() and not should_skip(source, output_zip):
            files.setdefault(rel(source), BundleFile(source=source, arcname=rel(source), reason="top_level_project_file"))


def add_config_plans(files: dict[str, BundleFile], output_zip: Path) -> None:
    if not CONFIG_SOURCE.exists():
        return
    for source in CONFIG_SOURCE.rglob("*"):
        if not source.is_file():
            continue
        if source == output_zip or source.suffix.lower() in EXCLUDED_SUFFIXES or source.suffix.lower() == ".zip":
            continue
        arcname = f"{CONFIG_DEST_PREFIX}/{source.relative_to(CONFIG_SOURCE).as_posix()}"
        files.setdefault(arcname, BundleFile(source=source, arcname=arcname, reason="remote_worker_shard_plan"))


def collect_local_run_files(output_zip: Path) -> dict[str, BundleFile]:
    files: dict[str, BundleFile] = {}
    add_top_level_files(files, output_zip)
    for directory in LOCAL_RUN_TOP_LEVEL_DIRS:
        add_path(files, directory, "project_source_and_docs", output_zip)
    for pattern in ACTIVE_INPUT_PATHS:
        add_path(files, pattern, "active_local_execution_state", output_zip)
    add_config_plans(files, output_zip)
    return files


def collect_full_files(output_zip: Path) -> dict[str, BundleFile]:
    files: dict[str, BundleFile] = {}
    for source in iter_files(REPO_ROOT, output_zip):
        files.setdefault(rel(source), BundleFile(source=source, arcname=rel(source), reason="full_project_mirror"))
    add_config_plans(files, output_zip)
    return files


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compression_for(name: str) -> int:
    lower = name.lower()
    compressed_suffixes = (".parquet", ".zip", ".gz", ".png", ".jpg", ".jpeg", ".pdf", ".pt", ".pkl")
    return zipfile.ZIP_STORED if lower.endswith(compressed_suffixes) else zipfile.ZIP_DEFLATED


def manifest_for(files: dict[str, BundleFile], profile: str, output_zip: Path, include_hashes: bool) -> dict[str, object]:
    entries = []
    total_size = 0
    for item in sorted(files.values(), key=lambda value: value.arcname):
        stat = item.source.stat()
        total_size += stat.st_size
        row = {
            "path": item.arcname,
            "source": rel(item.source) if item.source.is_relative_to(REPO_ROOT) else str(item.source),
            "size_bytes": stat.st_size,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "reason": item.reason,
        }
        if include_hashes:
            row["sha256"] = file_sha256(item.source)
        entries.append(row)
    required = {}
    for path in KEY_REQUIRED_PATHS:
        required[path] = {
            "source_exists": (REPO_ROOT / path).exists(),
            "in_bundle": path in files,
        }
    required["configs/shards_16jobs_remaining_6700_after1020_safe.csv"] = {
        "source_exists": (CONFIG_SOURCE / "shards_16jobs_remaining_6700_after1020_safe.csv").exists(),
        "in_bundle": "configs/shards_16jobs_remaining_6700_after1020_safe.csv" in files,
    }
    return {
        "artifact": "kaggle_local_mirror_bundle_manifest",
        "generated_at_utc": now_utc(),
        "profile": profile,
        "repo_root": str(REPO_ROOT),
        "output_zip": str(output_zip),
        "file_count": len(entries),
        "total_size_bytes": total_size,
        "total_size_gib": round(total_size / 1024 / 1024 / 1024, 3),
        "excluded": {
            "directories": sorted(EXCLUDED_DIR_NAMES),
            "files": sorted(EXCLUDED_FILE_NAMES),
            "suffixes": sorted(EXCLUDED_SUFFIXES | ARCHIVE_SUFFIXES),
            "note": ".env is intentionally excluded; set HF_TOKEN and other secrets in Kaggle/Colab secrets.",
        },
        "required_paths": required,
        "entries": entries,
    }


def write_report(manifest: dict[str, object], zip_size: int | None) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(manifest)
    payload["zip_size_bytes"] = zip_size
    payload["zip_size_gib"] = None if zip_size is None else round(zip_size / 1024 / 1024 / 1024, 3)
    REPORT_JSON.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    required = payload.get("required_paths", {})
    missing = [path for path, row in required.items() if not row.get("in_bundle")]
    lines = [
        "# Kaggle Local Mirror Bundle Manifest",
        "",
        f"- Generated: `{payload['generated_at_utc']}`",
        f"- Profile: `{payload['profile']}`",
        f"- Output zip: `{payload['output_zip']}`",
        f"- Files: `{payload['file_count']}`",
        f"- Source payload GiB: `{payload['total_size_gib']}`",
        f"- Zip GiB: `{payload['zip_size_gib']}`",
        f"- Required-path gaps: `{missing}`",
        "",
        "## Important Included State",
        "",
        "- Local runner, scenario factory, PF labels, OPF proxy, validation/export scripts.",
        "- Local1000 topology, scenario, label, surrogate dataset, and training run outputs.",
        "- The local PyLoVo/backbone prior `snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn`.",
        "- OS processed London data, UKPN secondary/EV snapshots, Dundee sessions, and normalized SimBench snapshots.",
        "- Kaggle/Colab worker script plus shard plan CSVs.",
        "",
        "## Intentional Exclusions",
        "",
        "- Previous zip archives and generated bundle folders.",
        "- Python caches and test caches.",
        "- `.env`; configure secrets in Kaggle/Colab instead.",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_zip(files: dict[str, BundleFile], output_zip: Path, manifest: dict[str, object]) -> None:
    if output_zip.exists():
        output_zip.unlink()
    with zipfile.ZipFile(output_zip, "w", allowZip64=True) as zf:
        total = len(files)
        for index, item in enumerate(sorted(files.values(), key=lambda value: value.arcname), start=1):
            if index == 1 or index % 1000 == 0 or index == total:
                print(f"[bundle] {index}/{total}: {item.arcname}", flush=True)
            zf.write(item.source, item.arcname, compress_type=compression_for(item.arcname), compresslevel=1)
        zf.writestr("KAGGLE_LOCAL_MIRROR_MANIFEST.json", json.dumps(manifest, indent=2, default=str), compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
        zf.writestr(
            "KAGGLE_LOCAL_MIRROR_README.md",
            "\n".join(
                [
                    "# Kaggle Local Mirror Bundle",
                    "",
                    "Install requirements, then run the worker from the extracted bundle root:",
                    "",
                    "```bash",
                    "pip install -r requirements_kaggle_local_mirror.txt",
                    "python scripts/run_remote_worker.py --worker-id worker01 --area-count 100 --area-offset 1020 --batch-size 100 --snapshot-suffix fix1_remote6700_after1020 --scenario-suite legacy --pf-mode auto --checkpoint-zip-after-batch --skip-visuals",
                    "```",
                    "",
                    "For notebook launching, edit `notebooks/kaggle_local_mirror_worker.py`.",
                    "Set `HF_TOKEN` through Kaggle/Colab secrets if uploading checkpoints.",
                ]
            ),
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=1,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--profile", choices=["local-run", "full"], default="local-run")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-hashes", action="store_true", help="Hash every payload file; slower for large bundles.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_zip = args.output_zip.resolve()
    if args.profile == "full":
        files = collect_full_files(output_zip)
    else:
        files = collect_local_run_files(output_zip)
    manifest = manifest_for(files, args.profile, output_zip, include_hashes=args.include_hashes)
    missing = [path for path, row in manifest["required_paths"].items() if not row["in_bundle"]]
    write_report(manifest, zip_size=None)
    print(json.dumps({k: manifest[k] for k in ["profile", "file_count", "total_size_gib", "output_zip"]}, indent=2), flush=True)
    if missing:
        print(f"[bundle] missing required paths: {missing}", file=sys.stderr, flush=True)
        return 2
    if args.dry_run:
        print(f"[bundle] dry run complete; report written to {REPORT_JSON}", flush=True)
        return 0
    write_zip(files, output_zip, manifest)
    zip_size = output_zip.stat().st_size
    write_report(manifest, zip_size=zip_size)
    print(f"[bundle] wrote {output_zip} ({zip_size / 1024 / 1024 / 1024:.3f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
