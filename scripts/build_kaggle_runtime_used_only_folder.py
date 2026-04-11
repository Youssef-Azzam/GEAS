"""Create a strict non-archived Kaggle folder of runtime-used local assets."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "kaggle_runtime_used_only_bundle"
REPORT_JSON = REPO_ROOT / "implementation_root" / "reports" / "kaggle_runtime_used_only_bundle_manifest.json"
REPORT_MD = REPO_ROOT / "implementation_root" / "reports" / "kaggle_runtime_used_only_bundle_manifest.md"

ARCHIVE_SUFFIXES = {".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz", ".tgz"}
SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git", ".agents", ".claude", "distributed_kaggle_colab_bundle", "kaggle_local_mirror_bundle", "kaggle_runtime_used_only_bundle"}

INCLUDE_PATTERNS = [
    "pyproject.toml",
    "uv.lock",
    "requirements_kaggle_local_mirror.txt",
    "requirements_kaggle_runtime_install_missing_only.txt",
    "README.md",
    "scripts/run_remote_worker.py",
    "scripts/export_pf_surrogate_v2_dataset.py",
    "scripts/validate_pf_surrogate_v2_outputs.py",
    "scripts/write_pf_surrogate_v2_visual_audit.py",
    "notebooks/kaggle_runtime_used_only_worker.ipynb",
    "notebooks/kaggle_local_mirror_worker.py",
    "notebooks/29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb",
    "python_packages",
    "site_packages",
    "data/processed/os/london/uprn_london.parquet",
    "data/processed/os/london/buildings_london.parquet",
    "data/processed/os/london/roads_london.parquet",
    "implementation_root/__init__.py",
    "implementation_root/topology/__init__.py",
    "implementation_root/topology/phase3_9/__init__.py",
    "implementation_root/topology/phase3_9/pylovo_backbone_uprn_simbench_builder.py",
    "implementation_root/topology/phase3_9/pylovo_backbone_uprn_simbench_profiles.py",
    "implementation_root/topology/phase3_9/pylovo_backbone_uprn_simbench_qa.py",
    "implementation_root/topology/phase3_9/run_pylovo_backbone_uprn_simbench_005.py",
    "implementation_root/topology/phase3_9/snapshot=phase39_4_high_ev_repair_010/secondary_area_containers.parquet",
    "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn/*.parquet",
    "implementation_root/topology/phase3_9/snapshot=pylovo_backbone_uprn_simbench_100area_fix1_sleep1000_batch*",
    "implementation_root/scenario_factory/__init__.py",
    "implementation_root/scenario_factory/pylovo_backbone_uprn_simbench_scenarios.py",
    "implementation_root/scenario_factory/snapshot=pylovo_backbone_uprn_simbench_scenarios_100area_fix1_sleep1000_batch*",
    "implementation_root/solver/__init__.py",
    "implementation_root/solver/stress_score.py",
    "implementation_root/solver/run_pylovo_backbone_uprn_simbench_pf_labels.py",
    "implementation_root/solver/run_pylovo_backbone_uprn_simbench_opf_proxy_labels.py",
    "implementation_root/solver/snapshot=pylovo_backbone_uprn_simbench_pf_labels_100area_fix1_sleep1000_batch*",
    "implementation_root/surrogate/datasets/pylovo_backbone_uprn_simbench_local1000_fix1",
    "implementation_root/surrogate/runs/pylovo_backbone_uprn_simbench_local1000_fix1",
    "implementation_root/canonical/simbench/simbench.1_complete_data_mixed_all_0_sw.load/snapshot=20260423T082255Z",
    "implementation_root/canonical/simbench/simbench.1_complete_data_mixed_all_0_sw.loadprofile/snapshot=20260423T082255Z",
    "implementation_root/canonical/ukpn/ukpn.network_infrastructure.uk_ev_charging_stations/snapshot=20260423T082255Z",
]

CONFIG_SOURCE_CANDIDATES = [
    REPO_ROOT / "distributed_kaggle_colab_bundle" / "configs",
    REPO_ROOT / "distributed_kaggle_colab_bundle_1" / "configs",
]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def is_archive_or_cache(path: Path) -> bool:
    if path.suffix.lower() in ARCHIVE_SUFFIXES:
        return True
    if path.name.upper().startswith("ARCHIVE_"):
        return True
    return any(part in SKIP_DIR_NAMES for part in path.parts)


def iter_files(path: Path):
    if not path.exists():
        return
    if path.is_file():
        if not is_archive_or_cache(path):
            yield path
        return
    for child in path.rglob("*"):
        if child.is_file() and not is_archive_or_cache(child):
            yield child


def collect_files() -> dict[str, Path]:
    files: dict[str, Path] = {}
    for pattern in INCLUDE_PATTERNS:
        for match in REPO_ROOT.glob(pattern):
            for source in iter_files(match):
                files.setdefault(rel(source), source)
    config_source = next((path for path in CONFIG_SOURCE_CANDIDATES if path.exists()), None)
    if config_source is not None:
        for source in config_source.rglob("*"):
            if source.is_file() and source.suffix.lower() not in ARCHIVE_SUFFIXES:
                files.setdefault(f"configs/{source.relative_to(config_source).as_posix()}", source)
    return files


def safe_clear_output_dir(path: Path) -> None:
    resolved = path.resolve()
    repo = REPO_ROOT.resolve()
    if resolved.parent != repo or resolved.name != "kaggle_runtime_used_only_bundle":
        raise ValueError(f"Refusing to clear unexpected output directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def copy_files(files: dict[str, Path]) -> None:
    safe_clear_output_dir(OUTPUT_DIR)
    total = len(files)
    for index, (arcname, source) in enumerate(sorted(files.items()), start=1):
        if index == 1 or index % 500 == 0 or index == total:
            print(f"[runtime_used_only] {index}/{total}: {arcname}", flush=True)
        target = OUTPUT_DIR / arcname
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def dir_size(path: Path) -> int:
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def write_reports(files: dict[str, Path], size_bytes: int) -> None:
    archive_entries = [
        path
        for path in files
        if Path(path).suffix.lower() in ARCHIVE_SUFFIXES
        or Path(path).name.upper().startswith("ARCHIVE_")
        or path.lower().startswith("archive ")
    ]
    required = [
        "scripts/run_remote_worker.py",
        "notebooks/kaggle_runtime_used_only_worker.ipynb",
        "notebooks/kaggle_local_mirror_worker.py",
        "python_packages/pandapower/__init__.py",
        "data/processed/os/london/uprn_london.parquet",
        "implementation_root/topology/phase3_9/snapshot=phase39_pylovo_v3_service_enriched_fix1_full_lpn/electrical_edges.parquet",
        "implementation_root/surrogate/datasets/pylovo_backbone_uprn_simbench_local1000_fix1/labels.parquet",
    ]
    missing = [path for path in required if path not in files]
    manifest = {
        "artifact": "kaggle_runtime_used_only_bundle_manifest",
        "generated_at_utc": now_utc(),
        "output_mode": "folder_no_archive_runtime_used_only",
        "output_dir": str(OUTPUT_DIR),
        "file_count": len(files),
        "size_bytes": size_bytes,
        "size_gib": round(size_bytes / 1024 / 1024 / 1024, 3),
        "archive_entries_included": archive_entries,
        "required_path_gaps": missing,
        "included_groups": [
            "runner/scenario/solver/topology code imported by the local pipeline",
            "processed OS London data used by the builder",
            "secondary-area containers used by area selection",
            "canonical SimBench normalized profile snapshots used by scenarios",
            "UK public EV station snapshot used by topology enrichment",
            "local PyLoVo prior root parquets read by builder/QA",
            "local1000 raw batches used by the training notebook",
            "local1000 surrogate dataset and model run outputs",
            "Kaggle worker launcher and shard plans",
        ],
        "entries": sorted(files),
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "KAGGLE_RUNTIME_USED_ONLY_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme = "\n".join(
        [
            "# Kaggle Runtime Used-Only Bundle",
            "",
            "Plain folder bundle. No archive files are included.",
            "",
            "Install:",
            "",
            "```bash",
            "pip install -r requirements_kaggle_local_mirror.txt",
            "```",
            "",
            "Run from the folder root:",
            "",
            "```bash",
            "python scripts/run_remote_worker.py --worker-id worker01 --area-count 100 --area-offset 1020 --batch-size 100 --snapshot-suffix fix1_remote6700_after1020 --scenario-suite legacy --pf-mode auto --checkpoint-zip-after-batch --skip-visuals",
            "```",
        ]
    )
    (OUTPUT_DIR / "KAGGLE_RUNTIME_USED_ONLY_README.md").write_text(readme, encoding="utf-8")
    REPORT_MD.write_text(
        "\n".join(
            [
                "# Kaggle Runtime Used-Only Bundle Manifest",
                "",
                f"- Generated: `{manifest['generated_at_utc']}`",
                f"- Output folder: `{manifest['output_dir']}`",
                f"- Files: `{manifest['file_count']}`",
                f"- Size GiB: `{manifest['size_gib']}`",
                f"- Archive entries included: `{len(archive_entries)}`",
                f"- Required-path gaps: `{missing}`",
                "",
                "This is the stricter bundle: runtime-used code/data/state only, with no old archive files or historical build folders.",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    files = collect_files()
    copy_files(files)
    size_bytes = dir_size(OUTPUT_DIR)
    write_reports(files, size_bytes)
    print(f"[runtime_used_only] wrote {OUTPUT_DIR} ({size_bytes / 1024 / 1024 / 1024:.3f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
