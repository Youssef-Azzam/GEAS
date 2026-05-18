"""Create a non-archived Kaggle folder with only local-use runtime state."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_kaggle_local_mirror_bundle import (
    collect_local_run_files,
    manifest_for,
)


OUTPUT_DIR = REPO_ROOT / "kaggle_local_mirror_bundle"
REPORT_JSON = REPO_ROOT / "implementation_root" / "reports" / "kaggle_local_used_only_folder_manifest.json"
REPORT_MD = REPO_ROOT / "implementation_root" / "reports" / "kaggle_local_used_only_folder_manifest.md"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_clear_output_dir(path: Path) -> None:
    resolved = path.resolve()
    repo = REPO_ROOT.resolve()
    if resolved.parent != repo or resolved.name != "kaggle_local_mirror_bundle":
        raise ValueError(f"Refusing to clear unexpected output directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def copy_files(files: dict, output_dir: Path) -> None:
    total = len(files)
    for index, item in enumerate(sorted(files.values(), key=lambda value: value.arcname), start=1):
        if index == 1 or index % 1000 == 0 or index == total:
            print(f"[folder_bundle] {index}/{total}: {item.arcname}", flush=True)
        target = output_dir / item.arcname
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.source, target)
    manifest_target = output_dir / "KAGGLE_LOCAL_USED_ONLY_MANIFEST.json"
    readme_target = output_dir / "KAGGLE_LOCAL_USED_ONLY_README.md"
    manifest_target.write_text(REPORT_JSON.read_text(encoding="utf-8"), encoding="utf-8")
    readme_target.write_text(
        "\n".join(
            [
                "# Kaggle Local Used-Only Folder",
                "",
                "This is a plain folder, not an archive. It excludes previous zip/tar/7z archives, caches, secrets, and old archive folders.",
                "",
                "Install requirements from the folder root:",
                "",
                "```bash",
                "pip install -r requirements_kaggle_local_mirror.txt",
                "```",
                "",
                "Run a worker from the folder root:",
                "",
                "```bash",
                "python scripts/run_remote_worker.py --worker-id worker01 --area-count 100 --area-offset 1020 --batch-size 100 --snapshot-suffix fix1_remote6700_after1020 --scenario-suite legacy --pf-mode auto --checkpoint-zip-after-batch --skip-visuals",
                "```",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    placeholder_zip = REPO_ROOT / "_not_created_no_archive_placeholder.zip"
    files = collect_local_run_files(placeholder_zip)
    manifest = manifest_for(files, "local-run-folder-no-archives", placeholder_zip, include_hashes=False)
    manifest["artifact"] = "kaggle_local_used_only_folder_manifest"
    manifest["generated_at_utc"] = now_utc()
    manifest["output_mode"] = "folder_no_archive"
    manifest["output_dir"] = str(OUTPUT_DIR)
    manifest["output_zip"] = None
    manifest["archive_entries_included"] = [
        entry["path"]
        for entry in manifest["entries"]
        if Path(entry["path"]).suffix.lower() in {".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz", ".tgz"}
        or entry["path"].lower().startswith("archive ")
        or Path(entry["path"]).name.upper().startswith("ARCHIVE_")
    ]
    missing = [path for path, row in manifest["required_paths"].items() if not row.get("in_bundle")]
    if missing:
        print(f"[folder_bundle] missing required paths: {missing}", file=sys.stderr, flush=True)
        return 2
    if manifest["archive_entries_included"]:
        print(f"[folder_bundle] archive entries unexpectedly included: {manifest['archive_entries_included'][:20]}", file=sys.stderr, flush=True)
        return 3

    write_json(REPORT_JSON, manifest)
    lines = [
        "# Kaggle Local Used-Only Folder Manifest",
        "",
        f"- Generated: `{manifest['generated_at_utc']}`",
        f"- Output mode: `{manifest['output_mode']}`",
        f"- Output folder: `{manifest['output_dir']}`",
        f"- Files: `{manifest['file_count']}`",
        f"- Payload GiB: `{manifest['total_size_gib']}`",
        "- Archive entries included: `0`",
        "- Required-path gaps: `[]`",
        "",
        "This folder contains the local-use runtime state only: active code, active inputs, the local PyLoVo prior, local1000 outputs, surrogate dataset/runs, notebook, worker launcher, and shard plans.",
    ]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")

    safe_clear_output_dir(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copy_files(files, OUTPUT_DIR)
    print(f"[folder_bundle] wrote folder: {OUTPUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
