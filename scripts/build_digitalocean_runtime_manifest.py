"""Write the curated runtime file list used by the DigitalOcean upload script."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / "data/digital_twin_outputs/hf_downloads/intake_registry/dashboard_v3_latest_area_source_policy.csv"
DEFAULT_OUTPUT = ROOT / "deploy/digitalocean/runtime-files.txt"
DEFAULT_SOURCE_OUTPUT = ROOT / "deploy/digitalocean/source-files.txt"
DEFAULT_UPLOAD_OUTPUT = ROOT / "deploy/digitalocean/upload-files.txt"
DEFAULT_REPORT = ROOT / "deploy/digitalocean/runtime-files-report.json"


def _runtime_file(path: Path) -> bool:
    relative = path.resolve().relative_to(ROOT.resolve())
    parts = {part.lower() for part in relative.parts}
    if "manual_opf_smoke" in parts:
        return False
    if "fallback_jobs" in parts:
        return False
    if path.name.lower().startswith("manual_smoke"):
        return False
    if path.suffix.lower() in {".sqlite", ".sqlite3", ".db"} and "outputs" in parts:
        return False
    return path.is_file()


def _iter_files_no_links(directory: Path):
    for current_root, dirnames, filenames in os.walk(directory, followlinks=False):
        current = Path(current_root)
        dirnames[:] = [
            name
            for name in dirnames
            if not (current / name).is_symlink()
            and not getattr(current / name, "is_junction", lambda: False)()
            and name != "__pycache__"
        ]
        for name in filenames:
            path = current / name
            if path.is_file() and not path.is_symlink() and path.suffix != ".pyc":
                yield path


def _lexical_relative_to_root(path: Path) -> Path | None:
    """Return a repository-relative path without resolving junctions/symlinks.

    The dashboard's ``final-twin-v3`` directory is a Windows junction to an
    archived payload. Resolving paths here writes ``archive/...`` entries into
    the rsync manifest, but the Linux deployment mounts the public dashboard
    path. Preserve the requested in-repository alias while still rejecting
    paths that are lexically outside the repository.
    """

    try:
        return path.absolute().relative_to(ROOT.absolute())
    except ValueError:
        return None


def _source_files() -> set[Path]:
    files: set[Path] = set()
    root_files = [
        ROOT / ".dockerignore",
        ROOT / "docker-compose.advisory.yml",
        ROOT / "docker-compose.digitalocean.yml",
        ROOT / "pyproject.toml",
    ]
    files.update(path for path in root_files if path.is_file())

    whole_roots = [
        ROOT / "docker",
        ROOT / "src/evside_advisory_bridge",
        ROOT / "src/grid_advisory",
        ROOT / "implementation_root/advisory_service",
        ROOT / "implementation_root/solver",
        ROOT / "implementation_root/surrogate/pf_opf_v2",
        ROOT / "implementation_root/scenario_factory/v3",
        ROOT / "dashboard/src",
        ROOT / "dashboard/scripts",
    ]
    for directory in whole_roots:
        if directory.exists():
            files.update(_iter_files_no_links(directory))

    package_files = [
        ROOT / "src/__init__.py",
        ROOT / "implementation_root/__init__.py",
        ROOT / "implementation_root/surrogate/__init__.py",
        ROOT / "implementation_root/scenario_factory/__init__.py",
        ROOT / "implementation_root/topology/__init__.py",
    ]
    files.update(path for path in package_files if path.is_file())
    topology_root = ROOT / "implementation_root/topology/phase3_9"
    if topology_root.exists():
        files.update(path for path in _iter_files_no_links(topology_root) if path.suffix == ".py")
    scripts_root = ROOT / "scripts"
    if scripts_root.exists():
        files.update(path for path in _iter_files_no_links(scripts_root) if path.suffix == ".py")

    dashboard_files = [
        "index.html",
        "package.json",
        "package-lock.json",
        "vite.config.js",
        "postcss.config.js",
        "tailwind.config.js",
        "tsconfig.json",
        "jsconfig.json",
    ]
    files.update(
        ROOT / "dashboard" / name
        for name in dashboard_files
        if (ROOT / "dashboard" / name).is_file()
    )

    deploy_root = ROOT / "deploy/digitalocean"
    deploy_names = {
        "Caddyfile",
        ".env.production.example",
        "bootstrap.sh",
        "package_and_upload.sh",
        "deploy.sh",
        "backup.sh",
    }
    files.update(
        path for path in deploy_root.iterdir()
        if path.is_file() and path.name in deploy_names
    )
    return files


def build_runtime_manifest(
    *,
    policy_path: Path = DEFAULT_POLICY,
    output_path: Path = DEFAULT_OUTPUT,
    source_output_path: Path = DEFAULT_SOURCE_OUTPUT,
    upload_output_path: Path = DEFAULT_UPLOAD_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
) -> dict:
    files: set[Path] = set()
    curated_dashboard_root = ROOT / "deploy/runtime/final-twin-v3"
    dashboard_root = (
        curated_dashboard_root
        if (curated_dashboard_root / "manifest.json").is_file()
        else ROOT / "dashboard/public/data/final-twin-v3"
    )
    required_roots = [
        dashboard_root,
        ROOT / "dashboard/public/data/final-twin-v3-empirical-balanced",
        ROOT / "data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3",
        ROOT / "outputs/advisory",
        ROOT / "outputs/evside_feeder_rl",
        ROOT / "outputs/evside_portable_context_exports/evside_digital_context_xl_20260613T185936Z",
    ]
    required_files = [
        policy_path,
        ROOT / "data/project_intelligence/final_twin_advisory_snapshot_bridge.json",
        ROOT / "data/project_intelligence/final_twin_clean_scenario_policy.json",
        ROOT / "data/project_intelligence/final_twin_pf_support_coverage.json",
        ROOT / "data/project_intelligence/final_twin_opf_pf_scenario_bridge.json",
        ROOT / "data/project_intelligence/final_twin_opf_overlay_manifest.json",
        ROOT / "data/project_intelligence/final_twin_opf_fallback_validation.json",
        ROOT / "data/project_intelligence/final_twin_station_session_join_failures.csv",
        ROOT / "data/project_intelligence/final_twin_station_session_ledger_report.json",
        ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk.csv",
        ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk_report.json",
        ROOT / "data/digital_twin_outputs/final_twin/station_session_timeline.parquet",
        ROOT / "implementation_root/canonical/ukpn/ukpn.network_infrastructure.uk_ev_charging_stations/snapshot=20260423T082255Z/part-00000.parquet",
    ]
    for root in required_roots:
        if root.exists():
            files.update(path for path in root.rglob("*") if _runtime_file(path))
    files.update(path for path in required_files if path.exists() and path.is_file())

    source_roots: list[Path] = []
    missing_source_roots: list[str] = []
    policy = pd.read_csv(policy_path)
    selected_area_ids: set[str] = set()
    curated_region_index = curated_dashboard_root / "region_index.json"
    if curated_region_index.is_file():
        selected_area_ids = {
            str(row.get("secondary_area_id") or "")
            for row in json.loads(curated_region_index.read_text(encoding="utf-8"))
            if row.get("secondary_area_id")
        }
        if selected_area_ids and "secondary_area_id" in policy.columns:
            policy = policy[policy["secondary_area_id"].astype(str).isin(selected_area_ids)].copy()
    for value in sorted(set(policy["keep_root"].dropna().astype(str))):
        path = Path(value)
        if not path.exists():
            normalized = value.replace("\\", "/")
            marker = normalized.find("data/")
            path = ROOT / normalized[marker:] if marker >= 0 else path
        if not path.exists():
            missing_source_roots.append(value)
            continue
        source_roots.append(path)
        files.update(item for item in path.rglob("*") if _runtime_file(item))

    relative_files = sorted(
        relative.as_posix()
        for path in files
        if (relative := _lexical_relative_to_root(path)) is not None
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(relative_files) + "\n", encoding="utf-8")
    runtime_bytes = sum((ROOT / path).stat().st_size for path in relative_files)
    source_relative_files = sorted(
        relative.as_posix()
        for path in _source_files()
        if (relative := _lexical_relative_to_root(path)) is not None
    )
    source_output_path.write_text("\n".join(source_relative_files) + "\n", encoding="utf-8")
    upload_relative_files = sorted(set(relative_files) | set(source_relative_files))
    upload_output_path.write_text("\n".join(upload_relative_files) + "\n", encoding="utf-8")
    source_bytes = sum((ROOT / path).stat().st_size for path in source_relative_files)
    total_bytes = sum((ROOT / path).stat().st_size for path in upload_relative_files)
    report = {
        "schema_version": "digitaltwin.digitalocean_runtime_manifest.v1",
        "runtime_file_count": len(relative_files),
        "source_file_count": len(source_relative_files),
        "upload_file_count": len(upload_relative_files),
        "runtime_bytes": runtime_bytes,
        "runtime_gib": round(runtime_bytes / 1024**3, 3),
        "source_bytes": source_bytes,
        "source_mib": round(source_bytes / 1024**2, 3),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / 1024**3, 3),
        "total_decimal_gb": round(total_bytes / 1_000_000_000, 3),
        "total_mib": round(total_bytes / 1024**2, 1),
        "policy_source_root_count": len(source_roots),
        "missing_policy_source_root_count": len(missing_source_roots),
        "dashboard_runtime_root": str(dashboard_root),
        "selected_area_count": len(selected_area_ids),
        "missing_policy_source_roots": missing_source_roots,
        "runtime_output": str(output_path),
        "source_output": str(source_output_path),
        "upload_output": str(upload_output_path),
        "exclusion_boundary": (
            "The 274 GiB research data tree, archives, notebooks, screenshots, legacy snapshots, "
            "transient manual-smoke outputs, and local fallback-job runs are not uploaded. "
            "The upload list contains only "
            "runtime source, current dashboard payloads, active model/evidence artifacts, and "
            "policy-referenced source roots that exist locally."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-output", type=Path, default=DEFAULT_SOURCE_OUTPUT)
    parser.add_argument("--upload-output", type=Path, default=DEFAULT_UPLOAD_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    print(
        json.dumps(
            build_runtime_manifest(
                policy_path=args.policy,
                output_path=args.output,
                source_output_path=args.source_output,
                upload_output_path=args.upload_output,
                report_path=args.report,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
