"""Stage PF surrogate v2 checkpoint/output ZIPs for notebook 30.

The training notebook discovers completed batches from canonical project
folders, not from arbitrary download folders.  This utility keeps downloaded
ZIPs as immutable evidence, validates each batch inside them, and extracts
accepted snapshots into:

* implementation_root/solver
* implementation_root/topology/phase3_9
* implementation_root/scenario_factory
* implementation_root/reports

It is intentionally conservative: existing identical files are skipped, while
existing differing files are never overwritten and are written to quarantine.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import posixpath
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_PF_FILES = (
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
    "run_manifest.json",
)

PROJECT_PREFIX = "implementation_root/"
WRAPPED_PROJECT_PREFIX = "distributed_kaggle_colab_bundle/implementation_root/"
PF_LABEL_PREFIX = "snapshot=pylovo_backbone_uprn_simbench_pf_labels_"
TOPOLOGY_PREFIX = "snapshot=pylovo_backbone_uprn_simbench_"
SCENARIO_PREFIX = "snapshot=pylovo_backbone_uprn_simbench_scenarios_"
DEFAULT_NAME_TOKENS = ("full6700_b50", "recovery39", "recovery_b50")


@dataclass(frozen=True)
class ValidRoot:
    zip_path: Path
    root_rel: str
    root_name: str
    suffix: str
    topology_rel: str
    scenario_rel: str
    worker_id: str
    shard_id: str
    batch_index: int | None
    area_offset: int | None
    actual_area_count: int
    expected_label_count: int
    actual_label_count: int
    node_row_count: int
    edge_row_count: int
    scenario_suite: str
    pf_detail_mode: str
    snapshot_suffix: str


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def csv_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_text(row.get(key)) for key in fieldnames})


def find_project_root(start: Path) -> Path:
    start = start.resolve()
    candidates = [start, *start.parents]
    for candidate in candidates:
        if (candidate / "implementation_root").exists():
            return candidate
    return start


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_safe_zip_name(name: str) -> bool:
    if not name or name.endswith("/"):
        return False
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        return False
    parts = normalized.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def canonical_member_name(name: str) -> str | None:
    if not is_safe_zip_name(name):
        return None
    normalized = posixpath.normpath(name.replace("\\", "/"))
    if normalized.startswith(WRAPPED_PROJECT_PREFIX):
        return PROJECT_PREFIX + normalized[len(WRAPPED_PROJECT_PREFIX) :]
    if normalized.startswith(PROJECT_PREFIX):
        return normalized
    return None


def read_json_from_zip(
    archive: zipfile.ZipFile,
    member_map: dict[str, zipfile.ZipInfo],
    canonical_name: str,
) -> dict[str, Any]:
    info = member_map.get(canonical_name)
    if not info:
        return {}
    try:
        return json.loads(archive.read(info).decode("utf-8"))
    except Exception:
        return {}


def parquet_row_count_from_zip(
    archive: zipfile.ZipFile,
    member_map: dict[str, zipfile.ZipInfo],
    canonical_name: str,
) -> int:
    info = member_map.get(canonical_name)
    if not info:
        return 0
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # pragma: no cover - exercised in environment checks.
        raise RuntimeError("pyarrow is required to validate parquet row counts") from exc
    data = archive.read(info)
    return int(pq.ParquetFile(io.BytesIO(data)).metadata.num_rows)


def parse_int(pattern: str, text: str) -> int | None:
    match = re.search(pattern, text)
    if not match:
        return None
    return int(match.group(1))


def suffix_from_root_name(root_name: str) -> str:
    if root_name.startswith(PF_LABEL_PREFIX):
        return root_name.replace(PF_LABEL_PREFIX, "", 1)
    return root_name


def canonical_topology_rel(suffix: str) -> str:
    return f"implementation_root/topology/phase3_9/{TOPOLOGY_PREFIX}{suffix}"


def canonical_scenario_rel(suffix: str) -> str:
    return f"implementation_root/scenario_factory/{SCENARIO_PREFIX}{suffix}"


def snapshot_name_is_accepted(root_name: str, tokens: tuple[str, ...]) -> bool:
    lowered = root_name.lower()
    return any(token.lower() in lowered for token in tokens)


def discover_zip_member_map(zip_path: Path) -> tuple[dict[str, zipfile.ZipInfo], list[dict[str, Any]]]:
    member_map: dict[str, zipfile.ZipInfo] = {}
    quarantine: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            canonical = canonical_member_name(info.filename)
            if canonical is None:
                if not info.is_dir():
                    quarantine.append(
                        {
                            "zip_path": str(zip_path),
                            "member": info.filename,
                            "reason": "unsafe_or_non_project_member",
                        }
                    )
                continue
            existing = member_map.get(canonical)
            if existing and existing.CRC != info.CRC:
                quarantine.append(
                    {
                        "zip_path": str(zip_path),
                        "member": info.filename,
                        "canonical_member": canonical,
                        "reason": "duplicate_canonical_member_crc_conflict",
                    }
                )
                continue
            member_map[canonical] = info
    return member_map, quarantine


def validate_roots_in_zip(
    zip_path: Path,
    accepted_name_tokens: tuple[str, ...],
) -> tuple[list[ValidRoot], list[dict[str, Any]], list[dict[str, Any]]]:
    valid_roots: list[ValidRoot] = []
    zip_rows: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    member_map, member_quarantine = discover_zip_member_map(zip_path)
    quarantine.extend(member_quarantine)
    label_files = sorted(name for name in member_map if name.endswith("/labels.parquet"))

    with zipfile.ZipFile(zip_path) as archive:
        for labels_member in label_files:
            root_rel = labels_member.rsplit("/", 1)[0]
            if not root_rel.startswith("implementation_root/solver/"):
                continue
            root_name = root_rel.rsplit("/", 1)[-1]
            suffix = suffix_from_root_name(root_name)
            topology_rel = canonical_topology_rel(suffix)
            scenario_rel = canonical_scenario_rel(suffix)

            missing_required = []
            for filename in REQUIRED_PF_FILES:
                member_name = f"{root_rel}/{filename}"
                info = member_map.get(member_name)
                if not info or info.file_size <= 0:
                    missing_required.append(filename)

            manifest = read_json_from_zip(archive, member_map, f"{root_rel}/run_manifest.json")
            topology_manifest = read_json_from_zip(archive, member_map, f"{topology_rel}/run_manifest.json")
            scenario_report = read_json_from_zip(
                archive,
                member_map,
                f"{scenario_rel}/scenario_generation_report.json",
            )
            scenario_suite = str(
                manifest.get("scenario_suite")
                or topology_manifest.get("scenario_suite")
                or scenario_report.get("scenario_suite")
                or ""
            )
            pf_detail_mode = str(
                manifest.get("pf_detail_mode")
                or topology_manifest.get("pf_detail_mode")
                or scenario_report.get("pf_detail_mode")
                or ""
            )
            actual_area_count = int(
                manifest.get("actual_area_count")
                or topology_manifest.get("actual_area_count")
                or parse_int(r"pf_labels_(\d+)area_", root_name)
                or 0
            )
            actual_label_count = 0
            node_rows = 0
            edge_rows = 0
            if "labels.parquet" not in missing_required:
                actual_label_count = parquet_row_count_from_zip(archive, member_map, f"{root_rel}/labels.parquet")
            if "pf_node_labels.parquet" not in missing_required:
                node_rows = parquet_row_count_from_zip(archive, member_map, f"{root_rel}/pf_node_labels.parquet")
            if "pf_edge_labels.parquet" not in missing_required:
                edge_rows = parquet_row_count_from_zip(archive, member_map, f"{root_rel}/pf_edge_labels.parquet")
            expected_label_count = actual_area_count * 22 if actual_area_count else 0
            batch_index = parse_int(r"_batch(\d+)", root_name)
            area_offset = parse_int(r"_offset(\d+)", root_name)
            worker_match = re.search(r"_(k42w\d{3}|r\d+\w*\d{3}(?:_t\d{2})?)(?:_|$)", root_name)
            worker_id = str(
                manifest.get("worker_id")
                or topology_manifest.get("worker_id")
                or (worker_match.group(1) if worker_match else "")
            )
            shard_id = str(manifest.get("shard_id") or topology_manifest.get("shard_id") or worker_id)
            snapshot_suffix = str(manifest.get("snapshot_suffix") or topology_manifest.get("snapshot_suffix") or suffix)

            validation_errors = []
            if missing_required:
                validation_errors.append("missing_required_files:" + ",".join(missing_required))
            if scenario_suite != "pf_surrogate_v2":
                validation_errors.append(f"scenario_suite_not_pf_surrogate_v2:{scenario_suite or 'unknown'}")
            if pf_detail_mode != "critical":
                validation_errors.append(f"pf_detail_mode_not_critical:{pf_detail_mode or 'unknown'}")
            if not actual_area_count:
                validation_errors.append("missing_actual_area_count")
            if expected_label_count and actual_label_count != expected_label_count:
                validation_errors.append(
                    f"label_count_expected_{expected_label_count}_actual_{actual_label_count}"
                )
            if not node_rows:
                validation_errors.append("missing_or_empty_node_labels")
            if not edge_rows:
                validation_errors.append("missing_or_empty_edge_labels")
            if not snapshot_name_is_accepted(root_name, accepted_name_tokens):
                validation_errors.append(
                    "snapshot_name_missing_accepted_token:" + "|".join(accepted_name_tokens)
                )

            row = {
                "zip_path": str(zip_path),
                "zip_name": zip_path.name,
                "root_rel": root_rel,
                "root_name": root_name,
                "worker_id": worker_id,
                "shard_id": shard_id,
                "batch_index": batch_index,
                "area_offset": area_offset,
                "actual_area_count": actual_area_count,
                "expected_label_count": expected_label_count,
                "actual_label_count": actual_label_count,
                "node_row_count": node_rows,
                "edge_row_count": edge_rows,
                "scenario_suite": scenario_suite,
                "pf_detail_mode": pf_detail_mode,
                "snapshot_suffix": snapshot_suffix,
                "is_valid": not validation_errors,
                "validation_errors": ";".join(validation_errors),
            }
            zip_rows.append(row)
            if validation_errors:
                quarantine.append(
                    {
                        **row,
                        "member": labels_member,
                        "reason": "validation_failed:" + ";".join(validation_errors),
                    }
                )
                continue

            valid_roots.append(
                ValidRoot(
                    zip_path=zip_path,
                    root_rel=root_rel,
                    root_name=root_name,
                    suffix=suffix,
                    topology_rel=topology_rel,
                    scenario_rel=scenario_rel,
                    worker_id=worker_id,
                    shard_id=shard_id,
                    batch_index=batch_index,
                    area_offset=area_offset,
                    actual_area_count=actual_area_count,
                    expected_label_count=expected_label_count,
                    actual_label_count=actual_label_count,
                    node_row_count=node_rows,
                    edge_row_count=edge_rows,
                    scenario_suite=scenario_suite,
                    pf_detail_mode=pf_detail_mode,
                    snapshot_suffix=snapshot_suffix,
                )
            )
    return valid_roots, zip_rows, quarantine


def members_for_valid_root(
    valid_root: ValidRoot,
    member_map: dict[str, zipfile.ZipInfo],
) -> list[str]:
    prefixes = (
        valid_root.root_rel + "/",
        valid_root.topology_rel + "/",
        valid_root.scenario_rel + "/",
    )
    members = [
        name
        for name in member_map
        if name.startswith(prefixes)
        or (name.startswith("implementation_root/reports/") and not name.endswith(".zip"))
    ]
    return sorted(set(members))


def materialize_member_to_temp(
    archive: zipfile.ZipFile,
    member_map: dict[str, zipfile.ZipInfo],
    canonical_name: str,
    staging_root: Path,
) -> Path:
    target = staging_root / Path(canonical_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member_map[canonical_name], "r") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


def copy_staged_file(
    staged_file: Path,
    target_file: Path,
    dry_run: bool,
) -> tuple[str, str | None]:
    if target_file.exists():
        staged_hash = sha256_file(staged_file)
        target_hash = sha256_file(target_file)
        if staged_hash == target_hash:
            return "skipped_identical", None
        return "conflict", "target_exists_with_different_hash"
    if dry_run:
        return "would_extract", None
    target_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(staged_file, target_file)
    return "extracted", None


def extract_valid_roots(
    project_root: Path,
    valid_roots: list[ValidRoot],
    dry_run: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    extract_rows: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    roots_by_zip: dict[Path, list[ValidRoot]] = {}
    for valid_root in valid_roots:
        roots_by_zip.setdefault(valid_root.zip_path, []).append(valid_root)

    for zip_path, roots in roots_by_zip.items():
        member_map, member_quarantine = discover_zip_member_map(zip_path)
        quarantine.extend(member_quarantine)
        if dry_run:
            for valid_root in roots:
                for canonical_name in members_for_valid_root(valid_root, member_map):
                    target_file = project_root / Path(canonical_name)
                    if target_file.exists():
                        action = "would_skip_or_compare_existing"
                    else:
                        action = "would_extract"
                    info = member_map[canonical_name]
                    extract_rows.append(
                        {
                            "zip_path": str(zip_path),
                            "root_rel": valid_root.root_rel,
                            "canonical_member": canonical_name,
                            "target_path": str(target_file),
                            "action": action,
                            "size_bytes": info.file_size,
                            "sha256": "",
                        }
                    )
            continue
        with zipfile.ZipFile(zip_path) as archive:
            with tempfile.TemporaryDirectory(prefix="pf_v2_intake_") as temp_dir:
                staging_root = Path(temp_dir)
                for valid_root in roots:
                    for canonical_name in members_for_valid_root(valid_root, member_map):
                        staged_file = materialize_member_to_temp(
                            archive,
                            member_map,
                            canonical_name,
                            staging_root,
                        )
                        target_file = project_root / Path(canonical_name)
                        action, conflict_reason = copy_staged_file(staged_file, target_file, dry_run)
                        row = {
                            "zip_path": str(zip_path),
                            "root_rel": valid_root.root_rel,
                            "canonical_member": canonical_name,
                            "target_path": str(target_file),
                            "action": action,
                            "size_bytes": staged_file.stat().st_size,
                            "sha256": sha256_file(staged_file),
                        }
                        extract_rows.append(row)
                        if conflict_reason:
                            quarantine.append({**row, "reason": conflict_reason})
    return extract_rows, quarantine


def discover_zip_paths(input_dirs: list[Path]) -> list[Path]:
    zip_paths: list[Path] = []
    seen: set[Path] = set()
    for input_dir in input_dirs:
        if not input_dir.exists():
            continue
        for zip_path in sorted(input_dir.rglob("*.zip")):
            resolved = zip_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                zip_paths.append(resolved)
    return zip_paths


def interval_merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = sorted((start, end) for start, end in intervals if end > start)
    merged: list[list[int]] = []
    for start, end in clean:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def format_ranges(intervals: list[tuple[int, int]]) -> str:
    parts = []
    for start, end in interval_merge(intervals):
        parts.append(str(start) if end - start == 1 else f"{start}-{end - 1}")
    return ";".join(parts)


def write_area_coverage(
    registry_root: Path,
    valid_roots: list[ValidRoot],
    total_areas: int,
) -> None:
    intervals = []
    area_rows = []
    for root in valid_roots:
        if root.area_offset is None:
            continue
        start = int(root.area_offset)
        end = start + int(root.actual_area_count)
        intervals.append((start, end))
        area_rows.append(
            {
                "worker_id": root.worker_id,
                "batch_index": root.batch_index,
                "area_offset": start,
                "area_count": root.actual_area_count,
                "exclusive_end": end,
                "range": f"{start}-{end - 1}",
                "root_rel": root.root_rel,
                "zip_path": str(root.zip_path),
            }
        )
    merged = interval_merge(intervals)
    missing = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            missing.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total_areas:
        missing.append((cursor, total_areas))

    write_csv(
        registry_root / "area_coverage.csv",
        area_rows,
        [
            "worker_id",
            "batch_index",
            "area_offset",
            "area_count",
            "exclusive_end",
            "range",
            "root_rel",
            "zip_path",
        ],
    )
    missing_rows = [
        {
            "missing_start": start,
            "missing_end_exclusive": end,
            "missing_area_count": end - start,
            "range": f"{start}-{end - 1}",
        }
        for start, end in missing
    ]
    write_csv(
        registry_root / "missing_area_ranges.csv",
        missing_rows,
        ["missing_start", "missing_end_exclusive", "missing_area_count", "range"],
    )


def write_summary(
    registry_root: Path,
    dry_run: bool,
    zip_count: int,
    valid_roots: list[ValidRoot],
    extract_rows: list[dict[str, Any]],
    quarantine_rows: list[dict[str, Any]],
) -> None:
    actions: dict[str, int] = {}
    for row in extract_rows:
        action = str(row.get("action") or "")
        actions[action] = actions.get(action, 0) + 1
    summary = {
        "generated_at_utc": utc_stamp(),
        "dry_run": dry_run,
        "zip_count": zip_count,
        "valid_batch_roots": len(valid_roots),
        "unique_valid_roots": len({root.root_rel for root in valid_roots}),
        "extract_actions": actions,
        "quarantine_rows": len(quarantine_rows),
        "registry_root": str(registry_root),
    }
    (registry_root / "intake_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# PF Surrogate V2 ZIP Intake Summary",
        "",
        f"- Generated UTC: `{summary['generated_at_utc']}`",
        f"- Dry run: `{dry_run}`",
        f"- ZIPs scanned: `{zip_count}`",
        f"- Valid batch roots: `{len(valid_roots)}`",
        f"- Unique valid roots: `{summary['unique_valid_roots']}`",
        f"- Extract actions: `{actions}`",
        f"- Quarantine rows: `{len(quarantine_rows)}`",
        "",
        "Notebook 30 should consume extracted roots from `implementation_root/solver`.",
    ]
    (registry_root / "intake_summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, action="append", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--total-areas", type=int, default=6700)
    parser.add_argument("--name-token", action="append", default=None)
    parser.add_argument("--include-downloads", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve() if args.project_root else find_project_root(Path.cwd())
    default_inputs = [
        project_root / "implementation_root" / "reports" / "hf_downloads" / "raw_zips",
        project_root / "implementation_root" / "reports" / "hf_downloads" / "Manually_downloaded",
    ]
    input_dirs = args.input_dir if args.input_dir else default_inputs
    if args.include_downloads:
        downloads = Path.home() / "Downloads"
        if downloads.exists():
            input_dirs.append(downloads)
    name_tokens = tuple(args.name_token or DEFAULT_NAME_TOKENS)
    registry_root = project_root / "implementation_root" / "reports" / "hf_downloads" / "intake_registry"
    registry_root.mkdir(parents=True, exist_ok=True)

    zip_paths = discover_zip_paths([path.resolve() for path in input_dirs])
    all_valid_roots: list[ValidRoot] = []
    zip_inventory: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    for zip_path in zip_paths:
        try:
            valid_roots, zip_rows, quarantine = validate_roots_in_zip(zip_path, name_tokens)
        except zipfile.BadZipFile as exc:
            valid_roots = []
            zip_rows = []
            quarantine = [{"zip_path": str(zip_path), "reason": f"bad_zip:{exc}"}]
        all_valid_roots.extend(valid_roots)
        zip_inventory.extend(zip_rows)
        quarantine_rows.extend(quarantine)

    extract_rows, extract_quarantine = extract_valid_roots(project_root, all_valid_roots, args.dry_run)
    quarantine_rows.extend(extract_quarantine)

    write_csv(
        registry_root / "intake_zip_inventory.csv",
        zip_inventory,
        [
            "zip_path",
            "zip_name",
            "root_rel",
            "root_name",
            "worker_id",
            "shard_id",
            "batch_index",
            "area_offset",
            "actual_area_count",
            "expected_label_count",
            "actual_label_count",
            "node_row_count",
            "edge_row_count",
            "scenario_suite",
            "pf_detail_mode",
            "snapshot_suffix",
            "is_valid",
            "validation_errors",
        ],
    )
    snapshot_rows = [
        {
            "zip_path": str(root.zip_path),
            "root_rel": root.root_rel,
            "root_name": root.root_name,
            "topology_rel": root.topology_rel,
            "scenario_rel": root.scenario_rel,
            "worker_id": root.worker_id,
            "shard_id": root.shard_id,
            "batch_index": root.batch_index,
            "area_offset": root.area_offset,
            "actual_area_count": root.actual_area_count,
            "actual_label_count": root.actual_label_count,
            "node_row_count": root.node_row_count,
            "edge_row_count": root.edge_row_count,
            "scenario_suite": root.scenario_suite,
            "pf_detail_mode": root.pf_detail_mode,
            "snapshot_suffix": root.snapshot_suffix,
        }
        for root in all_valid_roots
    ]
    write_csv(
        registry_root / "extracted_snapshot_registry.csv",
        snapshot_rows,
        [
            "zip_path",
            "root_rel",
            "root_name",
            "topology_rel",
            "scenario_rel",
            "worker_id",
            "shard_id",
            "batch_index",
            "area_offset",
            "actual_area_count",
            "actual_label_count",
            "node_row_count",
            "edge_row_count",
            "scenario_suite",
            "pf_detail_mode",
            "snapshot_suffix",
        ],
    )
    write_csv(
        registry_root / "extraction_actions.csv",
        extract_rows,
        ["zip_path", "root_rel", "canonical_member", "target_path", "action", "size_bytes", "sha256"],
    )
    write_csv(
        registry_root / "quarantine.csv",
        quarantine_rows,
        [
            "zip_path",
            "zip_name",
            "member",
            "canonical_member",
            "root_rel",
            "root_name",
            "worker_id",
            "area_offset",
            "actual_area_count",
            "actual_label_count",
            "reason",
            "validation_errors",
            "target_path",
            "action",
        ],
    )
    write_area_coverage(registry_root, all_valid_roots, args.total_areas)
    write_summary(
        registry_root,
        args.dry_run,
        len(zip_paths),
        all_valid_roots,
        extract_rows,
        quarantine_rows,
    )

    actions: dict[str, int] = {}
    for row in extract_rows:
        action = str(row.get("action") or "")
        actions[action] = actions.get(action, 0) + 1
    print(f"Project root: {project_root}")
    print(f"Input dirs: {[str(path) for path in input_dirs]}")
    print(f"Registry root: {registry_root}")
    print(f"Dry run: {args.dry_run}")
    print(f"ZIPs scanned: {len(zip_paths)}")
    print(f"Valid batch roots: {len(all_valid_roots)}")
    print(f"Extraction actions: {actions}")
    print(f"Quarantine rows: {len(quarantine_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
