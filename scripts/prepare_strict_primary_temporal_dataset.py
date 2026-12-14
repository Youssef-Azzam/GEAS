"""Prepare the strict primary-balanced temporal dataset for Notebook 36.

This script is intentionally space-aware. It does not fully extract the
recovery ZIP lake. Instead, it can pre-cache only the recovery NEAR sequences
needed to lift the temporal primary balance from the old 18,585/class limit to
20,942/class. Recovery workers are extracted one at a time into a temporary
folder, cached, then removed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
DATASET_NAME = "v3_empirical_balanced_plus_older_v3"
BASE_DATASET_POINTER = DATA_LAKE_ROOT / "training_datasets" / DATASET_NAME / "latest_balanced_training_dataset.json"
RECOVERY_ANALYSIS_ROOT = DATA_LAKE_ROOT / "reports" / "recovery_20260603_analysis"
RECOVERY_LABELS = RECOVERY_ANALYSIS_ROOT / "recovery_labels_summary.parquet"
RECOVERY_ZIP_ROOT = (
    DATA_LAKE_ROOT
    / "v3"
    / "manual_downloads"
    / "V3_Balanced_Manually_Dowanloaded"
)
TEMPORAL_OUTPUT_ROOT = DATA_LAKE_ROOT / "surrogate_outputs" / "temporal_pf_opf"
BIG_CACHE_ROOT = TEMPORAL_OUTPUT_ROOT / "runs" / "temporal_pf_opf_full_20260531T194317Z" / "cache"
STABLE_STRICT_CACHE_ROOT = TEMPORAL_OUTPUT_ROOT / "cache" / f"{DATASET_NAME}_full_48steps"
CAMPAIGN_ID = "v3_physical_empirical_balanced_v2_all48_full4395"
RECOVERY_SNAPSHOT_RE = re.compile(rf"pf_surrogate_{re.escape(CAMPAIGN_ID)}_recovery_(eb48rec\d{{3}})_batch_(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-per-class", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--precache-recovery-near", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--max-recovery-workers", type=int, default=None)
    parser.add_argument("--temp-root", type=Path, default=DATA_LAKE_ROOT / "_tmp" / "recovery_temporal_precache")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = _current_or_new_dataset_root(args)
    if args.skip_manifest:
        temporal_manifest = pd.read_parquet(dataset_root / "balanced_temporal_sequence_manifest.parquet")
        report = json.loads((dataset_root / "balanced_dataset_report.json").read_text(encoding="utf-8"))
    else:
        temporal_manifest, report = build_manifest(dataset_root, target_per_class=args.target_per_class)
    if args.precache_recovery_near:
        cache_report = precache_recovery_near(
            temporal_manifest,
            temp_root=args.temp_root,
            max_workers=args.max_recovery_workers,
        )
        report["recovery_near_precache_report"] = cache_report
        report["cache_reuse_preview"] = _cache_reuse_preview(temporal_manifest)
        _write_json(dataset_root / "balanced_dataset_report.json", report)
        _write_markdown(dataset_root / "balanced_dataset_report.md", _report_markdown(report))
    print(json.dumps(_summary(report), indent=2, default=str))
    return 0


def _current_or_new_dataset_root(args: argparse.Namespace) -> Path:
    if args.skip_manifest:
        pointer = json.loads(BASE_DATASET_POINTER.read_text(encoding="utf-8"))
        return Path(pointer["dataset_root"])
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DATA_LAKE_ROOT / "training_datasets" / DATASET_NAME / run_id


def build_manifest(dataset_root: Path, *, target_per_class: int | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    pointer = json.loads(BASE_DATASET_POINTER.read_text(encoding="utf-8"))
    base_root = Path(pointer["dataset_root"])
    old_sequences = pd.read_parquet(base_root / "temporal_sequence_manifest_all_candidates.parquet")
    old_static = pd.read_parquet(base_root / "raw_classification_label_pool.parquet")
    old_classification = pd.read_parquet(base_root / "classification_only_manifest.parquet")
    recovery_labels = pd.read_parquet(RECOVERY_LABELS)

    old_valid = old_sequences[old_sequences["sequence_valid_for_training"].astype(bool)].copy()
    old_valid = old_valid[old_valid["worst_primary_class"].astype(str).isin(["SAFE", "NEAR", "VIOLATION"])].copy()
    recovery_valid = recovery_labels[
        recovery_labels["pf_converged"].fillna(False).astype(bool)
        & recovery_labels["label_valid_for_gnn"].fillna(False).astype(bool)
        & recovery_labels["primary_class_canonical"].astype(str).isin(["SAFE", "NEAR", "VIOLATION"])
    ].copy()

    if target_per_class is None:
        combined_counts = old_valid["worst_primary_class"].astype(str).value_counts().to_dict()
        recovery_counts = recovery_valid["primary_class_canonical"].astype(str).value_counts().to_dict()
        target_per_class = int(
            min(
                int(combined_counts.get(name, 0)) + int(recovery_counts.get(name, 0))
                for name in ["SAFE", "NEAR", "VIOLATION"]
            )
        )

    cached_sequence_ids, cached_sequence_keys = _cached_sequence_identity()
    old_valid["__cached"] = (
        old_valid["sequence_id"].astype(str).isin(cached_sequence_ids)
        | _sequence_keys(old_valid).isin(cached_sequence_keys)
    )
    old_valid["__source_priority"] = old_valid["source_group"].astype(str).map(
        {"empirical_balanced_primary": 0, "older_v3_balancing_addon": 1}
    ).fillna(9).astype(int)
    old_valid["__class"] = old_valid["worst_primary_class"].astype(str)

    recovery_sequences = _recovery_sequence_rows(recovery_valid)
    recovery_sequences["__cached"] = False
    recovery_sequences["__source_priority"] = 2
    recovery_sequences["__class"] = recovery_sequences["worst_primary_class"].astype(str)

    selected_parts: list[pd.DataFrame] = []
    selection_report: dict[str, Any] = {}
    for class_name in ["SAFE", "NEAR", "VIOLATION"]:
        old_part = old_valid[old_valid["__class"].eq(class_name)].copy()
        recovery_part = recovery_sequences[recovery_sequences["__class"].eq(class_name)].copy()
        old_part = old_part.sort_values(
            ["__source_priority", "__cached", "source_group", "root_path", "scenario_id"],
            ascending=[True, False, True, True, True],
        )
        old_take = old_part.head(target_per_class).copy()
        need = target_per_class - len(old_take)
        recovery_take = recovery_part.head(max(need, 0)).copy()
        selected = pd.concat([old_take, recovery_take], ignore_index=True, sort=False)
        if len(selected) != target_per_class:
            raise RuntimeError(
                f"Cannot satisfy {class_name} target {target_per_class}: selected {len(selected)} "
                f"(old={len(old_part)}, recovery={len(recovery_part)})"
            )
        selected_parts.append(selected)
        selection_report[class_name] = {
            "target": int(target_per_class),
            "old_selected": int(len(old_take)),
            "recovery_selected": int(len(recovery_take)),
            "old_cached_selected": int(old_take["__cached"].sum()) if "__cached" in old_take else 0,
            "old_uncached_selected": int((~old_take["__cached"]).sum()) if "__cached" in old_take else 0,
        }

    temporal_manifest = pd.concat(selected_parts, ignore_index=True, sort=False)
    temporal_manifest = temporal_manifest.drop(columns=[col for col in temporal_manifest.columns if col.startswith("__")], errors="ignore")
    temporal_manifest = temporal_manifest.sort_values(["worst_primary_class", "source_group", "root_path", "scenario_id"]).reset_index(drop=True)
    temporal_manifest["manifest_kind"] = "temporal_sequence_regression_classification"

    static_manifest = _strict_static_manifest(old_static)
    classification_manifest = old_classification.copy()

    dataset_root.mkdir(parents=True, exist_ok=True)
    _write_frame(temporal_manifest, dataset_root / "balanced_temporal_sequence_manifest")
    _write_frame(static_manifest, dataset_root / "balanced_static_graph_manifest")
    _write_frame(_static_allowlist(static_manifest), dataset_root / "balanced_static_graph_allowlist")
    _write_frame(classification_manifest, dataset_root / "classification_only_manifest")
    _write_frame(old_sequences, dataset_root / "temporal_sequence_manifest_all_candidates")
    _write_frame(old_static, dataset_root / "raw_classification_label_pool")
    for name in ["candidate_root_index", "temporal_root_manifest"]:
        src = base_root / f"{name}.parquet"
        if src.exists():
            _write_frame(pd.read_parquet(src), dataset_root / name)

    static_balance = _distribution(static_manifest, "primary_class")
    temporal_balance = _distribution(temporal_manifest, "worst_primary_class")
    temporal_subclass = _distribution(temporal_manifest, "worst_primary_subclass")
    source_mix = _source_mix(static_manifest, temporal_manifest)
    _write_frame(static_balance, dataset_root / "static_balance_distribution")
    _write_frame(temporal_balance, dataset_root / "temporal_balance_distribution")
    _write_frame(_distribution(static_manifest, "primary_subclass"), dataset_root / "static_subclass_distribution")
    _write_frame(temporal_subclass, dataset_root / "temporal_subclass_distribution")
    _write_frame(static_balance, dataset_root / "static_primary_class_distribution")
    _write_frame(temporal_balance, dataset_root / "temporal_primary_class_distribution")
    _write_frame(source_mix, dataset_root / "source_mix")

    cache_preview = _cache_reuse_preview(temporal_manifest)
    report = {
        "dataset_name": DATASET_NAME,
        "dataset_root": str(dataset_root),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "balance_strategy": "strict_primary_temporal_20k_with_recovery_near_only",
        "static_balance_column": "primary_class",
        "temporal_balance_column": "worst_primary_class",
        "target_per_primary_class": int(target_per_class),
        "static_rows": int(len(static_manifest)),
        "temporal_sequences": int(len(temporal_manifest)),
        "classification_manifest_rows": int(len(classification_manifest)),
        "static_bucket_counts": static_manifest["primary_class"].astype(str).value_counts().to_dict(),
        "temporal_bucket_counts": temporal_manifest["worst_primary_class"].astype(str).value_counts().to_dict(),
        "temporal_subclass_counts": temporal_manifest["worst_primary_subclass"].astype(str).value_counts().to_dict(),
        "selection_report": selection_report,
        "cache_reuse_preview": cache_preview,
        "accepted_for_notebook30": True,
        "accepted_for_notebook36": True,
        "static_perfectly_balanced": bool(static_manifest["primary_class"].astype(str).value_counts().nunique() == 1),
        "temporal_perfectly_balanced": bool(temporal_manifest["worst_primary_class"].astype(str).value_counts().nunique() == 1),
        "perfect_balance_gate_passed": bool(temporal_manifest["worst_primary_class"].astype(str).value_counts().nunique() == 1),
        "notes": {
            "static_manifest": "Static Notebook 30 manifest uses existing extracted roots only; recovery static rows are not included until recovery ZIPs are fully extracted or graph-cached.",
            "temporal_manifest": "Temporal Notebook 36 manifest reaches strict primary balance by adding only recovery NEAR sequences. SAFE and VIOLATION are selected from already available V3 roots to minimize new cache work.",
            "cache": "Notebook 36 should use stable cache root and sibling-cache reuse. Only cache_reuse_preview.missing_sequences should be built.",
        },
        "artifacts": {
            "balanced_static_graph_manifest": str(dataset_root / "balanced_static_graph_manifest.parquet"),
            "balanced_static_graph_allowlist": str(dataset_root / "balanced_static_graph_allowlist.csv"),
            "balanced_temporal_sequence_manifest": str(dataset_root / "balanced_temporal_sequence_manifest.parquet"),
            "classification_only_manifest": str(dataset_root / "classification_only_manifest.parquet"),
            "report_json": str(dataset_root / "balanced_dataset_report.json"),
            "report_md": str(dataset_root / "balanced_dataset_report.md"),
        },
    }
    _write_json(dataset_root / "balanced_dataset_report.json", report)
    _write_markdown(dataset_root / "balanced_dataset_report.md", _report_markdown(report))
    pointer = {
        "dataset_name": DATASET_NAME,
        "dataset_root": str(dataset_root),
        "created_at_utc": report["created_at_utc"],
        "perfect_balance_gate_passed": report["perfect_balance_gate_passed"],
        "static_perfectly_balanced": report["static_perfectly_balanced"],
        "temporal_perfectly_balanced": report["temporal_perfectly_balanced"],
        "accepted_for_notebook30": True,
        "accepted_for_notebook36": True,
        "static_balance_column": "primary_class",
        "temporal_balance_column": "worst_primary_class",
        "target_per_primary_class": int(target_per_class),
        **report["artifacts"],
    }
    _write_json(DATA_LAKE_ROOT / "training_datasets" / DATASET_NAME / "latest_balanced_training_dataset.json", pointer)
    return temporal_manifest, report


def precache_recovery_near(
    temporal_manifest: pd.DataFrame,
    *,
    temp_root: Path,
    max_workers: int | None,
) -> dict[str, Any]:
    from implementation_root.surrogate.pf_opf_v2.temporal_dataset import build_temporal_cache

    recovery = temporal_manifest[temporal_manifest["source_group"].astype(str).eq("empirical_balanced_recovery")].copy()
    if recovery.empty:
        return {"requested_recovery_sequences": 0, "cached_recovery_sequences": 0, "worker_reports": []}

    temp_root = temp_root.resolve()
    safe_workspace = DATA_LAKE_ROOT.resolve()
    if not str(temp_root).lower().startswith(str(safe_workspace).lower()):
        raise RuntimeError(f"Refusing temp extraction outside data lake: {temp_root}")

    worker_reports: list[dict[str, Any]] = []
    workers = sorted(recovery["recovery_worker_id"].astype(str).unique().tolist())
    if max_workers is not None:
        workers = workers[: int(max_workers)]
    for worker_id in workers:
        worker_part = recovery[recovery["recovery_worker_id"].astype(str).eq(worker_id)].copy()
        zip_path = _zip_path_for_worker(worker_id)
        worker_temp = temp_root / worker_id
        if worker_temp.exists():
            shutil.rmtree(worker_temp)
        worker_temp.mkdir(parents=True, exist_ok=True)
        try:
            _extract_required_recovery_members(zip_path, worker_temp)
            worker_manifest = worker_part.copy()
            worker_manifest["root_path"] = worker_manifest["recovery_snapshot_name"].map(
                lambda snapshot: str(worker_temp / "implementation_root" / "solver" / f"snapshot={snapshot}")
            )
            worker_manifest["scenario_root_path"] = worker_manifest["recovery_snapshot_name"].map(
                lambda snapshot: str(worker_temp / "implementation_root" / "scenario_factory" / f"snapshot={snapshot}")
            )
            worker_manifest["topology_root_path"] = worker_manifest["recovery_snapshot_name"].map(
                lambda snapshot: str(worker_temp / "implementation_root" / "topology" / "phase3_9" / f"snapshot={snapshot}")
            )
            worker_cache_root = TEMPORAL_OUTPUT_ROOT / "cache" / f"recovery_precache_{worker_id}"
            cache_manifest, cache_report = build_temporal_cache(
                worker_manifest,
                worker_cache_root,
                max_sequences=None,
                expected_steps=48,
                force_rebuild=False,
                progress_every=100,
                checkpoint_every=100,
            )
            worker_reports.append(
                {
                    "worker_id": worker_id,
                    "zip_path": str(zip_path),
                    "requested_sequences": int(len(worker_manifest)),
                    "cached_sequences": int(len(cache_manifest)),
                    "cache_root": str(worker_cache_root),
                    "cache_report": cache_report,
                }
            )
        finally:
            if worker_temp.exists():
                shutil.rmtree(worker_temp)

    if temp_root.exists() and not any(temp_root.iterdir()):
        temp_root.rmdir()
    return {
        "requested_recovery_sequences": int(len(recovery)),
        "workers_processed": int(len(worker_reports)),
        "cached_recovery_sequences": int(sum(item["cached_sequences"] for item in worker_reports)),
        "worker_reports": worker_reports,
    }


def _recovery_sequence_rows(recovery_valid: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    virtual_base = DATA_LAKE_ROOT / "hf_downloads" / CAMPAIGN_ID / "recovery_extracted"
    for record in recovery_valid.to_dict(orient="records"):
        worker_id = str(record["__worker_id"])
        match = RECOVERY_SNAPSHOT_RE.search(str(record["scenario_id"]))
        if not match:
            continue
        batch_index = int(match.group(2))
        root_id = f"recovery_{worker_id}_batch_{batch_index}"
        snapshot = f"pf_surrogate_{CAMPAIGN_ID}_recovery_{worker_id}_batch_{batch_index}"
        rows.append(
            {
                "sequence_id": _stable_id(root_id, record["scenario_id"]),
                "root_id": root_id,
                "root_path": str(virtual_base / "implementation_root" / "solver" / f"snapshot={snapshot}"),
                "scenario_root_path": str(virtual_base / "implementation_root" / "scenario_factory" / f"snapshot={snapshot}"),
                "topology_root_path": str(virtual_base / "implementation_root" / "topology" / "phase3_9" / f"snapshot={snapshot}"),
                "scenario_id": record["scenario_id"],
                "secondary_area_id": record["secondary_area_id"],
                "scenario_family": record.get("scenario_family", ""),
                "production_proxy": False,
                "stress_training": True,
                "synthetic_stress": True,
                "synthetic_ev_session": True,
                "step_count": 48,
                "expected_steps": 48,
                "missing_step_count": 0,
                "missing_steps": "",
                "pf_converged_all": True,
                "label_valid_for_gnn": True,
                "sequence_valid_for_training": True,
                "worst_primary_class": str(record["primary_class_canonical"]),
                "worst_primary_subclass": str(record["primary_subclass"]),
                "source_group": "empirical_balanced_recovery",
                "source_priority_rank": 2,
                "split": _split_for_area(str(record["secondary_area_id"])),
                "split_seed": 20260531,
                "recovery_worker_id": worker_id,
                "recovery_zip_name": record["__zip_name"],
                "recovery_batch_index": batch_index,
                "recovery_snapshot_name": snapshot,
            }
        )
    return pd.DataFrame(rows)


def _strict_static_manifest(old_static: pd.DataFrame) -> pd.DataFrame:
    eligible = old_static[
        old_static["regression_training_eligible"].astype(bool)
        & old_static["primary_class"].astype(str).isin(["SAFE", "NEAR", "VIOLATION"])
    ].copy()
    counts = eligible["primary_class"].astype(str).value_counts()
    target = int(counts.reindex(["SAFE", "NEAR", "VIOLATION"]).min())
    selected: list[pd.DataFrame] = []
    eligible["__priority"] = eligible["source_group"].astype(str).map(
        {"empirical_balanced_primary": 0, "older_v3_balancing_addon": 1}
    ).fillna(9).astype(int)
    for class_name in ["SAFE", "NEAR", "VIOLATION"]:
        part = eligible[eligible["primary_class"].astype(str).eq(class_name)].copy()
        part = part.sort_values(["__priority", "source_root", "graph_id"])
        selected.append(part.head(target))
    out = pd.concat(selected, ignore_index=True, sort=False).drop(columns=["__priority"], errors="ignore")
    out["manifest_kind"] = "static_graph_regression_classification"
    return out.reset_index(drop=True)


def _extract_required_recovery_members(zip_path: Path, output_root: Path) -> None:
    required_tokens = (
        "/scenario_manifest.parquet",
        "/injection_timeseries.parquet",
        "/electrical_nodes.parquet",
        "/electrical_edges.parquet",
        "/per_step_summary.parquet",
        "/pf_node_labels.parquet/",
        "/pf_edge_labels.parquet/",
    )
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = member.filename.replace("\\", "/")
            if any(token in name for token in required_tokens):
                archive.extract(member, output_root)


def _zip_path_for_worker(worker_id: str) -> Path:
    matches = sorted(RECOVERY_ZIP_ROOT.glob(f"*{worker_id}.zip"))
    if not matches:
        raise FileNotFoundError(f"No recovery ZIP found for {worker_id} under {RECOVERY_ZIP_ROOT}")
    return matches[0]


def _cached_sequence_identity() -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    keys: set[str] = set()
    manifests = []
    if BIG_CACHE_ROOT.exists():
        manifests.append(BIG_CACHE_ROOT / "temporal_sequence_cache_manifest.csv")
    stable_manifest = STABLE_STRICT_CACHE_ROOT / "temporal_sequence_cache_manifest.csv"
    if stable_manifest.exists():
        manifests.append(stable_manifest)
    manifests.extend((TEMPORAL_OUTPUT_ROOT / "cache").glob("recovery_precache_*/temporal_sequence_cache_manifest.csv"))
    for manifest_path in manifests:
        if not manifest_path.exists():
            continue
        try:
            cache = pd.read_csv(manifest_path, usecols=lambda col: col in {"sequence_id", "root_path", "scenario_id", "cache_path"})
        except Exception:
            continue
        if "cache_path" in cache:
            cache = cache[cache["cache_path"].map(_cache_file_usable)].copy()
        if "sequence_id" in cache:
            ids.update(cache["sequence_id"].astype(str).tolist())
        if {"root_path", "scenario_id"}.issubset(cache.columns):
            keys.update(_sequence_keys(cache).tolist())
    return ids, keys


def _cache_reuse_preview(temporal_manifest: pd.DataFrame) -> dict[str, Any]:
    ids, keys = _cached_sequence_identity()
    work = temporal_manifest.copy()
    work["cache_hit"] = work["sequence_id"].astype(str).isin(ids) | _sequence_keys(work).isin(keys)
    missing = work[~work["cache_hit"]].copy()
    return {
        "selected_sequences": int(len(work)),
        "cache_hit_sequences": int(work["cache_hit"].sum()),
        "missing_sequences": int(len(missing)),
        "missing_by_class": missing["worst_primary_class"].astype(str).value_counts().to_dict(),
        "missing_by_source_group": missing["source_group"].astype(str).value_counts().to_dict(),
        "stable_cache_root_for_notebook36": str(STABLE_STRICT_CACHE_ROOT),
        "big_cache_root_reused": str(BIG_CACHE_ROOT),
    }


def _static_allowlist(static_manifest: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "source_root",
        "graph_id",
        "scenario_id",
        "secondary_area_id",
        "split",
        "primary_class",
        "primary_subclass",
        "source_group",
        "scenario_family",
    ]
    return static_manifest[[col for col in cols if col in static_manifest.columns]].drop_duplicates(["source_root", "graph_id"])


def _source_mix(static_manifest: pd.DataFrame, temporal_manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    if not static_manifest.empty:
        part = static_manifest.groupby(["source_group", "primary_class"]).size().rename("count").reset_index()
        part["manifest"] = "static"
        rows.append(part.rename(columns={"primary_class": "bucket"}))
    if not temporal_manifest.empty:
        part = temporal_manifest.groupby(["source_group", "worst_primary_class"]).size().rename("count").reset_index()
        part["manifest"] = "temporal"
        rows.append(part.rename(columns={"worst_primary_class": "bucket"}))
    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def _distribution(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return pd.DataFrame(columns=[column, "count", "percent"])
    out = frame[column].fillna("UNKNOWN").astype(str).value_counts().rename_axis(column).reset_index(name="count")
    out["percent"] = out["count"] / max(int(out["count"].sum()), 1)
    return out


def _sequence_keys(frame: pd.DataFrame) -> pd.Series:
    return frame["root_path"].astype(str) + "||" + frame["scenario_id"].astype(str)


def _cache_file_usable(value: Any) -> bool:
    try:
        path = Path(str(value))
        return path.exists() and path.is_file() and path.stat().st_size > 0 and zipfile.is_zipfile(path)
    except Exception:
        return False


def _stable_id(*parts: object) -> str:
    import hashlib

    text = "::".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _split_for_area(area: str, seed: int = 20260531) -> str:
    value = int(_stable_id(seed, area), 16) / float(16**20)
    if value < 0.70:
        return "train"
    if value < 0.80:
        return "validation"
    if value < 0.90:
        return "calibration"
    return "test"


def _write_frame(frame: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(stem.with_suffix(".parquet"), index=False)
    frame.to_csv(stem.with_suffix(".csv"), index=False)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report_markdown(report: dict[str, Any]) -> list[str]:
    lines = [
        "# Strict Primary Temporal Dataset Report",
        "",
        f"- Dataset root: `{report['dataset_root']}`",
        f"- Balance strategy: `{report['balance_strategy']}`",
        f"- Target per primary class: `{report['target_per_primary_class']}`",
        f"- Static rows: `{report['static_rows']}`",
        f"- Temporal sequences: `{report['temporal_sequences']}`",
        f"- Temporal bucket counts: `{report['temporal_bucket_counts']}`",
        f"- Cache preview: `{report['cache_reuse_preview']}`",
        "",
        "## Selection",
        "",
        json.dumps(report.get("selection_report", {}), indent=2),
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in report.get("notes", {}).items())
    if "recovery_near_precache_report" in report:
        lines.extend(["", "## Recovery NEAR Precache", "", json.dumps(report["recovery_near_precache_report"], indent=2, default=str)])
    return lines


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_root": report["dataset_root"],
        "temporal_bucket_counts": report["temporal_bucket_counts"],
        "static_bucket_counts": report["static_bucket_counts"],
        "cache_reuse_preview": report.get("cache_reuse_preview"),
        "recovery_near_precache": {
            key: value
            for key, value in report.get("recovery_near_precache_report", {}).items()
            if key != "worker_reports"
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
