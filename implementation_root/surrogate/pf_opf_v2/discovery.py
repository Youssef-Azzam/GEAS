from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import REQUIRED_PF_FILES, TERMINAL_MANIFEST_STATUSES


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def topology_root_from_label_root(project_root: Path, label_root: Path) -> Path:
    name = label_root.name
    if name.startswith("snapshot=pylovo_backbone_uprn_simbench_pf_labels_"):
        suffix = name.replace("snapshot=pylovo_backbone_uprn_simbench_pf_labels_", "", 1)
        return _first_existing(
            [
                project_root / "data" / "digital_twin_outputs" / version / "topology" / "phase3_9" / f"snapshot=pylovo_backbone_uprn_simbench_{suffix}"
                for version in ("v2", "v3", "legacy")
            ]
            + [
                project_root
                / "implementation_root"
                / "topology"
                / "phase3_9"
                / f"snapshot=pylovo_backbone_uprn_simbench_{suffix}"
            ]
        )
    if name.startswith("snapshot=pf_surrogate_v3"):
        impl_root = _implementation_root_from_snapshot(label_root)
        if impl_root is not None:
            return impl_root / "topology" / "phase3_9" / name
        return _first_existing(
            [
                project_root / "data" / "digital_twin_outputs" / "v3" / "topology" / "phase3_9" / name,
                project_root / "implementation_root" / "topology" / "phase3_9" / name,
            ]
        )
    return label_root


def scenario_root_from_label_root(project_root: Path, label_root: Path) -> Path:
    name = label_root.name
    if name.startswith("snapshot=pylovo_backbone_uprn_simbench_pf_labels_"):
        suffix = name.replace("snapshot=pylovo_backbone_uprn_simbench_pf_labels_", "", 1)
        return _first_existing(
            [
                project_root / "data" / "digital_twin_outputs" / version / "scenario_factory" / f"snapshot=pylovo_backbone_uprn_simbench_scenarios_{suffix}"
                for version in ("v2", "v3", "legacy")
            ]
            + [
                project_root
                / "implementation_root"
                / "scenario_factory"
                / f"snapshot=pylovo_backbone_uprn_simbench_scenarios_{suffix}"
            ]
        )
    if name.startswith("snapshot=pf_surrogate_v3"):
        impl_root = _implementation_root_from_snapshot(label_root)
        if impl_root is not None:
            return impl_root / "scenario_factory" / name
        return _first_existing(
            [
                project_root / "data" / "digital_twin_outputs" / "v3" / "scenario_factory" / name,
                project_root / "implementation_root" / "scenario_factory" / name,
            ]
        )
    return label_root


def _first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def _implementation_root_from_snapshot(label_root: Path) -> Path | None:
    for parent in label_root.parents:
        if parent.name == "implementation_root":
            return parent
    return None


def _parquet_path_present(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        return any(path.rglob("*.parquet"))
    return path.stat().st_size > 0


def _candidate_label_roots(base: Path) -> list[Path]:
    roots: set[Path] = set()
    roots.update(path for path in base.rglob("snapshot=pylovo_backbone_uprn_simbench_pf_labels_*") if path.is_dir())
    for manifest in base.rglob("run_manifest.json"):
        parent = manifest.parent
        if parent.is_dir() and _parquet_path_present(parent / "labels.parquet"):
            roots.add(parent)
    return sorted(roots)


def _has_blocking_markers(root: Path) -> list[str]:
    patterns = ("*.lock", "*.tmp", "_INCOMPLETE", "INCOMPLETE", "_RUNNING", "RUNNING")
    markers: list[str] = []
    for pattern in patterns:
        markers.extend(str(path.name) for path in root.glob(pattern))
    return markers


def _schema_hash(root: Path) -> str:
    try:
        import pyarrow.parquet as pq
    except Exception:
        parts = []
        for filename in REQUIRED_PF_FILES:
            path = root / filename
            parts.append(f"{filename}:{path.stat().st_size if path.exists() else -1}")
        return stable_hash_text("|".join(parts))

    schema_parts = []
    for filename in REQUIRED_PF_FILES:
        path = root / filename
        if path.exists():
            if path.is_dir():
                schema_parts.append(f"{filename}:{pq.ParquetDataset(path).schema}")
            else:
                schema_parts.append(f"{filename}:{pq.read_schema(path)}")
    return stable_hash_text("\n".join(schema_parts))


def _read_label_summary(root: Path) -> dict[str, Any]:
    labels_path = root / "labels.parquet"
    if not labels_path.exists():
        return {}
    cols = [
        "primary_class",
        "production_proxy",
        "stress_training",
        "synthetic_stress",
        "label_valid_for_gnn",
    ]
    try:
        labels = pd.read_parquet(labels_path, columns=[c for c in cols if c])
    except Exception:
        labels = pd.read_parquet(labels_path)
    summary: dict[str, Any] = {"actual_label_count": int(len(labels))}
    if "primary_class" in labels:
        summary["class_distribution"] = labels["primary_class"].astype(str).value_counts().to_dict()
    for col in ("production_proxy", "stress_training", "synthetic_stress", "label_valid_for_gnn"):
        if col in labels:
            summary[f"{col}_count"] = int(labels[col].fillna(False).astype(bool).sum())
    return summary


def _count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        import pyarrow.parquet as pq

        if path.is_dir():
            return int(sum(fragment.metadata.num_rows for fragment in pq.ParquetDataset(path).fragments if fragment.metadata))
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        try:
            return int(len(pd.read_parquet(path)))
        except Exception:
            return 0


def discover_completed_roots(
    project_root: Path,
    candidate_roots: list[Path],
    accepted_suites: tuple[str, ...],
    accepted_detail_modes: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for base in candidate_roots:
        if not base.exists():
            continue
        for label_root in _candidate_label_roots(base):
            label_root = label_root.resolve()
            if label_root in seen or not label_root.is_dir():
                continue
            seen.add(label_root)
            manifest_path = label_root / "run_manifest.json"
            report_path = label_root / "pf_label_factory_report.json"
            topology_root = topology_root_from_label_root(project_root, label_root)
            scenario_root = scenario_root_from_label_root(project_root, label_root)
            manifest = read_json(manifest_path)
            topo_manifest = read_json(topology_root / "run_manifest.json")
            report = read_json(report_path)
            read_json(scenario_root / "scenario_generation_report.json")
            status_raw = str(
                manifest.get("completion_status")
                or manifest.get("status")
                or topo_manifest.get("completion_status")
                or topo_manifest.get("status")
                or ""
            ).lower()
            scenario_suite = str(
                manifest.get("scenario_suite")
                or topo_manifest.get("scenario_suite")
                or report.get("scenario_generation_suite_distribution")
                or ""
            )
            if scenario_suite.startswith("{"):
                scenario_suite = ""
            if not scenario_suite:
                scenario_suite = str(topo_manifest.get("scenario_suite") or "")
            pf_detail_mode = str(
                manifest.get("pf_detail_mode")
                or topo_manifest.get("pf_detail_mode")
                or report.get("pf_detail_mode")
                or ""
            )
            required_missing = [
                name
                for name in REQUIRED_PF_FILES
                if not _parquet_path_present(label_root / name)
            ]
            markers = _has_blocking_markers(label_root)
            quarantine: list[str] = []
            if not manifest_path.exists():
                quarantine.append("missing_run_manifest")
            if status_raw not in TERMINAL_MANIFEST_STATUSES:
                quarantine.append(f"non_terminal_status:{status_raw or 'unknown'}")
            if required_missing:
                quarantine.append("missing_required_files:" + ",".join(required_missing))
            if markers:
                quarantine.append("blocking_markers:" + ",".join(markers))
            if not any(scenario_suite == suite or scenario_suite.startswith(suite) for suite in accepted_suites):
                quarantine.append(f"scenario_suite_not_accepted:{scenario_suite or 'unknown'}")
            if pf_detail_mode not in accepted_detail_modes:
                quarantine.append(f"pf_detail_mode_not_accepted:{pf_detail_mode or 'unknown'}")

            label_summary = _read_label_summary(label_root) if not required_missing else {}
            actual_area_count = int(
                manifest.get("actual_area_count")
                or topo_manifest.get("actual_area_count")
                or report.get("actual_area_count")
                or 0
            )
            if not actual_area_count and (label_root / "labels.parquet").exists():
                try:
                    labels_area = pd.read_parquet(label_root / "labels.parquet", columns=["secondary_area_id"])
                    actual_area_count = int(labels_area["secondary_area_id"].nunique())
                except Exception:
                    actual_area_count = 0
            expected_scenario_count = None
            if scenario_suite == "pf_surrogate_v2":
                expected_scenario_count = actual_area_count * 22
            elif scenario_suite.startswith("pf_surrogate_v2"):
                per_area = label_summary.get("actual_label_count", 0) / max(actual_area_count, 1)
                expected_scenario_count = int(round(per_area * actual_area_count))
            elif scenario_suite.startswith("pf_surrogate_v3"):
                per_area = label_summary.get("actual_label_count", 0) / max(actual_area_count, 1)
                expected_scenario_count = int(round(per_area * actual_area_count))

            rows.append(
                {
                    "root_path": str(label_root),
                    "topology_root_path": str(topology_root),
                    "scenario_root_path": str(scenario_root),
                    "manifest_path": str(manifest_path),
                    "snapshot_suffix": manifest.get("snapshot_suffix") or topo_manifest.get("snapshot_suffix"),
                    "scenario_suite": scenario_suite,
                    "pf_detail_mode": pf_detail_mode,
                    "area_offset": manifest.get("requested_area_offset") or topo_manifest.get("requested_area_offset"),
                    "requested_area_count": manifest.get("requested_area_count") or topo_manifest.get("requested_area_count"),
                    "actual_area_count": actual_area_count,
                    "expected_scenario_count": expected_scenario_count,
                    "actual_label_count": label_summary.get("actual_label_count", 0),
                    "node_label_row_count": _count_rows(label_root / "pf_node_labels.parquet"),
                    "edge_label_row_count": _count_rows(label_root / "pf_edge_labels.parquet"),
                    "class_distribution": json.dumps(label_summary.get("class_distribution", {}), sort_keys=True),
                    "production_proxy_count": label_summary.get("production_proxy_count", 0),
                    "stress_training_count": label_summary.get("stress_training_count", 0),
                    "synthetic_stress_count": label_summary.get("synthetic_stress_count", 0),
                    "worker_id": manifest.get("worker_id") or topo_manifest.get("worker_id"),
                    "shard_id": manifest.get("shard_id") or topo_manifest.get("shard_id"),
                    "bundle_hash": manifest.get("bundle_hash") or topo_manifest.get("bundle_hash"),
                    "schema_hash": _schema_hash(label_root) if not required_missing else None,
                    "manifest_hash": sha256_file(manifest_path) if manifest_path.exists() else None,
                    "status": "quarantined" if quarantine else "eligible",
                    "quarantine_reason": ";".join(quarantine),
                    "partial_artifacts_present": bool(list(label_root.glob("_partial_*.parquet"))),
                    "scenario_rows": _count_rows(scenario_root / "scenario_manifest.parquet"),
                    "scenario_generation_report": str(scenario_root / "scenario_generation_report.json")
                    if (scenario_root / "scenario_generation_report.json").exists()
                    else None,
                }
            )
    return pd.DataFrame(rows).sort_values(["status", "root_path"]).reset_index(drop=True)
