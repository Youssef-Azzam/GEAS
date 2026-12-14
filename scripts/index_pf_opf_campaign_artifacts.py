"""Index DigitalTwin PF/OPF campaign artifacts for EV-side feeder RL replay."""

from __future__ import annotations

import argparse
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
import zipfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_RE = re.compile(r"snapshot=([^/\\]+)")
OPF_FILES = (
    "opf_proxy_control_labels.parquet",
    "opf_proxy_post_pf_node_labels.parquet",
    "opf_proxy_post_pf_edge_labels.parquet",
    "opf_proxy_objective_labels.parquet",
    "opf_proxy_constraint_labels.parquet",
    "opf_proxy_solver_status.parquet",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "evside_feeder_rl")
    parser.add_argument("--search-root", type=Path, action="append", default=[])
    parser.add_argument("--manual-zip-root", type=Path, action="append", default=[])
    parser.add_argument("--no-default-roots", action="store_true")
    parser.add_argument("--max-zips", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for root in _default_search_roots(args.search_root, include_defaults=not args.no_default_roots):
        rows.extend(_index_filesystem_root(root))
    for root in _default_zip_roots(args.manual_zip_root, include_defaults=not args.no_default_roots):
        rows.extend(_index_zip_root(root, max_zips=args.max_zips))

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.drop_duplicates(subset=["artifact_root", "snapshot_id", "source_kind"]).reset_index(drop=True)
    index_path = output_dir / "pf_opf_artifact_index.parquet"
    _write_frame(frame, index_path)
    summary = _build_summary(frame)
    summary_path = output_dir / "pf_opf_artifact_index_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("indexed_pf_opf_artifacts")
    print(f"output_dir: {output_dir}")
    print(f"artifact_count: {len(frame)}")
    print(f"total_scenario_count: {summary['total_scenario_count']}")
    print(f"opf_artifact_count: {summary['opf_artifact_count']}")
    print(f"index_path: {index_path}")
    print(f"summary_path: {summary_path}")
    return 0


def _default_search_roots(extra_roots: list[Path], *, include_defaults: bool) -> list[Path]:
    roots = []
    if include_defaults:
        roots.append(ROOT / "implementation_root" / "solver")
        roots.extend(ROOT.glob("kaggle_v3_physical_*/implementation_root/solver"))
        roots.extend(ROOT.glob("kaggle_opf_proxy_label_workers/implementation_root/solver"))
    roots.extend(extra_roots)
    return [path.resolve() for path in roots if path.exists()]


def _default_zip_roots(extra_roots: list[Path], *, include_defaults: bool) -> list[Path]:
    roots = []
    if include_defaults:
        roots.append(ROOT / "data" / "digital_twin_outputs" / "v3" / "manual_downloads")
    roots.extend(extra_roots)
    return [path.resolve() for path in roots if path.exists()]


def _index_filesystem_root(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for snapshot_dir in sorted(root.glob("snapshot=*")):
        if not snapshot_dir.is_dir():
            continue
        row = _base_row(
            artifact_root=snapshot_dir,
            snapshot_id=_snapshot_id(snapshot_dir),
            source_kind=_source_kind_for_path(snapshot_dir),
        )
        labels = snapshot_dir / "labels.parquet"
        per_step = snapshot_dir / "per_step_summary.parquet"
        pf_node = snapshot_dir / "pf_node_labels.parquet"
        pf_edge = snapshot_dir / "pf_edge_labels.parquet"
        opf_root = snapshot_dir / "opf_proxy"
        opf_control = opf_root / "opf_proxy_control_labels.parquet"
        if not opf_control.exists():
            opf_control = snapshot_dir / "opf_proxy_labels.parquet"
        row.update(
            {
                "labels_path": str(labels) if labels.exists() else None,
                "per_step_summary_path": str(per_step) if per_step.exists() else None,
                "pf_node_labels_path": str(pf_node) if pf_node.exists() else None,
                "pf_edge_labels_path": str(pf_edge) if pf_edge.exists() else None,
                "opf_proxy_path": str(opf_control) if opf_control.exists() else None,
                "has_labels": labels.exists(),
                "has_per_step_summary": per_step.exists(),
                "has_pf_node_labels": pf_node.exists(),
                "has_pf_edge_labels": pf_edge.exists(),
                "has_opf_proxy": opf_control.exists(),
            }
        )
        _enrich_row_from_parquet_paths(row)
        if row["has_labels"] or row["has_per_step_summary"] or row["has_opf_proxy"]:
            rows.append(row)
    return rows


def _index_zip_root(root: Path, *, max_zips: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    zip_paths = sorted(root.rglob("*.zip")) if root.exists() else []
    if max_zips and max_zips > 0:
        zip_paths = zip_paths[:max_zips]
    for zip_path in zip_paths:
        try:
            rows.extend(_index_zip(zip_path))
        except (zipfile.BadZipFile, OSError):
            continue
    return rows


def _index_zip(zip_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        grouped: dict[str, set[str]] = {}
        for name in names:
            match = SNAPSHOT_RE.search(name)
            if not match:
                continue
            grouped.setdefault(match.group(1), set()).add(name)
        for snapshot_id, members in grouped.items():
            labels_member = _find_member(members, "labels.parquet")
            per_step_member = _find_member(members, "per_step_summary.parquet")
            pf_node_member = _find_member(members, "pf_node_labels.parquet")
            pf_edge_member = _find_member(members, "pf_edge_labels.parquet")
            opf_member = _find_opf_member(members)
            row = _base_row(
                artifact_root=zip_path,
                snapshot_id=snapshot_id,
                source_kind="worker_zip",
            )
            row.update(
                {
                    "zip_path": str(zip_path),
                    "labels_member": labels_member,
                    "per_step_summary_member": per_step_member,
                    "pf_node_labels_member": pf_node_member,
                    "pf_edge_labels_member": pf_edge_member,
                    "opf_proxy_member": opf_member,
                    "has_labels": labels_member is not None,
                    "has_per_step_summary": per_step_member is not None,
                    "has_pf_node_labels": pf_node_member is not None,
                    "has_pf_edge_labels": pf_edge_member is not None,
                    "has_opf_proxy": opf_member is not None,
                }
            )
            _enrich_row_from_zip_members(row, archive)
            if row["has_labels"] or row["has_per_step_summary"] or row["has_opf_proxy"]:
                rows.append(row)
    return rows


def _base_row(*, artifact_root: Path, snapshot_id: str, source_kind: str) -> dict[str, Any]:
    return {
        "artifact_root": str(artifact_root),
        "snapshot_id": snapshot_id,
        "campaign_id": _campaign_id(snapshot_id),
        "pf_campaign_mode": _pf_campaign_mode(snapshot_id),
        "dataset_view": _dataset_view(snapshot_id),
        "scenario_count": 0,
        "area_count": 0,
        "has_labels": False,
        "has_per_step_summary": False,
        "has_pf_node_labels": False,
        "has_pf_edge_labels": False,
        "has_opf_proxy": False,
        "opf_valid_for_training_count": 0,
        "source_kind": source_kind,
        "zip_path": None,
        "labels_path": None,
        "per_step_summary_path": None,
        "pf_node_labels_path": None,
        "pf_edge_labels_path": None,
        "opf_proxy_path": None,
        "labels_member": None,
        "per_step_summary_member": None,
        "pf_node_labels_member": None,
        "pf_edge_labels_member": None,
        "opf_proxy_member": None,
    }


def _enrich_row_from_parquet_paths(row: dict[str, Any]) -> None:
    labels_path = row.get("labels_path")
    if labels_path:
        labels = _safe_read_parquet(Path(labels_path))
        _set_label_counts(row, labels)
    opf_path = row.get("opf_proxy_path")
    if opf_path:
        opf = _safe_read_parquet(Path(opf_path))
        row["opf_valid_for_training_count"] = _opf_valid_count(opf)


def _enrich_row_from_zip_members(row: dict[str, Any], archive: zipfile.ZipFile) -> None:
    labels_member = row.get("labels_member")
    if labels_member:
        labels = _safe_read_zip_parquet(archive, labels_member)
        _set_label_counts(row, labels)
    opf_member = row.get("opf_proxy_member")
    if opf_member:
        opf = _safe_read_zip_parquet(archive, opf_member)
        row["opf_valid_for_training_count"] = _opf_valid_count(opf)


def _set_label_counts(row: dict[str, Any], labels: pd.DataFrame) -> None:
    if labels.empty:
        return
    row["scenario_count"] = int(labels["scenario_id"].nunique() if "scenario_id" in labels else len(labels))
    row["area_count"] = int(labels["secondary_area_id"].nunique() if "secondary_area_id" in labels else 0)


def _opf_valid_count(opf: pd.DataFrame) -> int:
    if opf.empty:
        return 0
    for column in ("opf_proxy_valid_for_training", "post_control_feasible", "opf_feasible"):
        if column in opf:
            return int(opf[column].fillna(False).astype(bool).sum())
    return int(len(opf))


def _safe_read_parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def _safe_read_zip_parquet(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    try:
        with archive.open(member) as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))
    except Exception:
        return pd.DataFrame()


def _find_member(members: set[str], suffix: str) -> str | None:
    candidates = sorted(member for member in members if member.endswith(f"/{suffix}") or member.endswith(suffix))
    return candidates[0] if candidates else None


def _find_opf_member(members: set[str]) -> str | None:
    for suffix in ("opf_proxy/opf_proxy_control_labels.parquet", "opf_proxy_labels.parquet"):
        member = _find_member(members, suffix)
        if member:
            return member
    return None


def _snapshot_id(path_or_name: Path | str) -> str:
    text = str(path_or_name)
    match = SNAPSHOT_RE.search(text)
    if match:
        return match.group(1)
    return Path(text).name.replace("snapshot=", "")


def _campaign_id(snapshot_id: str) -> str:
    if "v3_physical_" in snapshot_id:
        return snapshot_id.split("_batch")[0]
    if "pf_surrogate_" in snapshot_id:
        return snapshot_id.split("_batch")[0]
    return snapshot_id


def _pf_campaign_mode(snapshot_id: str) -> str:
    lowered = snapshot_id.lower()
    if "all96" in lowered:
        return "all96"
    if "all48" in lowered:
        return "all48"
    if "sampled6" in lowered:
        return "sampled6"
    if "sampled12" in lowered:
        return "sampled12"
    if "peak" in lowered or "critical" in lowered:
        return "peak_critical"
    return "unknown"


def _dataset_view(snapshot_id: str) -> str:
    mode = _pf_campaign_mode(snapshot_id)
    return {
        "all96": "PF_FULL_96_TIME_SLICE",
        "all48": "PF_FULL_TIME_SLICE",
        "sampled6": "PF_SAMPLED_TIME_SLICE",
        "sampled12": "PF_SAMPLED_TIME_SLICE",
        "peak_critical": "PF_CRITICAL_STATE",
    }.get(mode, "unknown")


def _source_kind_for_path(path: Path) -> str:
    text = str(path).lower()
    if "kaggle" in text:
        return "kaggle_package"
    if "huggingface" in text or "hf" in text:
        return "hf_download"
    return "local_snapshot"


def _build_summary(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "artifact_count": 0,
            "total_scenario_count": 0,
            "opf_artifact_count": 0,
        }
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_count": int(len(frame)),
        "total_scenario_count": int(frame["scenario_count"].fillna(0).sum()),
        "area_count_sum": int(frame["area_count"].fillna(0).sum()),
        "opf_artifact_count": int(frame["has_opf_proxy"].fillna(False).astype(bool).sum()),
        "source_kind_counts": frame["source_kind"].fillna("unknown").astype(str).value_counts().to_dict(),
        "pf_campaign_mode_counts": frame["pf_campaign_mode"].fillna("unknown").astype(str).value_counts().to_dict(),
    }


def _write_frame(frame: pd.DataFrame, parquet_path: Path) -> None:
    try:
        frame.to_parquet(parquet_path, index=False)
    except Exception:
        frame.to_csv(parquet_path.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    raise SystemExit(main())
