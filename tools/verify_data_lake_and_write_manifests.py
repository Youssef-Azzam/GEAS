from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


REQUIRED_SOLVER_FILES = (
    "run_manifest.json",
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
)

ROW_COUNT_FILES = (
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
)


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def is_parquet_present(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        return any(path.rglob("*.parquet"))
    return path.stat().st_size > 0


def parquet_rows(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        if path.is_dir():
            dataset = pq.ParquetDataset(path)
            return int(sum(fragment.metadata.num_rows for fragment in dataset.fragments if fragment.metadata))
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        return 0


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def classify_root(data_lake_root: Path, root: Path) -> tuple[str, str]:
    try:
        parts = root.relative_to(data_lake_root).parts
    except ValueError:
        return "unknown", "unknown"
    version = parts[0] if parts else "unknown"
    if "solver" in parts:
        stage = "solver"
    elif "scenario_factory" in parts:
        stage = "scenario_factory"
    elif "topology" in parts:
        stage = "topology"
    else:
        stage = "unknown"
    return version, stage


def path_size_gb(path: Path) -> float:
    total = 0
    if path.is_file():
        total = path.stat().st_size
    elif path.is_dir():
        for child in path.rglob("*"):
            if child.is_file():
                total += child.stat().st_size
    return round(total / 1024 / 1024 / 1024, 4)


def label_class_counts(root: Path) -> dict[str, int]:
    labels = root / "labels.parquet"
    if not labels.exists():
        return {}
    try:
        columns = pq.read_schema(labels).names
        if "primary_class" not in columns:
            return {}
        frame = pd.read_parquet(labels, columns=["primary_class"])
        return {str(key): int(value) for key, value in frame["primary_class"].astype(str).value_counts().items()}
    except Exception:
        return {}


def scan_snapshot_roots(data_lake_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for root in sorted(path for path in data_lake_root.rglob("snapshot=*") if path.is_dir()):
        version, stage = classify_root(data_lake_root, root)
        required_presence = {f"has_{name.replace('.', '_')}": (root / name).exists() for name in REQUIRED_SOLVER_FILES}
        row_counts = {f"{name.replace('.parquet', '')}_rows": parquet_rows(root / name) for name in ROW_COUNT_FILES}
        missing_required = [
            name
            for name in REQUIRED_SOLVER_FILES
            if not ((root / name).exists() if name.endswith(".json") else is_parquet_present(root / name))
        ]
        manifest = read_json(root / "run_manifest.json")
        class_counts = label_class_counts(root) if stage == "solver" else {}
        rows.append(
            {
                "version": version,
                "stage": stage,
                "snapshot_name": root.name,
                "relative_path": str(root.relative_to(data_lake_root)),
                "path": str(root),
                "size_gb": path_size_gb(root),
                "gnn_ready": stage == "solver" and not missing_required,
                "missing_required": ",".join(missing_required),
                "scenario_suite": manifest.get("scenario_suite") or manifest.get("scenario_generation_suite"),
                "pf_mode": manifest.get("pf_mode") or manifest.get("pf_campaign_mode"),
                "pf_detail_mode": manifest.get("pf_detail_mode"),
                "worker_id": manifest.get("worker_id"),
                "shard_id": manifest.get("shard_id"),
                "status": manifest.get("completion_status") or manifest.get("status"),
                "actual_area_count": manifest.get("actual_area_count"),
                "class_SAFE": class_counts.get("SAFE", 0),
                "class_NEAR": class_counts.get("NEAR", 0),
                "class_VIOLATION": class_counts.get("VIOLATION", 0),
                "class_INFEASIBLE": class_counts.get("INFEASIBLE", 0),
                **required_presence,
                **row_counts,
            }
        )
    return pd.DataFrame(rows)


def zip_contains_v3_all48(zip_path: Path) -> bool:
    text = str(zip_path).lower()
    return ("v3" in text or "pf_surrogate_v3" in text) and ("all48" in text or "full48" in text)


def zip_snapshot_names(zip_path: Path) -> list[str]:
    names: set[str] = set()
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                parts = Path(member.replace("\\", "/")).parts
                for part in parts:
                    if str(part).startswith("snapshot="):
                        names.add(str(part))
    except Exception:
        return []
    return sorted(names)


def scan_zip_extraction_state(data_lake_root: Path, manifest_df: pd.DataFrame) -> pd.DataFrame:
    snapshot_names = set(manifest_df["snapshot_name"].astype(str)) if not manifest_df.empty else set()
    rows: list[dict[str, Any]] = []
    zip_roots = [
        data_lake_root / "v3" / "manual_downloads",
        data_lake_root / "hf_downloads",
    ]
    zips = sorted({path for root in zip_roots if root.exists() for path in root.rglob("*.zip")})
    for zip_path in zips:
        snapshots = zip_snapshot_names(zip_path)
        extracted = [name for name in snapshots if name in snapshot_names]
        rows.append(
            {
                "zip_path": str(zip_path),
                "zip_name": zip_path.name,
                "size_mb": round(zip_path.stat().st_size / 1024 / 1024, 3),
                "is_v3_all48_candidate": zip_contains_v3_all48(zip_path),
                "snapshot_count_in_zip": len(snapshots),
                "extracted_snapshot_count": len(extracted),
                "all_snapshots_extracted": bool(snapshots) and len(extracted) == len(snapshots),
                "snapshot_names": json.dumps(snapshots),
                "extracted_snapshot_names": json.dumps(extracted),
            }
        )
    return pd.DataFrame(rows)


def write_outputs(data_lake_root: Path, manifest_df: pd.DataFrame, zip_df: pd.DataFrame, stamp: str) -> dict[str, Path]:
    output_dir = data_lake_root / "_manifests"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_csv = output_dir / f"current_data_lake_manifest_{stamp}.csv"
    manifest_json = output_dir / f"current_data_lake_manifest_{stamp}.json"
    manifest_md = output_dir / f"current_data_lake_manifest_{stamp}.md"
    readiness_csv = output_dir / f"gnn_training_data_readiness_sheet_{stamp}.csv"
    readiness_summary_json = output_dir / f"gnn_training_data_readiness_summary_{stamp}.json"
    zip_csv = output_dir / f"zip_extraction_state_{stamp}.csv"

    manifest_df.to_csv(manifest_csv, index=False)
    manifest_json.write_text(manifest_df.to_json(orient="records", indent=2), encoding="utf-8")

    readiness_df = manifest_df[manifest_df["stage"].eq("solver")].copy() if not manifest_df.empty else pd.DataFrame()
    readiness_df.to_csv(readiness_csv, index=False)
    zip_df.to_csv(zip_csv, index=False)

    solver_df = readiness_df
    summary = {
        "stamp": stamp,
        "data_lake_root": str(data_lake_root),
        "snapshot_roots": int(len(manifest_df)),
        "solver_roots": int(len(solver_df)),
        "gnn_ready_solver_roots": int(solver_df["gnn_ready"].sum()) if not solver_df.empty else 0,
        "v3_solver_roots": int(((solver_df["version"] == "v3")).sum()) if not solver_df.empty else 0,
        "v3_gnn_ready_solver_roots": int(((solver_df["version"] == "v3") & solver_df["gnn_ready"]).sum()) if not solver_df.empty else 0,
        "label_rows": int(solver_df["labels_rows"].sum()) if "labels_rows" in solver_df else 0,
        "node_label_rows": int(solver_df["pf_node_labels_rows"].sum()) if "pf_node_labels_rows" in solver_df else 0,
        "edge_label_rows": int(solver_df["pf_edge_labels_rows"].sum()) if "pf_edge_labels_rows" in solver_df else 0,
        "class_SAFE": int(solver_df["class_SAFE"].sum()) if "class_SAFE" in solver_df else 0,
        "class_NEAR": int(solver_df["class_NEAR"].sum()) if "class_NEAR" in solver_df else 0,
        "class_VIOLATION": int(solver_df["class_VIOLATION"].sum()) if "class_VIOLATION" in solver_df else 0,
        "class_INFEASIBLE": int(solver_df["class_INFEASIBLE"].sum()) if "class_INFEASIBLE" in solver_df else 0,
        "zip_files_scanned": int(len(zip_df)),
        "v3_all48_zip_files_scanned": int(zip_df["is_v3_all48_candidate"].sum()) if not zip_df.empty else 0,
        "v3_all48_zip_files_fully_extracted": int(
            (zip_df["is_v3_all48_candidate"] & zip_df["all_snapshots_extracted"]).sum()
        )
        if not zip_df.empty
        else 0,
    }
    readiness_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    stage_counts = manifest_df.groupby(["version", "stage"]).size().reset_index(name="roots") if not manifest_df.empty else pd.DataFrame()
    missing_counts = (
        solver_df.loc[~solver_df["gnn_ready"], "missing_required"].value_counts().reset_index(name="roots")
        if not solver_df.empty
        else pd.DataFrame()
    )
    md = [
        "# Current Data Lake Manifest",
        "",
        f"Generated: `{stamp}`",
        "",
        "## Summary",
        "",
        f"- Snapshot roots: `{summary['snapshot_roots']}`",
        f"- Solver roots: `{summary['solver_roots']}`",
        f"- GNN-ready solver roots: `{summary['gnn_ready_solver_roots']}`",
        f"- V3 solver roots: `{summary['v3_solver_roots']}`",
        f"- V3 GNN-ready solver roots: `{summary['v3_gnn_ready_solver_roots']}`",
        f"- Label rows: `{summary['label_rows']}`",
        f"- Node-label rows: `{summary['node_label_rows']}`",
        f"- Edge-label rows: `{summary['edge_label_rows']}`",
        "",
        "## Class Counts",
        "",
        f"- SAFE: `{summary['class_SAFE']}`",
        f"- NEAR: `{summary['class_NEAR']}`",
        f"- VIOLATION: `{summary['class_VIOLATION']}`",
        f"- INFEASIBLE: `{summary['class_INFEASIBLE']}`",
        "",
        "## Roots By Version And Stage",
        "",
        stage_counts.to_markdown(index=False) if not stage_counts.empty else "_No roots found._",
        "",
        "## Non-GNN-Ready Solver Root Reasons",
        "",
        missing_counts.head(30).to_markdown(index=False) if not missing_counts.empty else "_All solver roots are GNN-ready._",
        "",
        "## Written Files",
        "",
        f"- `{manifest_csv}`",
        f"- `{manifest_json}`",
        f"- `{readiness_csv}`",
        f"- `{readiness_summary_json}`",
        f"- `{zip_csv}`",
    ]
    manifest_md.write_text("\n".join(md), encoding="utf-8")
    return {
        "manifest_csv": manifest_csv,
        "manifest_json": manifest_json,
        "manifest_md": manifest_md,
        "readiness_csv": readiness_csv,
        "readiness_summary_json": readiness_summary_json,
        "zip_csv": zip_csv,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    data_lake_root = args.project_root / "data" / "digital_twin_outputs"
    stamp = utc_stamp()
    manifest_df = scan_snapshot_roots(data_lake_root)
    zip_df = scan_zip_extraction_state(data_lake_root, manifest_df)
    paths = write_outputs(data_lake_root, manifest_df, zip_df, stamp)

    summary = read_json(paths["readiness_summary_json"])
    print(json.dumps(summary, indent=2))
    print("manifest_csv", paths["manifest_csv"])
    print("readiness_csv", paths["readiness_csv"])
    print("zip_csv", paths["zip_csv"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
