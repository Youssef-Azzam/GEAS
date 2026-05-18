"""Analyze V3 empirical-balanced Kaggle worker recovery without extraction.

This script is intentionally space-light:

- It parses the worker-status PDF for red/green state.
- It inventories local worker ZIP central directories.
- It reads only small label/report members directly from ZIP streams.
- It writes a recovery plan for missing red-worker batches.

It does not download Hugging Face artifacts and does not extract worker ZIPs.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_ID = "v3_physical_empirical_balanced_v2_all48_full4395"
PLAN_NAME = "shards_v3_physical_empirical_balanced_v2_all48_full4395_88workers.csv"
DEFAULT_PLAN = PROJECT_ROOT / "kaggle_v3_physical_empirical_balanced_v2_all48_full4395" / "configs" / PLAN_NAME
DEFAULT_PDF = Path(os.environ.get("GEAS_KAGGLE_DIR") or (PROJECT_ROOT / "data" / "kaggle")).expanduser() / "Kaggle workers.pdf"
DEFAULT_LOCAL_ZIP_ROOT = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "v3"
    / "manual_downloads"
    / "V3_Balanced_Manually_Dowanloaded"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports" / "kaggle_recovery" / CAMPAIGN_ID
WORKER_RE = re.compile(rf"distributed_output_pf_surrogate_{re.escape(CAMPAIGN_ID)}_(eb48(?:on|off)\d{{3}})\.zip$")
SNAPSHOT_BATCH_RE = re.compile(r"snapshot=([^/]*?_batch_(\d+))(?:/|$)")
EXPECTED_OPF_FILES = (
    "opf_proxy_control_labels.parquet",
    "opf_proxy_post_pf_node_labels.parquet",
    "opf_proxy_post_pf_edge_labels.parquet",
    "opf_proxy_objective_labels.parquet",
    "opf_proxy_constraint_labels.parquet",
    "opf_proxy_solver_status.parquet",
)


@dataclass(frozen=True)
class ZipBatch:
    worker_id: str
    batch_index: int
    labels_path: str | None
    label_count: int
    class_counts: dict[str, int]
    subclass_counts: dict[str, int]
    scenario_family_counts: dict[str, int]
    opf_complete: bool
    opf_files_present: int
    opf_label_count: int | None
    opf_valid_for_training_count: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--local-zip-root", type=Path, default=DEFAULT_LOCAL_ZIP_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--account-count", type=int, default=17)
    parser.add_argument("--workers-per-account", type=int, default=5)
    parser.add_argument("--min-areas-per-worker", type=int, default=10)
    return parser.parse_args()


def parse_pdf_status(pdf_path: Path) -> pd.DataFrame:
    import fitz

    rows: list[dict[str, Any]] = []
    doc = fitz.open(str(pdf_path))
    for page_index, page in enumerate(doc):
        labels = [
            word
            for word in page.get_text("words")
            if re.fullmatch(r"eb48(?:on|off)\d{3}", word[4] or "")
        ]
        rects: list[tuple[Any, tuple[float, float, float], float]] = []
        for drawing in page.get_drawings():
            fill = drawing.get("fill")
            if fill is None:
                continue
            for item in drawing.get("items", []):
                if item[0] != "re":
                    continue
                rect = item[1]
                area = max(0, rect.width) * max(0, rect.height)
                if area > 10:
                    rects.append((rect, tuple(round(float(channel), 3) for channel in fill), area))

        for word in labels:
            x0, y0, x1, y1, text, *_ = word
            center_y = (y0 + y1) / 2
            candidates = [
                (rect, fill, area)
                for rect, fill, area in rects
                if rect.y0 - 2 <= center_y <= rect.y1 + 2 and rect.x0 <= x0 + 5 and rect.x1 >= x1 - 5
            ]
            fill = None
            if candidates:
                _, fill, _ = max(candidates, key=lambda item: item[2])
            status = "unfilled"
            if fill is not None:
                red, green, blue = fill
                if green > 0.5 and red < 0.2:
                    status = "green"
                elif red > 0.5 and green < 0.2:
                    status = "red"
                elif red > 0.8 and green > 0.8 and blue < 0.3:
                    status = "yellow"
                else:
                    status = f"other_{fill}"
            rows.append(
                {
                    "worker_id": str(text),
                    "pdf_status": status,
                    "pdf_fill": "" if fill is None else str(fill),
                    "pdf_page": page_index + 1,
                }
            )
    if not rows:
        raise RuntimeError(f"No eb48 worker labels found in {pdf_path}")
    return pd.DataFrame(rows).drop_duplicates("worker_id").sort_values("worker_id").reset_index(drop=True)


def local_zip_inventory(root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.zip")) if root.exists() else []:
        match = WORKER_RE.fullmatch(path.name)
        if not match:
            continue
        rows.append(
            {
                "worker_id": match.group(1),
                "zip_path": str(path),
                "zip_name": path.name,
                "zip_size_bytes": int(path.stat().st_size),
            }
        )
    return pd.DataFrame(rows).sort_values("worker_id").reset_index(drop=True) if rows else pd.DataFrame()


def read_zip_json(archive: zipfile.ZipFile, path: str) -> dict[str, Any]:
    with archive.open(path) as fh:
        return json.loads(fh.read().decode("utf-8"))


def read_zip_parquet(archive: zipfile.ZipFile, path: str) -> pd.DataFrame:
    with archive.open(path) as fh:
        return pd.read_parquet(io.BytesIO(fh.read()))


def inspect_zip(zip_path: Path, worker_id: str) -> tuple[list[ZipBatch], dict[str, Any]]:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        name_set = set(names)
        batch_indices = sorted({int(match.group(2)) for name in names for match in [SNAPSHOT_BATCH_RE.search(name)] if match})
        batches: list[ZipBatch] = []
        for batch_index in batch_indices:
            solver_prefix = f"implementation_root/solver/snapshot=pf_surrogate_{CAMPAIGN_ID}_{worker_id}_batch_{batch_index}/"
            labels_path = solver_prefix + "labels.parquet"
            labels = pd.DataFrame()
            class_counts: dict[str, int] = {}
            subclass_counts: dict[str, int] = {}
            family_counts: dict[str, int] = {}
            if labels_path in name_set:
                labels = read_zip_parquet(archive, labels_path)
                class_col = "primary_class_canonical" if "primary_class_canonical" in labels else "primary_class"
                if class_col in labels:
                    class_counts = {str(k): int(v) for k, v in labels[class_col].fillna("UNKNOWN").astype(str).value_counts().to_dict().items()}
                if "primary_subclass" in labels:
                    subclass_counts = {str(k): int(v) for k, v in labels["primary_subclass"].fillna("UNKNOWN").astype(str).value_counts().to_dict().items()}
                if "scenario_family" in labels:
                    family_counts = {str(k): int(v) for k, v in labels["scenario_family"].fillna("UNKNOWN").astype(str).value_counts().to_dict().items()}

            opf_root = solver_prefix + "opf_proxy/"
            opf_expected = [opf_root + name for name in EXPECTED_OPF_FILES]
            opf_files_present = sum(1 for path in opf_expected if path in name_set)
            report_path = opf_root + "opf_proxy_report.json"
            opf_label_count = None
            opf_valid_count = None
            if report_path in name_set:
                report = read_zip_json(archive, report_path)
                opf_label_count = _maybe_int(report.get("label_count"))
                opf_valid_count = _maybe_int(report.get("valid_for_training_count"))

            batches.append(
                ZipBatch(
                    worker_id=worker_id,
                    batch_index=batch_index,
                    labels_path=labels_path if labels_path in name_set else None,
                    label_count=int(len(labels)),
                    class_counts=class_counts,
                    subclass_counts=subclass_counts,
                    scenario_family_counts=family_counts,
                    opf_complete=opf_files_present == len(EXPECTED_OPF_FILES),
                    opf_files_present=opf_files_present,
                    opf_label_count=opf_label_count,
                    opf_valid_for_training_count=opf_valid_count,
                )
            )
        zip_summary = {
            "zip_path": str(zip_path),
            "zip_name": zip_path.name,
            "zip_size_bytes": int(zip_path.stat().st_size),
            "member_count": len(names),
            "batch_indices_seen": batch_indices,
            "parquet_member_count": int(sum(name.endswith(".parquet") or ".parquet/" in name for name in names)),
            "opf_member_count": int(sum("/opf_proxy/" in name for name in names)),
        }
    return batches, zip_summary


def _maybe_int(value: Any) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def flatten_batch(batch: ZipBatch) -> dict[str, Any]:
    return {
        "worker_id": batch.worker_id,
        "batch_index": batch.batch_index,
        "has_labels": batch.labels_path is not None,
        "label_count": batch.label_count,
        "completed_for_pf_training": bool(batch.labels_path and batch.label_count > 0),
        "opf_complete": batch.opf_complete,
        "opf_files_present": batch.opf_files_present,
        "opf_expected_files": len(EXPECTED_OPF_FILES),
        "opf_label_count": batch.opf_label_count,
        "opf_valid_for_training_count": batch.opf_valid_for_training_count,
        "class_counts_json": json.dumps(batch.class_counts, sort_keys=True),
        "subclass_counts_json": json.dumps(batch.subclass_counts, sort_keys=True),
        "scenario_family_counts_json": json.dumps(batch.scenario_family_counts, sort_keys=True),
    }


def aggregate_counts(batch_rows: pd.DataFrame, count_column: str, name_column: str) -> pd.DataFrame:
    counts: dict[str, int] = {}
    for payload in batch_rows[count_column].fillna("{}"):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {}
        for key, value in parsed.items():
            counts[str(key)] = counts.get(str(key), 0) + int(value)
    total = sum(counts.values())
    frame = pd.DataFrame(
        [
            {name_column: key, "count": value, "share": float(value / total) if total else 0.0}
            for key, value in sorted(counts.items())
        ]
    )
    if frame.empty:
        return pd.DataFrame(columns=[name_column, "count", "share"])
    return frame.sort_values("count", ascending=False).reset_index(drop=True)


def expected_worker_batches(plan: pd.DataFrame, worker_id: str) -> list[int]:
    row = plan.loc[plan["worker_id"].astype(str).eq(worker_id)]
    if row.empty:
        return []
    batch_count = int(row.iloc[0].get("batch_count", 5))
    return list(range(batch_count))


def batch_area_ids(plan: pd.DataFrame, worker_id: str, batch_index: int) -> list[str]:
    row = plan.loc[plan["worker_id"].astype(str).eq(worker_id)].iloc[0]
    area_ids = [str(value) for value in json.loads(row["area_ids_json"])]
    batch_size = int(row.get("batch_size_areas", 10))
    return area_ids[batch_index * batch_size : (batch_index + 1) * batch_size]


def build_recovery_units(plan: pd.DataFrame, recovery_status: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in recovery_status.to_dict("records"):
        if record["pdf_status"] != "red":
            continue
        worker_id = str(record["worker_id"])
        missing = json.loads(record["missing_batch_indices_json"])
        for batch_index in missing:
            area_ids = batch_area_ids(plan, worker_id, int(batch_index))
            rows.append(
                {
                    "source_worker_id": worker_id,
                    "source_batch_index": int(batch_index),
                    "area_count": len(area_ids),
                    "area_ids_json": json.dumps(area_ids),
                    "expected_scenarios": len(area_ids) * 14,
                    "expected_pf_runs": len(area_ids) * 14 * 48,
                }
            )
    return pd.DataFrame(rows)


def build_online_recovery_plan(
    units: pd.DataFrame,
    *,
    account_count: int,
    workers_per_account: int,
    min_areas_per_worker: int,
) -> pd.DataFrame:
    if units.empty:
        return pd.DataFrame()
    max_workers = max(int(account_count) * int(workers_per_account), 1)
    work = units.sort_values(["source_worker_id", "source_batch_index"]).reset_index(drop=True)
    groups: list[list[dict[str, Any]]] = []
    for row in work.to_dict("records"):
        if groups and sum(int(item["area_count"]) for item in groups[-1]) < min_areas_per_worker:
            groups[-1].append(row)
        elif len(groups) >= max_workers:
            groups[-1].append(row)
        else:
            groups.append([row])
    while len(groups) > max_workers:
        tail = groups.pop()
        groups[-1].extend(tail)

    rows: list[dict[str, Any]] = []
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assignments = account_assignments(
        worker_count=len(groups),
        account_count=account_count,
        workers_per_account=workers_per_account,
    )
    for index, group in enumerate(groups, start=1):
        area_ids: list[str] = []
        source_units = []
        for item in group:
            ids = json.loads(item["area_ids_json"])
            area_ids.extend(str(value) for value in ids)
            source_units.append(
                {
                    "source_worker_id": item["source_worker_id"],
                    "source_batch_index": int(item["source_batch_index"]),
                    "area_count": int(item["area_count"]),
                }
            )
        area_count = len(area_ids)
        if area_count < min_areas_per_worker:
            raise RuntimeError(f"Recovery worker {index} would have only {area_count} areas")
        batch_size = 10 if area_count % 10 == 0 else area_count
        worker_id = f"eb48rec{index:03d}"
        account_index, account_slot = assignments[index - 1]
        rows.append(
            {
                "worker_id": worker_id,
                "pool": "online",
                "wave": 1,
                "account_group": f"online_recovery_account_{account_index:02d}",
                "account_slot": account_slot,
                "area_count": area_count,
                "batch_size_areas": batch_size,
                "batch_count": int(math.ceil(area_count / batch_size)),
                "scenario_count_expected": area_count * 14,
                "expected_pf_runs": area_count * 14 * 48,
                "snapshot_id": f"pf_surrogate_{CAMPAIGN_ID}_recovery_{worker_id}",
                "scenario_suite": "pf_surrogate_v3",
                "pf_campaign_mode": "all48",
                "pf_detail_mode": "all",
                "pf_mode": "full48",
                "pf_expected_steps_per_scenario": 48,
                "timesteps": 48,
                "pf_dataset_view": "PF_FULL_TIME_SLICE",
                "run_real_pandapower_pf": True,
                "upload_to_hf_recommended": True,
                "class_balance_mode": "empirical_balanced_v2",
                "scenario_family_mode": "empirical_balanced_v2",
                "class_policy_target_version": "class_policy_v1_2026_05_28",
                "area_ids_json": json.dumps(area_ids),
                "source_units_json": json.dumps(source_units, sort_keys=True),
                "source_worker_ids_json": json.dumps(sorted({item["source_worker_id"] for item in group})),
                "source_batch_indices_json": json.dumps([int(item["source_batch_index"]) for item in group]),
                "task_ranges": f"recovery_source_batches:{len(group)}",
                "created_at_utc": created_at,
            }
        )
    return pd.DataFrame(rows)


def account_assignments(worker_count: int, account_count: int, workers_per_account: int) -> list[tuple[int, int]]:
    if worker_count <= 0:
        return []
    if account_count * workers_per_account < worker_count:
        raise RuntimeError(
            f"{worker_count} workers exceed capacity {account_count}*{workers_per_account}"
        )
    used_accounts = min(max(int(account_count), 1), worker_count)
    base, remainder = divmod(worker_count, used_accounts)
    capacities = [base + (1 if index < remainder else 0) for index in range(used_accounts)]
    if any(capacity > workers_per_account for capacity in capacities):
        raise RuntimeError(f"Account capacity exceeded: {capacities}")
    assignments: list[tuple[int, int]] = []
    for account_index, capacity in enumerate(capacities, start=1):
        for account_slot in range(1, capacity + 1):
            assignments.append((account_index, account_slot))
    return assignments


def render_markdown(summary: dict[str, Any], status: pd.DataFrame, class_dist: pd.DataFrame, subclass_dist: pd.DataFrame, recovery_plan: pd.DataFrame) -> str:
    lines = [
        f"# Kaggle Recovery Analysis: {CAMPAIGN_ID}",
        "",
        "This analysis did not download Hugging Face artifacts and did not extract local ZIPs. It used the PDF status board and streamed small metadata/label files directly from local ZIP members.",
        "",
        "## Summary",
    ]
    for key, value in summary.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## PDF Status Counts"])
    lines.append(status["pdf_status"].value_counts().rename_axis("pdf_status").reset_index(name="count").to_markdown(index=False))
    lines.extend(["", "## Recovery Plan"])
    if recovery_plan.empty:
        lines.append("No missing red-worker batches were detected.")
    else:
        lines.append(
            recovery_plan[
                ["worker_id", "account_group", "account_slot", "area_count", "batch_size_areas", "batch_count", "source_units_json"]
            ].to_markdown(index=False)
        )
    lines.extend(["", "## Local ZIP Class Distribution"])
    lines.append(class_dist.to_markdown(index=False) if not class_dist.empty else "No local labels were available.")
    lines.extend(["", "## Local ZIP Subclass Distribution"])
    lines.append(subclass_dist.to_markdown(index=False) if not subclass_dist.empty else "No local subclass labels were available.")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(args.plan)
    pdf_status = parse_pdf_status(args.pdf)
    zips = local_zip_inventory(args.local_zip_root)

    batch_rows: list[dict[str, Any]] = []
    zip_rows: list[dict[str, Any]] = []
    for row in zips.to_dict("records"):
        batches, zip_summary = inspect_zip(Path(row["zip_path"]), str(row["worker_id"]))
        zip_rows.append(zip_summary | {"worker_id": row["worker_id"]})
        batch_rows.extend(flatten_batch(batch) for batch in batches)
    zip_inventory = pd.DataFrame(zip_rows)
    batch_inventory = pd.DataFrame(batch_rows)

    status = plan[["worker_id", "pool", "area_count", "batch_size_areas", "batch_count", "area_ids_json"]].copy()
    status = status.merge(pdf_status, on="worker_id", how="left")
    if not zips.empty:
        status = status.merge(zips[["worker_id", "zip_name", "zip_size_bytes"]], on="worker_id", how="left")
    else:
        status["zip_name"] = ""
        status["zip_size_bytes"] = pd.NA
    completed_by_worker: dict[str, set[int]] = {}
    opf_complete_by_worker: dict[str, set[int]] = {}
    if not batch_inventory.empty:
        for worker_id, group in batch_inventory.groupby("worker_id"):
            completed_by_worker[str(worker_id)] = set(group.loc[group["completed_for_pf_training"], "batch_index"].astype(int).tolist())
            opf_complete_by_worker[str(worker_id)] = set(group.loc[group["opf_complete"], "batch_index"].astype(int).tolist())

    expected_list = []
    completed_list = []
    missing_list = []
    opf_complete_list = []
    for row in status.to_dict("records"):
        worker_id = str(row["worker_id"])
        expected = expected_worker_batches(plan, worker_id)
        completed = sorted(completed_by_worker.get(worker_id, set()))
        opf_complete = sorted(opf_complete_by_worker.get(worker_id, set()))
        if row.get("pdf_status") == "green":
            missing = []
        else:
            missing = [idx for idx in expected if idx not in completed]
        expected_list.append(json.dumps(expected))
        completed_list.append(json.dumps(completed))
        missing_list.append(json.dumps(missing))
        opf_complete_list.append(json.dumps(opf_complete))
    status["expected_batch_indices_json"] = expected_list
    status["local_completed_batch_indices_json"] = completed_list
    status["local_opf_complete_batch_indices_json"] = opf_complete_list
    status["missing_batch_indices_json"] = missing_list
    status["missing_batch_count"] = status["missing_batch_indices_json"].map(lambda text: len(json.loads(text)))
    status["assumed_complete_from_hf_pdf_green"] = status["pdf_status"].eq("green")

    units = build_recovery_units(plan, status)
    upload_only = status[
        status["pdf_status"].eq("red")
        & status["zip_name"].fillna("").astype(str).ne("")
        & status["missing_batch_count"].eq(0)
    ].copy()
    recovery_plan = build_online_recovery_plan(
        units,
        account_count=args.account_count,
        workers_per_account=args.workers_per_account,
        min_areas_per_worker=args.min_areas_per_worker,
    )
    class_dist = aggregate_counts(batch_inventory, "class_counts_json", "primary_class") if not batch_inventory.empty else pd.DataFrame()
    subclass_dist = aggregate_counts(batch_inventory, "subclass_counts_json", "primary_subclass") if not batch_inventory.empty else pd.DataFrame()
    family_dist = aggregate_counts(batch_inventory, "scenario_family_counts_json", "scenario_family") if not batch_inventory.empty else pd.DataFrame()

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_workers": int(len(plan)),
        "pdf_red_workers": int((status["pdf_status"] == "red").sum()),
        "pdf_green_workers": int((status["pdf_status"] == "green").sum()),
        "local_campaign_zips": int(len(zips)),
        "local_completed_batches": int(batch_inventory["completed_for_pf_training"].sum()) if not batch_inventory.empty else 0,
        "local_opf_complete_batches": int(batch_inventory["opf_complete"].sum()) if not batch_inventory.empty else 0,
        "missing_red_batches": int(units.shape[0]),
        "missing_red_areas": int(units["area_count"].sum()) if not units.empty else 0,
        "red_workers_complete_locally_upload_only": int(len(upload_only)),
        "recovery_workers": int(len(recovery_plan)),
        "recovery_accounts_used": int(recovery_plan["account_group"].nunique()) if not recovery_plan.empty else 0,
        "recovery_min_accounts_at_5_workers_each": int(math.ceil(len(recovery_plan) / max(int(args.workers_per_account), 1))) if not recovery_plan.empty else 0,
        "no_hf_downloads": True,
        "no_zip_extraction": True,
    }

    status.to_csv(args.output_root / "worker_completion_status.csv", index=False)
    if not zip_inventory.empty:
        zip_inventory.to_csv(args.output_root / "local_zip_inventory.csv", index=False)
    if not batch_inventory.empty:
        batch_inventory.to_csv(args.output_root / "local_batch_inventory.csv", index=False)
    units.to_csv(args.output_root / "missing_batch_recovery_units.csv", index=False)
    upload_only.to_csv(args.output_root / "red_workers_complete_locally_upload_only.csv", index=False)
    recovery_plan.to_csv(args.output_root / "online_recovery_worker_plan.csv", index=False)
    class_dist.to_csv(args.output_root / "local_completed_class_distribution.csv", index=False)
    subclass_dist.to_csv(args.output_root / "local_completed_subclass_distribution.csv", index=False)
    family_dist.to_csv(args.output_root / "local_completed_scenario_family_distribution.csv", index=False)
    (args.output_root / "recovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_root / "recovery_analysis.md").write_text(
        render_markdown(summary, status, class_dist, subclass_dist, recovery_plan),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote recovery artifacts to {args.output_root}")


if __name__ == "__main__":
    main()
