"""Build a V3 all48 Kaggle package for only the remaining PDF-status work.

This is a recovery-package builder for the legacy all48 worker status PDF.  It
uses the completed/failed/not-run color table from the PDF, maps old worker
names such as ``v3on001`` to the current package convention
``v3_online_001``, and repacks only the remaining area IDs into 50-area
workers.  The runtime worker still splits each 50-area row into 10-area
recoverable batches.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_PDF = PROJECT_ROOT / "shards_v3_physical_eligible4395_v3b_all48_b50_wave88_88workers.pdf"
DEFAULT_SOURCE_PACKAGE = PROJECT_ROOT / "kaggle_v3_physical_eligible4395_v3b_all48_b50_wave88_88workers_v3_recovery_40workers"
DEFAULT_DOWNLOAD_ROOT = PROJECT_ROOT / "implementation_root" / "reports" / "V3_manually_Downloaded"
DEFAULT_CAMPAIGN_PREFIX = "remaining3446_v3b_all48_b50_pdf_status"
SCENARIOS_PER_AREA = 14
PF_STEPS_PER_SCENARIO = 48


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-status-path", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--source-package-root", type=Path, default=DEFAULT_SOURCE_PACKAGE)
    parser.add_argument("--download-root", type=Path, default=DEFAULT_DOWNLOAD_ROOT)
    parser.add_argument("--output-package-root", type=Path, default=None)
    parser.add_argument("--campaign-prefix", default=DEFAULT_CAMPAIGN_PREFIX)
    parser.add_argument("--worker-area-count", type=int, default=50)
    parser.add_argument("--batch-size-areas", type=int, default=10)
    parser.add_argument("--completed-exception", action="append", default=["v3on019"])
    parser.add_argument("--force", action="store_true", help="Replace an existing output package folder.")
    return parser.parse_args()


def legacy_to_current_worker_id(worker_id: str) -> str:
    match = re.fullmatch(r"v3(on|off)(\d{3})", worker_id)
    if match:
        pool = "online" if match.group(1) == "on" else "offline"
        return f"v3_{pool}_{match.group(2)}"
    return worker_id


def current_to_legacy_worker_id(worker_id: str) -> str:
    match = re.fullmatch(r"v3_(online|offline)_(\d{3})", worker_id)
    if match:
        prefix = "on" if match.group(1) == "online" else "off"
        return f"v3{prefix}{match.group(2)}"
    return worker_id


def parse_pdf_status(pdf_path: Path) -> pd.DataFrame:
    import fitz

    rows: list[dict[str, object]] = []
    doc = fitz.open(str(pdf_path))
    for page_index, page in enumerate(doc):
        labels = [
            word
            for word in page.get_text("words")
            if re.fullmatch(r"v3(?:on|off)\d{3}|v3_(?:online|offline)_\d{3}", word[4] or "")
        ]
        rects: list[tuple[object, tuple[float, float, float], float]] = []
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
                    rects.append((rect, tuple(round(channel, 3) for channel in fill), area))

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
            status = "not_run_unfilled"
            if fill is not None:
                red, green, blue = fill
                if green > 0.5 and red < 0.2:
                    status = "succeeded_green"
                elif red > 0.5 and green < 0.2:
                    status = "failed_red"
                elif red > 0.9 and green > 0.9 and blue < 0.7:
                    status = "unknown_yellow"
                else:
                    status = f"other_{fill}"
            rows.append(
                {
                    "legacy_worker_id": text,
                    "worker_id": legacy_to_current_worker_id(text),
                    "pdf_page": page_index + 1,
                    "pdf_status": status,
                    "pdf_fill": "" if fill is None else str(fill),
                }
            )
    return pd.DataFrame(rows).drop_duplicates("legacy_worker_id").sort_values("legacy_worker_id").reset_index(drop=True)


def disk_completed_legacy_workers(download_root: Path) -> set[str]:
    completed: set[str] = set()
    if not download_root.exists():
        return completed
    pattern = re.compile(r"_(v3(?:on|off)\d{3}|v3_(?:online|offline)_\d{3})\.zip$", re.IGNORECASE)
    for path in download_root.rglob("*.zip"):
        match = pattern.search(path.name)
        if not match:
            continue
        completed.add(current_to_legacy_worker_id(match.group(1).lower()))
    return completed


def read_source_plan(source_package_root: Path) -> tuple[pd.DataFrame, Path]:
    config_dir = source_package_root / "configs"
    matches = sorted(config_dir.glob("shards_v3_physical_*v3_recovery*.csv"))
    if not matches:
        matches = sorted(config_dir.glob("*.csv"))
    if not matches:
        raise FileNotFoundError(f"No plan CSV found under {config_dir}")
    plan = pd.read_csv(matches[0])
    return plan, matches[0]


def load_source_selection(source_package_root: Path) -> pd.DataFrame:
    matches = sorted(source_package_root.glob("physical_smoke_area_selection_*.parquet"))
    if not matches:
        raise FileNotFoundError(f"No physical_smoke_area_selection_*.parquet found under {source_package_root}")
    frame = pd.read_parquet(matches[0])
    if "secondary_area_id" not in frame.columns:
        raise ValueError(f"{matches[0]} is missing secondary_area_id")
    return frame.set_index("secondary_area_id", drop=False)


def area_source_map(plan: pd.DataFrame) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    for _, row in plan.iterrows():
        area_ids = json.loads(row["area_ids_json"])
        legacy = current_to_legacy_worker_id(str(row["worker_id"]))
        for area_id in area_ids:
            mapping[str(area_id)] = {
                "source_worker_id": str(row["worker_id"]),
                "source_legacy_worker_id": legacy,
                "source_pool": str(row["pool"]),
            }
    return mapping


def chunked(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def worker_row(
    worker_id: str,
    pool: str,
    slot: int,
    area_ids: list[str],
    campaign_name: str,
    created_at: str,
    batch_size_areas: int,
    source_workers: list[str],
) -> dict[str, object]:
    parallel_slots = 20
    wave = ((slot - 1) // parallel_slots) + 1
    slot_in_wave = ((slot - 1) % parallel_slots) + 1
    area_count = len(area_ids)
    return {
        "worker_id": worker_id,
        "pool": pool,
        "wave": int(wave),
        "account_group": f"{pool}_account_{((slot_in_wave - 1) // 5) + 1}",
        "account_slot": ((slot_in_wave - 1) % 5) + 1,
        "area_count": area_count,
        "batch_size_areas": int(batch_size_areas),
        "batch_count": int(math.ceil(area_count / max(batch_size_areas, 1))),
        "scenario_count_expected": int(area_count * SCENARIOS_PER_AREA),
        "expected_pf_runs": int(area_count * SCENARIOS_PER_AREA * PF_STEPS_PER_SCENARIO),
        "snapshot_id": f"pf_surrogate_v3_physical_{campaign_name}_{worker_id}",
        "scenario_suite": "pf_surrogate_v3",
        "pf_campaign_mode": "all48",
        "pf_detail_mode": "all",
        "pf_mode": "full48",
        "pf_expected_steps_per_scenario": PF_STEPS_PER_SCENARIO,
        "pf_dataset_view": "PF_FULL_TIME_SLICE",
        "pf_claim_boundary": "Full 48-step daily PF labels for every scenario; supports full daily time-slice PF claims.",
        "run_real_pandapower_pf": True,
        "upload_to_hf_recommended": pool == "online",
        "area_ids_json": json.dumps(area_ids),
        "task_ranges": f"explicit_area_ids:{area_count}",
        "source_legacy_workers_json": json.dumps(sorted(set(source_workers))),
        "status_policy": "pdf_remaining_green_excluded_except_v3on019",
        "created_at_utc": created_at,
    }


def copy_package_template(source: Path, destination: Path, force: bool) -> None:
    if destination.exists():
        if not force:
            raise FileExistsError(f"{destination} already exists. Pass --force to replace it.")
        shutil.rmtree(destination)

    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {name for name in names if name in {"configs", "worker_inputs"}}

    shutil.copytree(source, destination, ignore=ignore)
    (destination / "configs").mkdir(parents=True, exist_ok=True)
    (destination / "worker_inputs").mkdir(parents=True, exist_ok=True)


def write_worker_inputs(package_root: Path, plan: pd.DataFrame, selection: pd.DataFrame) -> None:
    from implementation_root.scenario_factory.v3.physical_smoke import write_smoke_topology_snapshot

    for _, row in plan.iterrows():
        worker_root = package_root / "worker_inputs" / str(row["worker_id"])
        worker_root.mkdir(parents=True, exist_ok=True)
        row_dict = row.to_dict()
        (worker_root / "worker_input_manifest.json").write_text(json.dumps(row_dict, indent=2), encoding="utf-8")
        area_ids = json.loads(row["area_ids_json"])
        chunk = selection.loc[area_ids].reset_index(drop=True).copy()
        write_smoke_topology_snapshot(chunk, worker_root / "topology")
        packaged_chunk = chunk.copy()
        packaged_chunk["topology_root"] = "__BUNDLED_WORKER_TOPOLOGY__"
        packaged_chunk["topology_root_name"] = "worker_inputs/<worker_id>/topology"
        packaged_chunk.to_parquet(worker_root / "physical_smoke_area_selection.parquet", index=False)


def update_notebook(package_root: Path, plan_name: str, campaign_name: str) -> None:
    import nbformat

    notebook_path = package_root / "notebooks" / "kaggle_v3_physical_worker.ipynb"
    if not notebook_path.exists():
        return
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        source = re.sub(r'WORKER_ID = ".*?"', 'WORKER_ID = "v3_online_001"', source)
        source = re.sub(r'PLAN_CSV_NAME = ".*?"', f'PLAN_CSV_NAME = "{plan_name}"', source)
        source = re.sub(
            r'HF_PATH_PREFIX = ".*?"',
            f'HF_PATH_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_{campaign_name}"',
            source,
        )
        cell.source = source
    nbformat.write(notebook, notebook_path)


def write_package_readme(package_root: Path, plan: pd.DataFrame, plan_name: str, campaign_name: str) -> None:
    online_count = int((plan["pool"] == "online").sum())
    offline_count = int((plan["pool"] == "offline").sum())
    total_areas = int(plan["area_count"].sum())
    expected_labels = int(plan["scenario_count_expected"].sum())
    expected_pf_runs = int(plan["expected_pf_runs"].sum())
    readme = f"""# Kaggle V3 Physical Remaining All48 Recovery Package

This package runs only the remaining work from the legacy all48 status PDF.

## Campaign

- Campaign: `{campaign_name}`
- Source status PDF: `shards_v3_physical_eligible4395_v3b_all48_b50_wave88_88workers.pdf`
- PF campaign mode: `all48`
- PF worker mode: `full48`
- PF detail mode: `all`
- Total areas: `{total_areas}`
- Total workers: `{len(plan)}`
- Online workers: `{online_count}`
- Offline workers: `{offline_count}`
- Scenario families per area: `14`
- Expected labels: `{expected_labels}`
- Expected PF solves: `{expected_pf_runs}`
- Worker area cap: `50`
- Batch size inside each worker: `10` areas

## Worker IDs

- Online: `v3_online_001` .. `v3_online_{online_count:03d}`
- Offline: `v3_offline_001` .. `v3_offline_{offline_count:03d}`

The worker runner internally splits each 50-area worker into five 10-area batches. Each finished batch writes a batch ZIP, batch manifest, readiness report, safety-gate report, and then refreshes the cumulative worker ZIP.

## Status Policy

Green PDF workers are excluded as complete, except legacy `v3on019`, which remains in this remaining package because the artifact is not on disk. Legacy `v3off024` is treated as complete because it is missing from the PDF but exists in the manually downloaded disk artifacts.

Legacy `v3on*`/`v3off*` names are status-board names only. Run the current workers with `v3_online_*` and `v3_offline_*`.

## Kaggle Usage

1. Upload this folder as a Kaggle dataset.
2. Open `notebooks/kaggle_v3_physical_worker.ipynb`.
3. Change only `WORKER_ID`.
4. Paste the repo-scoped Hugging Face token into `HF_TOKEN = ""` for online workers.
5. Run all cells.

Kaggle mounts datasets read-only, so the notebook copies this package to `/kaggle/working/v3_physical_worker_bundle` before running.

Do not claim hidden UKPN LV cable truth.
"""
    (package_root / "README.md").write_text(readme, encoding="utf-8")

    cells_md = f"""# Notebook Cells For V3 Remaining All48 Recovery

Use `notebooks/kaggle_v3_physical_worker.ipynb`.

Change only:

```python
WORKER_ID = "v3_online_001"  # See configs/{plan_name}; run workers by wave.
```

Package mode: `all48`. Each worker has at most 50 areas and runs 10-area recoverable batches.
"""
    (package_root / f"notebook_cells_for_v3_physical_{campaign_name}.md").write_text(cells_md, encoding="utf-8")


def main() -> None:
    args = parse_args()
    pdf_status = parse_pdf_status(args.pdf_status_path)
    disk_completed = disk_completed_legacy_workers(args.download_root)
    source_plan, source_plan_path = read_source_plan(args.source_package_root)
    source_selection = load_source_selection(args.source_package_root)

    pdf_workers = set(pdf_status["legacy_worker_id"].astype(str))
    completed_exceptions = {str(value) for value in args.completed_exception}
    pdf_green = set(pdf_status.loc[pdf_status["pdf_status"] == "succeeded_green", "legacy_worker_id"].astype(str))
    completed_from_pdf = pdf_green - completed_exceptions
    completed_from_disk_missing_pdf = disk_completed - pdf_workers
    completed = completed_from_pdf | completed_from_disk_missing_pdf

    source_plan = source_plan.copy()
    source_plan["legacy_worker_id"] = source_plan["worker_id"].map(current_to_legacy_worker_id)
    source_plan["remaining_status"] = source_plan["legacy_worker_id"].map(
        lambda value: "completed_excluded" if value in completed else "remaining"
    )
    source_plan = source_plan.merge(
        pdf_status[["legacy_worker_id", "pdf_status", "pdf_fill"]],
        on="legacy_worker_id",
        how="left",
    )
    source_plan["disk_completed"] = source_plan["legacy_worker_id"].isin(disk_completed)
    source_plan["completed_exception"] = source_plan["legacy_worker_id"].isin(completed_exceptions)

    area_source_map(source_plan)
    remaining_by_pool: dict[str, list[str]] = {"online": [], "offline": []}
    remaining_source_workers_by_area: dict[str, str] = {}
    for _, row in source_plan[source_plan["remaining_status"] == "remaining"].iterrows():
        pool = str(row["pool"])
        area_ids = [str(value) for value in json.loads(row["area_ids_json"])]
        remaining_by_pool.setdefault(pool, []).extend(area_ids)
        for area_id in area_ids:
            remaining_source_workers_by_area[area_id] = str(row["legacy_worker_id"])

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total_remaining_areas = sum(len(values) for values in remaining_by_pool.values())
    campaign_name = f"{args.campaign_prefix}_{total_remaining_areas}areas"
    output_root = args.output_package_root or PROJECT_ROOT / f"kaggle_v3_physical_{campaign_name}"

    rows: list[dict[str, object]] = []
    for pool in ("online", "offline"):
        for slot, area_ids in enumerate(chunked(remaining_by_pool.get(pool, []), args.worker_area_count), start=1):
            worker_id = f"v3_{pool}_{slot:03d}"
            source_workers = [remaining_source_workers_by_area[area_id] for area_id in area_ids]
            rows.append(
                worker_row(
                    worker_id=worker_id,
                    pool=pool,
                    slot=slot,
                    area_ids=area_ids,
                    campaign_name=campaign_name,
                    created_at=created_at,
                    batch_size_areas=args.batch_size_areas,
                    source_workers=source_workers,
                )
            )
    plan = pd.DataFrame(rows)
    plan_name = f"shards_v3_physical_{campaign_name}.csv"

    copy_package_template(args.source_package_root, output_root, force=args.force)
    plan.to_csv(output_root / "configs" / plan_name, index=False)
    pdf_status.to_csv(output_root / "configs" / "pdf_worker_status_inventory.csv", index=False)
    source_plan.to_csv(output_root / "configs" / "source_worker_status_reconciliation.csv", index=False)
    write_worker_inputs(output_root, plan, source_selection)
    update_notebook(output_root, plan_name, campaign_name)
    write_package_readme(output_root, plan, plan_name, campaign_name)

    summary = {
        "created_at_utc": created_at,
        "campaign_name": campaign_name,
        "package_root": str(output_root),
        "source_package_root": str(args.source_package_root),
        "source_plan_csv": str(source_plan_path),
        "pdf_status_path": str(args.pdf_status_path),
        "plan_csv": str(output_root / "configs" / plan_name),
        "worker_count": int(len(plan)),
        "online_workers": int((plan["pool"] == "online").sum()),
        "offline_workers": int((plan["pool"] == "offline").sum()),
        "area_count": int(plan["area_count"].sum()),
        "scenario_count_expected": int(plan["scenario_count_expected"].sum()),
        "expected_pf_runs": int(plan["expected_pf_runs"].sum()),
        "worker_area_count": int(args.worker_area_count),
        "batch_size_areas": int(args.batch_size_areas),
        "pdf_status_counts": pdf_status["pdf_status"].value_counts().to_dict(),
        "completed_from_pdf_green": sorted(completed_from_pdf),
        "completed_from_disk_missing_pdf": sorted(completed_from_disk_missing_pdf),
        "completed_exceptions_forced_remaining": sorted(completed_exceptions),
        "disk_completed_but_pdf_remaining": sorted((disk_completed & set(source_plan.loc[source_plan["remaining_status"] == "remaining", "legacy_worker_id"].astype(str)))),
        "caveat": "Remaining package based on PDF status; v3on019 is forced remaining because artifact is not on disk.",
    }
    (output_root / "configs" / f"{Path(plan_name).stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
