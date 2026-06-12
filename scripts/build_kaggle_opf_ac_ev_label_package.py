"""Build the Kaggle-ready package for final AC-EV OPF label workers."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import nbformat
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "kaggle_opf_ac_ev_label_workers_full_hf"
PLAN_NAME = "opf_ac_ev_worker_plan.csv"
PACKAGE_ZIP_NAME = "kaggle_opf_ac_ev_label_workers_full_hf.zip"
DEFAULT_WORKER_ID = "opf_ac_ev_0001"
WORKERS_PER_ACCOUNT = 5
DEFAULT_MAX_SCENARIOS_PER_WORKER = 0
DEFAULT_BATCH_SIZE_SCENARIOS = 5
TARGET_ASSIGNED_SCENARIOS_PER_WORKER = 600
HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_SOURCE_REPO_ID = HF_REPO_ID
HF_OUTPUT_PATH_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395/opf_ac_ev_labels_v1"
HF_WORKER_TOKEN_ENV = "HF_TOKEN"
KAGGLE_DATASET_SOURCE = "lorcanfloran/geas-ussee"
KAGGLE_DATASET_METADATA = {
    "accelerator": "none",
    "dataSources": [
        {
            "sourceType": "datasetVersion",
            "sourceId": 16511422,
            "datasetId": 10375850,
            "databundleVersionId": 17514491,
            "mountSlug": "datasets/lorcanfloran/geas-ussee",
        }
    ],
    "dockerImageVersionId": 31328,
    "isInternetEnabled": True,
    "language": "python",
    "sourceType": "notebook",
    "isGpuEnabled": False,
}
HF_SCENARIO_INVENTORY = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "_manifests"
    / "hf_full_scenario_inventory_after_missing_upload_20260612"
    / "hf_full_scenario_inventory_outputs"
    / "hf_scenario_level_inventory.csv"
)
CURRENT_V3_LAKE = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "_manifests"
    / "v3_training_lake_hf_post_upload_verify_20260612"
    / "current_v3_training_lake_with_hf_post_upload_presence.csv"
)
KAGGLE_ACCOUNTS_FILE_ENV = "GEAS_KAGGLE_ACCOUNTS_FILE"


def load_kaggle_accounts() -> list[tuple[str, str]]:
    configured = os.environ.get(KAGGLE_ACCOUNTS_FILE_ENV, "").strip()
    if not configured:
        return []
    path = Path(configured).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Configured Kaggle account file does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    accounts: list[tuple[str, str]] = []
    for row in payload:
        username = str(row.get("username") or "").strip()
        email = str(row.get("email") or "").strip()
        if not username:
            raise ValueError("Each Kaggle account entry requires a username")
        accounts.append((email, username))
    return accounts


KAGGLE_ACCOUNTS = load_kaggle_accounts()
CONCURRENT_WORKER_SLOTS = max(1, len(KAGGLE_ACCOUNTS) * WORKERS_PER_ACCOUNT)


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(
    src: Path,
    dst: Path,
    ignore: Iterable[str] = ("__pycache__", ".pytest_cache", "runs", "cache", "snapshot=*"),
) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore))


def reset_package_root() -> None:
    if PACKAGE_ROOT.exists():
        resolved = PACKAGE_ROOT.resolve()
        workspace = PROJECT_ROOT.resolve()
        if not str(resolved).startswith(str(workspace)):
            raise RuntimeError(f"Refusing to remove outside workspace: {resolved}")
        try:
            shutil.rmtree(PACKAGE_ROOT)
        except PermissionError:
            stale = PACKAGE_ROOT.with_name(
                f"{PACKAGE_ROOT.name}_stale_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            )
            PACKAGE_ROOT.rename(stale)
    PACKAGE_ROOT.mkdir(parents=True)


def load_current_v3_hf_join() -> pd.DataFrame:
    if not CURRENT_V3_LAKE.exists():
        raise FileNotFoundError(f"Missing current V3 lake map: {CURRENT_V3_LAKE}")
    if not HF_SCENARIO_INVENTORY.exists():
        raise FileNotFoundError(f"Missing HF scenario inventory: {HF_SCENARIO_INVENTORY}")
    local = pd.read_csv(CURRENT_V3_LAKE, low_memory=False)
    hf = pd.read_csv(HF_SCENARIO_INVENTORY, low_memory=False)
    required_local = {"dataset_group", "snapshot_id", "worker_id", "scenario_id", "area_id_normalized", "scenario_family"}
    required_hf = {"scenario_id", "hf_zip_path", "hf_zip_name", "hf_campaign_prefix"}
    missing_local = sorted(required_local - set(local.columns))
    missing_hf = sorted(required_hf - set(hf.columns))
    if missing_local:
        raise ValueError(f"Current V3 lake map missing columns: {missing_local}")
    if missing_hf:
        raise ValueError(f"HF scenario inventory missing columns: {missing_hf}")
    joined = local.merge(
        hf[["scenario_id", "hf_zip_path", "hf_zip_name", "hf_campaign_prefix"]].drop_duplicates("scenario_id"),
        on="scenario_id",
        how="left",
    )
    missing_hf_rows = joined[joined["hf_zip_path"].isna()]
    if not missing_hf_rows.empty:
        raise RuntimeError(f"{len(missing_hf_rows)} current V3 scenarios are not present in HF inventory")
    joined["hf_zip_path"] = joined["hf_zip_path"].astype(str).str.replace("\\", "/", regex=False)
    return joined.sort_values(["dataset_group", "snapshot_id", "scenario_id"]).reset_index(drop=True)


def build_worker_units(
    joined: pd.DataFrame,
    worker_count: int | None = None,
) -> list[dict[str, Any]]:
    if worker_count is not None:
        if worker_count <= 0:
            raise ValueError("worker_count must be positive")
        path_column = "source_zip_hf_path" if "source_zip_hf_path" in joined else "hf_zip_path"
        name_column = "source_zip_name" if "source_zip_name" in joined else "hf_zip_name"
        if path_column not in joined:
            raise ValueError("worker inventory is missing a source zip path column")
        inventory = joined.copy()
        inventory[path_column] = inventory[path_column].astype(str).str.replace("\\", "/", regex=False)
        inventory["_size_mb"] = pd.to_numeric(inventory.get("hf_size_mb", 0.0), errors="coerce").fillna(0.0)
        inventory = inventory.sort_values(["_size_mb", path_column], ascending=[False, True])
        bins = [{"size_mb": 0.0, "rows": []} for _ in range(worker_count)]
        for record in inventory.to_dict(orient="records"):
            target = min(range(worker_count), key=lambda index: (bins[index]["size_mb"], index))
            bins[target]["rows"].append(record)
            bins[target]["size_mb"] += float(record.get("_size_mb") or 0.0)
        units: list[dict[str, Any]] = []
        for index, bucket in enumerate(bins, start=1):
            records = bucket["rows"]
            if not records:
                continue
            paths = [str(record[path_column]) for record in records]
            names = [str(record.get(name_column) or Path(path).name) for record, path in zip(records, paths)]
            source_worker_ids = [str(record.get("worker_id") or "") for record in records]
            units.append(
                {
                    "dataset_group": "legacy_balanced_inventory",
                    "snapshot_id": "",
                    "source_zip_paths": "|".join(paths),
                    "source_zip_name": "|".join(names),
                    "source_worker_id": "|".join(value for value in source_worker_ids if value),
                    "source_zip_size_mb": float(bucket["size_mb"]),
                    "estimated_source_zip_count": len(paths),
                    "assigned_scenario_count": 0,
                    "assigned_area_count": 0,
                    "assigned_family_count": 0,
                    "scenario_ids": [],
                    "scenario_records": [],
                    "root_count": len(paths),
                    "legacy_worker_slot": index,
                }
            )
        return units

    rows: list[dict[str, Any]] = []
    for (dataset_group, snapshot_id), group in joined.groupby(["dataset_group", "snapshot_id"], sort=True):
        source_paths = sorted(group["hf_zip_path"].dropna().astype(str).unique())
        source_names = sorted(group["hf_zip_name"].dropna().astype(str).unique())
        source_worker_ids = sorted(group["worker_id"].dropna().astype(str).unique())
        scenario_records = (
            group[["scenario_id", "snapshot_id", "dataset_group", "area_id_normalized", "scenario_family"]]
            .fillna("")
            .astype(str)
            .to_dict(orient="records")
        )
        rows.append(
            {
                "dataset_group": dataset_group,
                "snapshot_id": snapshot_id,
                "source_zip_paths": "|".join(source_paths),
                "source_zip_name": "|".join(source_names),
                "source_worker_id": "|".join(source_worker_ids),
                "source_zip_size_mb": "",
                "estimated_source_zip_count": len(source_paths),
                "assigned_scenario_count": int(len(group)),
                "assigned_area_count": int(group["area_id_normalized"].nunique()),
                "assigned_family_count": int(group["scenario_family"].nunique()),
                "scenario_ids": group["scenario_id"].astype(str).tolist(),
                "scenario_records": scenario_records,
                "root_count": 1,
            }
        )
    return rows


def split_joined_values(value: Any) -> list[str]:
    return [item.strip() for item in str(value or "").split("|") if item.strip()]


def join_unique(values: Iterable[Any]) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for value in values:
        for item in split_joined_values(value):
            if item not in seen:
                items.append(item)
                seen.add(item)
    return "|".join(items)


def group_worker_units(units: list[dict[str, Any]], target_scenarios: int) -> list[dict[str, Any]]:
    if target_scenarios <= 0:
        return units

    grouped: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    current_count = 0

    def flush() -> None:
        nonlocal current, current_count
        if not current:
            return
        records = [record for unit in current for record in unit.get("scenario_records", [])]
        area_ids = {str(record.get("area_id_normalized", "")) for record in records if str(record.get("area_id_normalized", "")).strip()}
        families = {str(record.get("scenario_family", "")) for record in records if str(record.get("scenario_family", "")).strip()}
        snapshots = [unit.get("snapshot_id", "") for unit in current]
        grouped.append(
            {
                "dataset_group": join_unique(unit.get("dataset_group", "") for unit in current),
                "snapshot_id": join_unique(snapshots),
                "source_zip_paths": join_unique(unit.get("source_zip_paths", "") for unit in current),
                "source_zip_name": join_unique(unit.get("source_zip_name", "") for unit in current),
                "source_worker_id": join_unique(unit.get("source_worker_id", "") for unit in current),
                "source_zip_size_mb": "",
                "estimated_source_zip_count": len(
                    set(item for unit in current for item in split_joined_values(unit.get("source_zip_paths", "")))
                ),
                "assigned_scenario_count": int(sum(int(unit.get("assigned_scenario_count", 0)) for unit in current)),
                "assigned_area_count": int(len(area_ids)),
                "assigned_family_count": int(len(families)),
                "scenario_ids": [str(record["scenario_id"]) for record in records],
                "scenario_records": records,
                "root_count": int(len(set(item for snapshot in snapshots for item in split_joined_values(snapshot)))),
            }
        )
        current = []
        current_count = 0

    for unit in units:
        unit_count = int(unit.get("assigned_scenario_count", 0))
        if current and current_count + unit_count > target_scenarios:
            flush()
        current.append(unit)
        current_count += unit_count
    flush()
    return grouped


def write_plan() -> pd.DataFrame:
    if not KAGGLE_ACCOUNTS:
        raise RuntimeError(
            f"No Kaggle accounts configured. Set {KAGGLE_ACCOUNTS_FILE_ENV} "
            "to a private JSON account file."
        )
    joined = load_current_v3_hf_join()
    root_units = build_worker_units(joined)
    units = group_worker_units(root_units, TARGET_ASSIGNED_SCENARIOS_PER_WORKER)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[dict[str, Any]] = []
    assignment_root = PACKAGE_ROOT / "configs" / "scenario_assignments"
    assignment_root.mkdir(parents=True, exist_ok=True)
    for idx, unit in enumerate(units, start=1):
        slot_index = (idx - 1) % CONCURRENT_WORKER_SLOTS
        wave_index = ((idx - 1) // CONCURRENT_WORKER_SLOTS) + 1
        account_index = slot_index // WORKERS_PER_ACCOUNT
        account_worker_index = ((idx - 1) % WORKERS_PER_ACCOUNT) + 1
        account_email, account_username = KAGGLE_ACCOUNTS[account_index]
        worker_id = f"opf_ac_ev_{idx:04d}"
        assignment_rel = Path("scenario_assignments") / f"{worker_id}_scenarios.csv"
        assignment_frame = pd.DataFrame(unit["scenario_records"])
        if assignment_frame.empty:
            assignment_frame = pd.DataFrame(columns=["scenario_id", "snapshot_id", "dataset_group", "area_id_normalized", "scenario_family"])
        assignment_frame.to_csv(PACKAGE_ROOT / "configs" / assignment_rel, index=False)
        rows.append(
            {
                "worker_id": worker_id,
                "wave_index": wave_index,
                "account_email": account_email,
                "account_username": account_username,
                "account_worker_index": account_worker_index,
                "dataset_group": unit.get("dataset_group", ""),
                "snapshot_id": unit.get("snapshot_id", ""),
                "source_zip_paths": unit.get("source_zip_paths", ""),
                "source_zip_name": unit.get("source_zip_name", ""),
                "source_worker_id": unit.get("source_worker_id", ""),
                "source_zip_size_mb": unit.get("source_zip_size_mb", 0.0),
                "estimated_source_zip_count": unit.get("estimated_source_zip_count", 0),
                "assigned_scenario_count": unit.get("assigned_scenario_count", 0),
                "assigned_area_count": unit.get("assigned_area_count", 0),
                "assigned_family_count": unit.get("assigned_family_count", 0),
                "scenario_ids_file": assignment_rel.as_posix(),
                "selection_mode": "all",
                "worker_index": 0,
                "worker_count": 1,
                "root_offset": "",
                "max_roots": unit.get("root_count", 1),
                "max_scenarios": "",
                "engine": "all48_radial_branch_flow_socp",
                "sampling_strategy": "scenario_id_list",
                "batch_size_scenarios": DEFAULT_BATCH_SIZE_SCENARIOS,
                "solver_timeout_seconds": 600,
                "max_runtime_per_scenario": 900,
                "max_failures_before_abort": 20,
                "availability_mode": "session_aware_then_terminal_aggregate",
                "v_max_hard": 1.05,
                "source_vm_pu": 1.02,
                "expected_steps": 48,
                "time_step_hours": 0.5,
                "radialization_mode": "auto_spanning_tree",
                "skip_known_bad_areas": True,
                "include_regex": "all48|balanced|empirical|full4395|v3",
                "exclude_regex": "smoke|canary|sampled6",
                "snapshot_ids": unit.get("snapshot_id", ""),
                "created_at_utc": created_at,
                "note": f"Full HF current-V3 AC-EV OPF grouped worker. Target approximately {TARGET_ASSIGNED_SCENARIOS_PER_WORKER} assigned scenarios; downloads assigned source PF zips/roots and processes exact scenario_ids_file per snapshot.",
            }
        )
    plan = pd.DataFrame(rows)
    config_root = PACKAGE_ROOT / "configs"
    config_root.mkdir(parents=True, exist_ok=True)
    plan.to_csv(config_root / PLAN_NAME, index=False)
    joined.drop(columns=[]).to_csv(config_root / "opf_ac_ev_current_v3_hf_scenario_inventory.csv", index=False)
    return plan


def copy_code() -> None:
    copy_file(PROJECT_ROOT / "scripts" / "run_opf_ac_ev_kaggle_worker.py", PACKAGE_ROOT / "scripts" / "run_opf_ac_ev_kaggle_worker.py")
    copy_tree(PROJECT_ROOT / "implementation_root" / "solver", PACKAGE_ROOT / "implementation_root" / "solver")
    copy_file(PROJECT_ROOT / "implementation_root" / "scenario_factory" / "__init__.py", PACKAGE_ROOT / "implementation_root" / "scenario_factory" / "__init__.py")
    copy_tree(PROJECT_ROOT / "implementation_root" / "scenario_factory" / "v3", PACKAGE_ROOT / "implementation_root" / "scenario_factory" / "v3")
    copy_tree(PROJECT_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2", PACKAGE_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2")
    copy_tree(PROJECT_ROOT / "implementation_root" / "topology", PACKAGE_ROOT / "implementation_root" / "topology")
    copy_file(PROJECT_ROOT / "implementation_root" / "__init__.py", PACKAGE_ROOT / "implementation_root" / "__init__.py")
    copy_file(PROJECT_ROOT / "implementation_root" / "surrogate" / "__init__.py", PACKAGE_ROOT / "implementation_root" / "surrogate" / "__init__.py")
    copy_file(PROJECT_ROOT / "pyproject.toml", PACKAGE_ROOT / "pyproject.toml")


def build_notebook(worker_id: str = DEFAULT_WORKER_ID) -> None:
    notebook_root = PACKAGE_ROOT / "notebooks"
    notebook_root.mkdir(parents=True, exist_ok=True)
    cells = [
        nbformat.v4.new_markdown_cell(
            "# Final AC-EV OPF Label Worker\n\n"
            "This notebook runs one `WORKER_ID`, downloads assigned PF/source ZIPs from Hugging Face, "
            "extracts heavy source data under `/kaggle/temp`, writes compact `opf_ac_ev` overlays under "
            "`/kaggle/working`, and uploads partial outputs after each root."
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path
import os
import shutil
import sys
import zipfile

WORKER_ID = "{worker_id}"
PLAN_CSV_NAME = "{PLAN_NAME}"
PACKAGE_ZIP_NAME = "{PACKAGE_ZIP_NAME}"

MAX_SCENARIOS_OVERRIDE = None
MAX_ROOTS_OVERRIDE = None
UPLOAD_EACH_ROOT = True
DOWNLOAD_SOURCE_ZIPS_FROM_HF = True
NO_HF_UPLOAD = False

HF_REPO_ID = "{HF_REPO_ID}"
HF_SOURCE_REPO_ID = "{HF_SOURCE_REPO_ID}"
HF_OUTPUT_PATH_PREFIX = "{HF_OUTPUT_PATH_PREFIX}"
HF_TOKEN = os.environ.get("{HF_WORKER_TOKEN_ENV}", "")

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
KAGGLE_WORKING_ROOT = Path("/kaggle/working") if Path("/kaggle").exists() else Path.cwd()
KAGGLE_TEMP_ROOT = Path("/kaggle/temp") if Path("/kaggle").exists() else (Path.cwd() / ".kaggle_temp")
BUNDLE_ROOT = KAGGLE_WORKING_ROOT / "opf_ac_ev_label_worker_bundle"
SOURCE_STAGE_ROOT = KAGGLE_TEMP_ROOT / "opf_ac_ev_source" / WORKER_ID
SOURCE_ZIP_DIR = SOURCE_STAGE_ROOT / "source_zips"
SOURCE_EXTRACT_DIR = SOURCE_STAGE_ROOT / "source_extract"
OUTPUT_ROOT = KAGGLE_WORKING_ROOT / "opf_ac_ev_worker_outputs" / WORKER_ID
OUTPUT_ZIP = KAGGLE_WORKING_ROOT / f"opf_ac_ev_output_{{WORKER_ID}}.zip"


def safe_extract(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (target_dir / member.filename).resolve()
            if not str(target).startswith(str(resolved)):
                raise RuntimeError(f"Unsafe zip member: {{member.filename}}")
        zf.extractall(target_dir)


def find_input_bundle_root(plan_csv_name: str, package_zip_name: str) -> Path:
    candidates = sorted(KAGGLE_INPUT_ROOT.rglob(plan_csv_name)) if KAGGLE_INPUT_ROOT.exists() else []
    candidates = [path.parents[1] for path in candidates if path.parent.name == "configs"]
    if candidates:
        return sorted(candidates, key=lambda path: (len(str(path)), str(path)))[0]
    zip_candidates = sorted(KAGGLE_INPUT_ROOT.rglob(package_zip_name)) if KAGGLE_INPUT_ROOT.exists() else []
    if not zip_candidates and KAGGLE_INPUT_ROOT.exists():
        zip_candidates = sorted(KAGGLE_INPUT_ROOT.rglob("*.zip"))
    if zip_candidates:
        if BUNDLE_ROOT.exists():
            shutil.rmtree(BUNDLE_ROOT)
        safe_extract(zip_candidates[0], BUNDLE_ROOT)
        nested = sorted(BUNDLE_ROOT.rglob(plan_csv_name))
        if nested:
            return nested[0].parents[1]
    local = Path.cwd()
    if (local / "configs" / plan_csv_name).exists():
        return local
    raise FileNotFoundError(f"Could not find {{plan_csv_name}} or {{package_zip_name}} under /kaggle/input")


INPUT_BUNDLE_ROOT = find_input_bundle_root(PLAN_CSV_NAME, PACKAGE_ZIP_NAME)
if Path("/kaggle").exists() and INPUT_BUNDLE_ROOT != BUNDLE_ROOT:
    if BUNDLE_ROOT.exists():
        shutil.rmtree(BUNDLE_ROOT)
    shutil.copytree(INPUT_BUNDLE_ROOT, BUNDLE_ROOT)
elif not Path("/kaggle").exists():
    BUNDLE_ROOT = INPUT_BUNDLE_ROOT
os.chdir(BUNDLE_ROOT)

for path in [SOURCE_STAGE_ROOT, SOURCE_ZIP_DIR, SOURCE_EXTRACT_DIR, OUTPUT_ROOT]:
    path.mkdir(parents=True, exist_ok=True)

if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))
print("Bundle root:", BUNDLE_ROOT)
print("Temp source root:", SOURCE_STAGE_ROOT)
print("Output root:", OUTPUT_ROOT)
print("Worker:", WORKER_ID)
"""
        ),
        nbformat.v4.new_code_cell(
            """import subprocess
import sys
from pathlib import Path

if Path("/kaggle").exists():
    constraints_path = Path("/kaggle/working/opf_ac_ev_runtime_constraints.txt")
    constraints_path.write_text(
        "\\n".join(
            [
                "numpy==2.1.3",
                "pandas==2.2.2",
                "numba>=0.60,<0.63",
                "decorator>=4.0.2,<5",
                "google-cloud-bigquery-storage>=2.30,<3",
                "pandapower==3.2.1",
            ]
        )
        + "\\n",
        encoding="utf-8",
    )
    bootstrap_packages = [
        "numpy==2.1.3",
        "pandas==2.2.2",
        "numba>=0.60,<0.63",
        "decorator>=4.0.2,<5",
        "google-cloud-bigquery-storage>=2.30,<3",
        "pandapower==3.2.1",
    ]
    opf_packages = [
        "huggingface_hub>=0.23",
        "pandapower==3.2.1",
        "cvxpy>=1.6,<1.8",
        "clarabel>=0.10",
        "scs>=3.2",
        "pyarrow>=16,<23",
        "networkx>=3.2",
        "geopandas>=0.14",
    ]
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "--upgrade-strategy",
            "only-if-needed",
            "--no-warn-conflicts",
            *bootstrap_packages,
        ]
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade-strategy",
            "only-if-needed",
            "--no-warn-conflicts",
            "-c",
            str(constraints_path),
            *opf_packages,
        ]
    )
"""
        ),
        nbformat.v4.new_code_cell(
            """import subprocess
import sys

cmd = [
    sys.executable,
    "scripts/run_opf_ac_ev_kaggle_worker.py",
    "--worker-id", WORKER_ID,
    "--plan-csv", f"configs/{PLAN_CSV_NAME}",
    "--output-root", str(OUTPUT_ROOT),
    "--output-zip", str(OUTPUT_ZIP),
    "--skip-known-bad-areas",
    "--no-post-pf-details",
]
if Path("/kaggle/input").exists():
    cmd.extend(["--input-root", "/kaggle/input"])
else:
    cmd.extend(["--input-root", str(BUNDLE_ROOT)])
if MAX_SCENARIOS_OVERRIDE is not None:
    cmd.extend(["--max-scenarios", str(MAX_SCENARIOS_OVERRIDE)])
if MAX_ROOTS_OVERRIDE is not None:
    cmd.extend(["--max-roots", str(MAX_ROOTS_OVERRIDE)])
if DOWNLOAD_SOURCE_ZIPS_FROM_HF:
    cmd.append("--download-source-zips")
    cmd.extend(["--source-zip-dir", str(SOURCE_ZIP_DIR)])
    cmd.extend(["--source-extract-dir", str(SOURCE_EXTRACT_DIR)])
    cmd.extend(["--hf-source-repo-id", HF_SOURCE_REPO_ID])
if HF_REPO_ID and not NO_HF_UPLOAD:
    cmd.extend(["--hf-repo-id", HF_REPO_ID])
    cmd.extend(["--hf-path-prefix", HF_OUTPUT_PATH_PREFIX])
    if HF_TOKEN.strip():
        cmd.extend(["--hf-token", HF_TOKEN.strip()])
    if UPLOAD_EACH_ROOT:
        cmd.append("--upload-each-root")
else:
    cmd.append("--no-hf-upload")

safe_cmd = ["<HF_TOKEN>" if HF_TOKEN.strip() and part == HF_TOKEN.strip() else part for part in cmd]
print("Running:", " ".join(map(str, safe_cmd)))
completed = subprocess.run(cmd, check=False)
if completed.returncode != 0:
    raise SystemExit(completed.returncode)
print("Done:", OUTPUT_ZIP)
"""
        ),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata["kaggle"] = KAGGLE_DATASET_METADATA
    nbformat.write(notebook, notebook_root / "opf_ac_ev_label_worker.ipynb")


def write_readme(plan: pd.DataFrame) -> None:
    summary = {
        "artifact": "kaggle_opf_ac_ev_label_workers",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "worker_count": int(len(plan)),
        "available_source_zip_assignments": int((plan["source_zip_paths"].astype(str).str.len() > 0).sum()),
        "wave_count": int(plan["wave_index"].max()) if "wave_index" in plan and len(plan) else 0,
        "total_assigned_scenarios": int(plan["assigned_scenario_count"].sum()) if "assigned_scenario_count" in plan else 0,
        "hf_repo_id": HF_REPO_ID,
        "hf_output_path_prefix": HF_OUTPUT_PATH_PREFIX,
        "default_max_scenarios_per_worker": DEFAULT_MAX_SCENARIOS_PER_WORKER,
        "default_batch_size_scenarios": DEFAULT_BATCH_SIZE_SCENARIOS,
        "target_assigned_scenarios_per_worker": TARGET_ASSIGNED_SCENARIOS_PER_WORKER,
        "median_assigned_scenarios_per_worker": float(plan["assigned_scenario_count"].median())
        if "assigned_scenario_count" in plan and len(plan)
        else 0.0,
        "max_assigned_scenarios_per_worker": int(plan["assigned_scenario_count"].max())
        if "assigned_scenario_count" in plan and len(plan)
        else 0,
    }
    write_json(PACKAGE_ROOT / "build_summary.json", summary)
    readme = f"""# Kaggle AC-EV OPF Label Workers

This package generates final `opf_ac_ev/` labels using the radial branch-flow SOCP relaxation with nonlinear AC-PF validation.

## How to use

1. Upload `{PACKAGE_ZIP_NAME}` as a Kaggle dataset.
2. Open `notebooks/opf_ac_ev_label_worker.ipynb`.
3. Set `WORKER_ID` to one row from `configs/{PLAN_NAME}`.
4. Set a short-lived, repository-scoped `HF_TOKEN` in the notebook environment. Never store or print it.
5. Commit the notebook. Each commit should run exactly one worker id.

The notebook metadata points at `{KAGGLE_DATASET_SOURCE}`. If Kaggle does not attach
that dataset automatically, add the uploaded `GEAS_USSEE` dataset manually before
committing.

Workers are grouped to target approximately `{TARGET_ASSIGNED_SCENARIOS_PER_WORKER}` assigned all48 scenarios each. Roots are indivisible, so most workers are slightly below the target instead of exceeding the 12-hour session budget.

Heavy source ZIPs are downloaded into `/kaggle/temp/opf_ac_ev_source`. Only compact overlays are written under `/kaggle/working`.

## Readiness policy

Workers skip known topology-deferred areas and preserve rejected rows with explicit status. Valid OPF labels require tight SOCP relaxation and nonlinear AC-PF validation.

## Research basis

- Branch-flow SOCP relaxation for OPF: Farivar and Low, Branch Flow Model: Relaxations and Convexification.
- Exactness caveats for radial SOCP OPF with voltage/current constraints: Gan and Low radial OPF exactness literature.
- OPF and branch/voltage constraints: MATPOWER OPF and pandapower OPF documentation.
- EV charging with distribution-grid constraints: Sundstrom and Binding, flexible EV charging optimization.
"""
    (PACKAGE_ROOT / "README.md").write_text(readme, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def zip_package() -> Path:
    zip_path = PROJECT_ROOT / PACKAGE_ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for path in PACKAGE_ROOT.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(PACKAGE_ROOT.parent).as_posix())
    return zip_path


def main() -> int:
    reset_package_root()
    plan = write_plan()
    copy_code()
    build_notebook()
    write_readme(plan)
    zip_path = zip_package()
    print(json.dumps({"package_root": str(PACKAGE_ROOT), "zip_path": str(zip_path), "workers": len(plan)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
