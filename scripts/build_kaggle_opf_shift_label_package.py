"""Build a Kaggle-ready package for final OPF-shift label workers."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import nbformat
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PACKAGE_ROOT = PROJECT_ROOT / "kaggle_opf_shift_label_workers"
PLAN_NAME = "opf_shift_label_worker_plan.csv"
DEFAULT_WORKER_ID = "opf_shift_001"
WORKERS_PER_ACCOUNT = 5
DEFAULT_MAX_SCENARIOS_PER_WORKER = 0
CURRENT_LOCAL_EMPIRICAL_BALANCED_ROOTS = 382
HISTORICAL_FULL4395_ROOT_CAPACITY = 537
SOURCE_HF_PATH_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395"
HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_PATH_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395/opf_shift_labels_v1"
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
LOCAL_SOURCE_ZIP_ROOT = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "v3"
    / "manual_downloads"
    / "V3_Balanced_Manually_Dowanloaded"
)
HF_TREE_INVENTORY_JSON = PROJECT_ROOT / "data" / "digital_twin_outputs" / "simulation_jobs" / "hf_empirical_balanced_tree_20260605.json"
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
WORKER_COUNT = max(1, len(KAGGLE_ACCOUNTS) * WORKERS_PER_ACCOUNT)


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
        shutil.rmtree(PACKAGE_ROOT)
    PACKAGE_ROOT.mkdir(parents=True)


def _worker_id_from_zip_name(name: str) -> str:
    match = re.search(r"(eb48(?:rec|on|off)\d{3})", name)
    return match.group(1) if match else ""


def _count_zip_solver_roots(zip_path: Path) -> int:
    roots: set[str] = set()
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                marker = "implementation_root/solver/snapshot="
                if marker not in name or not name.endswith("/labels.parquet"):
                    continue
                prefix = name.split("/labels.parquet", 1)[0]
                roots.add(prefix)
    except zipfile.BadZipFile:
        return 0
    return len(roots)


def source_zip_inventory() -> pd.DataFrame:
    rows = []
    if HF_TREE_INVENTORY_JSON.exists():
        payload = json.loads(HF_TREE_INVENTORY_JSON.read_text(encoding="utf-8"))
        for item in payload:
            repo_path = str(item.get("path") or item.get("rfilename") or "")
            if not repo_path.startswith(SOURCE_HF_PATH_PREFIX + "/") or not repo_path.endswith(".zip"):
                continue
            source_worker_id = _worker_id_from_zip_name(repo_path)
            if not source_worker_id:
                continue
            rows.append(
                {
                    "source_zip_name": Path(repo_path).name,
                    "source_worker_id": source_worker_id,
                    "source_zip_path_in_repo": repo_path,
                    "local_size_bytes": int(item.get("size") or 0),
                    "source_root_count": 0,
                    "source_inventory_origin": "hf_tree_api",
                }
            )
        if rows:
            return pd.DataFrame(rows).sort_values(["source_worker_id", "source_zip_name"]).reset_index(drop=True)

    for zip_path in sorted(LOCAL_SOURCE_ZIP_ROOT.glob("*.zip")):
        source_worker_id = _worker_id_from_zip_name(zip_path.name)
        if not source_worker_id:
            continue
        repo_path = f"{SOURCE_HF_PATH_PREFIX}/{source_worker_id}/{zip_path.name}"
        rows.append(
            {
                "source_zip_name": zip_path.name,
                "source_worker_id": source_worker_id,
                "source_zip_path_in_repo": repo_path,
                "local_size_bytes": int(zip_path.stat().st_size),
                "source_root_count": _count_zip_solver_roots(zip_path),
                "source_inventory_origin": "local_manual_download",
            }
        )
    return pd.DataFrame(rows).sort_values(["source_worker_id", "source_zip_name"]).reset_index(drop=True) if rows else pd.DataFrame()


def build_source_work_units(inventory: pd.DataFrame) -> list[dict[str, object]]:
    if inventory.empty:
        return []
    records = inventory.to_dict(orient="records")
    if len(records) > WORKER_COUNT:
        bins = [
            {
                "source_zip_paths": [],
                "source_zip_name": [],
                "source_worker_id": [],
                "source_zip_size_mb": 0.0,
                "estimated_local_roots": 0,
            }
            for _ in range(WORKER_COUNT)
        ]
        for row in sorted(records, key=lambda item: int(item.get("local_size_bytes", 0) or 0), reverse=True):
            target = min(bins, key=lambda item: float(item["source_zip_size_mb"]))
            target["source_zip_paths"].append(row["source_zip_path_in_repo"])
            target["source_zip_name"].append(row["source_zip_name"])
            target["source_worker_id"].append(row["source_worker_id"])
            target["source_zip_size_mb"] = float(target["source_zip_size_mb"]) + float(row["local_size_bytes"]) / 1024 / 1024
            target["estimated_local_roots"] = int(target["estimated_local_roots"]) + int(row.get("source_root_count", 0) or 0)
        return [
            {
                "source_zip_paths": "|".join(map(str, item["source_zip_paths"])),
                "source_zip_name": "|".join(map(str, item["source_zip_name"])),
                "source_worker_id": "|".join(map(str, item["source_worker_id"])),
                "selection_mode": "all",
                "worker_index": 0,
                "worker_count": 1,
                "estimated_local_roots": int(item["estimated_local_roots"]),
                "source_zip_size_mb": round(float(item["source_zip_size_mb"]), 3),
            }
            for item in bins
        ]

    split_counts = {str(row["source_zip_name"]): 1 for row in records}
    by_name = {str(row["source_zip_name"]): row for row in records}
    while sum(split_counts.values()) < WORKER_COUNT:
        candidates = [
            name
            for name, count in split_counts.items()
            if int(by_name[name].get("source_root_count", 0) or 0) > count
        ]
        if not candidates:
            break
        chosen = max(candidates, key=lambda name: float(by_name[name]["local_size_bytes"]) / split_counts[name])
        split_counts[chosen] += 1

    units: list[dict[str, object]] = []
    for row in records:
        name = str(row["source_zip_name"])
        count = split_counts[name]
        for split_idx in range(count):
            units.append(
                {
                    "source_zip_paths": row["source_zip_path_in_repo"],
                    "source_zip_name": name,
                    "source_worker_id": row["source_worker_id"],
                    "selection_mode": "all" if count == 1 else "round_robin",
                    "worker_index": 0 if count == 1 else split_idx,
                    "worker_count": 1 if count == 1 else count,
                    "estimated_local_roots": max(1, int(round(float(row.get("source_root_count", 0) or 0) / count))),
                    "source_zip_size_mb": round(float(row["local_size_bytes"]) / 1024 / 1024, 3),
                }
            )

    if len(units) > WORKER_COUNT:
        units = sorted(units, key=lambda item: float(item.get("source_zip_size_mb", 0)), reverse=True)[:WORKER_COUNT]
    return units


def write_plan() -> pd.DataFrame:
    if not KAGGLE_ACCOUNTS:
        raise RuntimeError(
            f"No Kaggle accounts configured. Set {KAGGLE_ACCOUNTS_FILE_ENV} "
            "to a private JSON account file."
        )
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    inventory = source_zip_inventory()
    units = build_source_work_units(inventory)
    rows = []
    base_capacity_roots_per_worker = HISTORICAL_FULL4395_ROOT_CAPACITY // WORKER_COUNT
    extra_capacity_root_workers = HISTORICAL_FULL4395_ROOT_CAPACITY % WORKER_COUNT
    for idx in range(1, WORKER_COUNT + 1):
        account_index = (idx - 1) // WORKERS_PER_ACCOUNT
        account_worker_index = ((idx - 1) % WORKERS_PER_ACCOUNT) + 1
        account_email, account_username = KAGGLE_ACCOUNTS[account_index]
        estimated_capacity_roots = base_capacity_roots_per_worker + (1 if idx <= extra_capacity_root_workers else 0)
        unit = units[idx - 1] if idx - 1 < len(units) else {}
        rows.append(
            {
                "worker_id": f"opf_shift_{idx:03d}",
                "account_email": account_email,
                "account_username": account_username,
                "account_worker_index": account_worker_index,
                "source_zip_paths": unit.get("source_zip_paths", ""),
                "source_zip_name": unit.get("source_zip_name", ""),
                "source_worker_id": unit.get("source_worker_id", ""),
                "selection_mode": unit.get("selection_mode", "all"),
                "worker_index": unit.get("worker_index", 0),
                "worker_count": unit.get("worker_count", 1),
                "root_offset": "",
                "max_roots": "",
                "estimated_local_roots": unit.get("estimated_local_roots", 0),
                "estimated_capacity_roots": estimated_capacity_roots,
                "source_zip_size_mb": unit.get("source_zip_size_mb", 0),
                "max_scenarios": DEFAULT_MAX_SCENARIOS_PER_WORKER,
                "scenario_filter": "stress_or_non_safe",
                "max_origin_times": 2,
                "max_candidate_times": 4,
                "max_candidate_evaluations": 12,
                "max_shift_steps": 12,
                "max_terminal_actions_per_time": 2,
                "target_stack_multiplier": 1.5,
                "include_regex": "all48|balanced|remaining|empirical|full4395|v3",
                "exclude_regex": "smoke|canary|sampled6",
                "snapshot_ids": "",
                "created_at_utc": created_at,
                "note": "Full OPF-shift label worker. Downloads assigned source PF zip(s), labels selected roots, uploads after each root.",
            }
        )
    plan = pd.DataFrame(rows)
    config_root = PACKAGE_ROOT / "configs"
    config_root.mkdir(parents=True, exist_ok=True)
    plan.to_csv(config_root / PLAN_NAME, index=False)
    if not inventory.empty:
        inventory.to_csv(config_root / "opf_shift_source_zip_inventory.csv", index=False)
    return plan


def copy_code() -> None:
    copy_file(PROJECT_ROOT / "scripts" / "run_opf_shift_kaggle_worker.py", PACKAGE_ROOT / "scripts" / "run_opf_shift_kaggle_worker.py")
    copy_tree(
        PROJECT_ROOT / "implementation_root" / "solver",
        PACKAGE_ROOT / "implementation_root" / "solver",
        ignore=("__pycache__", ".pytest_cache", "snapshot=*"),
    )
    copy_tree(PROJECT_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2", PACKAGE_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2")
    copy_file(PROJECT_ROOT / "implementation_root" / "__init__.py", PACKAGE_ROOT / "implementation_root" / "__init__.py")
    copy_file(PROJECT_ROOT / "implementation_root" / "surrogate" / "__init__.py", PACKAGE_ROOT / "implementation_root" / "surrogate" / "__init__.py")
    copy_file(PROJECT_ROOT / "implementation_root" / "scenario_factory" / "__init__.py", PACKAGE_ROOT / "implementation_root" / "scenario_factory" / "__init__.py")
    copy_tree(PROJECT_ROOT / "implementation_root" / "scenario_factory" / "v3", PACKAGE_ROOT / "implementation_root" / "scenario_factory" / "v3")
    for rel in [
        "requirements_kaggle_runtime_install_missing_only.txt",
        "requirements_kaggle_local_mirror.txt",
        "pyproject.toml",
    ]:
        src = PROJECT_ROOT / "distributed_kaggle_colab_bundle" / rel
        if src.exists():
            copy_file(src, PACKAGE_ROOT / rel)
    old_packages = PROJECT_ROOT / "kaggle_plan_update_42workers" / "python_packages"
    if old_packages.exists():
        copy_tree(old_packages, PACKAGE_ROOT / "python_packages")


def _opf_shift_notebook(worker_id: str = DEFAULT_WORKER_ID) -> nbformat.NotebookNode:
    """Create a real one-worker Kaggle notebook.

    Heavy source PF zips are downloaded/extracted under /kaggle/temp because
    /kaggle/working is output-persistent and has the tighter practical quota.
    Only reports, logs, and compact OPF-shift overlay zips are written under
    /kaggle/working so Kaggle can persist them after the commit.
    """

    notebook_root = PACKAGE_ROOT / "notebooks"
    notebook_root.mkdir(parents=True, exist_ok=True)
    cells = [
        nbformat.v4.new_markdown_cell(
            "# Final OPF Shift Label Worker\n\n"
            "This notebook generates `opf_shift/` labels from existing PF-ready roots. "
            "It preserves EV energy by shifting controllable EV load across all48 timesteps, "
            "then validates changed/stress timesteps with AC power flow.\n\n"
            "**Commit rule:** this notebook runs exactly one `WORKER_ID`. For the final "
            "distributed job, change `WORKER_ID`, save/commit, then repeat for the next worker. "
            "Do not put several workers into one commit."
        ),
        nbformat.v4.new_markdown_cell(
            "## 1. Configuration\n\n"
            "Configure `HF_TOKEN` via environment variable or Kaggle Secrets. Source PF/scenario "
            "archives are staged in `/kaggle/temp`; output overlays and logs stay in "
            "`/kaggle/working` and are uploaded to Hugging Face after each root."
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path
import os
import shutil
import sys
import zipfile

WORKER_ID = "{worker_id}"
PLAN_CSV_NAME = "{PLAN_NAME}"
PACKAGE_ZIP_NAME = "kaggle_opf_shift_label_workers_20260605.zip"

MAX_SCENARIOS_OVERRIDE = None  # None uses the worker plan. Use 20/100 only for manual validation.
MAX_ROOTS_OVERRIDE = None  # None uses the worker plan root slice.
SCENARIO_FILTER = "stress_or_non_safe"
MAX_ORIGIN_TIMES = 2
MAX_CANDIDATE_TIMES = 4
MAX_CANDIDATE_EVALUATIONS = 12
MAX_SHIFT_STEPS = 12
MAX_TERMINAL_ACTIONS_PER_TIME = 2
TARGET_STACK_MULTIPLIER = 1.5
SOURCE_VM_PU = 1.02
INCLUDE_REGEX = "all48|balanced|remaining|empirical|full4395|v3"
EXCLUDE_REGEX = "smoke|canary|sampled6"
VALIDATE_ALL_STEPS = False
WRITE_POST_PF_DETAILS = True
OVERWRITE_EXISTING_OPF_SHIFT = False
INVENTORY_ONLY = False
UPLOAD_EACH_ROOT = True
DOWNLOAD_SOURCE_ZIPS_FROM_HF = True

HF_REPO_ID = "{HF_REPO_ID}"
HF_PATH_PREFIX = "{HF_PATH_PREFIX}"
HF_SOURCE_REPO_ID = "{HF_REPO_ID}"
HF_SOURCE_PATH_PREFIX = "{SOURCE_HF_PATH_PREFIX}"
def _resolve_hf_token() -> str:
    token = (os.environ.get("{HF_WORKER_TOKEN_ENV}") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret("{HF_WORKER_TOKEN_ENV}") or "").strip()
    except Exception:
        return ""

HF_TOKEN = _resolve_hf_token()

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
KAGGLE_WORKING_ROOT = Path("/kaggle/working") if Path("/kaggle").exists() else Path.cwd()
KAGGLE_TEMP_ROOT = Path("/kaggle/temp") if Path("/kaggle").exists() else (Path.cwd() / ".kaggle_temp")
BUNDLE_ROOT = KAGGLE_WORKING_ROOT / "opf_shift_label_worker_bundle"
SOURCE_STAGE_ROOT = KAGGLE_TEMP_ROOT / "opf_shift_source_stage" / WORKER_ID
SOURCE_ZIP_DIR = SOURCE_STAGE_ROOT / "source_zips"
SOURCE_EXTRACT_DIR = SOURCE_STAGE_ROOT / "source_extract"
OUTPUT_ROOT = KAGGLE_WORKING_ROOT / "opf_shift_worker_outputs" / WORKER_ID
OUTPUT_ZIP = KAGGLE_WORKING_ROOT / f"opf_shift_output_{{WORKER_ID}}.zip"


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
    if KAGGLE_INPUT_ROOT.exists():
        candidates = sorted(KAGGLE_INPUT_ROOT.rglob(plan_csv_name))
        candidates = [path.parents[1] for path in candidates if path.parent.name == "configs"]
        if candidates:
            return sorted(candidates, key=lambda path: (len(str(path)), str(path)))[0]
        zip_candidates = sorted(KAGGLE_INPUT_ROOT.rglob(package_zip_name))
        if not zip_candidates:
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

for package_dir in [BUNDLE_ROOT / "python_packages"] + sorted(KAGGLE_INPUT_ROOT.rglob("python_packages") if KAGGLE_INPUT_ROOT.exists() else []):
    if package_dir.exists():
        text = str(package_dir)
        if text not in sys.path:
            sys.path.insert(0, text)
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

print("Input bundle root:", INPUT_BUNDLE_ROOT)
print("Writable bundle root:", BUNDLE_ROOT)
print("Source stage root:", SOURCE_STAGE_ROOT)
print("Output root:", OUTPUT_ROOT)
print("Worker:", WORKER_ID)
"""
        ),
        nbformat.v4.new_markdown_cell(
            "## 2. Generate OPF-Shift Overlay\n\n"
            "The output zip contains only new `opf_shift/` files, so it can be extracted into the data lake "
            "without duplicating the PF/source data. The heavy downloaded PF source zip and extracted source "
            "tree are kept in `/kaggle/temp`, not `/kaggle/working`."
        ),
        nbformat.v4.new_code_cell(
            """import subprocess
import sys
from pathlib import Path

cmd = [
    sys.executable,
    "scripts/run_opf_shift_kaggle_worker.py",
    "--worker-id", WORKER_ID,
    "--plan-csv", f"configs/{PLAN_CSV_NAME}",
    "--scenario-filter", SCENARIO_FILTER,
    "--max-origin-times", str(MAX_ORIGIN_TIMES),
    "--max-candidate-times", str(MAX_CANDIDATE_TIMES),
    "--max-candidate-evaluations", str(MAX_CANDIDATE_EVALUATIONS),
    "--max-shift-steps", str(MAX_SHIFT_STEPS),
    "--max-terminal-actions-per-time", str(MAX_TERMINAL_ACTIONS_PER_TIME),
    "--target-stack-multiplier", str(TARGET_STACK_MULTIPLIER),
    "--source-vm-pu", str(SOURCE_VM_PU),
    "--include-regex", INCLUDE_REGEX,
    "--exclude-regex", EXCLUDE_REGEX,
    "--output-root", str(OUTPUT_ROOT),
    "--output-zip", str(OUTPUT_ZIP),
]
if Path("/kaggle/input").exists():
    cmd.extend(["--input-root", "/kaggle/input"])
else:
    cmd.extend(["--input-root", str(BUNDLE_ROOT)])
if MAX_SCENARIOS_OVERRIDE is not None:
    cmd.extend(["--max-scenarios", str(MAX_SCENARIOS_OVERRIDE)])
if MAX_ROOTS_OVERRIDE is not None:
    cmd.extend(["--max-roots", str(MAX_ROOTS_OVERRIDE)])
if VALIDATE_ALL_STEPS:
    cmd.append("--validate-all-steps")
if not WRITE_POST_PF_DETAILS:
    cmd.append("--no-post-pf-details")
if OVERWRITE_EXISTING_OPF_SHIFT:
    cmd.append("--overwrite")
if INVENTORY_ONLY:
    cmd.append("--inventory-only")
if DOWNLOAD_SOURCE_ZIPS_FROM_HF:
    cmd.append("--download-source-zips")
    cmd.extend(["--source-zip-dir", str(SOURCE_ZIP_DIR)])
    cmd.extend(["--source-extract-dir", str(SOURCE_EXTRACT_DIR)])
    cmd.extend(["--hf-source-repo-id", HF_SOURCE_REPO_ID])
    cmd.extend(["--hf-source-path-prefix", HF_SOURCE_PATH_PREFIX])
if HF_REPO_ID:
    cmd.extend(["--hf-repo-id", HF_REPO_ID, "--hf-path-prefix", HF_PATH_PREFIX])
    if HF_TOKEN.strip():
        cmd.extend(["--hf-token", HF_TOKEN.strip()])
    if UPLOAD_EACH_ROOT:
        cmd.append("--upload-each-root")
else:
    cmd.append("--no-hf-upload")

print("Running:")
_hf_tok = HF_TOKEN.strip()
safe_cmd = ["<HF_TOKEN>" if (_hf_tok and part == _hf_tok) else part for part in cmd]
print(" ".join(map(str, safe_cmd)))
result = subprocess.run(cmd, text=True)
if result.returncode != 0:
    raise SystemExit(result.returncode)
"""
        ),
        nbformat.v4.new_markdown_cell(
            "## 3. Summary\n\n"
            "This cell prints the worker summary, reports, inventory sample, and output zip location. "
            "The same artifacts should already be uploaded to Hugging Face if upload did not fail."
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import pandas as pd

root = OUTPUT_ROOT
summary_path = root / "opf_shift_worker_summary.json"
if summary_path.exists():
    print(json.dumps(json.loads(summary_path.read_text()), indent=2)[:4000])
reports = root / "opf_shift_worker_reports.csv"
if reports.exists():
    display(pd.read_csv(reports))
inventory = root / "opf_shift_root_inventory.csv"
if inventory.exists():
    display(pd.read_csv(inventory).head(20))
print("Output zip:", OUTPUT_ZIP.resolve())
"""
        ),
    ]
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "kaggle": KAGGLE_DATASET_METADATA,
        },
    )
    return nb


def write_notebook(plan: pd.DataFrame) -> None:
    notebook_root = PACKAGE_ROOT / "notebooks"
    notebook_root.mkdir(parents=True, exist_ok=True)
    nbformat.write(_opf_shift_notebook(DEFAULT_WORKER_ID), notebook_root / "opf_shift_label_worker.ipynb")

    worker_root = notebook_root / "worker_specific"
    worker_root.mkdir(parents=True, exist_ok=True)
    launch_rows = []
    for row in plan.to_dict(orient="records"):
        worker_id = str(row["worker_id"])
        account_username = str(row["account_username"])
        worker_slug = worker_id.replace("_", "-")
        notebook_path = worker_root / f"{worker_id}.ipynb"
        nbformat.write(_opf_shift_notebook(worker_id), notebook_path)
        launch_rows.append(
            {
                "worker_id": worker_id,
                "account_username": account_username,
                "notebook_path": str(notebook_path.relative_to(PACKAGE_ROOT)),
                "kaggle_slug": f"{account_username}/opf-shift-{worker_slug}",
                "kaggle_title": f"OPF Shift {worker_id}",
                "dataset": KAGGLE_DATASET_SOURCE,
                "commit_rule": "one_worker_per_commit",
            }
        )
    pd.DataFrame(launch_rows).to_csv(worker_root / "worker_notebook_launch_mapping.csv", index=False)


def write_readme(plan: pd.DataFrame) -> None:
    planned_roots_estimate = int(plan["estimated_local_roots"].fillna(0).sum()) or CURRENT_LOCAL_EMPIRICAL_BALANCED_ROOTS
    planned_source_zip_count = int(plan["source_zip_name"].replace("", pd.NA).dropna().str.split("|").map(len).sum())
    payload = {
        "package": PACKAGE_ROOT.name,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_csv": f"configs/{PLAN_NAME}",
        "worker_count": int(len(plan)),
        "workers_per_account": WORKERS_PER_ACCOUNT,
        "account_count": len(KAGGLE_ACCOUNTS),
        "source_mode": "download_pf_worker_zips_from_huggingface",
        "source_hf_repo_id": HF_REPO_ID,
        "source_hf_path_prefix": SOURCE_HF_PATH_PREFIX,
        "source_zip_count": planned_source_zip_count,
        "current_local_empirical_balanced_roots": CURRENT_LOCAL_EMPIRICAL_BALANCED_ROOTS,
        "planned_local_roots_estimate": planned_roots_estimate,
        "historical_full4395_root_capacity": HISTORICAL_FULL4395_ROOT_CAPACITY,
        "hf_repo_id": HF_REPO_ID,
        "hf_path_prefix": HF_PATH_PREFIX,
        "default_worker_id": DEFAULT_WORKER_ID,
        "purpose": "Generate final energy-preserving EV OPF-shift labels from existing PF-ready roots.",
    }
    (PACKAGE_ROOT / "package_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# Final OPF Shift Label Worker Package",
        "",
        "This package generates `opf_shift/` labels from existing PF-ready V3 all48 roots.",
        "",
        "It writes an overlay zip and does not duplicate source/PF data.",
        "",
        f"The default plan has {len(plan)} workers across {len(KAGGLE_ACCOUNTS)} accounts, "
        f"{WORKERS_PER_ACCOUNT} workers per account.",
        f"The Hugging Face source inventory used by this package has {planned_source_zip_count} PF worker zips. "
        f"The current local extracted lake has {CURRENT_LOCAL_EMPIRICAL_BALANCED_ROOTS} PF-ready roots; use this "
        "as the current root-count estimate because the HF tree API reports file sizes, not per-zip root counts.",
        "Workers download their assigned PF output zip(s) from Hugging Face, extract them into `/kaggle/temp`, "
        "generate OPF-shift labels, upload one OPF-shift zip after every root, then upload one final worker zip.",
        "Only logs, summaries, and compact OPF-shift overlay zips are kept in `/kaggle/working` for persistence.",
        "",
        "Expected runtime from the 20-scenario canary, doubled for Kaggle slowdown: about 3-5 hours per worker "
        "for the current source-zip assignment, plus download/upload overhead. "
        "This is intentionally below the 12-hour session limit.",
        "",
        "## Required Mounted Data",
        "",
        "- `implementation_root/scenario_factory/snapshot=<id>/scenario_manifest.parquet`",
        "- `implementation_root/scenario_factory/snapshot=<id>/injection_timeseries.parquet`",
        "- `implementation_root/topology/phase3_9/snapshot=<id>/electrical_nodes.parquet`",
        "- `implementation_root/topology/phase3_9/snapshot=<id>/electrical_edges.parquet`",
        "- `implementation_root/topology/phase3_9/snapshot=<id>/topology_candidates.parquet`",
        "- `implementation_root/solver/snapshot=<id>/labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/pf_node_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/pf_edge_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/per_step_summary.parquet`",
        "",
        "## Output Contract",
        "",
        "- `opf_shift_schedule_labels.parquet`",
        "- `opf_shift_terminal_labels.parquet`",
        "- `opf_shift_post_pf_node_labels.parquet`",
        "- `opf_shift_post_pf_edge_labels.parquet`",
        "- `opf_shift_objective_labels.parquet`",
        "- `opf_shift_constraint_labels.parquet`",
        "- `opf_shift_solver_status.parquet`",
        "",
        "## Validation",
        "",
        "The local 20-scenario canary passed. For one extra remote validation, set "
        "`MAX_SCENARIOS_OVERRIDE = 20` in one notebook only. For the full distributed run, leave "
        "`MAX_SCENARIOS_OVERRIDE = None` and `MAX_ROOTS_OVERRIDE = None` so the CSV plan controls the slice.",
    ]
    (PACKAGE_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    reset_package_root()
    plan = write_plan()
    copy_code()
    write_notebook(plan)
    write_readme(plan)
    print(f"Package written: {PACKAGE_ROOT}")
    print(f"Notebook: {PACKAGE_ROOT / 'notebooks' / 'opf_shift_label_worker.ipynb'}")
    print(f"Plan: {PACKAGE_ROOT / 'configs' / PLAN_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
