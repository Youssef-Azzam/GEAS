"""Build a self-contained Kaggle package for V3 physical smoke workers.

The package is intentionally compact: it pre-slices the selected area topology
per worker so Kaggle workers can run Scenario Factory V3 + pandapower labels
without rebuilding the whole local project.
"""

from __future__ import annotations

import json
import shutil
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import nbformat
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
PACKAGE_ROOT = PROJECT_ROOT / "kaggle_v3_physical_smoke500_40workers"
REPORT_ROOT = PROJECT_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
PLAN_NAME = "shards_v3_physical_smoke500_40workers_b13online_b12offline.csv"
WORKER_COUNT_ONLINE = 20
WORKER_COUNT_OFFLINE = 20
TOTAL_AREA_COUNT = 500
CAMPAIGN_NAME = "smoke500"
PF_CAMPAIGN_MODE = "peak_critical"
ONLINE_PARALLEL_SLOTS = 20
OFFLINE_PARALLEL_SLOTS = 20
ONLINE_WORKER_PREFIX = "v3_online_"
OFFLINE_WORKER_PREFIX = "v3_offline_"
DEFAULT_WORKER_ID = "v3_online_001"
CLASS_BALANCE_MODE = "standard"
SCENARIO_FAMILY_MODE = "v3_current_14_family"
BATCH_SIZE_AREAS = 10
TIMESTEPS_OVERRIDE: int | None = None
BALANCED_CANARY_REFERENCE = "none"
RECOVERY_CAMPAIGN_NAME = "remaining510_v3b_all48_boundary_heavy_rv3"
RECOVERY_PLAN_NAME = "shards_v3_physical_remaining510_v3b_all48_boundary_heavy_rv3_51workers.csv"

RECOVERY_FULL_RERUN_WORKERS = {
    "v3_online_001": tuple(range(5)),
    "v3_offline_016": tuple(range(5)),
    "v3_offline_017": tuple(range(5)),
    "v3_offline_018": tuple(range(5)),
    "v3_offline_019": tuple(range(5)),
    "v3_offline_020": tuple(range(5)),
}

RECOVERY_PARTIAL_MISSING_BATCHES = {
    "v3_online_004": (4,),
    "v3_online_005": (4,),
    "v3_online_008": (4,),
    "v3_online_010": (4,),
    "v3_online_012": (4,),
    "v3_online_020": (3, 4),
    "v3_offline_001": (3, 4),
    "v3_offline_002": (4,),
    "v3_offline_003": (3, 4),
    "v3_offline_005": (2, 3, 4),
    "v3_offline_008": (3, 4),
    "v3_offline_011": (4,),
    "v3_offline_024": (4,),
    "v3_offline_025": (3, 4),
}


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path, ignore: Iterable[str] = ("__pycache__", ".pytest_cache")) -> None:
    if not src.exists():
        return
    ignore_set = set(ignore)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore_set))


def reset_package_root() -> None:
    if PACKAGE_ROOT.exists():
        resolved = PACKAGE_ROOT.resolve()
        workspace = PROJECT_ROOT.resolve()
        if not str(resolved).startswith(str(workspace)):
            raise RuntimeError(f"Refusing to remove outside workspace: {resolved}")
        shutil.rmtree(PACKAGE_ROOT)
    PACKAGE_ROOT.mkdir(parents=True)


def worker_rows(selected: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    cursor = 0
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    counts = _worker_area_counts(len(selected))
    for idx in range(1, WORKER_COUNT_ONLINE + 1):
        worker_id = f"{ONLINE_WORKER_PREFIX}{idx:03d}"
        count = counts[worker_id]
        chunk = selected.iloc[cursor : cursor + count].copy()
        cursor += count
        rows.append(_worker_row(worker_id, "online", idx, chunk, created_at, upload=True))
    for idx in range(1, WORKER_COUNT_OFFLINE + 1):
        worker_id = f"{OFFLINE_WORKER_PREFIX}{idx:03d}"
        count = counts[worker_id]
        chunk = selected.iloc[cursor : cursor + count].copy()
        cursor += count
        rows.append(_worker_row(worker_id, "offline", idx, chunk, created_at, upload=False))
    if cursor != len(selected):
        raise RuntimeError(f"Worker allocation mismatch: allocated {cursor}, selected {len(selected)}")
    return rows


def _worker_area_counts(total_area_count: int) -> dict[str, int]:
    worker_ids = [f"{ONLINE_WORKER_PREFIX}{idx:03d}" for idx in range(1, WORKER_COUNT_ONLINE + 1)]
    worker_ids += [f"{OFFLINE_WORKER_PREFIX}{idx:03d}" for idx in range(1, WORKER_COUNT_OFFLINE + 1)]
    base, remainder = divmod(total_area_count, len(worker_ids))
    return {
        worker_id: base + (1 if index < remainder else 0)
        for index, worker_id in enumerate(worker_ids)
    }


def _worker_row(worker_id: str, pool: str, slot: int, chunk: pd.DataFrame, created_at: str, upload: bool) -> dict:
    from implementation_root.scenario_factory.v3.pf_modes import normalize_pf_campaign_mode

    mode = normalize_pf_campaign_mode(PF_CAMPAIGN_MODE)
    timesteps = int(TIMESTEPS_OVERRIDE or mode.expected_pf_steps_per_scenario)
    parallel_slots = ONLINE_PARALLEL_SLOTS if pool == "online" else OFFLINE_PARALLEL_SLOTS
    wave = ((slot - 1) // max(parallel_slots, 1)) + 1
    slot_in_wave = ((slot - 1) % max(parallel_slots, 1)) + 1
    area_ids = [str(value) for value in chunk["secondary_area_id"].tolist()]
    class_share_hint = _class_share_hint_for_mode(CLASS_BALANCE_MODE)
    return {
        "worker_id": worker_id,
        "pool": pool,
        "wave": int(wave),
        "account_group": f"{pool}_account_{((slot_in_wave - 1) // 5) + 1}",
        "account_slot": ((slot_in_wave - 1) % 5) + 1,
        "area_count": int(len(area_ids)),
        "batch_size_areas": int(BATCH_SIZE_AREAS),
        "batch_count": int((len(area_ids) + max(BATCH_SIZE_AREAS, 1) - 1) // max(BATCH_SIZE_AREAS, 1)),
        "scenario_count_expected": int(len(area_ids) * 14),
        "expected_pf_runs": int(len(area_ids) * 14 * timesteps),
        "snapshot_id": f"pf_surrogate_v3_physical_{CAMPAIGN_NAME}_{worker_id}",
        "scenario_suite": "pf_surrogate_v3",
        "pf_campaign_mode": mode.name,
        "pf_detail_mode": mode.pf_detail_mode,
        "pf_mode": mode.pf_mode,
        "pf_expected_steps_per_scenario": timesteps,
        "timesteps": timesteps,
        "pf_dataset_view": mode.dataset_view,
        "pf_claim_boundary": mode.claim_boundary,
        "run_real_pandapower_pf": True,
        "upload_to_hf_recommended": bool(upload),
        "class_balance_mode": CLASS_BALANCE_MODE,
        "scenario_family_mode": SCENARIO_FAMILY_MODE,
        "class_policy_target_version": "class_policy_v1_2026_05_28",
        "balanced_canary_reference": BALANCED_CANARY_REFERENCE,
        "balanced_canary_safe_share": class_share_hint["safe"],
        "balanced_canary_near_share": class_share_hint["near"],
        "balanced_canary_violation_share": class_share_hint["violation"],
        "balanced_canary_infeasible_share_all": class_share_hint["infeasible"],
        "area_ids_json": json.dumps(area_ids),
        "task_ranges": f"explicit_area_ids:{len(area_ids)}",
        "created_at_utc": created_at,
    }


def write_worker_inputs(rows: list[dict], selected: pd.DataFrame) -> None:
    from implementation_root.scenario_factory.v3.physical_smoke import write_smoke_topology_snapshot

    selected_by_area = selected.set_index("secondary_area_id", drop=False)
    for row in rows:
        area_ids = json.loads(row["area_ids_json"])
        chunk = selected_by_area.loc[area_ids].reset_index(drop=True)
        worker_root = PACKAGE_ROOT / "worker_inputs" / row["worker_id"]
        worker_root.mkdir(parents=True, exist_ok=True)
        (worker_root / "worker_input_manifest.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        write_smoke_topology_snapshot(chunk, worker_root / "topology")
        packaged_chunk = chunk.copy()
        packaged_chunk["topology_root"] = "__BUNDLED_WORKER_TOPOLOGY__"
        packaged_chunk["topology_root_name"] = "worker_inputs/<worker_id>/topology"
        packaged_chunk.to_parquet(worker_root / "physical_smoke_area_selection.parquet", index=False)


def copy_code_and_data() -> None:
    copy_file(PROJECT_ROOT / "scripts" / "run_v3_physical_kaggle_worker.py", PACKAGE_ROOT / "scripts" / "run_v3_physical_kaggle_worker.py")
    copy_tree(PROJECT_ROOT / "implementation_root" / "scenario_factory" / "v3", PACKAGE_ROOT / "implementation_root" / "scenario_factory" / "v3")
    for rel in [
        "implementation_root/__init__.py",
        "implementation_root/scenario_factory/__init__.py",
        "implementation_root/surrogate/__init__.py",
        "implementation_root/surrogate/pf_opf_v2/__init__.py",
        "implementation_root/surrogate/pf_opf_v2/class_policy.py",
        "implementation_root/surrogate/pf_opf_v2/config.py",
        "implementation_root/solver/__init__.py",
        "implementation_root/solver/run_pylovo_backbone_uprn_simbench_pf_labels.py",
        "implementation_root/solver/run_pylovo_backbone_uprn_simbench_opf_proxy_labels.py",
        "implementation_root/solver/stress_score.py",
        "implementation_root/topology/__init__.py",
        "implementation_root/topology/phase3_9/__init__.py",
        "implementation_root/topology/phase3_9/pylovo_backbone_uprn_simbench_builder.py",
    ]:
        src = PROJECT_ROOT / rel
        if src.exists():
            copy_file(src, PACKAGE_ROOT / rel)
    for rel in [
        "pyproject.toml",
        "requirements_kaggle_runtime_install_missing_only.txt",
        "requirements_kaggle_local_mirror.txt",
    ]:
        src = PROJECT_ROOT / "distributed_kaggle_colab_bundle" / rel
        if src.exists():
            copy_file(src, PACKAGE_ROOT / rel)
    old_packages = PROJECT_ROOT / "kaggle_plan_update_42workers" / "python_packages"
    if old_packages.exists():
        copy_tree(old_packages, PACKAGE_ROOT / "python_packages")
    report_dst = PACKAGE_ROOT / "implementation_root" / "reports" / "scenario_factory_v3"
    report_dst.mkdir(parents=True, exist_ok=True)
    required_reports = [
        "source_registry.csv",
        "source_registry.md",
        "source_dataset_manifest.json",
        "base_load_calibration.parquet",
        "base_load_calibration_report.md",
        "ev_session_library.parquet",
        "ev_session_library_report.md",
        "pcc_assignment.parquet",
        "pcc_assignment_report.md",
        "upstream_network_evidence.parquet",
        "upstream_network_evidence_report.md",
        "overhead_route_inventory.parquet",
        "secondary_primary_rollup_constraints.parquet",
    ]
    for name in required_reports:
        copy_file(REPORT_ROOT / name, report_dst / name)


def write_kaggle_notebook() -> None:
    from implementation_root.scenario_factory.v3.pf_modes import normalize_pf_campaign_mode

    mode = normalize_pf_campaign_mode(PF_CAMPAIGN_MODE)
    notebook_dir = PACKAGE_ROOT / "notebooks"
    notebook_dir.mkdir(parents=True, exist_ok=True)
    cells = [
        nbformat.v4.new_markdown_cell(
            f"# Scenario Factory V3 Physical Worker\n\n"
            f"Run one row from the {WORKER_COUNT_ONLINE + WORKER_COUNT_OFFLINE}-worker V3 `{CAMPAIGN_NAME}` plan. "
            f"This package mode is `{mode.name}`: `{mode.claim_boundary}` "
            "Change only `WORKER_ID` per Kaggle instance."
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path\nimport os\nimport shutil\nimport sys\n\nWORKER_ID = \"{DEFAULT_WORKER_ID}\"  # See configs/{{PLAN_NAME}}; run workers by wave.\nPLAN_CSV_NAME = \"{PLAN_NAME}\"\nHF_REPO_ID = \"AIsekai/lv-twin-checkpoints\"\nHF_PATH_PREFIX = \"pylovo_backbone_uprn_simbench/v3_physical_{CAMPAIGN_NAME}\"\nHF_UPLOAD_MAX_ATTEMPTS = 5\nSTOP_ON_HF_UPLOAD_ERROR = False\nFORCE_HF_UPLOAD = False  # Set True when running an rv3fof/offline-plan row on an online Kaggle account.\nNO_HF_UPLOAD = False     # Set True to suppress upload even for online-plan rows.\n# Optional: leave blank to use the plan CSV mode, or set sampled6, sampled12, all48, all96, peak_critical.\nPF_CAMPAIGN_MODE_OVERRIDE = ""\nRUN_OPF_PROXY_LABELS = True\nOPF_PROXY_SCENARIO_FILTER = "stress_or_non_safe"\nOPF_PROXY_BINARY_ITERATIONS = 8\n\n# Paste the short-lived, repo-scoped Hugging Face token here before running online workers.\n# Keep the quotes. Do not print this value. Offline workers do not need it unless FORCE_HF_UPLOAD=True.\n# This is manual notebook configuration, not Kaggle Secrets.\nHF_TOKEN = \"\"\nHF_TOKEN_ENV = \"HF_TOKEN\"\nif HF_TOKEN.strip():\n    os.environ[HF_TOKEN_ENV] = HF_TOKEN.strip()\n    print('HF upload token configured from manual notebook variable.')\nelse:\n    print('HF_TOKEN is blank. Online upload will fail softly unless you paste the repo-scoped token above.')\n\n# Kaggle datasets under /kaggle/input are read-only. Copy the package to /kaggle/working\n# before running the worker, because the worker writes topology, scenario, solver, report,\n# and output-zip artifacts inside the package root.\ndef find_input_bundle_root(plan_csv_name: str) -> Path:\n    candidates = []\n    input_root = Path('/kaggle/input')\n    if input_root.exists():\n        for plan_path in sorted(input_root.rglob(plan_csv_name)):\n            if plan_path.parent.name == 'configs':\n                candidates.append(plan_path.parents[1])\n    if not candidates:\n        raise FileNotFoundError(f'Could not find {{plan_csv_name}} under /kaggle/input/*/configs')\n    return sorted(candidates, key=lambda path: (len(str(path)), str(path)))[0]\n\nINPUT_BUNDLE_ROOT = find_input_bundle_root(PLAN_CSV_NAME)\nBUNDLE_ROOT = Path('/kaggle/working/v3_physical_worker_bundle')\nFORCE_RECOPY_BUNDLE = False  # Set True if you upload a corrected dataset and rerun in the same Kaggle session.\nbundle_ready = (\n    (BUNDLE_ROOT / 'scripts' / 'run_v3_physical_kaggle_worker.py').exists()\n    and (BUNDLE_ROOT / 'configs' / PLAN_CSV_NAME).exists()\n)\nif FORCE_RECOPY_BUNDLE or not bundle_ready:\n    if BUNDLE_ROOT.exists():\n        shutil.rmtree(BUNDLE_ROOT)\n    print('Copying read-only Kaggle dataset to writable working bundle...')\n    shutil.copytree(INPUT_BUNDLE_ROOT, BUNDLE_ROOT)\nelse:\n    print('Reusing writable working bundle:', BUNDLE_ROOT)\n\nos.chdir(BUNDLE_ROOT)\nfor package_dir in [BUNDLE_ROOT / 'python_packages'] + sorted(Path('/kaggle/input').rglob('python_packages')):\n    if package_dir.exists():\n        text = str(package_dir)\n        if text not in sys.path:\n            sys.path.insert(0, text)\n        os.environ['PYTHONPATH'] = text + os.pathsep + os.environ.get('PYTHONPATH', '')\nprint('Input bundle root:', INPUT_BUNDLE_ROOT)\nprint('Writable bundle root:', BUNDLE_ROOT)\nprint('Worker:', WORKER_ID)\nprint('Visible plan CSVs:')\nfor csv in sorted((BUNDLE_ROOT / 'configs').glob('*.csv')):\n    print(' -', csv)\nfor csv in sorted(Path('/kaggle/input').rglob('*.csv')):\n    print(' -', csv)\n"""
        ),
        nbformat.v4.new_markdown_cell(
            "## Dependency Check\n\nOnline workers may install missing runtime packages. Offline workers should already have Kaggle base packages plus bundled `python_packages`; if not, this cell fails early with a clear report."
        ),
        nbformat.v4.new_code_cell(
            """import importlib\nimport subprocess\n\nREQUIRED_MODULES = [\n    \"pandas\", \"numpy\", \"pyarrow\", \"networkx\", \"scipy\",\n    \"pandapower\", \"geopandas\", \"shapely\", \"pyproj\", \"huggingface_hub\",\n]\nmissing = []\nfor module_name in REQUIRED_MODULES:\n    try:\n        importlib.import_module(module_name)\n    except Exception as exc:\n        missing.append((module_name, repr(exc)))\n\nif missing:\n    print(\"Missing modules before optional install:\")\n    for name, err in missing:\n        print(\" -\", name, err)\n    req = BUNDLE_ROOT / \"requirements_kaggle_runtime_install_missing_only.txt\"\n    if req.exists():\n        print(\"Trying online install from\", req)\n        subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-r\", str(req), \"--quiet\"], check=False)\n\nmissing_after = []\nfor module_name in REQUIRED_MODULES:\n    try:\n        importlib.import_module(module_name)\n    except Exception as exc:\n        missing_after.append((module_name, repr(exc)))\n\nif missing_after:\n    print(\"Still missing modules after optional install:\")\n    for name, err in missing_after:\n        print(\" -\", name, err)\n    raise RuntimeError(\"Dependencies are missing. On offline Kaggle accounts, use the packaged python_packages plus Kaggle base image, or run this worker on an online account.\")\n\nprint(\"Dependency check passed.\")\n"""
        ),
        nbformat.v4.new_code_cell(
            """import subprocess\nimport sys\n\ncmd = [\n    sys.executable,\n    'scripts/run_v3_physical_kaggle_worker.py',\n    '--worker-id', WORKER_ID,\n    '--plan-csv-name', PLAN_CSV_NAME,\n    '--hf-repo-id', HF_REPO_ID,\n    '--hf-path-prefix', HF_PATH_PREFIX,\n    '--hf-token-env', HF_TOKEN_ENV,\n    '--hf-upload-max-attempts', str(HF_UPLOAD_MAX_ATTEMPTS),\n]\nif PF_CAMPAIGN_MODE_OVERRIDE.strip():\n    cmd.extend(['--pf-campaign-mode', PF_CAMPAIGN_MODE_OVERRIDE.strip()])\nif RUN_OPF_PROXY_LABELS:\n    cmd.append('--run-opf-proxy-labels')\n    cmd.extend(['--opf-proxy-scenario-filter', OPF_PROXY_SCENARIO_FILTER])\n    cmd.extend(['--opf-proxy-binary-iterations', str(OPF_PROXY_BINARY_ITERATIONS)])\nif FORCE_HF_UPLOAD:\n    cmd.append('--force-hf-upload')\nif NO_HF_UPLOAD:\n    cmd.append('--no-hf-upload')\nif STOP_ON_HF_UPLOAD_ERROR:\n    cmd.append('--stop-on-hf-upload-error')\nprint('Running:', ' '.join(cmd))\nresult = subprocess.run(cmd)\nprint('Exit code:', result.returncode)\nif result.returncode != 0:\n    raise SystemExit(result.returncode)\n"""
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path\nprint('Output zips:')\nfor path in sorted(BUNDLE_ROOT.glob('distributed_output_pf_surrogate_v3_physical_{CAMPAIGN_NAME}_*.zip')):\n    print(path, f'{{path.stat().st_size / 1024 / 1024:.1f}} MB')\n"""
        ),
    ]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbformat.write(nb, notebook_dir / "kaggle_v3_physical_worker.ipynb")


def write_operator_notebooks(rows: list[dict]) -> None:
    """Write online/offline Kaggle notebooks matching the current operator workflow."""

    from implementation_root.scenario_factory.v3.pf_modes import normalize_pf_campaign_mode

    mode = normalize_pf_campaign_mode(PF_CAMPAIGN_MODE)
    notebook_dir = PACKAGE_ROOT / "notebooks"
    notebook_dir.mkdir(parents=True, exist_ok=True)
    online_default = next((row["worker_id"] for row in rows if row.get("pool") == "online"), DEFAULT_WORKER_ID)
    offline_default = next((row["worker_id"] for row in rows if row.get("pool") == "offline"), DEFAULT_WORKER_ID)
    _write_online_operator_notebook(notebook_dir / "kaggle_v3_physical_worker_online.ipynb", online_default, mode)
    _write_offline_operator_notebook(notebook_dir / "kaggle_v3_physical_worker_offline.ipynb", offline_default, mode)


def _notebook_metadata() -> dict:
    return {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}


def _write_online_operator_notebook(path: Path, default_worker_id: str, mode: object) -> None:
    cells = [
        nbformat.v4.new_markdown_cell(
            f"# Kaggle Online V3 Balanced {mode.name} Worker\n\n"
            f"This notebook runs one online worker from `{PLAN_NAME}` for campaign `{CAMPAIGN_NAME}`. "
            "Change only `WORKER_ID` for each Kaggle session. The Hugging Face token cell is intentionally blank in the generated package."
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path\nimport os\nimport shutil\nimport sys\n\nWORKER_ID = \"{default_worker_id}\"\nPLAN_CSV_NAME = \"{PLAN_NAME}\"\nPF_CAMPAIGN_MODE_OVERRIDE = \"{mode.name}\"\nRUN_REAL_PANDAPOWER_PF = True\nREUSE_EXISTING = True\nRUN_OPF_PROXY_LABELS = True\nOPF_PROXY_SCENARIO_FILTER = \"stress_or_non_safe\"\nOPF_PROXY_BINARY_ITERATIONS = 8\nHF_REPO_ID = \"AIsekai/lv-twin-checkpoints\"\nHF_PATH_PREFIX = \"pylovo_backbone_uprn_simbench/v3_physical_{CAMPAIGN_NAME}\"\nHF_UPLOAD_MAX_ATTEMPTS = 5\nSTOP_ON_HF_UPLOAD_ERROR = False\nFORCE_HF_UPLOAD = False\nNO_HF_UPLOAD = False\nHF_TOKEN = \"\"\nHF_TOKEN_ENV = \"HF_TOKEN\"\nif HF_TOKEN.strip():\n    os.environ[HF_TOKEN_ENV] = HF_TOKEN.strip()\n    print(\"HF token configured for this notebook process.\")\nelse:\n    print(\"HF_TOKEN is blank. Paste a short-lived repo-scoped token for online upload.\")\n\ndef find_input_bundle_root(plan_csv_name: str) -> Path:\n    input_root = Path(\"/kaggle/input\")\n    candidates = []\n    if input_root.exists():\n        candidates.extend(sorted(input_root.rglob(plan_csv_name)))\n    candidates.extend(sorted(Path.cwd().rglob(plan_csv_name)))\n    if not candidates:\n        raise FileNotFoundError(f\"Could not find {{plan_csv_name!r}} under /kaggle/input or current directory\")\n    return sorted([path.parents[1] if path.parent.name == \"configs\" else path.parent for path in candidates], key=lambda p: (len(str(p)), str(p)))[0]\n\nINPUT_BUNDLE_ROOT = find_input_bundle_root(PLAN_CSV_NAME)\nBUNDLE_ROOT = Path(\"/kaggle/working/v3_physical_worker_bundle\")\nFORCE_RECOPY_BUNDLE = False\nif FORCE_RECOPY_BUNDLE or not (BUNDLE_ROOT / \"scripts\" / \"run_v3_physical_kaggle_worker.py\").exists():\n    if BUNDLE_ROOT.exists():\n        shutil.rmtree(BUNDLE_ROOT)\n    shutil.copytree(INPUT_BUNDLE_ROOT, BUNDLE_ROOT)\nos.chdir(BUNDLE_ROOT)\nfor package_dir in [BUNDLE_ROOT / \"python_packages\", BUNDLE_ROOT / \"site_packages\"]:\n    if package_dir.exists():\n        text = str(package_dir)\n        if text not in sys.path:\n            sys.path.insert(0, text)\n        os.environ[\"PYTHONPATH\"] = text + os.pathsep + os.environ.get(\"PYTHONPATH\", \"\")\nprint(\"Input bundle root:\", INPUT_BUNDLE_ROOT)\nprint(\"Writable bundle root:\", BUNDLE_ROOT)\nprint(\"Worker:\", WORKER_ID)\n"""
        ),
        nbformat.v4.new_code_cell(_dependency_check_cell(allow_install=True)),
        nbformat.v4.new_code_cell(
            """import pandas as pd\nplan = pd.read_csv(BUNDLE_ROOT / \"configs\" / PLAN_CSV_NAME)\nprint(\"Plan rows:\", len(plan))\nprint(\"Area total:\", int(plan[\"area_count\"].sum()))\nprint(\"PF mode counts:\")\nprint(plan[\"pf_campaign_mode\"].value_counts().to_string())\nmatch = plan[plan[\"worker_id\"].astype(str).str.strip().eq(WORKER_ID)]\nif match.empty:\n    raise ValueError(f\"WORKER_ID={WORKER_ID!r} not found in {PLAN_CSV_NAME}\")\nrow = match.iloc[0]\nif str(row.get(\"pool\", \"\")).lower() != \"online\":\n    raise ValueError(f\"This is the online notebook, but {WORKER_ID} has pool={row.get('pool')!r}.\")\nprint(row[[\"worker_id\", \"pool\", \"area_count\", \"batch_count\", \"pf_campaign_mode\", \"timesteps\", \"class_balance_mode\"]].to_string())\n"""
        ),
        nbformat.v4.new_code_cell(_runtime_estimate_cell()),
        nbformat.v4.new_code_cell(_run_worker_cell(include_hf=True)),
        nbformat.v4.new_code_cell(_output_summary_cell()),
    ]
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata=_notebook_metadata()), path)


def _write_offline_operator_notebook(path: Path, default_worker_id: str, mode: object) -> None:
    cells = [
        nbformat.v4.new_markdown_cell(
            f"# Kaggle Offline V3 Balanced {mode.name} Worker\n\n"
            f"This notebook runs one offline worker from `{PLAN_NAME}` for campaign `{CAMPAIGN_NAME}`. "
            "Change only `WORKER_ID`. Offline workers do not upload to Hugging Face; download the output ZIP manually."
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path\nimport os\nimport shutil\nimport sys\n\nWORKER_ID = \"{default_worker_id}\"\nPLAN_CSV_NAME = \"{PLAN_NAME}\"\nPF_CAMPAIGN_MODE_OVERRIDE = \"{mode.name}\"\nRUN_REAL_PANDAPOWER_PF = True\nREUSE_EXISTING = True\nRUN_OPF_PROXY_LABELS = True\nOPF_PROXY_SCENARIO_FILTER = \"stress_or_non_safe\"\nOPF_PROXY_BINARY_ITERATIONS = 8\n\ndef find_input_bundle_root(plan_csv_name: str) -> Path:\n    input_root = Path(\"/kaggle/input\")\n    candidates = []\n    if input_root.exists():\n        candidates.extend(sorted(input_root.rglob(plan_csv_name)))\n    candidates.extend(sorted(Path.cwd().rglob(plan_csv_name)))\n    if not candidates:\n        raise FileNotFoundError(f\"Could not find {{plan_csv_name!r}} under /kaggle/input or current directory\")\n    return sorted([path.parents[1] if path.parent.name == \"configs\" else path.parent for path in candidates], key=lambda p: (len(str(p)), str(p)))[0]\n\nINPUT_BUNDLE_ROOT = find_input_bundle_root(PLAN_CSV_NAME)\nBUNDLE_ROOT = Path(\"/kaggle/working/v3_physical_worker_bundle\")\nFORCE_RECOPY_BUNDLE = False\nif FORCE_RECOPY_BUNDLE or not (BUNDLE_ROOT / \"scripts\" / \"run_v3_physical_kaggle_worker.py\").exists():\n    if BUNDLE_ROOT.exists():\n        shutil.rmtree(BUNDLE_ROOT)\n    shutil.copytree(INPUT_BUNDLE_ROOT, BUNDLE_ROOT)\nos.chdir(BUNDLE_ROOT)\nfor package_dir in [BUNDLE_ROOT / \"python_packages\", BUNDLE_ROOT / \"site_packages\"]:\n    if package_dir.exists():\n        text = str(package_dir)\n        if text not in sys.path:\n            sys.path.insert(0, text)\n        os.environ[\"PYTHONPATH\"] = text + os.pathsep + os.environ.get(\"PYTHONPATH\", \"\")\nprint(\"Input bundle root:\", INPUT_BUNDLE_ROOT)\nprint(\"Writable bundle root:\", BUNDLE_ROOT)\nprint(\"Worker:\", WORKER_ID)\n"""
        ),
        nbformat.v4.new_code_cell(
            """REQUIRED_PATHS = [\n    \"scripts/run_v3_physical_kaggle_worker.py\",\n    \"configs/\" + PLAN_CSV_NAME,\n    \"implementation_root/scenario_factory/v3/physical_smoke.py\",\n    \"implementation_root/scenario_factory/v3/canary_balance.py\",\n    \"implementation_root/surrogate/pf_opf_v2/class_policy.py\",\n    \"implementation_root/surrogate/pf_opf_v2/config.py\",\n    \"implementation_root/solver/run_pylovo_backbone_uprn_simbench_pf_labels.py\",\n    \"implementation_root/solver/run_pylovo_backbone_uprn_simbench_opf_proxy_labels.py\",\n    \"implementation_root/solver/stress_score.py\",\n    \"python_packages/pandapower\",\n    \"worker_inputs/\" + WORKER_ID + \"/physical_smoke_area_selection.parquet\",\n    \"worker_inputs/\" + WORKER_ID + \"/topology\",\n]\nmissing = []\nfor rel_path in REQUIRED_PATHS:\n    exists = (BUNDLE_ROOT / rel_path).exists()\n    print(f\"{rel_path}: {'OK' if exists else 'MISSING'}\")\n    if not exists:\n        missing.append(rel_path)\nif missing:\n    raise FileNotFoundError(\"Missing required offline package paths: \" + \", \".join(missing))\n"""
        ),
        nbformat.v4.new_code_cell(_dependency_check_cell(allow_install=False)),
        nbformat.v4.new_code_cell(
            """import pandas as pd\nplan = pd.read_csv(BUNDLE_ROOT / \"configs\" / PLAN_CSV_NAME)\nprint(\"Plan rows:\", len(plan))\nprint(\"Area total:\", int(plan[\"area_count\"].sum()))\nprint(\"PF mode counts:\")\nprint(plan[\"pf_campaign_mode\"].value_counts().to_string())\nmatch = plan[plan[\"worker_id\"].astype(str).str.strip().eq(WORKER_ID)]\nif match.empty:\n    raise ValueError(f\"WORKER_ID={WORKER_ID!r} not found in {PLAN_CSV_NAME}\")\nrow = match.iloc[0]\nif str(row.get(\"pool\", \"\")).lower() != \"offline\":\n    raise ValueError(f\"This is the offline notebook, but {WORKER_ID} has pool={row.get('pool')!r}.\")\nprint(row[[\"worker_id\", \"pool\", \"area_count\", \"batch_count\", \"pf_campaign_mode\", \"timesteps\", \"class_balance_mode\"]].to_string())\n"""
        ),
        nbformat.v4.new_code_cell(_runtime_estimate_cell()),
        nbformat.v4.new_code_cell(_run_worker_cell(include_hf=False)),
        nbformat.v4.new_code_cell(_output_summary_cell()),
    ]
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata=_notebook_metadata()), path)


def _dependency_check_cell(*, allow_install: bool) -> str:
    install_text = "True" if allow_install else "False"
    return f"""import importlib\nimport subprocess\nimport sys\n\nALLOW_NETWORK_PIP_INSTALL = {install_text}\nREQUIRED_MODULES = [\"pandas\", \"numpy\", \"pyarrow\", \"networkx\", \"scipy\", \"pandapower\", \"geopandas\", \"shapely\", \"pyproj\"]\nmissing = []\nfor module_name in REQUIRED_MODULES:\n    try:\n        importlib.import_module(module_name)\n    except Exception as exc:\n        missing.append((module_name, repr(exc)))\nif missing and ALLOW_NETWORK_PIP_INSTALL:\n    req = BUNDLE_ROOT / \"requirements_kaggle_runtime_install_missing_only.txt\"\n    if req.exists():\n        print(\"Trying online install from\", req)\n        subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-r\", str(req), \"--quiet\"], check=False)\nmissing_after = []\nfor module_name in REQUIRED_MODULES:\n    try:\n        importlib.import_module(module_name)\n    except Exception as exc:\n        missing_after.append((module_name, repr(exc)))\nif missing_after:\n    for name, err in missing_after:\n        print(\"Missing:\", name, err)\n    raise RuntimeError(\"Dependencies are missing for this Kaggle worker.\")\nprint(\"Dependency check passed.\")\n"""


def _runtime_estimate_cell() -> str:
    return """MEASURED_HOURS_PER_25_AREAS_FULL48 = 4 + 40 / 60\nselected_area_count = int(row[\"area_count\"])\ntimesteps = int(row.get(\"timesteps\", 48))\nestimated_hours = MEASURED_HOURS_PER_25_AREAS_FULL48 * selected_area_count / 25 * timesteps / 48\nprint(f\"Measured baseline: {MEASURED_HOURS_PER_25_AREAS_FULL48:.2f} hours / 25 areas / 48 steps\")\nprint(f\"Selected worker area count: {selected_area_count}\")\nprint(f\"Timesteps: {timesteps}\")\nprint(f\"Estimated PF runtime: {estimated_hours:.2f} hours before ZIP/output overhead\")\nprint(\"12-hour Kaggle cap buffer:\", f\"{12 - estimated_hours:.2f} hours\")\nif estimated_hours > 10.5:\n    print(\"WARNING: little runtime buffer. Consider a smaller worker or watch early ETA closely.\")\n"""


def _run_worker_cell(*, include_hf: bool) -> str:
    hf_args = """
cmd.extend([
    "--hf-repo-id", HF_REPO_ID,
    "--hf-path-prefix", HF_PATH_PREFIX,
    "--hf-token-env", HF_TOKEN_ENV,
    "--hf-upload-max-attempts", str(HF_UPLOAD_MAX_ATTEMPTS),
])
if FORCE_HF_UPLOAD:
    cmd.append("--force-hf-upload")
if NO_HF_UPLOAD:
    cmd.append("--no-hf-upload")
if STOP_ON_HF_UPLOAD_ERROR:
    cmd.append("--stop-on-hf-upload-error")
""" if include_hf else "cmd.append(\"--no-hf-upload\")\n"
    return f"""import subprocess\nimport sys\n\ncmd = [sys.executable, \"scripts/run_v3_physical_kaggle_worker.py\", \"--worker-id\", WORKER_ID, \"--plan-csv-name\", PLAN_CSV_NAME]\nif RUN_REAL_PANDAPOWER_PF:\n    cmd.append(\"--run-real-pandapower-pf\")\nelse:\n    cmd.append(\"--no-run-real-pandapower-pf\")\nif REUSE_EXISTING:\n    cmd.append(\"--reuse-existing\")\nif PF_CAMPAIGN_MODE_OVERRIDE.strip():\n    cmd.extend([\"--pf-campaign-mode\", PF_CAMPAIGN_MODE_OVERRIDE.strip()])\nif RUN_OPF_PROXY_LABELS:\n    cmd.append(\"--run-opf-proxy-labels\")\n    cmd.extend([\"--opf-proxy-scenario-filter\", OPF_PROXY_SCENARIO_FILTER])\n    cmd.extend([\"--opf-proxy-binary-iterations\", str(OPF_PROXY_BINARY_ITERATIONS)])\n{hf_args}\nprint(\"Running:\", \" \".join(cmd))\nresult = subprocess.run(cmd, cwd=str(BUNDLE_ROOT), env=dict(os.environ))\nprint(\"Exit code:\", result.returncode)\nif result.returncode != 0:\n    raise SystemExit(result.returncode)\n"""


def _output_summary_cell() -> str:
    return """import json\nimport pandas as pd\nprint(\"Output zips:\")\nfor path in sorted(BUNDLE_ROOT.glob(\"distributed_output_*.zip\")):\n    print(path, f\"{path.stat().st_size / 1024 / 1024:.1f} MB\")\nprint(\"Worker reports:\")\nreport_root = BUNDLE_ROOT / \"implementation_root\" / \"reports\" / \"scenario_factory_v3\"\nif report_root.exists():\n    for path in sorted(report_root.glob(WORKER_ID + \"_*\")):\n        print(path, f\"{path.stat().st_size / 1024:.1f} KB\")\nsnapshot_id = str(row.get(\"snapshot_id\"))\nsolver_roots = sorted((BUNDLE_ROOT / \"implementation_root\" / \"solver\").glob(f\"snapshot={snapshot_id}*\"))\nfor solver_root in solver_roots:\n    labels_path = solver_root / \"labels.parquet\"\n    if labels_path.exists():\n        labels = pd.read_parquet(labels_path)\n        print(\"Solver root:\", solver_root)\n        print(\"labels:\", len(labels))\n        for col in [\"primary_class_canonical\", \"primary_class\", \"primary_subclass\"]:\n            if col in labels:\n                print(col + \" counts:\")\n                print(labels[col].value_counts(dropna=False).to_string())\n    opf_root = solver_root / \"opf_proxy\"\n    report_path = opf_root / \"opf_proxy_report.json\"\n    if report_path.exists():\n        report = json.loads(report_path.read_text())\n        print(\"OPF proxy labels:\", report.get(\"label_count\", 0), \"valid:\", report.get(\"valid_for_training_count\", 0))\n        expected = [\n            \"opf_proxy_control_labels.parquet\",\n            \"opf_proxy_post_pf_node_labels.parquet\",\n            \"opf_proxy_post_pf_edge_labels.parquet\",\n            \"opf_proxy_objective_labels.parquet\",\n            \"opf_proxy_constraint_labels.parquet\",\n            \"opf_proxy_solver_status.parquet\",\n        ]\n        for name in expected:\n            path = opf_root / name\n            print(\" \", name, \"OK\" if path.exists() else \"MISSING\")\n"""


def write_docs(rows: list[dict]) -> None:
    from implementation_root.scenario_factory.v3.pf_modes import campaign_modes_dataframe, normalize_pf_campaign_mode

    mode = normalize_pf_campaign_mode(PF_CAMPAIGN_MODE)
    modes_frame = campaign_modes_dataframe()
    mode_cols = ["pf_campaign_mode", "pf_mode", "pf_detail_mode", "expected_pf_steps_per_scenario", "dataset_view"]
    modes_md = _markdown_table(modes_frame[mode_cols])
    readme = f"""# Kaggle V3 Physical {CAMPAIGN_NAME} Package

This package runs a V3 physical distributed campaign.

## PF Campaign Mode

- PF campaign mode: `{mode.name}`
- PF worker mode: `{mode.pf_mode}`
- PF detail mode: `{mode.pf_detail_mode}`
- Class-balance mode: `{rows[0].get("class_balance_mode", "standard") if rows else "standard"}`
- Expected PF solves per scenario: `{mode.expected_pf_steps_per_scenario}`
- Dataset view: `{mode.dataset_view}`
- Claim boundary: {mode.claim_boundary}
- Recommended use: {mode.recommended_use}
- Kaggle guidance: {mode.kaggle_guidance}

## Worker Plan

- Total workers: {len(rows)}
- Online workers: `{ONLINE_WORKER_PREFIX}001` .. `{ONLINE_WORKER_PREFIX}{WORKER_COUNT_ONLINE:03d}`
- Offline workers: `{OFFLINE_WORKER_PREFIX}001` .. `{OFFLINE_WORKER_PREFIX}{WORKER_COUNT_OFFLINE:03d}`
- Class-balance mode: `{rows[0].get("class_balance_mode", "standard") if rows else "standard"}`
- Online workers in this package: {sum(1 for row in rows if row["pool"] == "online")}
- Offline workers in this package: {sum(1 for row in rows if row["pool"] == "offline")}
- Campaign: `{CAMPAIGN_NAME}`
- Total areas: {sum(int(row["area_count"]) for row in rows)}
- Scenario families per area: 14
- Expected labels: {sum(int(row["scenario_count_expected"]) for row in rows)}
- Expected PF solves: {sum(int(row["expected_pf_runs"]) for row in rows)}

Online workers are marked for Hugging Face upload. Offline workers create local output zips for manual Kaggle download.

Use the `wave` column in the plan CSV when there are more workers than concurrent Kaggle slots.

If the output folder name contains `_40workers`, treat that as a historical 40-concurrent-slot naming convention. The plan CSV and this README are authoritative for the actual worker count.

## Temporal PF And OPF Training Contract

The generated workers are intended for temporal surrogate training, not only class-count analysis.

Each completed batch writes the temporal PF inputs and targets:

- `scenario_manifest.parquet`
- `injection_timeseries.parquet`
- `electrical_nodes.parquet`
- `electrical_edges.parquet`
- `labels.parquet`
- `pf_node_labels.parquet`
- `pf_edge_labels.parquet`
- `per_step_summary.parquet`
- `timeseries_margins.parquet`

The operator notebooks default `RUN_OPF_PROXY_LABELS = True`, so each completed batch also writes the OPF proxy target contract under `solver/.../opf_proxy/`:

- `opf_proxy_control_labels.parquet`
- `opf_proxy_post_pf_node_labels.parquet`
- `opf_proxy_post_pf_edge_labels.parquet`
- `opf_proxy_objective_labels.parquet`
- `opf_proxy_constraint_labels.parquet`
- `opf_proxy_solver_status.parquet`

The OPF proxy is the deterministic EV curtailment/served-fraction proxy. It is suitable as the first OPF-surrogate target set, while true time-granular EV load shifting remains a later label-generation extension.

## Kaggle Usage

1. Upload this folder as a Kaggle dataset.
2. Open `notebooks/kaggle_v3_physical_worker_online.ipynb` for online workers, or `notebooks/kaggle_v3_physical_worker_offline.ipynb` for offline workers. The generic `notebooks/kaggle_v3_physical_worker.ipynb` is also kept for compatibility.
3. Change `WORKER_ID` only.
4. Run all cells.

## Hugging Face Upload

- Repo: `AIsekai/lv-twin-checkpoints`
- Path prefix: `pylovo_backbone_uprn_simbench/v3_physical_{CAMPAIGN_NAME}`
- Token entry: paste the short-lived repo-scoped token into `HF_TOKEN = ""` in the notebook.

The token is **not** stored in this package. Paste it manually into `HF_TOKEN = ""` in the notebook. The notebook copies that value into the current Python process variable named `HF_TOKEN` only so the worker can read it through `--hf-token-env`; this does not require Kaggle Secrets or a preconfigured environment variable.
Online workers upload to Hugging Face. Offline workers still write local output zips for manual download.

The worker uses its own compact `worker_inputs/<worker_id>` topology slice and does not rebuild the whole local topology.

## Claim Boundary

This is a physical secondary-area LV PF campaign. It does not claim hidden UKPN underground LV cable truth.

## Available Mode Contracts

{modes_md}
"""
    (PACKAGE_ROOT / "README.md").write_text(readme, encoding="utf-8")
    cells_md = f"""# Notebook Cells For V3 Physical {CAMPAIGN_NAME}

Use the generated notebook:

`notebooks/kaggle_v3_physical_worker.ipynb`

Change only:

```python
WORKER_ID = "{DEFAULT_WORKER_ID}"  # See configs/{PLAN_NAME}; run workers by wave.
```

The notebook locates the read-only package under `/kaggle/input`, copies it to `/kaggle/working/v3_physical_worker_bundle`, bootstraps bundled `python_packages`, runs `scripts/run_v3_physical_kaggle_worker.py` from the writable copy, and writes a `distributed_output_*.zip`.

Package mode: `{mode.name}`.
"""
    (PACKAGE_ROOT / f"notebook_cells_for_v3_physical_{CAMPAIGN_NAME}.md").write_text(cells_md, encoding="utf-8")
    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package_root": str(PACKAGE_ROOT),
        "plan_csv": str(PACKAGE_ROOT / "configs" / PLAN_NAME),
        "worker_count": len(rows),
        "online_workers": WORKER_COUNT_ONLINE,
        "offline_workers": WORKER_COUNT_OFFLINE,
        "area_count": int(sum(int(row["area_count"]) for row in rows)),
        "scenario_count_expected": int(sum(int(row["scenario_count_expected"]) for row in rows)),
        "expected_pf_runs": int(sum(int(row["expected_pf_runs"]) for row in rows)),
        "campaign_name": CAMPAIGN_NAME,
        "pf_campaign_mode": mode.name,
        "pf_mode": mode.pf_mode,
        "pf_detail_mode": mode.pf_detail_mode,
        "opf_proxy_default_enabled_in_notebooks": True,
        "opf_proxy_scenario_filter": "stress_or_non_safe",
        "temporal_training_contract": [
            "scenario_manifest.parquet",
            "injection_timeseries.parquet",
            "electrical_nodes.parquet",
            "electrical_edges.parquet",
            "labels.parquet",
            "pf_node_labels.parquet",
            "pf_edge_labels.parquet",
            "per_step_summary.parquet",
            "timeseries_margins.parquet",
        ],
        "opf_proxy_training_contract": [
            "opf_proxy/opf_proxy_control_labels.parquet",
            "opf_proxy/opf_proxy_post_pf_node_labels.parquet",
            "opf_proxy/opf_proxy_post_pf_edge_labels.parquet",
            "opf_proxy/opf_proxy_objective_labels.parquet",
            "opf_proxy/opf_proxy_constraint_labels.parquet",
            "opf_proxy/opf_proxy_solver_status.parquet",
        ],
        "claim_boundary": f"Physical secondary-area LV {mode.name} campaign; not hidden UKPN LV cable truth. {mode.claim_boundary}",
    }
    (PACKAGE_ROOT / "configs" / f"{Path(PLAN_NAME).stem}_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def _class_share_hint_for_mode(class_balance_mode: str) -> dict[str, float]:
    mode = str(class_balance_mode or "standard").strip().lower()
    if mode == "empirical_balanced_v2":
        return {
            "safe": 0.2791,
            "near": 0.3242,
            "violation": 0.3253,
            "infeasible": 1.0 / 14.0,
        }
    if mode == "boundary_heavy_recovery":
        return {
            "safe": 0.38461538461538464,
            "near": 0.3076923076923077,
            "violation": 0.3076923076923077,
            "infeasible": 1.0 / 14.0,
        }
    return {"safe": 0.33, "near": 0.33, "violation": 0.33, "infeasible": 0.0}


def build_boundary_heavy_recovery_package() -> None:
    """Add the 51-row rv3 recovery plan to the existing remaining package.

    This mode is intentionally additive. It does not delete the old 69-worker
    remaining plan or its worker inputs; it writes a new config and new compact
    worker inputs for the known missing 10-area batches only.
    """

    global CAMPAIGN_NAME, PLAN_NAME, PF_CAMPAIGN_MODE, WORKER_COUNT_ONLINE, WORKER_COUNT_OFFLINE
    global ONLINE_PARALLEL_SLOTS, OFFLINE_PARALLEL_SLOTS, ONLINE_WORKER_PREFIX, OFFLINE_WORKER_PREFIX, DEFAULT_WORKER_ID

    CAMPAIGN_NAME = RECOVERY_CAMPAIGN_NAME
    PLAN_NAME = RECOVERY_PLAN_NAME
    PF_CAMPAIGN_MODE = "all48"
    WORKER_COUNT_ONLINE = 12
    WORKER_COUNT_OFFLINE = 39
    ONLINE_PARALLEL_SLOTS = 40
    OFFLINE_PARALLEL_SLOTS = 45
    ONLINE_WORKER_PREFIX = "rv3on"
    OFFLINE_WORKER_PREFIX = "rv3fof"
    DEFAULT_WORKER_ID = "rv3on001"

    PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
    copy_code_and_data()
    rows = _recovery_worker_rows()
    configs = PACKAGE_ROOT / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(configs / PLAN_NAME, index=False)
    _write_recovery_worker_inputs(rows)
    write_kaggle_notebook()
    write_operator_notebooks(rows)
    write_docs(rows)
    _write_recovery_report(rows)
    print(json.dumps({
        "package_root": str(PACKAGE_ROOT),
        "plan_csv": str(configs / PLAN_NAME),
        "workers": len(rows),
        "online_workers": sum(1 for row in rows if row["pool"] == "online"),
        "offline_workers": sum(1 for row in rows if row["pool"] == "offline"),
        "areas": int(sum(row["area_count"] for row in rows)),
        "expected_labels": int(sum(row["scenario_count_expected"] for row in rows)),
        "expected_pf_runs": int(sum(row["expected_pf_runs"] for row in rows)),
        "campaign_name": CAMPAIGN_NAME,
        "class_balance_mode": "boundary_heavy_recovery",
    }, indent=2))


def _recovery_worker_rows() -> list[dict]:
    from implementation_root.scenario_factory.v3.pf_modes import normalize_pf_campaign_mode

    source_plan = _remaining_source_plan()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mode = normalize_pf_campaign_mode("all48")
    rows: list[dict] = []
    online_index = 0
    offline_index = 0
    missing_map = {**RECOVERY_FULL_RERUN_WORKERS, **RECOVERY_PARTIAL_MISSING_BATCHES}
    for source_worker_id in sorted(missing_map, key=_recovery_sort_key):
        source = source_plan[source_plan["worker_id"].astype(str).eq(source_worker_id)]
        if source.empty:
            raise ValueError(f"Recovery source worker not found in remaining plan: {source_worker_id}")
        source_row = source.iloc[0]
        source_areas = json.loads(str(source_row["area_ids_json"]))
        pool = str(source_row["pool"])
        for source_batch_index in missing_map[source_worker_id]:
            area_ids = source_areas[int(source_batch_index) * 10 : int(source_batch_index + 1) * 10]
            if not area_ids:
                continue
            if pool == "online":
                online_index += 1
                worker_id = f"rv3on{online_index:03d}"
                slot = online_index
                upload = True
                parallel_slots = ONLINE_PARALLEL_SLOTS
            else:
                offline_index += 1
                worker_id = f"rv3fof{offline_index:03d}"
                slot = offline_index
                upload = False
                parallel_slots = OFFLINE_PARALLEL_SLOTS
            slot_in_wave = ((slot - 1) % max(parallel_slots, 1)) + 1
            wave = ((slot - 1) // max(parallel_slots, 1)) + 1
            rows.append({
                "worker_id": worker_id,
                "pool": pool,
                "wave": int(wave),
                "account_group": f"{pool}_account_{((slot_in_wave - 1) // 5) + 1}",
                "account_slot": ((slot_in_wave - 1) % 5) + 1,
                "area_count": int(len(area_ids)),
                "batch_size_areas": int(len(area_ids)),
                "batch_count": 1,
                "scenario_count_expected": int(len(area_ids) * 14),
                "expected_pf_runs": int(len(area_ids) * 14 * mode.expected_pf_steps_per_scenario),
                "snapshot_id": f"pf_surrogate_v3_physical_{RECOVERY_CAMPAIGN_NAME}_{worker_id}",
                "scenario_suite": "pf_surrogate_v3",
                "pf_campaign_mode": mode.name,
                "pf_detail_mode": mode.pf_detail_mode,
                "pf_mode": mode.pf_mode,
                "pf_expected_steps_per_scenario": mode.expected_pf_steps_per_scenario,
                "timesteps": mode.expected_pf_steps_per_scenario,
                "pf_dataset_view": mode.dataset_view,
                "pf_claim_boundary": mode.claim_boundary,
                "run_real_pandapower_pf": True,
                "upload_to_hf_recommended": bool(upload),
                "class_balance_mode": "boundary_heavy_recovery",
                "scenario_family_mode": "v3_boundary_heavy_recovery_14_family",
                "class_policy_target_version": "class_policy_v1_2026_05_28",
                "balanced_canary_reference": "sampled6_i02_safe38_near31_violation31_infeasible7_all_subclasses_present",
                "area_ids_json": json.dumps([str(value) for value in area_ids]),
                "task_ranges": f"source_worker={source_worker_id};source_batch={source_batch_index};explicit_area_ids:{len(area_ids)}",
                "source_parent_worker_id": source_worker_id,
                "source_legacy_worker_id": str(source_row.get("source_legacy_workers_json", source_row.get("legacy_worker_id", ""))),
                "source_batch_index": int(source_batch_index),
                "source_pdf_status": str(source_row.get("pdf_status", "")),
                "source_remaining_status": str(source_row.get("remaining_status", "")),
                "status_policy": "rv3_boundary_heavy_recovery_known_missing_red_or_partial_excluding_yellow",
                "created_at_utc": created_at,
            })
    if online_index != 12 or offline_index != 39 or len(rows) != 51:
        raise RuntimeError(f"Unexpected recovery allocation: online={online_index}, offline={offline_index}, rows={len(rows)}")
    return rows


def _remaining_source_plan() -> pd.DataFrame:
    candidates = sorted((PACKAGE_ROOT / "configs").glob("shards_v3_physical_remaining3446*_pdf_status_3446areas.csv"))
    if not candidates:
        raise FileNotFoundError(f"No remaining3446 source plan found under {PACKAGE_ROOT / 'configs'}")
    return pd.read_csv(candidates[0])


def _recovery_sort_key(worker_id: str) -> tuple[int, int]:
    pool_order = 0 if "_online_" in worker_id else 1
    number = int(worker_id.rsplit("_", 1)[-1])
    full_rerun_order = 0 if worker_id in RECOVERY_FULL_RERUN_WORKERS else 1
    return (pool_order, full_rerun_order, number)


def _write_recovery_worker_inputs(rows: list[dict]) -> None:
    from implementation_root.scenario_factory.v3.physical_smoke import write_smoke_topology_snapshot

    for row in rows:
        source_worker_id = row["source_parent_worker_id"]
        source_root = PACKAGE_ROOT / "worker_inputs" / source_worker_id
        source_selection_path = source_root / "physical_smoke_area_selection.parquet"
        source_topology = source_root / "topology"
        if not source_selection_path.exists():
            raise FileNotFoundError(source_selection_path)
        if not source_topology.exists():
            raise FileNotFoundError(source_topology)
        source_selection = pd.read_parquet(source_selection_path)
        area_ids = [str(value) for value in json.loads(row["area_ids_json"])]
        chunk = source_selection[source_selection["secondary_area_id"].astype(str).isin(area_ids)].copy()
        if len(chunk) != len(area_ids):
            raise ValueError(f"{row['worker_id']} expected {len(area_ids)} areas from {source_worker_id}, found {len(chunk)}")
        chunk["topology_root"] = str(source_topology)
        worker_root = PACKAGE_ROOT / "worker_inputs" / row["worker_id"]
        worker_root.mkdir(parents=True, exist_ok=True)
        (worker_root / "worker_input_manifest.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        write_smoke_topology_snapshot(chunk, worker_root / "topology")
        packaged_chunk = chunk.copy()
        packaged_chunk["topology_root"] = "__BUNDLED_WORKER_TOPOLOGY__"
        packaged_chunk["topology_root_name"] = "worker_inputs/<worker_id>/topology"
        packaged_chunk.to_parquet(worker_root / "physical_smoke_area_selection.parquet", index=False)


def _write_recovery_report(rows: list[dict]) -> None:
    configs = PACKAGE_ROOT / "configs"
    frame = pd.DataFrame(rows)
    summary = {
        "campaign_name": RECOVERY_CAMPAIGN_NAME,
        "plan_name": RECOVERY_PLAN_NAME,
        "worker_count": int(len(frame)),
        "area_count": int(frame["area_count"].sum()),
        "scenario_count_expected": int(frame["scenario_count_expected"].sum()),
        "expected_pf_runs": int(frame["expected_pf_runs"].sum()),
        "online_workers": int((frame["pool"] == "online").sum()),
        "offline_workers": int((frame["pool"] == "offline").sum()),
        "online_worker_ids": [row["worker_id"] for row in rows if row["pool"] == "online"],
        "offline_worker_ids": [row["worker_id"] for row in rows if row["pool"] == "offline"],
        "class_balance_mode": "boundary_heavy_recovery",
        "yellow_unknown_policy": "excluded_until_partner_status_is_confirmed",
    }
    (configs / f"{Path(RECOVERY_PLAN_NAME).stem}_recovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# RV3 Boundary-Heavy Recovery Plan",
        "",
        f"- Campaign: `{RECOVERY_CAMPAIGN_NAME}`",
        f"- Plan CSV: `{RECOVERY_PLAN_NAME}`",
        f"- Workers: `{summary['worker_count']}` (`{summary['online_workers']}` online, `{summary['offline_workers']}` offline)",
        f"- Areas: `{summary['area_count']}`",
        f"- Expected labels: `{summary['scenario_count_expected']}`",
        f"- Expected all48 PF solves: `{summary['expected_pf_runs']}`",
        "- Worker IDs: `rv3on001..rv3on012`, `rv3fof001..rv3fof039`",
        "- Class-balance mode: `boundary_heavy_recovery`",
        "- Yellow/partner-unknown workers are excluded from this first recovery package.",
        "",
        "This recovery package is boundary-training-heavy. It should improve NEAR/VIOLATION coverage, but it is not a real-world class-prior estimate.",
    ]
    (configs / f"{Path(RECOVERY_PLAN_NAME).stem}_recovery_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area-count", type=int, default=500)
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--plan-name", default=None)
    parser.add_argument("--campaign-name", default=None)
    parser.add_argument("--pf-campaign-mode", default="peak_critical", help="peak_critical, sampled6, sampled12, all48, or all96.")
    parser.add_argument("--online-workers", type=int, default=20)
    parser.add_argument("--offline-workers", type=int, default=20)
    parser.add_argument("--online-worker-prefix", default=None)
    parser.add_argument("--offline-worker-prefix", default=None)
    parser.add_argument("--online-parallel-slots", type=int, default=None)
    parser.add_argument("--offline-parallel-slots", type=int, default=None)
    parser.add_argument("--class-balance-mode", default="standard", choices=["standard", "boundary_heavy_recovery", "empirical_balanced_v2"])
    parser.add_argument("--scenario-family-mode", default=None)
    parser.add_argument("--batch-size-areas", type=int, default=10)
    parser.add_argument("--timesteps", type=int, default=None, help="Override generated timesteps; use 96 with --pf-campaign-mode all96.")
    parser.add_argument("--balanced-canary-reference", default=None)
    parser.add_argument(
        "--source-worker-input-root",
        type=Path,
        default=None,
        help="Optional existing package worker_inputs directory to reuse as topology source after a Windows reinstall.",
    )
    parser.add_argument(
        "--source-selection-parquet",
        type=Path,
        default=None,
        help="Optional physical_smoke_area_selection parquet to reuse, remapping topology roots by topology_root_name.",
    )
    parser.add_argument(
        "--topology-search-root",
        type=Path,
        default=None,
        help="Topology root search base used with --source-selection-parquet.",
    )
    parser.add_argument("--recovery-boundary-heavy", action="store_true", help="Add the rv3 51-worker boundary-heavy recovery plan to the package root.")
    return parser.parse_args()


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in cols) + " |")
    return "\n".join(lines)


def _selection_from_worker_inputs(worker_input_root: Path, area_count: int) -> pd.DataFrame:
    worker_input_root = Path(worker_input_root)
    if not worker_input_root.exists():
        raise FileNotFoundError(worker_input_root)
    frames: list[pd.DataFrame] = []
    for selection_path in sorted(worker_input_root.glob("*/physical_smoke_area_selection.parquet")):
        worker_root = selection_path.parent
        topology_root = worker_root / "topology"
        if not topology_root.exists():
            continue
        frame = pd.read_parquet(selection_path)
        if frame.empty:
            continue
        frame = frame.copy()
        frame["topology_root"] = str(topology_root)
        frame["topology_root_name"] = topology_root.name
        frame["source_worker_input_id"] = worker_root.name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No usable worker input selections found under {worker_input_root}")
    selected = pd.concat(frames, ignore_index=True)
    selected = selected.drop_duplicates(subset=["secondary_area_id"], keep="first").reset_index(drop=True)
    if len(selected) < area_count:
        raise ValueError(f"Requested {area_count} areas but only found {len(selected)} reusable worker-input areas")
    return selected.head(area_count).copy()


def _selection_from_existing_selection(
    selection_path: Path,
    *,
    area_count: int,
    topology_search_root: Path,
) -> pd.DataFrame:
    selection_path = Path(selection_path)
    topology_search_root = Path(topology_search_root)
    if not selection_path.exists():
        raise FileNotFoundError(selection_path)
    if not topology_search_root.exists():
        raise FileNotFoundError(topology_search_root)
    selected = pd.read_parquet(selection_path)
    required_columns = {"secondary_area_id", "topology_root", "topology_root_name"}
    missing_columns = sorted(required_columns - set(selected.columns))
    if missing_columns:
        raise ValueError(f"{selection_path} is missing required columns: {missing_columns}")
    selected = selected.drop_duplicates(subset=["secondary_area_id"], keep="first").reset_index(drop=True)
    topology_index = _topology_root_index(topology_search_root)

    remapped_roots: list[str] = []
    unresolved: list[dict[str, str]] = []
    for row in selected.to_dict(orient="records"):
        source_root = Path(str(row.get("topology_root", "")))
        source_name = str(row.get("topology_root_name") or source_root.name).strip()
        if _usable_topology_root(source_root):
            remapped_roots.append(str(source_root))
            continue
        candidates = topology_index.get(source_name, [])
        if candidates:
            remapped_roots.append(str(candidates[0]))
        else:
            unresolved.append(
                {
                    "secondary_area_id": str(row.get("secondary_area_id", "")),
                    "topology_root_name": source_name,
                }
            )
            remapped_roots.append("")
    if unresolved:
        sample = unresolved[:10]
        raise FileNotFoundError(
            f"Could not remap {len(unresolved)} topology roots from {selection_path}; examples={sample}"
        )

    selected = selected.copy()
    selected["topology_root"] = remapped_roots
    selected["topology_root_name"] = [Path(root).name for root in remapped_roots]
    selected["source_selection_path"] = str(selection_path)
    selected["source_selection_topology_remapped"] = True
    verified = _filter_selection_to_present_areas(selected)
    if len(verified) < area_count:
        raise ValueError(
            f"Requested {area_count} areas but only {len(verified)} remapped areas were present in topology files"
        )
    return verified.head(area_count).copy().reset_index(drop=True)


def _topology_root_index(topology_search_root: Path) -> dict[str, list[Path]]:
    search_bases = _topology_search_bases(topology_search_root)
    roots_by_name: dict[str, list[Path]] = {}
    seen: set[Path] = set()
    for base in search_bases:
        if not base.exists():
            continue
        for nodes_path in base.rglob("electrical_nodes.parquet"):
            root = nodes_path.parent
            if root in seen or not _usable_topology_root(root):
                continue
            seen.add(root)
            roots_by_name.setdefault(root.name, []).append(root)
    for name, roots in roots_by_name.items():
        roots_by_name[name] = sorted(roots, key=_topology_root_preference_key)
    return roots_by_name


def _topology_search_bases(topology_search_root: Path) -> list[Path]:
    root = Path(topology_search_root)
    project_candidates = [
        root / "implementation_root" / "topology" / "phase3_9",
        root / "data" / "digital_twin_outputs",
    ]
    candidates = [candidate for candidate in project_candidates if candidate.exists()] or [root]
    bases: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate.exists():
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                bases.append(candidate)
    return bases


def _topology_root_preference_key(path: Path) -> tuple[int, int, str]:
    text = str(path).replace("\\", "/").lower()
    if "/implementation_root/topology/phase3_9/" in text:
        tier = 0
    elif "/data/digital_twin_outputs/" in text:
        tier = 1
    else:
        tier = 2
    return (tier, len(text), text)


def _usable_topology_root(path: Path) -> bool:
    try:
        return (
            path.exists()
            and (path / "electrical_nodes.parquet").exists()
            and (path / "electrical_edges.parquet").exists()
        )
    except OSError:
        return False


def _filter_selection_to_present_areas(selected: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for topology_root, group in selected.groupby("topology_root", dropna=True, sort=False):
        root = Path(str(topology_root))
        if not _usable_topology_root(root):
            continue
        try:
            nodes = pd.read_parquet(root / "electrical_nodes.parquet", columns=["secondary_area_id"])
        except Exception:
            continue
        present = set(nodes["secondary_area_id"].astype(str))
        keep = group[group["secondary_area_id"].astype(str).isin(present)].copy()
        if not keep.empty:
            frames.append(keep)
    if not frames:
        return selected.iloc[0:0].copy()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["secondary_area_id"], keep="first")


def main() -> None:
    global PACKAGE_ROOT, PLAN_NAME, TOTAL_AREA_COUNT, CAMPAIGN_NAME, PF_CAMPAIGN_MODE, WORKER_COUNT_ONLINE, WORKER_COUNT_OFFLINE
    global ONLINE_WORKER_PREFIX, OFFLINE_WORKER_PREFIX, ONLINE_PARALLEL_SLOTS, OFFLINE_PARALLEL_SLOTS
    global CLASS_BALANCE_MODE, SCENARIO_FAMILY_MODE, BATCH_SIZE_AREAS, TIMESTEPS_OVERRIDE, BALANCED_CANARY_REFERENCE, DEFAULT_WORKER_ID

    args = parse_args()
    from implementation_root.scenario_factory.v3.pf_modes import normalize_pf_campaign_mode

    TOTAL_AREA_COUNT = int(args.area_count)
    PF_CAMPAIGN_MODE = normalize_pf_campaign_mode(args.pf_campaign_mode).name
    WORKER_COUNT_ONLINE = int(args.online_workers)
    WORKER_COUNT_OFFLINE = int(args.offline_workers)
    ONLINE_WORKER_PREFIX = args.online_worker_prefix or ONLINE_WORKER_PREFIX
    OFFLINE_WORKER_PREFIX = args.offline_worker_prefix or OFFLINE_WORKER_PREFIX
    ONLINE_PARALLEL_SLOTS = int(args.online_parallel_slots or WORKER_COUNT_ONLINE)
    OFFLINE_PARALLEL_SLOTS = int(args.offline_parallel_slots or WORKER_COUNT_OFFLINE)
    CLASS_BALANCE_MODE = str(args.class_balance_mode)
    SCENARIO_FAMILY_MODE = args.scenario_family_mode or (
        "v3_boundary_heavy_canonical_balanced_14_family"
        if CLASS_BALANCE_MODE == "boundary_heavy_recovery"
        else "v3_empirical_balanced_v2_14_family"
        if CLASS_BALANCE_MODE == "empirical_balanced_v2"
        else "v3_current_14_family"
    )
    BATCH_SIZE_AREAS = max(1, int(args.batch_size_areas))
    TIMESTEPS_OVERRIDE = int(args.timesteps) if args.timesteps is not None else None
    BALANCED_CANARY_REFERENCE = args.balanced_canary_reference or (
        "sampled6_i02_safe38_near31_violation31_infeasible7_all_subclasses_present"
        if CLASS_BALANCE_MODE == "boundary_heavy_recovery"
        else "manual_5worker_empirical_recipe_safe30_near35_violation35_converged_infeasible7_all"
        if CLASS_BALANCE_MODE == "empirical_balanced_v2"
        else "none"
    )
    CAMPAIGN_NAME = args.campaign_name or f"eligible{TOTAL_AREA_COUNT}"
    PACKAGE_ROOT = args.package_root or PROJECT_ROOT / f"kaggle_v3_physical_{CAMPAIGN_NAME}_40workers"
    PLAN_NAME = args.plan_name or f"shards_v3_physical_{CAMPAIGN_NAME}_40workers.csv"
    DEFAULT_WORKER_ID = f"{ONLINE_WORKER_PREFIX}001"
    if args.recovery_boundary_heavy:
        if args.package_root is None:
            PACKAGE_ROOT = PROJECT_ROOT / "kaggle_v3_physical_remaining_v3b_all48_b50_pdf_status_3446areas"
        build_boundary_heavy_recovery_package()
        return
    from implementation_root.scenario_factory.v3.physical_smoke import select_physical_smoke_areas

    reset_package_root()
    copy_code_and_data()
    if args.source_selection_parquet is not None:
        selected = _selection_from_existing_selection(
            args.source_selection_parquet,
            area_count=TOTAL_AREA_COUNT,
            topology_search_root=args.topology_search_root or PROJECT_ROOT,
        )
        rejected = pd.DataFrame(columns=list(selected.columns) + ["rejection_reason"])
    elif args.source_worker_input_root is not None:
        selected = _selection_from_worker_inputs(args.source_worker_input_root, TOTAL_AREA_COUNT)
        rejected = pd.DataFrame(columns=list(selected.columns) + ["rejection_reason"])
    else:
        selected, rejected = select_physical_smoke_areas(
            report_root=REPORT_ROOT,
            topology_search_root=PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9",
            area_count=TOTAL_AREA_COUNT,
        )
    selected.to_parquet(PACKAGE_ROOT / f"physical_smoke_area_selection_{TOTAL_AREA_COUNT}.parquet", index=False)
    rejected.to_parquet(PACKAGE_ROOT / f"physical_smoke_rejections_{TOTAL_AREA_COUNT}.parquet", index=False)
    rows = worker_rows(selected)
    configs = PACKAGE_ROOT / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(configs / PLAN_NAME, index=False)
    write_worker_inputs(rows, selected)
    write_kaggle_notebook()
    write_operator_notebooks(rows)
    write_docs(rows)
    print(json.dumps({
        "package_root": str(PACKAGE_ROOT),
        "plan_csv": str(configs / PLAN_NAME),
        "workers": len(rows),
        "areas": int(len(selected)),
        "expected_labels": int(len(selected) * 14),
        "expected_pf_runs": int(sum(int(row["expected_pf_runs"]) for row in rows)),
        "campaign_name": CAMPAIGN_NAME,
        "pf_campaign_mode": PF_CAMPAIGN_MODE,
    }, indent=2))


if __name__ == "__main__":
    main()
