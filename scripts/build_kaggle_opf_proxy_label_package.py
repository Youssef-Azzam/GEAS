"""Build a Kaggle-ready package for OPF-proxy label workers.

The package is intentionally different from the physical PF workers:

- it does not generate new scenarios;
- it does not rerun the original PF campaign;
- it scans mounted/extracted PF-ready data roots;
- it writes only nested ``opf_proxy`` label files as an overlay zip.

Upload the generated folder as a Kaggle dataset, mount one or more datasets
containing extracted PF-ready roots, then run the included notebook.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import nbformat
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PACKAGE_ROOT = PROJECT_ROOT / "kaggle_opf_proxy_label_workers"
PLAN_NAME = "opf_proxy_label_worker_plan.csv"
DEFAULT_WORKER_ID = "opf_proxy_001"
WORKER_COUNT = 5
DEFAULT_MAX_SCENARIOS_PER_WORKER = 100
DEFAULT_SCENARIO_FILTER = "stress_or_non_safe"
DEFAULT_BINARY_ITERATIONS = 8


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


def write_plan() -> pd.DataFrame:
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for idx in range(1, WORKER_COUNT + 1):
        rows.append(
            {
                "worker_id": f"opf_proxy_{idx:03d}",
                "max_roots": 1,
                "max_scenarios": DEFAULT_MAX_SCENARIOS_PER_WORKER,
                "scenario_filter": DEFAULT_SCENARIO_FILTER,
                "binary_iterations": DEFAULT_BINARY_ITERATIONS,
                "include_regex": "all48|balanced|remaining|empirical|full4395|v3",
                "exclude_regex": "smoke|canary|sampled6",
                "snapshot_ids": "",
                "created_at_utc": created_at,
                "note": "Canary row. Leave snapshot_ids blank to use first discoverable PF-ready root, or set pipe-separated snapshot ids.",
            }
        )
    plan = pd.DataFrame(rows)
    config_root = PACKAGE_ROOT / "configs"
    config_root.mkdir(parents=True, exist_ok=True)
    plan.to_csv(config_root / PLAN_NAME, index=False)
    return plan


def copy_code() -> None:
    copy_file(PROJECT_ROOT / "scripts" / "run_opf_proxy_kaggle_worker.py", PACKAGE_ROOT / "scripts" / "run_opf_proxy_kaggle_worker.py")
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


def write_notebook() -> None:
    notebook_root = PACKAGE_ROOT / "notebooks"
    notebook_root.mkdir(parents=True, exist_ok=True)
    cells = [
        nbformat.v4.new_markdown_cell(
            "# OPF Proxy Label Worker\n\n"
            "This notebook generates only EV demand-response OPF-proxy labels from existing PF-ready roots. "
            "It does not rebuild scenarios and does not rerun the original PF campaign. Mount this package "
            "plus one or more datasets containing extracted V3 PF roots."
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path
import os
import shutil
import sys

WORKER_ID = "{DEFAULT_WORKER_ID}"
PLAN_CSV_NAME = "{PLAN_NAME}"

# Canary default: generate up to 100 OPF scenario labels from one discoverable PF root.
# For a full worker, set MAX_SCENARIOS_OVERRIDE = 0 and choose snapshot_ids in the plan CSV
# or use INCLUDE_REGEX to target the mounted PF dataset.
MAX_SCENARIOS_OVERRIDE = {DEFAULT_MAX_SCENARIOS_PER_WORKER}
MAX_ROOTS_OVERRIDE = 1
SCENARIO_FILTER = "{DEFAULT_SCENARIO_FILTER}"  # stress_or_non_safe, stress_only, mixed_safe_near_violation, all
BINARY_ITERATIONS = {DEFAULT_BINARY_ITERATIONS}
SOURCE_VM_PU = 1.02
INCLUDE_REGEX = "all48|balanced|remaining|empirical|full4395|v3"
EXCLUDE_REGEX = "smoke|canary|sampled6"
OVERWRITE_EXISTING_OPF = False
INVENTORY_ONLY = False

HF_REPO_ID = ""  # Optional dataset repo id for uploading output zips.
HF_PATH_PREFIX = "pylovo_backbone_uprn_simbench/opf_proxy_labels"
HF_TOKEN = ""  # Optional. Prefer Kaggle Secrets when possible.
if HF_TOKEN.strip():
    os.environ["HF_TOKEN"] = HF_TOKEN.strip()


def find_input_bundle_root(plan_csv_name: str) -> Path:
    candidates = []
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for plan_path in sorted(input_root.rglob(plan_csv_name)):
            if plan_path.parent.name == "configs":
                candidates.append(plan_path.parents[1])
    if not candidates:
        # Local/dev fallback when opening the notebook from the package folder.
        local = Path.cwd()
        if (local / "configs" / plan_csv_name).exists():
            return local
        raise FileNotFoundError(f"Could not find {{plan_csv_name}} under /kaggle/input/*/configs")
    return sorted(candidates, key=lambda path: (len(str(path)), str(path)))[0]


INPUT_BUNDLE_ROOT = find_input_bundle_root(PLAN_CSV_NAME)
BUNDLE_ROOT = Path("/kaggle/working/opf_proxy_label_worker_bundle") if Path("/kaggle").exists() else INPUT_BUNDLE_ROOT
if Path("/kaggle").exists():
    if BUNDLE_ROOT.exists():
        shutil.rmtree(BUNDLE_ROOT)
    shutil.copytree(INPUT_BUNDLE_ROOT, BUNDLE_ROOT)

os.chdir(BUNDLE_ROOT)
for package_dir in [BUNDLE_ROOT / "python_packages"] + sorted(Path("/kaggle/input").rglob("python_packages") if Path("/kaggle/input").exists() else []):
    if package_dir.exists():
        text = str(package_dir)
        if text not in sys.path:
            sys.path.insert(0, text)
        os.environ["PYTHONPATH"] = text + os.pathsep + os.environ.get("PYTHONPATH", "")
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

print("Input bundle root:", INPUT_BUNDLE_ROOT)
print("Writable bundle root:", BUNDLE_ROOT)
print("Worker:", WORKER_ID)
print("Mounted inputs:")
for path in sorted(Path("/kaggle/input").glob("*") if Path("/kaggle/input").exists() else []):
    print(" -", path)
"""
        ),
        nbformat.v4.new_markdown_cell(
            "## Discover And Generate\n\n"
            "The worker scans mounted input datasets for PF-ready roots, writes an inventory, selects roots "
            "for this worker, generates nested OPF labels, and creates an overlay zip."
        ),
        nbformat.v4.new_code_cell(
            """import subprocess
import sys
from pathlib import Path

cmd = [
    sys.executable,
    "scripts/run_opf_proxy_kaggle_worker.py",
    "--worker-id", WORKER_ID,
    "--plan-csv", f"configs/{PLAN_CSV_NAME}",
    "--scenario-filter", SCENARIO_FILTER,
    "--binary-iterations", str(BINARY_ITERATIONS),
    "--source-vm-pu", str(SOURCE_VM_PU),
    "--include-regex", INCLUDE_REGEX,
    "--exclude-regex", EXCLUDE_REGEX,
    "--output-root", f"opf_proxy_worker_outputs/{WORKER_ID}",
    "--output-zip", f"opf_proxy_output_{WORKER_ID}.zip",
]
if Path("/kaggle/input").exists():
    cmd.extend(["--input-root", "/kaggle/input"])
else:
    cmd.extend(["--input-root", str(BUNDLE_ROOT)])
if MAX_SCENARIOS_OVERRIDE:
    cmd.extend(["--max-scenarios", str(MAX_SCENARIOS_OVERRIDE)])
if MAX_ROOTS_OVERRIDE:
    cmd.extend(["--max-roots", str(MAX_ROOTS_OVERRIDE)])
if OVERWRITE_EXISTING_OPF:
    cmd.append("--overwrite")
if INVENTORY_ONLY:
    cmd.append("--inventory-only")
if HF_REPO_ID:
    cmd.extend(["--hf-repo-id", HF_REPO_ID, "--hf-path-prefix", HF_PATH_PREFIX])
else:
    cmd.append("--no-hf-upload")

print("Running:")
print(" ".join(map(str, cmd)))
result = subprocess.run(cmd, text=True)
if result.returncode != 0:
    raise SystemExit(result.returncode)
"""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import pandas as pd

root = Path(f"opf_proxy_worker_outputs/{WORKER_ID}")
summary_path = root / "opf_proxy_worker_summary.json"
if summary_path.exists():
    print(json.dumps(json.loads(summary_path.read_text()), indent=2)[:4000])
reports = root / "opf_proxy_worker_reports.csv"
if reports.exists():
    display(pd.read_csv(reports))
inventory = root / "opf_proxy_root_inventory.csv"
if inventory.exists():
    display(pd.read_csv(inventory).head(20))
print("Output zip:", Path(f"opf_proxy_output_{WORKER_ID}.zip").resolve())
"""
        ),
    ]
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    nbformat.write(nb, notebook_root / "opf_proxy_label_worker.ipynb")


def write_readme(plan: pd.DataFrame) -> None:
    payload = {
        "package": PACKAGE_ROOT.name,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_csv": f"configs/{PLAN_NAME}",
        "worker_count": int(len(plan)),
        "default_worker_id": DEFAULT_WORKER_ID,
        "purpose": "Generate EV demand-response OPF proxy labels only from existing PF-ready roots.",
        "claim_boundary": "OPF proxy is curtailment/maximum-served demand response with post-control PF validation, not full AC OPF.",
    }
    (PACKAGE_ROOT / "package_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# OPF Proxy Label Worker Package",
        "",
        "This Kaggle package generates nested OPF-proxy label files from existing PF-ready V3 roots.",
        "",
        "It does not generate scenarios and does not rerun the original PF campaign.",
        "",
        "## Required Mounted Data",
        "",
        "Mount one or more datasets containing extracted roots with:",
        "",
        "- `implementation_root/scenario_factory/snapshot=<id>/scenario_manifest.parquet`",
        "- `implementation_root/scenario_factory/snapshot=<id>/injection_timeseries.parquet`",
        "- `implementation_root/topology/phase3_9/snapshot=<id>/electrical_nodes.parquet`",
        "- `implementation_root/topology/phase3_9/snapshot=<id>/electrical_edges.parquet`",
        "- `implementation_root/topology/phase3_9/snapshot=<id>/topology_candidates.parquet`",
        "- `implementation_root/solver/snapshot=<id>/labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/pf_node_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/pf_edge_labels.parquet`",
        "",
        "## Output",
        "",
        "The worker writes an overlay zip containing:",
        "",
        "- `implementation_root/solver/snapshot=<id>/opf_proxy/opf_proxy_control_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/opf_proxy/opf_proxy_post_pf_node_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/opf_proxy/opf_proxy_post_pf_edge_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/opf_proxy/opf_proxy_objective_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/opf_proxy/opf_proxy_constraint_labels.parquet`",
        "- `implementation_root/solver/snapshot=<id>/opf_proxy/opf_proxy_solver_status.parquet`",
        "",
        "## Canary",
        "",
        "The notebook defaults to `MAX_SCENARIOS_OVERRIDE = 100` and `MAX_ROOTS_OVERRIDE = 1`.",
        "Set `MAX_SCENARIOS_OVERRIDE = 0` for full selected roots after the canary report looks sane.",
        "",
        "## Caveat",
        "",
        "This is EV curtailment / maximum-served OPF proxy labeling with post-control PF validation, not full AC OPF.",
    ]
    (PACKAGE_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    reset_package_root()
    plan = write_plan()
    copy_code()
    write_notebook()
    write_readme(plan)
    print(f"Package written: {PACKAGE_ROOT}")
    print(f"Notebook: {PACKAGE_ROOT / 'notebooks' / 'opf_proxy_label_worker.ipynb'}")
    print(f"Plan: {PACKAGE_ROOT / 'configs' / PLAN_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
