"""Build a Kaggle notebook that uploads restored empirical source ZIPs to HF.

The notebook reads `HF_TOKEN` from the environment or Kaggle Secrets at runtime
and locates the staged ZIP folder under `/kaggle/input` or the current directory.
"""

from __future__ import annotations

from pathlib import Path

import nbformat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "empirical_missing_hf_source_upload_20260605"
)
NOTEBOOK_PATH = UPLOAD_ROOT / "upload_missing_empirical_sources_to_hf.ipynb"


def main() -> int:
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    cells = [
        nbformat.v4.new_markdown_cell(
            "# Upload Missing V3 Empirical Source ZIPs To Hugging Face\n\n"
            "Upload this folder as a Kaggle dataset, attach it to this notebook, "
            "then run all. The notebook reads `upload_manifest_ready.csv`, finds the "
            "staged ZIPs under the Kaggle input mount, and uploads each ZIP to "
            "the exact Hugging Face path listed in the manifest."
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import os
import pandas as pd

def _resolve_hf_token() -> str:
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""

HF_TOKEN = _resolve_hf_token()
HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_REPO_TYPE = "dataset"

MANIFEST_NAME = "upload_manifest_ready.csv"
DRY_RUN = False
SKIP_EXISTING_ON_HF = True

def find_manifest() -> Path:
    roots = [Path("/kaggle/input"), Path.cwd()]
    for root in roots:
        if root.exists():
            matches = sorted(root.rglob(MANIFEST_NAME))
            if matches:
                return matches[0]
    raise FileNotFoundError(f"Could not find {MANIFEST_NAME} under /kaggle/input or cwd")

manifest_path = find_manifest()
bundle_root = manifest_path.parent
zip_root = bundle_root / "zips"
manifest = pd.read_csv(manifest_path)
if "status" in manifest.columns:
    manifest = manifest[manifest["status"].astype(str).ne("not_recoverable")].copy()
manifest = manifest[manifest["hf_target_path"].fillna("").astype(str).str.len().gt(0)].copy()
manifest = manifest[manifest["zip_name"].fillna("").astype(str).str.len().gt(0)].copy()
manifest["local_zip"] = manifest["zip_name"].map(lambda name: str((zip_root / str(name)).resolve()))
manifest["local_exists"] = manifest["local_zip"].map(lambda p: Path(p).exists())
display(manifest[["worker_id", "status", "zip_name", "zip_size_mb", "hf_target_path", "local_exists"]])
print("Manifest:", manifest_path)
print("ZIP root:", zip_root)
print("Rows ready:", len(manifest), "existing files:", int(manifest["local_exists"].sum()))
if not bool(manifest["local_exists"].all()):
    missing = manifest.loc[~manifest["local_exists"], ["worker_id", "zip_name", "local_zip"]]
    raise FileNotFoundError("Some ZIP files are missing from the Kaggle input dataset:\\n" + missing.to_string(index=False))
"""
        ),
        nbformat.v4.new_code_cell(
            """import time
from huggingface_hub import HfApi, list_repo_files

if not DRY_RUN and not HF_TOKEN:
    raise RuntimeError("HF_TOKEN is required for upload. Set HF_TOKEN in environment or Kaggle Secrets.")
api = HfApi(token=HF_TOKEN or None)
existing = set(list_repo_files(repo_id=HF_REPO_ID, repo_type=HF_REPO_TYPE, token=HF_TOKEN or None)) if SKIP_EXISTING_ON_HF else set()
results = []
start_all = time.time()

for idx, row in manifest.reset_index(drop=True).iterrows():
    local_zip = Path(row["local_zip"])
    target = str(row["hf_target_path"]).strip().strip("/")
    worker_id = str(row["worker_id"])
    if not target:
        results.append({"worker_id": worker_id, "target": target, "status": "skipped_no_target"})
        continue
    if SKIP_EXISTING_ON_HF and target in existing:
        print(f"[{idx+1}/{len(manifest)}] SKIP existing {target}")
        results.append({"worker_id": worker_id, "target": target, "status": "already_exists"})
        continue
    print(f"[{idx+1}/{len(manifest)}] UPLOAD {worker_id}: {local_zip.name} -> {target} ({local_zip.stat().st_size/1024/1024:.1f} MB)", flush=True)
    if DRY_RUN:
        results.append({"worker_id": worker_id, "target": target, "status": "dry_run"})
        continue
    t0 = time.time()
    api.upload_file(
        path_or_fileobj=str(local_zip),
        path_in_repo=target,
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        token=HF_TOKEN,
        commit_message=f"Restore missing empirical source ZIP {worker_id}",
    )
    elapsed = time.time() - t0
    print(f"done {worker_id} in {elapsed/60:.1f} min", flush=True)
    results.append({"worker_id": worker_id, "target": target, "status": "uploaded", "elapsed_seconds": elapsed})

summary = {
    "repo_id": HF_REPO_ID,
    "dry_run": DRY_RUN,
    "rows": len(manifest),
    "uploaded": sum(1 for r in results if r["status"] == "uploaded"),
    "already_exists": sum(1 for r in results if r["status"] == "already_exists"),
    "elapsed_seconds": time.time() - start_all,
    "results": results,
}
Path("/kaggle/working/missing_empirical_source_upload_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2)[:5000])
"""
        ),
    ]
    nb = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "kaggle": {
                "accelerator": "none",
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
                "isGpuEnabled": False,
            },
        },
    )
    nbformat.write(nb, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
