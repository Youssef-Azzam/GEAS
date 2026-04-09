from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "37_HF_Empirical_Balanced_V3_All48_Download.ipynb"


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


cells = [
    md(
        r"""
# Hugging Face Empirical Balanced V3 All48 Download

This notebook stages the new empirical balanced V3 all48 worker ZIPs from Hugging Face into the project data lake.

Default behavior for this readiness pass is extraction/register only:

- `RUN_REMOTE_INVENTORY = False`
- `RUN_DOWNLOAD = False`
- `RUN_OPTIONAL_EXTRACT_AND_REGISTER = True`

The notebook reuses the local ZIP cache first and does not need to pull
payloads from Hugging Face unless `RUN_DOWNLOAD=True`. The ZIP staging target is:

`data/digital_twin_outputs/v3/manual_downloads/V3_Balanced_Manually_Dowanloaded`

The optional extracted-root target is:

`data/digital_twin_outputs/hf_downloads/v3_physical_empirical_balanced_v2_all48_full4395/extracted`

The ZIP folder is the raw manual cache. The extracted-root folder is what Notebook 30 and Notebook 36 can discover for PF/OPF surrogate training.
"""
    ),
    md(
        r"""
## 0. Disk-Safety Notes

The full empirical balanced repo is large. Do the inventory first, check the missing bytes, then download.

For this project, good cleanup candidates are old generated caches and old raw ZIP caches, not canonical source data. In particular:

- `data/digital_twin_outputs/surrogate_outputs/temporal_pf_opf/runs/temporal_pf_opf_full_20260526T234714Z` was previously measured around 36 GB and is mostly temporal cache artifacts.
- `data/digital_twin_outputs/v3/manual_downloads/V3_manually_Downloaded` was previously measured around 19 GB. It is old V3 PF-only raw ZIP cache, lower priority than the new balanced OPF-capable data, but it is not proven to be a perfect duplicate.
- `data/digital_twin_outputs/v3/zip_intake` was previously measured around 25 GB and should be audited before deletion because it may contain extracted/intake staging.
- `implementation_root/reports/hf_downloads` and `implementation_root/reports/V3_manually_Downloaded` can be junctions to the real data folders. Do not treat them as duplicate copies without checking.
- Keep `data/digital_twin_outputs/canonical` unless you are deliberately rebuilding canonical external datasets.
"""
    ),
    code(
        r"""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import sys
import time

import pandas as pd

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "implementation_root").exists():
    PROJECT_ROOT = Path(os.environ.get("GEAS_PROJECT_ROOT", "")).expanduser().resolve() if os.environ.get("GEAS_PROJECT_ROOT", "").strip() else next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents) if (p / "implementation_root").exists()), Path.cwd().resolve())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Hugging Face location. This is a folder prefix inside the project checkpoint dataset repo.
HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_REPO_TYPE = "dataset"
HF_REVISION = "main"
HF_PATH_PREFIX = "pylovo_backbone_uprn_simbench/v3_physical_empirical_balanced_v2_all48_full4395"
CAMPAIGN_ID = "v3_physical_empirical_balanced_v2_all48_full4395"

# Local raw ZIP cache. Existing project intake tools can recursively reuse ZIPs from here.
ZIP_DOWNLOAD_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "v3" / "manual_downloads" / "V3_Balanced_Manually_Dowanloaded"
ZIP_STAGING_ROOT = ZIP_DOWNLOAD_ROOT / "_hf_staging"

# Optional extracted roots for Notebook 30 / Notebook 36 discovery.
HF_DOWNLOAD_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "hf_downloads"
EXTRACT_ROOT = HF_DOWNLOAD_ROOT / CAMPAIGN_ID / "extracted"
REGISTRY_ROOT = HF_DOWNLOAD_ROOT / "intake_registry"

# Readiness-pass defaults: use the local ZIP cache, do not download, extract/register for Notebook 30/36.
RUN_REMOTE_INVENTORY = False
RUN_DOWNLOAD = False
RUN_OPTIONAL_EXTRACT_AND_REGISTER = True

# Useful controls.
MAX_FILES = None                 # Example: 3 for a canary download.
MIN_FREE_GB_AFTER_DOWNLOAD = 15  # Raise this if Windows or notebooks need breathing room.
DISABLE_SSL_VERIFICATION = True  # Useful on this Windows install if cert verification fails.
READ_TOKEN_FROM_EXISTING_NOTEBOOK = True
KEEP_HF_STAGING_AFTER_MOVE = False

# Token loading. Prefer an env var; otherwise optionally read the older local notebook without printing the token.
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN and READ_TOKEN_FROM_EXISTING_NOTEBOOK:
    existing_notebook = PROJECT_ROOT / "notebooks" / "huggingface_download.ipynb"
    if existing_notebook.exists():
        match = re.search(r"HF_TOKEN\s*=\s*[\"']([^\"']+)[\"']", existing_notebook.read_text(encoding="utf-8"))
        if match:
            HF_TOKEN = match.group(1).strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

ZIP_DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
REGISTRY_ROOT.mkdir(parents=True, exist_ok=True)

REMOTE_INVENTORY_PATH = ZIP_DOWNLOAD_ROOT / f"{CAMPAIGN_ID}_remote_inventory.csv"
ZIP_MANIFEST_PATH = ZIP_DOWNLOAD_ROOT / f"{CAMPAIGN_ID}_zip_download_manifest.csv"

print("Project root:", PROJECT_ROOT)
print("HF repo:", HF_REPO_ID)
print("HF prefix:", HF_PATH_PREFIX)
print("ZIP target:", ZIP_DOWNLOAD_ROOT)
print("Optional extract target:", EXTRACT_ROOT)
print("Token configured:", bool(HF_TOKEN))
print("Download enabled:", RUN_DOWNLOAD)
print("Extract/register enabled:", RUN_OPTIONAL_EXTRACT_AND_REGISTER)
"""
    ),
    md(
        r"""
## 1. Helpers

These helpers only inspect disk and configure Hugging Face HTTP. They do not download anything by themselves.
"""
    ),
    code(
        r"""
def configure_hf_http(disable_ssl_verification: bool) -> None:
    if not disable_ssl_verification:
        return
    os.environ["CURL_CA_BUNDLE"] = ""
    os.environ["REQUESTS_CA_BUNDLE"] = ""
    import urllib3

    urllib3.disable_warnings()

    try:
        import requests
        from huggingface_hub import configure_http_backend

        def backend_factory() -> requests.Session:
            session = requests.Session()
            session.verify = False
            return session

        configure_http_backend(backend_factory=backend_factory)
        return
    except ImportError:
        pass

    import httpx
    from huggingface_hub.utils import _http as hf_http

    def client_factory() -> httpx.Client:
        return httpx.Client(
            verify=False,
            event_hooks={"request": [hf_http.hf_request_event_hook]},
            follow_redirects=True,
        )

    hf_http.set_client_factory(client_factory)


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / 1024**3


def folder_size_gb(path: Path) -> tuple[float, int]:
    total = 0
    files = 0
    if not path.exists():
        return 0.0, 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
                files += 1
        except OSError:
            pass
    return total / 1024**3, files


def local_zip_index(root: Path) -> pd.DataFrame:
    rows = []
    if root.exists():
        for path in root.rglob("*.zip"):
            try:
                stat = path.stat()
            except OSError:
                continue
            rows.append(
                {
                    "name": path.name,
                    "size_bytes": int(stat.st_size),
                    "local_path": str(path),
                    "modified_utc": pd.Timestamp(stat.st_mtime, unit="s", tz="UTC").isoformat(),
                }
            )
    return pd.DataFrame(rows).sort_values(["name", "local_path"]).reset_index(drop=True) if rows else pd.DataFrame(columns=["name", "size_bytes", "local_path", "modified_utc"])


def cleanup_empty_dirs(path: Path, stop_at: Path) -> None:
    path = path.resolve()
    stop_at = stop_at.resolve()
    for parent in [path, *path.parents]:
        if parent == stop_at or not str(parent).startswith(str(stop_at)):
            break
        try:
            parent.rmdir()
        except OSError:
            pass


def load_cached_remote_inventory() -> pd.DataFrame:
    if REMOTE_INVENTORY_PATH.exists() and REMOTE_INVENTORY_PATH.stat().st_size > 0:
        return pd.read_csv(REMOTE_INVENTORY_PATH)
    return pd.DataFrame()


print("Free GB at ZIP target:", round(free_gb(ZIP_DOWNLOAD_ROOT), 2))
for path in [
    PROJECT_ROOT / "data" / "digital_twin_outputs" / "surrogate_outputs" / "temporal_pf_opf",
    PROJECT_ROOT / "data" / "digital_twin_outputs" / "v3" / "manual_downloads" / "V3_manually_Downloaded",
    PROJECT_ROOT / "data" / "digital_twin_outputs" / "v3" / "manual_downloads" / "V3_Balanced_Manually_Dowanloaded",
    PROJECT_ROOT / "data" / "digital_twin_outputs" / "v3" / "zip_intake",
    PROJECT_ROOT / "data" / "digital_twin_outputs" / "canonical",
]:
    size, files = folder_size_gb(path)
    print(f"{size:8.3f} GB  {files:8d} files  {path}")
"""
    ),
    md(
        r"""
## 2. Remote Inventory

This cell lists remote files under the empirical balanced V3 all48 prefix and writes a local inventory CSV. It is safe to run once you have network access; it downloads metadata only, not ZIP payloads.
"""
    ),
    code(
        r"""
remote_zips = load_cached_remote_inventory()

if RUN_REMOTE_INVENTORY or RUN_DOWNLOAD:
    configure_hf_http(DISABLE_SSL_VERIFICATION)
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN or None)
    rows = []
    for item in api.list_repo_tree(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        revision=HF_REVISION,
        path_in_repo=HF_PATH_PREFIX,
        recursive=True,
        expand=True,
        token=HF_TOKEN or None,
    ):
        if item.__class__.__name__ != "RepoFile":
            continue
        remote_path = str(getattr(item, "path", ""))
        if not remote_path.lower().endswith(".zip"):
            continue
        lfs = getattr(item, "lfs", None) or {}
        if not isinstance(lfs, dict):
            lfs = getattr(lfs, "__dict__", {}) or {}
        rows.append(
            {
                "remote_path": remote_path,
                "name": Path(remote_path).name,
                "size_bytes": int(getattr(item, "size", 0) or 0),
                "blob_id": getattr(item, "blob_id", None),
                "lfs_sha256": lfs.get("sha256") or lfs.get("oid"),
                "lfs_size": lfs.get("size"),
            }
        )
    remote_zips = pd.DataFrame(rows).sort_values("remote_path").reset_index(drop=True) if rows else pd.DataFrame(columns=["remote_path", "name", "size_bytes", "blob_id", "lfs_sha256", "lfs_size"])
    if MAX_FILES is not None:
        remote_zips = remote_zips.head(int(MAX_FILES)).copy()
    remote_zips.to_csv(REMOTE_INVENTORY_PATH, index=False)
    print("Wrote remote inventory:", REMOTE_INVENTORY_PATH)
else:
    print("Remote inventory disabled. Using cached remote inventory if present; extraction can also use local ZIP inventory.")
    if remote_zips.empty:
        print("No cached inventory found yet.")

print("Remote ZIP count:", len(remote_zips))
print("Remote ZIP GB:", round(remote_zips["size_bytes"].sum() / 1024**3, 3) if not remote_zips.empty else 0)
display(remote_zips.head(20))
"""
    ),
    md(
        r"""
## 3. Local Coverage And Disk Preflight

This compares the remote inventory with ZIPs already present under the balanced manual-download folder. A ZIP is considered present only when both filename and byte size match.
"""
    ),
    code(
        r"""
local_zips = local_zip_index(ZIP_DOWNLOAD_ROOT)
remote_zips = remote_zips.copy() if "remote_zips" in globals() and not remote_zips.empty else load_cached_remote_inventory()

if remote_zips.empty:
    print("No remote inventory loaded. Local ZIP inventory will still be usable for extraction/register.")
    coverage = local_zips.copy()
    coverage["present_locally"] = True
    coverage.to_csv(ZIP_DOWNLOAD_ROOT / f"{CAMPAIGN_ID}_local_coverage.csv", index=False)
    display(coverage.head(50))
else:
    coverage = remote_zips.merge(
        local_zips[["name", "size_bytes", "local_path"]],
        on=["name", "size_bytes"],
        how="left",
        indicator=True,
    )
    coverage["present_locally"] = coverage["_merge"].eq("both")
    missing = coverage[~coverage["present_locally"]].copy()
    missing_bytes = int(missing["size_bytes"].sum())
    free_before = free_gb(ZIP_DOWNLOAD_ROOT)
    free_after = free_before - (missing_bytes / 1024**3)
    print("Remote ZIPs:", len(remote_zips))
    print("Already present:", int(coverage["present_locally"].sum()))
    print("Missing:", len(missing))
    print("Missing GB:", round(missing_bytes / 1024**3, 3))
    print("Free GB before:", round(free_before, 2))
    print("Estimated free GB after ZIP download:", round(free_after, 2))
    if free_after < MIN_FREE_GB_AFTER_DOWNLOAD:
        print(f"WARNING: Estimated free space after download is below MIN_FREE_GB_AFTER_DOWNLOAD={MIN_FREE_GB_AFTER_DOWNLOAD} GB.")
    coverage.to_csv(ZIP_DOWNLOAD_ROOT / f"{CAMPAIGN_ID}_local_coverage.csv", index=False)
    display(coverage[["present_locally", "name", "size_bytes", "local_path", "remote_path"]].head(50))
"""
    ),
    md(
        r"""
## 4. Download Missing ZIPs

This is the heavy cell. It is resumable at the file level:

- already-present ZIPs are skipped by filename and size,
- the manifest is rewritten after every file,
- interrupted runs can be restarted,
- downloaded ZIPs are flattened into the manual-download folder.

Leave `RUN_DOWNLOAD=False` until you are ready.
"""
    ),
    code(
        r"""
if not RUN_DOWNLOAD:
    print("Download skipped. Set RUN_DOWNLOAD=True after freeing disk space.")
else:
    if remote_zips.empty:
        raise RuntimeError("No remote inventory is loaded. Run the inventory cell first.")

    configure_hf_http(DISABLE_SSL_VERIFICATION)
    from huggingface_hub import hf_hub_download

    manifest_rows = []
    if ZIP_MANIFEST_PATH.exists() and ZIP_MANIFEST_PATH.stat().st_size > 0:
        manifest_rows = pd.read_csv(ZIP_MANIFEST_PATH).to_dict(orient="records")

    local_zips = local_zip_index(ZIP_DOWNLOAD_ROOT)
    local_keys = {(row["name"], int(row["size_bytes"])): row["local_path"] for _, row in local_zips.iterrows()}

    work = remote_zips.copy()
    if MAX_FILES is not None:
        work = work.head(int(MAX_FILES)).copy()

    for i, row in enumerate(work.to_dict(orient="records"), start=1):
        remote_path = row["remote_path"]
        name = row["name"]
        size_bytes = int(row["size_bytes"])
        key = (name, size_bytes)
        started = time.time()

        if key in local_keys and Path(local_keys[key]).exists():
            status = "skipped_already_present"
            target_path = Path(local_keys[key])
            print(f"[{i}/{len(work)}] skip {name}")
        else:
            free_now = free_gb(ZIP_DOWNLOAD_ROOT)
            if free_now - size_bytes / 1024**3 < MIN_FREE_GB_AFTER_DOWNLOAD:
                raise RuntimeError(
                    f"Refusing to download {name}: free space would fall below {MIN_FREE_GB_AFTER_DOWNLOAD} GB."
                )
            print(f"[{i}/{len(work)}] download {name} ({size_bytes / 1024**3:.3f} GB)")
            downloaded = Path(
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    repo_type=HF_REPO_TYPE,
                    revision=HF_REVISION,
                    filename=remote_path,
                    token=HF_TOKEN or None,
                    local_dir=ZIP_STAGING_ROOT,
                )
            )
            target_path = ZIP_DOWNLOAD_ROOT / name
            if target_path.exists() and target_path.stat().st_size == size_bytes:
                downloaded.unlink(missing_ok=True)
                status = "downloaded_but_target_already_present"
            else:
                if target_path.exists():
                    raise FileExistsError(f"Target exists with different size: {target_path}")
                shutil.move(str(downloaded), str(target_path))
                status = "downloaded"
            if not KEEP_HF_STAGING_AFTER_MOVE:
                cleanup_empty_dirs(downloaded.parent, ZIP_STAGING_ROOT)

        elapsed = round(time.time() - started, 2)
        manifest_rows.append(
            {
                **row,
                "status": status,
                "local_path": str(target_path),
                "elapsed_seconds": elapsed,
                "checked_at_utc": pd.Timestamp.utcnow().isoformat(),
            }
        )
        pd.DataFrame(manifest_rows).drop_duplicates(subset=["remote_path"], keep="last").to_csv(ZIP_MANIFEST_PATH, index=False)

    print("Wrote ZIP manifest:", ZIP_MANIFEST_PATH)
    display(pd.read_csv(ZIP_MANIFEST_PATH).tail(20))
"""
    ),
    md(
        r"""
## 5. Optional Extract And Register

Run this only when you have enough space for extracted Parquet roots. It reuses the local ZIP cache first and writes the standard intake manifests that Notebook 30 and Notebook 36 can discover.
"""
    ),
    code(
        r"""
if not RUN_OPTIONAL_EXTRACT_AND_REGISTER:
    print("Extract/register skipped. Keep this false if you only want to stage ZIPs for now.")
else:
    from implementation_root.surrogate.pf_opf_v2.hf_v3_intake import (
        HFV3IntakeConfig,
        build_extracted_root_index,
        download_and_extract_remote_files,
        local_zip_inventory,
        write_gnn_handoff,
    )

    if remote_zips.empty:
        remote_zips = load_cached_remote_inventory()
    local_inventory = local_zip_inventory((ZIP_DOWNLOAD_ROOT,), path_prefix=HF_PATH_PREFIX, max_files=MAX_FILES)
    if remote_zips.empty:
        extract_inventory = local_inventory
    else:
        remote_zips = remote_zips.copy()
        if "name" not in remote_zips.columns:
            remote_zips["name"] = remote_zips["remote_path"].map(lambda value: Path(str(value)).name)
        local_keys = set(zip(local_inventory["name"], local_inventory["size_bytes"])) if not local_inventory.empty else set()
        remote_keys = set(zip(remote_zips["name"], remote_zips["size_bytes"])) if not remote_zips.empty else set()
        local_only = local_inventory[
            [key not in remote_keys for key in zip(local_inventory["name"], local_inventory["size_bytes"])]
        ].copy() if not local_inventory.empty else local_inventory
        extract_inventory = pd.concat([remote_zips, local_only], ignore_index=True, sort=False)
    if extract_inventory.empty:
        raise RuntimeError("No ZIP inventory is available. Add local ZIPs or refresh remote inventory.")
    print("Extraction ZIP inventory rows:", len(extract_inventory))
    print("Extraction ZIP inventory GB:", round(extract_inventory["size_bytes"].sum() / 1024**3, 3))

    cfg = HFV3IntakeConfig(
        project_root=PROJECT_ROOT,
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        revision=HF_REVISION,
        path_prefix=HF_PATH_PREFIX,
        campaign_id=CAMPAIGN_ID,
        token=HF_TOKEN or None,
        disable_ssl_verification=DISABLE_SSL_VERIFICATION,
        keep_raw_zips=True,
        max_files=MAX_FILES,
        local_zip_sources=(ZIP_DOWNLOAD_ROOT,),
    )
    manifest = download_and_extract_remote_files(cfg, extract_inventory)
    root_index = build_extracted_root_index(cfg)
    handoff = write_gnn_handoff(cfg, root_index)
    print("Extract manifest:", cfg.manifest_path)
    print("Root index:", cfg.extracted_roots_path)
    print("Handoff:", cfg.gnn_handoff_path)
    print(json.dumps(handoff, indent=2, default=str)[:4000])
    display(root_index.head(30))
"""
    ),
    md(
        r"""
## 6. Discovery Smoke Check

After extraction, this checks whether the project discovery logic can see the empirical balanced roots. It does not train anything.
"""
    ),
    code(
        r"""
if not RUN_OPTIONAL_EXTRACT_AND_REGISTER:
    print("Discovery skipped because extraction was skipped.")
else:
    from implementation_root.surrogate.pf_opf_v2.config import ExperimentConfig
    from implementation_root.surrogate.pf_opf_v2.discovery import discover_completed_roots

    training_cfg = ExperimentConfig(
        project_root=PROJECT_ROOT,
        candidate_roots=[HF_DOWNLOAD_ROOT],
    )
    registry = discover_completed_roots(
        project_root=PROJECT_ROOT,
        candidate_roots=training_cfg.candidate_roots,
        accepted_suites=training_cfg.accepted_suites,
        accepted_detail_modes=training_cfg.accepted_detail_modes,
    )
    mask = registry["root_path"].astype(str).str.contains("empirical_balanced|balanced_all48|v3_physical", case=False, na=False) if not registry.empty else []
    balanced = registry[mask].copy() if len(registry) else registry
    print("Discovered roots:", len(registry))
    print("Balanced/V3-looking roots:", len(balanced))
    print("Eligible balanced/V3 roots:", int((balanced["status"] == "eligible").sum()) if not balanced.empty else 0)
    display(
        balanced[["status", "scenario_suite", "pf_detail_mode", "actual_area_count", "actual_label_count", "worker_id", "quarantine_reason", "root_path"]].head(50)
        if not balanced.empty
        else balanced
    )
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
