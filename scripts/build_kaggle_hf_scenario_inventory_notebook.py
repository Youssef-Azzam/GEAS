"""Build a Kaggle notebook for full Hugging Face scenario ZIP inventory.

The notebook is intentionally streaming: it downloads one ZIP to /kaggle/temp,
reads scenario manifests directly from the ZIP, writes CSV outputs under
/kaggle/working, then deletes the downloaded ZIP before moving on.
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "41_Kaggle_HF_Full_Scenario_Warehouse_Inventory.ipynb"
SIM_JOB_DIR = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "simulation_jobs"
    / "hf_full_scenario_inventory_kaggle_20260612"
)


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip() + "\n",
    }


def build_notebook() -> dict:
    cells = [
        md(
            """
# Hugging Face Full Scenario Warehouse Inventory

This notebook runs on Kaggle and audits every source ZIP under
`AIsekai/lv-twin-checkpoints/pylovo_backbone_uprn_simbench`.

It does **not** extract the whole repository at once. Instead it downloads one ZIP
to `/kaggle/temp`, reads `scenario_manifest.parquet` directly from inside the ZIP,
writes detailed CSV outputs to `/kaggle/working`, deletes the ZIP, and continues.

Use this to answer:

- Which scenario IDs exist on Hugging Face?
- Which areas and scenario families exist in each campaign?
- Which worker/source ZIP produced each scenario?
- Which expected missing worker ZIPs are still absent from Hugging Face?
"""
        ),
        code(
            '''
from pathlib import Path
import os
import shutil
import time

HF_REPO_ID = "AIsekai/lv-twin-checkpoints"
HF_REPO_TYPE = "dataset"
HF_BASE_PREFIX = "pylovo_backbone_uprn_simbench"

# Resolve HF_TOKEN at runtime from environment or Kaggle Secrets. Do not print it.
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

# Empty list means discover every immediate folder under HF_BASE_PREFIX.
CAMPAIGN_PREFIXES = []

# Set for a fast test, e.g. 2. Use None for the full inventory.
MAX_ZIPS = None

# If True, the notebook reads injection_timeseries.parquet to validate per-scenario timestep counts.
# This is slower. The scenario manifest itself is enough for exact scenario names.
READ_INJECTION_TIMESTEPS = False

# Keep heavy/cache data out of /kaggle/working. Only final CSV/ZIP outputs stay in /kaggle/working.
CLEAR_TEMP_BEFORE_RUN = True
CLEAR_TEMP_AFTER_EACH_ZIP = True

# Upload the finished inventory ZIP back to Hugging Face so it survives the Kaggle session.
UPLOAD_INVENTORY_TO_HF = True
HF_INVENTORY_UPLOAD_PREFIX = "pylovo_backbone_uprn_simbench/_inventory/hf_full_scenario_inventory"

EXPECTED_MISSING_WORKER_IDS = [
    "eb48off004",
    "eb48off005",
    "eb48off006",
    "eb48off011",
    "eb48off019",
    "eb48off021",
    "eb48rec030",
    "eb48rec034",
]

KAGGLE_ROOT = Path("/kaggle")
TEMP_ROOT = Path("/kaggle/temp/hf_full_scenario_inventory") if KAGGLE_ROOT.exists() else Path.cwd() / ".kaggle_temp" / "hf_full_scenario_inventory"
WORKING_ROOT = Path("/kaggle/working/hf_full_scenario_inventory_outputs") if KAGGLE_ROOT.exists() else Path.cwd() / "hf_full_scenario_inventory_outputs"
DOWNLOAD_ROOT = TEMP_ROOT / "downloads"
HF_CACHE_ROOT = TEMP_ROOT / "hf_cache"

if CLEAR_TEMP_BEFORE_RUN and TEMP_ROOT.exists():
    shutil.rmtree(TEMP_ROOT, ignore_errors=True)

for path in [TEMP_ROOT, WORKING_ROOT, DOWNLOAD_ROOT, HF_CACHE_ROOT]:
    path.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_ROOT)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_ROOT / "hub")

print("Working output:", WORKING_ROOT)
print("Temporary download root:", TEMP_ROOT)
print("Temporary HF cache root:", HF_CACHE_ROOT)
print("Campaign mode:", "auto-discover" if not CAMPAIGN_PREFIXES else CAMPAIGN_PREFIXES)
'''
        ),
        code(
            '''
import subprocess
import sys

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "--upgrade-strategy",
    "only-if-needed",
    "huggingface_hub>=0.23",
    "pandas>=2.1",
    "pyarrow>=15",
    "tqdm>=4.66",
])
'''
        ),
        code(
            '''
from huggingface_hub import HfApi
from pathlib import Path
import pandas as pd

api = HfApi(token=HF_TOKEN.strip() or None)

if CAMPAIGN_PREFIXES:
    campaign_prefixes = list(CAMPAIGN_PREFIXES)
else:
    campaign_prefixes = [
        item.path
        for item in api.list_repo_tree(
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            path_in_repo=HF_BASE_PREFIX,
            recursive=False,
        )
        if item.__class__.__name__.lower().endswith("folder")
    ]

zip_rows = []
for campaign in campaign_prefixes:
    for item in api.list_repo_tree(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        path_in_repo=campaign,
        recursive=True,
    ):
        path = str(getattr(item, "path", "")).replace("\\\\", "/")
        if not path.lower().endswith(".zip"):
            continue
        size = int(getattr(item, "size", 0) or 0)
        zip_rows.append(
            {
                "hf_campaign_prefix": campaign,
                "hf_zip_path": path,
                "hf_zip_name": Path(path).name,
                "hf_size_bytes": size,
                "hf_size_mb": round(size / 1024**2, 3),
            }
        )

zip_inventory = pd.DataFrame(zip_rows).sort_values(["hf_campaign_prefix", "hf_zip_path"]).reset_index(drop=True)
if MAX_ZIPS is not None:
    zip_inventory = zip_inventory.head(int(MAX_ZIPS)).copy()

zip_inventory.to_csv(WORKING_ROOT / "hf_zip_inventory.csv", index=False)
print("ZIPs to process:", len(zip_inventory))
display(zip_inventory.groupby("hf_campaign_prefix").agg(zip_count=("hf_zip_path", "count"), size_gb=("hf_size_bytes", lambda s: round(s.sum()/1024**3, 3))).reset_index())
'''
        ),
        code(
            '''
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import gc
import json
import re
import shutil
import time

import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm


def now_utc():
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def infer_worker_id(text: str) -> str:
    patterns = [
        r"(eb48(?:on|off)\\d{3})",
        r"(eb48rec\\d{3})",
        r"(bal48on\\d{3})",
        r"(v3_online_\\d{3})",
        r"(v3on\\d{3})",
        r"(rv3fof\\d{3})",
        r"(r39(?:on|off)\\d{3})",
        r"(k42w\\d{3})",
        r"(worker\\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return ""


def snapshot_from_member(member: str) -> str:
    for part in member.replace("\\\\", "/").split("/"):
        if part.startswith("snapshot="):
            return part.split("=", 1)[1]
    return ""


def root_prefix(member: str) -> str:
    member = member.replace("\\\\", "/")
    if "/scenario_manifest.parquet" in member:
        return member.rsplit("/scenario_manifest.parquet", 1)[0]
    return str(Path(member).parent).replace("\\\\", "/")


def normalize_area(value) -> str:
    text = str(value)
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    return text.strip()


def append_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    write_header = not path.exists()
    frame.to_csv(path, mode="a", index=False, header=write_header)


def member_exists(members: set[str], suffix: str) -> bool:
    suffix = suffix.replace("\\\\", "/").strip("/")
    return any(m.endswith(suffix) for m in members)


def read_parquet_member(zf: ZipFile, member: str) -> pd.DataFrame:
    data = zf.read(member)
    return pd.read_parquet(BytesIO(data))


def clear_temp_payload():
    """Remove per-ZIP downloads and hub cache while preserving output CSVs."""
    for path in [DOWNLOAD_ROOT, HF_CACHE_ROOT]:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)


scenario_csv = WORKING_ROOT / "hf_scenario_level_inventory.csv"
root_csv = WORKING_ROOT / "hf_root_level_inventory.csv"
missing_trace_csv = WORKING_ROOT / "expected_missing_worker_trace.csv"
progress_json = WORKING_ROOT / "progress.json"

# Start clean for a fresh notebook run.
for output_file in [scenario_csv, root_csv, missing_trace_csv, progress_json]:
    if output_file.exists():
        output_file.unlink()

processed_zip_rows = []
failed_zip_rows = []

zip_records = zip_inventory.to_dict(orient="records")
for idx, zip_row in enumerate(tqdm(zip_records, desc="HF ZIP inventory")):
    hf_path = zip_row["hf_zip_path"]
    local_zip = None
    started = time.time()
    try:
        local_zip = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                repo_type=HF_REPO_TYPE,
                filename=hf_path,
                token=HF_TOKEN.strip() or None,
                local_dir=DOWNLOAD_ROOT,
            )
        )
        with ZipFile(local_zip) as zf:
            members = [m.filename.replace("\\\\", "/") for m in zf.infolist() if not m.is_dir()]
            member_set = set(members)
            manifest_members = [m for m in members if m.endswith("scenario_manifest.parquet")]

            root_rows = []
            scenario_rows = []

            for manifest_member in manifest_members:
                snapshot_id = snapshot_from_member(manifest_member)
                scenario_root = root_prefix(manifest_member)
                worker_id = infer_worker_id(snapshot_id) or infer_worker_id(hf_path)
                df = read_parquet_member(zf, manifest_member)

                has_labels = member_exists(member_set, f"solver/snapshot={snapshot_id}/labels.parquet")
                has_pf_node = member_exists(member_set, f"solver/snapshot={snapshot_id}/pf_node_labels.parquet")
                has_pf_edge = member_exists(member_set, f"solver/snapshot={snapshot_id}/pf_edge_labels.parquet")
                has_injection = member_exists(member_set, f"{scenario_root}/injection_timeseries.parquet")
                has_nodes = any(m.endswith(f"snapshot={snapshot_id}/electrical_nodes.parquet") for m in member_set)
                has_edges = any(m.endswith(f"snapshot={snapshot_id}/electrical_edges.parquet") for m in member_set)

                time_step_min = None
                time_step_max = None
                complete_48_sequence_count = None
                incomplete_sequence_count = None
                if READ_INJECTION_TIMESTEPS and has_injection:
                    inj_member = next((m for m in member_set if m.endswith(f"{scenario_root}/injection_timeseries.parquet")), None)
                    if inj_member:
                        inj = read_parquet_member(zf, inj_member)
                        if "time_index" in inj.columns:
                            time_step_min = int(inj["time_index"].min())
                            time_step_max = int(inj["time_index"].max())
                        if {"scenario_id", "time_index"}.issubset(inj.columns):
                            counts = inj.groupby("scenario_id")["time_index"].nunique()
                            complete_48_sequence_count = int((counts == 48).sum())
                            incomplete_sequence_count = int((counts != 48).sum())
                        del inj

                root_rows.append(
                    {
                        "hf_campaign_prefix": zip_row["hf_campaign_prefix"],
                        "hf_zip_path": hf_path,
                        "hf_zip_name": zip_row["hf_zip_name"],
                        "hf_size_bytes": zip_row["hf_size_bytes"],
                        "worker_id": worker_id,
                        "snapshot_id": snapshot_id,
                        "manifest_member": manifest_member,
                        "scenario_count": int(len(df)),
                        "area_count": int(df["secondary_area_id"].nunique()) if "secondary_area_id" in df.columns else 0,
                        "scenario_family_count": int(df["scenario_family"].nunique()) if "scenario_family" in df.columns else 0,
                        "has_labels": has_labels,
                        "has_pf_node_labels": has_pf_node,
                        "has_pf_edge_labels": has_pf_edge,
                        "has_injection_timeseries": has_injection,
                        "has_electrical_nodes": has_nodes,
                        "has_electrical_edges": has_edges,
                        "pf_ready_for_opf": bool(has_labels and has_pf_node and has_pf_edge and has_injection and has_nodes and has_edges),
                        "time_step_min": time_step_min,
                        "time_step_max": time_step_max,
                        "complete_48_sequence_count": complete_48_sequence_count,
                        "incomplete_sequence_count": incomplete_sequence_count,
                    }
                )

                for rec in df.to_dict(orient="records"):
                    scenario_rows.append(
                        {
                            "hf_campaign_prefix": zip_row["hf_campaign_prefix"],
                            "hf_zip_path": hf_path,
                            "hf_zip_name": zip_row["hf_zip_name"],
                            "worker_id": worker_id,
                            "snapshot_id": snapshot_id,
                            "scenario_id": rec.get("scenario_id", ""),
                            "secondary_area_id": rec.get("secondary_area_id", ""),
                            "area_id_normalized": normalize_area(rec.get("secondary_area_id", "")),
                            "scenario_family": rec.get("scenario_family", ""),
                            "scenario_category": rec.get("scenario_category", ""),
                            "pf_ready_for_opf": bool(has_labels and has_pf_node and has_pf_edge and has_injection and has_nodes and has_edges),
                        }
                    )
                del df

            append_csv(root_csv, root_rows)
            append_csv(scenario_csv, scenario_rows)

        processed_zip_rows.append(
            {
                **zip_row,
                "processed": True,
                "manifest_count": len(manifest_members),
                "runtime_seconds": round(time.time() - started, 3),
            }
        )
    except Exception as exc:
        failed_zip_rows.append({**zip_row, "processed": False, "error": repr(exc)})
    finally:
        if local_zip is not None:
            try:
                local_zip.unlink(missing_ok=True)
            except Exception:
                pass
        if CLEAR_TEMP_AFTER_EACH_ZIP:
            clear_temp_payload()
        # Remove Python references before the next ZIP to keep RAM flat.
        gc.collect()
        progress_json.write_text(
            json.dumps(
                {
                    "generated_at_utc": now_utc(),
                    "processed_zip_count": len(processed_zip_rows),
                    "failed_zip_count": len(failed_zip_rows),
                    "total_zip_count": len(zip_records),
                    "last_zip": hf_path,
                    "temp_root": str(TEMP_ROOT),
                    "clear_temp_after_each_zip": bool(CLEAR_TEMP_AFTER_EACH_ZIP),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

pd.DataFrame(processed_zip_rows).to_csv(WORKING_ROOT / "processed_zip_status.csv", index=False)
pd.DataFrame(failed_zip_rows).to_csv(WORKING_ROOT / "failed_zip_status.csv", index=False)

print("Processed ZIPs:", len(processed_zip_rows))
print("Failed ZIPs:", len(failed_zip_rows))
print("Scenario CSV:", scenario_csv)
print("Root CSV:", root_csv)
'''
        ),
        code(
            '''
import pandas as pd
import json
from pathlib import Path

root_df = pd.read_csv(WORKING_ROOT / "hf_root_level_inventory.csv") if (WORKING_ROOT / "hf_root_level_inventory.csv").exists() else pd.DataFrame()
scenario_df = pd.read_csv(WORKING_ROOT / "hf_scenario_level_inventory.csv") if (WORKING_ROOT / "hf_scenario_level_inventory.csv").exists() else pd.DataFrame()
zip_df = pd.read_csv(WORKING_ROOT / "hf_zip_inventory.csv")

summary = {
    "hf_repo_id": HF_REPO_ID,
    "hf_base_prefix": HF_BASE_PREFIX,
    "zip_count": int(len(zip_df)),
    "root_count": int(len(root_df)),
    "scenario_row_count": int(len(scenario_df)),
    "pf_ready_scenario_row_count": int(scenario_df["pf_ready_for_opf"].sum()) if not scenario_df.empty and "pf_ready_for_opf" in scenario_df.columns else 0,
    "area_count": int(scenario_df["area_id_normalized"].nunique()) if not scenario_df.empty else 0,
}

if not scenario_df.empty:
    campaign_summary = (
        scenario_df.groupby("hf_campaign_prefix")
        .agg(
            scenario_rows=("scenario_id", "count"),
            areas=("area_id_normalized", "nunique"),
            snapshots=("snapshot_id", "nunique"),
            pf_ready_rows=("pf_ready_for_opf", "sum"),
        )
        .reset_index()
    )
    campaign_summary.to_csv(WORKING_ROOT / "hf_campaign_scenario_summary.csv", index=False)
    area_summary = (
        scenario_df.groupby(["area_id_normalized", "hf_campaign_prefix"])
        .agg(
            scenario_rows=("scenario_id", "count"),
            scenario_families=("scenario_family", "nunique"),
            snapshots=("snapshot_id", "nunique"),
            pf_ready_rows=("pf_ready_for_opf", "sum"),
        )
        .reset_index()
    )
    area_summary.to_csv(WORKING_ROOT / "hf_area_campaign_coverage_summary.csv", index=False)

trace_rows = []
for worker_id in EXPECTED_MISSING_WORKER_IDS:
    mask = zip_df["hf_zip_path"].astype(str).str.contains(worker_id, case=False, regex=False)
    trace_rows.append(
        {
            "worker_id": worker_id,
            "found_zip_path_count": int(mask.sum()),
            "found_zip_paths": "|".join(zip_df.loc[mask, "hf_zip_path"].astype(str).tolist()),
        }
    )
pd.DataFrame(trace_rows).to_csv(WORKING_ROOT / "expected_missing_worker_trace.csv", index=False)
summary["expected_missing_worker_trace"] = trace_rows

(WORKING_ROOT / "hf_full_scenario_inventory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2)[:6000])
if not scenario_df.empty:
    display(campaign_summary)
'''
        ),
        code(
            '''
import zipfile
import time
from pathlib import Path
from huggingface_hub import HfApi

zip_out = Path("/kaggle/working/hf_full_scenario_inventory_outputs.zip") if Path("/kaggle").exists() else Path.cwd() / "hf_full_scenario_inventory_outputs.zip"
if zip_out.exists():
    zip_out.unlink()
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
    for path in WORKING_ROOT.rglob("*"):
        if path.is_file():
            zf.write(path, path.relative_to(WORKING_ROOT.parent).as_posix())
print("Output ZIP:", zip_out)

if UPLOAD_INVENTORY_TO_HF:
    api = HfApi(token=HF_TOKEN.strip() or None)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    remote_path = f"{HF_INVENTORY_UPLOAD_PREFIX.rstrip('/')}/{stamp}/{zip_out.name}"
    api.upload_file(
        path_or_fileobj=str(zip_out),
        path_in_repo=remote_path,
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        token=HF_TOKEN.strip() or None,
    )
    (WORKING_ROOT / "hf_inventory_upload_record.json").write_text(
        __import__("json").dumps(
            {
                "uploaded": True,
                "repo_id": HF_REPO_ID,
                "repo_type": HF_REPO_TYPE,
                "path_in_repo": remote_path,
                "zip_name": zip_out.name,
                "zip_size_bytes": zip_out.stat().st_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Uploaded inventory ZIP to Hugging Face:", remote_path)
'''
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    SIM_JOB_DIR.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    (SIM_JOB_DIR / NOTEBOOK_PATH.name).write_text(json.dumps(nb, indent=2), encoding="utf-8")
    readme = f"""# Kaggle Hugging Face Full Scenario Inventory

Notebook:

- `{NOTEBOOK_PATH}`
- `{SIM_JOB_DIR / NOTEBOOK_PATH.name}`

Run this notebook on Kaggle with internet enabled. It writes inventory CSVs under
`/kaggle/working/hf_full_scenario_inventory_outputs` and a zipped copy at
`/kaggle/working/hf_full_scenario_inventory_outputs.zip`.

The job streams one ZIP at a time through `/kaggle/temp`; it does not extract the
whole Hugging Face repository at once. It clears the per-ZIP download/cache
folder after each ZIP and can upload the final inventory ZIP to Hugging Face
under `pylovo_backbone_uprn_simbench/_inventory/hf_full_scenario_inventory/...`.
"""
    (SIM_JOB_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"notebook": str(NOTEBOOK_PATH), "copy": str(SIM_JOB_DIR / NOTEBOOK_PATH.name)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
