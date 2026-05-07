from __future__ import annotations

import json
import textwrap
from pathlib import Path


DEFAULT_HF_TOKEN = ""


def _md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n"}


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(source).strip() + "\n",
    }


def build_notebook(*, hf_token: str = DEFAULT_HF_TOKEN) -> dict:
    return {
        "cells": [
            _md(
                """
                # Kaggle HF Streaming Temporal PFNet Cache + Training

                This notebook does the full workflow directly in visible cells:

                1. Load the active Notebook 36 temporal manifest and the exact Hugging Face ZIP plan.
                2. Split Hugging Face downloads into bounded batches.
                3. Download one batch of ZIPs from Hugging Face.
                4. Extract that batch under `/kaggle/temp`.
                5. Build temporal `.pt` cache tensors for only that batch's matching snapshots.
                6. Append the cache manifest.
                7. Delete raw ZIPs, extracted files, and HF cache for that batch.
                8. Repeat until the full active cache is built.
                9. Optionally upload/cache-version the generated cache.
                10. Train the selected Temporal PFNet models from the built cache.

                The small attached Kaggle dataset contains code and manifests only. It does not contain the 34+ GiB tensor cache.
                """
            ),
            _code(
                f"""
                from pathlib import Path
                import importlib.util
                import json
                import os
                import re
                import shutil
                import subprocess
                import sys
                import time
                import zipfile
                from datetime import datetime, timezone

                # Resolve Hugging Face token at runtime from environment or Kaggle Secrets.
                # Do not print this value in notebook outputs.
                def _resolve_hf_token() -> str:
                    token = ("{hf_token}" or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
                    if token:
                        return token
                    try:
                        from kaggle_secrets import UserSecretsClient
                        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
                    except Exception:
                        return ""

                HF_TOKEN = _resolve_hf_token()
                if HF_TOKEN:
                    os.environ["HF_TOKEN"] = HF_TOKEN
                    os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN

                REPO_ID = "AIsekai/lv-twin-checkpoints"
                REPO_TYPE = "dataset"
                REVISION = "main"

                MODELS = "circuit_resistance_pfnet,resistance_attention_pfnet"
                EPOCHS = 30
                HIDDEN_DIM = 64
                LEARNING_RATE = 1e-3
                CHECKPOINT_EVERY_EPOCHS = 1

                # Batch memory/storage control.
                MAX_BATCH_COMPRESSED_GB = 4.0
                EXPECTED_STEPS = 48

                # Smoke controls. Leave all as None/False for the real run.
                MAX_ZIPS = None
                MAX_BATCHES = None
                MAX_TRAIN_SEQUENCES_PER_EPOCH = None
                MAX_EVAL_SEQUENCES = None
                RESTART_CACHE_PLAN = False
                RUN_CACHE_BUILD = True
                RUN_TRAINING = True

                # Optional cache publishing controls. Leave disabled on the first run.
                ENABLE_KAGGLE_DATASET_UPLOAD = False
                KAGGLE_DATASET_ID = ""  # Example: "your-kaggle-name/temporal-pfnet-cache"
                KAGGLE_DATASET_MESSAGE = "Temporal PFNet cache built from Hugging Face streamed ZIPs"

                TEMP_ROOT = Path("/kaggle/temp/temporal_pfnet_hf_stream") if Path("/kaggle").exists() else Path.cwd() / ".kaggle_temp" / "temporal_pfnet_hf_stream"
                ZIP_STAGE_ROOT = TEMP_ROOT / "hf_zip_stage"
                EXTRACT_ROOT = TEMP_ROOT / "hf_extract_stage"
                HF_HOME_ROOT = TEMP_ROOT / "hf_home"
                CACHE_ROOT = Path("/kaggle/temp/temporal_pfnet_cache") if Path("/kaggle").exists() else Path.cwd() / ".kaggle_temp" / "temporal_pfnet_cache"
                OUTPUT_ROOT = Path("/kaggle/working/temporal_pfnet_hf_stream_outputs") if Path("/kaggle").exists() else Path.cwd() / "temporal_pfnet_hf_stream_outputs"
                PROGRESS_ROOT = OUTPUT_ROOT / "cache_progress"

                for path in [TEMP_ROOT, ZIP_STAGE_ROOT, EXTRACT_ROOT, HF_HOME_ROOT, CACHE_ROOT, OUTPUT_ROOT, PROGRESS_ROOT]:
                    path.mkdir(parents=True, exist_ok=True)

                os.environ["HF_HOME"] = str(HF_HOME_ROOT)
                os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_HOME_ROOT / "hub")

                print("Temp root:", TEMP_ROOT)
                print("Cache root:", CACHE_ROOT)
                print("Output root:", OUTPUT_ROOT)
                print("HF token variable is set:", bool(HF_TOKEN and HF_TOKEN.startswith("hf_")))
                """
            ),
            _md(
                """
                ## 1. Install Dependencies and Locate Attached Bundle

                The notebook expects the small Kaggle dataset bundle to be attached under `/kaggle/input`.
                It searches for `kaggle_hf_streaming_temporal_pfnet_marker.json`.
                """
            ),
            _code(
                """
                missing = []
                for package in ["pandas", "pyarrow", "sklearn", "tqdm", "huggingface_hub"]:
                    if importlib.util.find_spec(package) is None:
                        missing.append(package)

                if missing:
                    subprocess.check_call([
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "pandas",
                        "pyarrow",
                        "scikit-learn",
                        "tqdm",
                        "huggingface_hub",
                    ])

                import pandas as pd
                from tqdm.auto import tqdm

                def find_package_root() -> Path:
                    marker_name = "kaggle_hf_streaming_temporal_pfnet_marker.json"
                    search_roots = [Path("/kaggle/input"), Path.cwd()]
                    for search_root in search_roots:
                        if not search_root.exists():
                            continue
                        direct_marker = search_root / marker_name
                        if direct_marker.exists():
                            return search_root.resolve()
                        for marker in search_root.rglob(marker_name):
                            return marker.parent.resolve()
                    raise FileNotFoundError(
                        "Could not find kaggle_hf_streaming_temporal_pfnet_marker.json. "
                        "Attach kaggle_hf_streaming_temporal_pfnet_bundle.zip as a Kaggle Dataset."
                    )

                PACKAGE_ROOT = find_package_root()
                sys.path.insert(0, str(PACKAGE_ROOT))
                marker = json.loads((PACKAGE_ROOT / "kaggle_hf_streaming_temporal_pfnet_marker.json").read_text())
                print("Package root:", PACKAGE_ROOT)
                print(json.dumps(marker, indent=2))
                """
            ),
            _md(
                """
                ## 2. Load the Active Manifest and Exact Hugging Face ZIP Plan

                This preserves the same Notebook 36 sequence IDs and split assignment.
                The ZIP plan is already filtered to the Hugging Face files needed for this active manifest.
                """
            ),
            _code(
                """
                active_manifest = pd.read_csv(PACKAGE_ROOT / "data" / "active_temporal_sequence_manifest.csv")
                hf_zip_plan = pd.read_csv(PACKAGE_ROOT / "data" / "matched_hf_zip_plan.csv")

                if MAX_ZIPS is not None:
                    hf_zip_plan = hf_zip_plan.head(int(MAX_ZIPS)).copy()

                print("Active manifest rows:", len(active_manifest))
                print("Valid sequences:", int(active_manifest["sequence_valid_for_training"].astype(bool).sum()))
                print("Matched HF ZIPs in this run:", len(hf_zip_plan))
                print("Matched compressed GiB:", round(float(hf_zip_plan["size_bytes"].sum() / 1024**3), 3))

                campaign_summary = (
                    hf_zip_plan.groupby("campaign_prefix")
                    .agg(zip_count=("remote_path", "count"), size_gb=("size_bytes", lambda s: round(float(s.sum() / 1024**3), 3)))
                    .reset_index()
                    .sort_values("size_gb", ascending=False)
                )
                display(campaign_summary)
                display(hf_zip_plan[["remote_path", "size_mb"]].head(10))
                """
            ),
            _md(
                """
                ## 3. Helper Functions for Batching, Extraction, Cache Manifest Merging, and Cleanup
                """
            ),
            _code(
                """
                def utc_stamp() -> str:
                    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

                def write_json(path: Path, payload: dict) -> None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

                def snapshot_name(value: str) -> str:
                    match = re.search(r"snapshot=([^\\\\/]+)", str(value))
                    return match.group(1) if match else ""

                def snapshot_group(snapshot: str) -> str:
                    return re.sub(r"_batch_\\d+$", "", str(snapshot))

                def safe_extract_zip(zip_path: Path, destination: Path) -> list[str]:
                    destination.mkdir(parents=True, exist_ok=True)
                    extracted = []
                    dest_resolved = destination.resolve()
                    with zipfile.ZipFile(zip_path) as archive:
                        for member in archive.infolist():
                            member_path = destination / member.filename
                            resolved = member_path.resolve()
                            if not str(resolved).startswith(str(dest_resolved)):
                                raise ValueError(f"Unsafe ZIP member outside extraction root: {member.filename}")
                            archive.extract(member, destination)
                            extracted.append(member.filename)
                    return extracted

                def find_solver_roots(extract_root: Path) -> list[Path]:
                    roots = []
                    for manifest in extract_root.rglob("run_manifest.json"):
                        parent = manifest.parent
                        if parent.name.startswith("snapshot=") and (parent / "labels.parquet").exists():
                            roots.append(parent.resolve())
                    return sorted(set(roots))

                def matching_sidecar_root(extract_root: Path, kind: str, snapshot: str) -> Path:
                    if kind == "scenario":
                        direct = extract_root / "implementation_root" / "scenario_factory" / f"snapshot={snapshot}"
                        if direct.exists():
                            return direct
                        matches = list((extract_root / "implementation_root").glob(f"**/scenario_factory/snapshot={snapshot}"))
                    else:
                        direct = extract_root / "implementation_root" / "topology" / "phase3_9" / f"snapshot={snapshot}"
                        if direct.exists():
                            return direct
                        matches = list((extract_root / "implementation_root").glob(f"**/topology/**/snapshot={snapshot}"))
                    return matches[0] if matches else direct

                def build_batches(plan: pd.DataFrame, max_batch_compressed_gb: float) -> list[pd.DataFrame]:
                    batches = []
                    current = []
                    current_bytes = 0
                    limit_bytes = int(float(max_batch_compressed_gb) * 1024**3)
                    for row in plan.to_dict(orient="records"):
                        size = int(row.get("size_bytes") or 0)
                        if current and current_bytes + size > limit_bytes:
                            batches.append(pd.DataFrame(current))
                            current = []
                            current_bytes = 0
                        current.append(row)
                        current_bytes += size
                    if current:
                        batches.append(pd.DataFrame(current))
                    return batches

                def cleanup_paths(*paths: Path) -> None:
                    for path in paths:
                        if path.exists():
                            if path.is_dir():
                                shutil.rmtree(path, ignore_errors=True)
                            else:
                                try:
                                    path.unlink()
                                except OSError:
                                    pass

                def load_combined_manifest(cache_root: Path) -> pd.DataFrame:
                    for name in ["temporal_sequence_cache_manifest.combined.csv", "temporal_sequence_cache_manifest.csv"]:
                        path = cache_root / name
                        if path.exists() and path.stat().st_size > 0:
                            return pd.read_csv(path)
                    return pd.DataFrame()

                def save_combined_manifest(cache_root: Path, manifest: pd.DataFrame) -> None:
                    cache_root.mkdir(parents=True, exist_ok=True)
                    out = manifest.drop_duplicates("sequence_id", keep="last").sort_values("sequence_id").reset_index(drop=True)
                    out.to_csv(cache_root / "temporal_sequence_cache_manifest.combined.csv", index=False)
                    out.to_csv(cache_root / "temporal_sequence_cache_manifest.csv", index=False)

                def append_batch_manifest(cache_root: Path, batch_rows: pd.DataFrame) -> pd.DataFrame:
                    existing = load_combined_manifest(cache_root)
                    combined = batch_rows.copy() if existing.empty else pd.concat([existing, batch_rows], ignore_index=True, sort=False)
                    save_combined_manifest(cache_root, combined)
                    return load_combined_manifest(cache_root)

                def cache_status(cache_root: Path, active: pd.DataFrame) -> dict:
                    combined = load_combined_manifest(cache_root)
                    valid = active[active["sequence_valid_for_training"].astype(bool)].copy()
                    requested_ids = set(valid["sequence_id"].astype(str))
                    cached_ids = set(combined["sequence_id"].astype(str)) if not combined.empty and "sequence_id" in combined else set()
                    sequence_dir = cache_root / "sequences"
                    cache_size = sum(path.stat().st_size for path in sequence_dir.glob("*.pt")) if sequence_dir.exists() else 0
                    return {
                        "requested_valid_sequences": len(requested_ids),
                        "cached_sequences": len(cached_ids & requested_ids),
                        "missing_sequences": len(requested_ids - cached_ids),
                        "cache_tensor_files": len(list(sequence_dir.glob("*.pt"))) if sequence_dir.exists() else 0,
                        "cache_size_gb": round(cache_size / 1024**3, 3),
                    }

                def build_manifest_for_extracted_roots(active: pd.DataFrame, extract_root: Path) -> pd.DataFrame:
                    work = active.copy()
                    if "snapshot_name" not in work.columns:
                        work["snapshot_name"] = work["root_path"].astype(str).map(snapshot_name)
                    frames = []
                    for solver_root in find_solver_roots(extract_root):
                        snap = solver_root.name.replace("snapshot=", "", 1)
                        part = work[work["snapshot_name"].astype(str).eq(snap)].copy()
                        if part.empty:
                            continue
                        scenario_root = matching_sidecar_root(extract_root, "scenario", snap)
                        topology_root = matching_sidecar_root(extract_root, "topology", snap)
                        required = [
                            solver_root / "labels.parquet",
                            solver_root / "pf_node_labels.parquet",
                            solver_root / "pf_edge_labels.parquet",
                            solver_root / "per_step_summary.parquet",
                            solver_root / "timeseries_margins.parquet",
                            scenario_root / "scenario_manifest.parquet",
                            scenario_root / "injection_timeseries.parquet",
                            topology_root / "electrical_nodes.parquet",
                            topology_root / "electrical_edges.parquet",
                        ]
                        missing = [str(path) for path in required if not path.exists()]
                        if missing:
                            print(json.dumps({"snapshot": snap, "missing_required_files": missing[:8]}), flush=True)
                            continue
                        part["root_path"] = str(solver_root)
                        part["scenario_root_path"] = str(scenario_root)
                        part["topology_root_path"] = str(topology_root)
                        frames.append(part)
                    if not frames:
                        return pd.DataFrame(columns=work.columns)
                    return pd.concat(frames, ignore_index=True, sort=False)
                """
            ),
            _md(
                """
                ## 4. Validate Coverage and Create Hugging Face Download Batches

                This is where we prove the ZIP plan still covers every active snapshot group before downloading anything.
                """
            ),
            _code(
                """
                active_manifest["snapshot_name"] = active_manifest["root_path"].astype(str).map(snapshot_name)
                active_manifest["snapshot_group"] = active_manifest["snapshot_name"].astype(str).map(snapshot_group)

                active_groups = set(active_manifest["snapshot_group"].dropna().astype(str))
                zip_names = hf_zip_plan["file_name"].astype(str)
                missing_groups = [group for group in sorted(active_groups) if not zip_names.str.contains(re.escape(group), regex=True).any()]

                print("Active snapshot groups:", len(active_groups))
                print("Missing groups from HF ZIP plan:", len(missing_groups))
                if missing_groups:
                    raise RuntimeError(f"HF ZIP plan does not cover active snapshot groups. Examples: {missing_groups[:10]}")

                hf_batches = build_batches(hf_zip_plan, MAX_BATCH_COMPRESSED_GB)
                if MAX_BATCHES is not None:
                    hf_batches = hf_batches[: int(MAX_BATCHES)]

                batch_summary = pd.DataFrame(
                    [
                        {
                            "batch": idx,
                            "zip_count": len(batch),
                            "compressed_gb": round(float(batch["size_bytes"].sum() / 1024**3), 3),
                        }
                        for idx, batch in enumerate(hf_batches, start=1)
                    ]
                )
                display(batch_summary)
                print("Batches to run:", len(hf_batches))
                """
            ),
            _md(
                """
                ## 5. Build the Temporal Cache from Hugging Face in Batches

                This is the main loop:

                - download a bounded batch of HF ZIPs
                - extract it
                - match extracted snapshot roots back to the active manifest
                - build cache tensors
                - append the global manifest
                - delete raw ZIPs/extracted roots/HF hub cache

                You can stop/restart the notebook. Already processed HF paths and completed `.pt` tensors are reused.
                """
            ),
            _code(
                """
                from huggingface_hub import hf_hub_download
                from implementation_root.surrogate.pf_opf_v2.temporal_dataset import build_temporal_cache

                processed_path = PROGRESS_ROOT / "processed_hf_paths.json"
                if RESTART_CACHE_PLAN and processed_path.exists():
                    processed_path.unlink()

                if processed_path.exists():
                    processed_payload = json.loads(processed_path.read_text(encoding="utf-8"))
                    processed_remote_paths = set(processed_payload.get("processed_remote_paths", []))
                else:
                    processed_remote_paths = set()

                if RUN_CACHE_BUILD:
                    for batch_index, batch in enumerate(hf_batches, start=1):
                        unprocessed = batch[~batch["remote_path"].astype(str).isin(processed_remote_paths)].copy()
                        if unprocessed.empty:
                            print(f"Batch {batch_index}: already processed, skipping.")
                            continue

                        cleanup_paths(ZIP_STAGE_ROOT, EXTRACT_ROOT, HF_HOME_ROOT)
                        ZIP_STAGE_ROOT.mkdir(parents=True, exist_ok=True)
                        EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
                        HF_HOME_ROOT.mkdir(parents=True, exist_ok=True)

                        print(json.dumps({
                            "batch": batch_index,
                            "zip_count": int(len(unprocessed)),
                            "compressed_gb": round(float(unprocessed["size_bytes"].sum() / 1024**3), 3),
                        }), flush=True)

                        local_zips = []
                        for item_no, row in enumerate(tqdm(unprocessed.to_dict(orient="records"), desc=f"download batch {batch_index}"), start=1):
                            remote_path = str(row["remote_path"])
                            print(json.dumps({"download": item_no, "of": len(unprocessed), "remote_path": remote_path}), flush=True)
                            local_zip = Path(
                                hf_hub_download(
                                    repo_id=REPO_ID,
                                    repo_type=REPO_TYPE,
                                    revision=REVISION,
                                    filename=remote_path,
                                    token=HF_TOKEN or None,
                                    local_dir=ZIP_STAGE_ROOT,
                                )
                            )
                            local_zips.append(local_zip)

                        for local_zip in tqdm(local_zips, desc=f"extract batch {batch_index}"):
                            print(json.dumps({"extract": local_zip.name}), flush=True)
                            safe_extract_zip(local_zip, EXTRACT_ROOT)

                        batch_manifest = build_manifest_for_extracted_roots(active_manifest, EXTRACT_ROOT)
                        combined_before = load_combined_manifest(CACHE_ROOT)
                        existing_ids = set(combined_before["sequence_id"].astype(str)) if not combined_before.empty and "sequence_id" in combined_before else set()
                        if not batch_manifest.empty:
                            batch_manifest = batch_manifest[~batch_manifest["sequence_id"].astype(str).isin(existing_ids)].copy()

                        if batch_manifest.empty:
                            print(json.dumps({"batch": batch_index, "cache_action": "skip_no_new_matching_sequences"}), flush=True)
                        else:
                            print(json.dumps({"batch": batch_index, "new_sequences": int(len(batch_manifest))}), flush=True)
                            cache_manifest, cache_report = build_temporal_cache(
                                batch_manifest,
                                CACHE_ROOT,
                                expected_steps=EXPECTED_STEPS,
                                force_rebuild=False,
                                progress_every=250,
                                checkpoint_every=250,
                            )
                            combined = append_batch_manifest(CACHE_ROOT, cache_manifest)
                            write_json(
                                PROGRESS_ROOT / f"cache_batch_{batch_index:04d}_report.json",
                                {"cache_report": cache_report, "combined_rows": int(len(combined))},
                            )

                        processed_remote_paths.update(unprocessed["remote_path"].astype(str).tolist())
                        write_json(
                            processed_path,
                            {"updated_at_utc": utc_stamp(), "processed_remote_paths": sorted(processed_remote_paths)},
                        )
                        write_json(PROGRESS_ROOT / "cache_status.json", cache_status(CACHE_ROOT, active_manifest))

                        cleanup_paths(ZIP_STAGE_ROOT, EXTRACT_ROOT, HF_HOME_ROOT)
                        print("After cleanup:", json.dumps(cache_status(CACHE_ROOT, active_manifest)), flush=True)

                final_status = cache_status(CACHE_ROOT, active_manifest)
                write_json(PROGRESS_ROOT / "cache_status.json", final_status)
                print(json.dumps(final_status, indent=2))
                """
            ),
            _md(
                """
                ## 6. Validate Built Cache

                For the full run, `missing_sequences` must become zero before final training.
                For a smoke run with `MAX_ZIPS` or `MAX_BATCHES`, missing sequences are expected.
                """
            ),
            _code(
                """
                combined_cache_manifest = load_combined_manifest(CACHE_ROOT)
                status = cache_status(CACHE_ROOT, active_manifest)
                print(json.dumps(status, indent=2))

                if combined_cache_manifest.empty:
                    raise RuntimeError("No cache manifest was built.")

                display(combined_cache_manifest.head())
                if MAX_ZIPS is None and MAX_BATCHES is None and status["missing_sequences"] != 0:
                    raise RuntimeError(f"Full cache is incomplete: {status}")
                """
            ),
            _md(
                """
                ## 7. Optional: Upload the Completed Cache as a Kaggle Dataset

                This is disabled by default. Enable only after the cache validates.

                It writes `dataset-metadata.json` into the cache root, then calls Kaggle CLI:

                `kaggle datasets version -p /kaggle/temp/temporal_pfnet_cache -m "..."`
                """
            ),
            _code(
                """
                if ENABLE_KAGGLE_DATASET_UPLOAD:
                    if not KAGGLE_DATASET_ID:
                        raise ValueError("Set KAGGLE_DATASET_ID before enabling upload.")
                    metadata = {
                        "title": KAGGLE_DATASET_ID.split("/")[-1].replace("-", " ").title(),
                        "id": KAGGLE_DATASET_ID,
                        "licenses": [{"name": "CC0-1.0"}],
                    }
                    write_json(CACHE_ROOT / "dataset-metadata.json", metadata)
                    subprocess.check_call([
                        "kaggle",
                        "datasets",
                        "version",
                        "-p",
                        str(CACHE_ROOT),
                        "-m",
                        KAGGLE_DATASET_MESSAGE,
                    ])
                else:
                    print("Kaggle dataset upload disabled. Cache remains at:", CACHE_ROOT)
                """
            ),
            _md(
                """
                ## 8. Train Selected Temporal PFNet Models

                This trains directly from the completed cache manifest.
                Checkpoints and outputs are written under `/kaggle/working/temporal_pfnet_hf_stream_outputs`.
                """
            ),
            _code(
                """
                if RUN_TRAINING:
                    import torch
                    from implementation_root.surrogate.pf_opf_v2.temporal_training import train_torch_temporal_models

                    cache_manifest_for_training = load_combined_manifest(CACHE_ROOT)
                    if cache_manifest_for_training.empty:
                        raise RuntimeError("Cannot train: cache manifest is empty.")

                    model_names = [part.strip() for part in MODELS.split(",") if part.strip()]
                    run_root = OUTPUT_ROOT / f"temporal_pfnet_hf_stream_{'_'.join(model_names)}_{utc_stamp()}"
                    run_root.mkdir(parents=True, exist_ok=True)

                    train_config = {
                        "models": model_names,
                        "epochs": EPOCHS,
                        "hidden_dim": HIDDEN_DIM,
                        "learning_rate": LEARNING_RATE,
                        "checkpoint_every_epochs": CHECKPOINT_EVERY_EPOCHS,
                        "max_train_sequences_per_epoch": MAX_TRAIN_SEQUENCES_PER_EPOCH,
                        "max_eval_sequences": MAX_EVAL_SEQUENCES,
                        "device": "cuda" if torch.cuda.is_available() else "cpu",
                        "cuda_available": bool(torch.cuda.is_available()),
                        "cuda_device_count": int(torch.cuda.device_count()),
                        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    }
                    write_json(run_root / "kaggle_hf_stream_training_config.json", train_config)
                    print(json.dumps(train_config, indent=2))

                    metrics, predictions, skipped = train_torch_temporal_models(
                        cache_manifest_for_training,
                        run_root,
                        model_names=model_names,
                        epochs=EPOCHS,
                        hidden_dim=HIDDEN_DIM,
                        learning_rate=LEARNING_RATE,
                        device=train_config["device"],
                        max_train_sequences_per_epoch=MAX_TRAIN_SEQUENCES_PER_EPOCH,
                        max_eval_sequences=MAX_EVAL_SEQUENCES,
                        progress_every=25,
                        checkpoint_every_epochs=CHECKPOINT_EVERY_EPOCHS,
                        resume_from_checkpoint=True,
                        use_progress_bar=True,
                        run_state_path=run_root / "last_temporal_training_run.json",
                    )
                    metrics.to_csv(run_root / "temporal_torch_model_metrics.csv", index=False)
                    predictions.to_csv(run_root / "temporal_torch_model_predictions.csv", index=False)
                    write_json(run_root / "skipped_models.json", skipped)
                    display(metrics)
                    print("Run root:", run_root)
                else:
                    print("RUN_TRAINING is False; cache build/validation only.")
                """
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, *, hf_token: str = DEFAULT_HF_TOKEN) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_notebook(hf_token=hf_token), indent=2), encoding="utf-8")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Write the self-contained Kaggle HF streaming Temporal PFNet notebook.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--hf-token", default=DEFAULT_HF_TOKEN)
    args = parser.parse_args()
    write_notebook(args.output, hf_token=args.hf_token)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
