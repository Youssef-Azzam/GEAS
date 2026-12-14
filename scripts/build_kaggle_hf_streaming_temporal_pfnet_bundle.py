from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import textwrap
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "kaggle_hf_streaming_temporal_pfnet_bundle"
ANALYSIS_ROOT = PROJECT_ROOT / "outputs" / "analysis" / "kaggle_hf_temporal_training_feasibility_20260628"
HF_TOKEN_ENV = "HF_TOKEN"
ACTIVE_SEQUENCE_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "surrogate_outputs"
    / "temporal_pf_opf"
    / "runs"
    / "temporal_pf_opf_full_20260627T234403Z"
    / "temporal_sequence_manifest.csv"
)
HF_BASE_INVENTORY = ANALYSIS_ROOT / "hf_file_inventory_base.csv"


def _copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_or_create_package_init(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy2(src, dst)
    else:
        dst.write_text("", encoding="utf-8")


def _copy_tree(src: Path, dst: Path, *, patterns: tuple[str, ...] = ("*.py",)) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    for pattern in patterns:
        for file_path in src.glob(pattern):
            if file_path.is_file():
                _copy_file(file_path, dst / file_path.name)


def _zip_dir(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in source.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(source))


def _snapshot_name(value: str) -> str:
    match = re.search(r"snapshot=([^\\/]+)", str(value))
    return match.group(1) if match else ""


def _snapshot_group(snapshot: str) -> str:
    return re.sub(r"_batch_\d+$", "", str(snapshot))


def _build_matched_hf_plan(active_manifest: pd.DataFrame, hf_inventory: pd.DataFrame) -> pd.DataFrame:
    active = active_manifest.copy()
    active["snapshot_name"] = active["root_path"].astype(str).map(_snapshot_name)
    groups = sorted({_snapshot_group(snapshot) for snapshot in active["snapshot_name"].dropna().astype(str) if snapshot})
    zips = hf_inventory[hf_inventory["is_zip"].astype(bool)].copy()
    zips["file_name"] = zips["file_name"].astype(str)
    matched = zips[zips["file_name"].map(lambda name: any(group in name for group in groups))].copy()
    if matched.empty:
        raise RuntimeError("No Hugging Face ZIPs matched the active temporal manifest snapshot groups.")
    matched = matched.sort_values(["campaign_prefix", "remote_path"]).reset_index(drop=True)
    matched["match_policy"] = "snapshot_group_in_file_name"
    return matched


def _write_runtime_script(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        textwrap.dedent(
            r'''
            from __future__ import annotations

            import argparse
            import json
            import os
            import re
            import shutil
            import subprocess
            import sys
            import time
            import zipfile
            from datetime import datetime, timezone
            from pathlib import Path
            from typing import Any

            import pandas as pd


            REPO_ID = "AIsekai/lv-twin-checkpoints"
            REPO_TYPE = "dataset"
            REVISION = "main"


            def utc_stamp() -> str:
                return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


            def find_package_root(explicit: str | None = None) -> Path:
                if explicit:
                    root = Path(explicit).resolve()
                    if (root / "kaggle_hf_streaming_temporal_pfnet_marker.json").exists():
                        return root
                    raise FileNotFoundError(f"Marker not found under explicit package root: {root}")
                marker_name = "kaggle_hf_streaming_temporal_pfnet_marker.json"
                for search_root in (Path("/kaggle/input"), Path.cwd()):
                    if not search_root.exists():
                        continue
                    direct_marker = search_root / marker_name
                    if direct_marker.exists():
                        return search_root.resolve()
                    for marker in search_root.rglob(marker_name):
                        return marker.parent.resolve()
                raise FileNotFoundError("Attach the small HF-streaming Temporal PFNet Kaggle bundle first.")


            def resolve_hf_token() -> str | None:
                for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
                    value = os.environ.get(key)
                    if value:
                        return value.strip()
                try:
                    from kaggle_secrets import UserSecretsClient

                    client = UserSecretsClient()
                    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
                        try:
                            value = client.get_secret(key)
                        except Exception:
                            value = None
                        if value:
                            return str(value).strip()
                except Exception:
                    pass
                return None


            def snapshot_name(value: str) -> str:
                match = re.search(r"snapshot=([^\\/]+)", str(value))
                return match.group(1) if match else ""


            def split_models(text: str) -> list[str]:
                return [part.strip() for part in text.split(",") if part.strip()]


            def safe_extract_zip(zip_path: Path, destination: Path) -> list[str]:
                destination.mkdir(parents=True, exist_ok=True)
                extracted: list[str] = []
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
                if matches:
                    return matches[0]
                return direct


            def build_batches(plan: pd.DataFrame, max_batch_compressed_gb: float) -> list[pd.DataFrame]:
                batches: list[list[dict[str, Any]]] = []
                current: list[dict[str, Any]] = []
                current_bytes = 0
                limit_bytes = int(float(max_batch_compressed_gb) * 1024**3)
                for row in plan.to_dict(orient="records"):
                    size = int(row.get("size_bytes") or 0)
                    if current and current_bytes + size > limit_bytes:
                        batches.append(current)
                        current = []
                        current_bytes = 0
                    current.append(row)
                    current_bytes += size
                if current:
                    batches.append(current)
                return [pd.DataFrame(rows) for rows in batches]


            def load_combined_manifest(cache_root: Path) -> pd.DataFrame:
                combined = cache_root / "temporal_sequence_cache_manifest.combined.csv"
                canonical = cache_root / "temporal_sequence_cache_manifest.csv"
                for path in (combined, canonical):
                    if path.exists() and path.stat().st_size > 0:
                        return pd.read_csv(path)
                return pd.DataFrame()


            def save_combined_manifest(cache_root: Path, manifest: pd.DataFrame) -> None:
                cache_root.mkdir(parents=True, exist_ok=True)
                combined = cache_root / "temporal_sequence_cache_manifest.combined.csv"
                canonical = cache_root / "temporal_sequence_cache_manifest.csv"
                manifest = manifest.drop_duplicates("sequence_id", keep="last").sort_values("sequence_id").reset_index(drop=True)
                manifest.to_csv(combined, index=False)
                manifest.to_csv(canonical, index=False)


            def append_batch_manifest(cache_root: Path, batch_rows: pd.DataFrame) -> pd.DataFrame:
                existing = load_combined_manifest(cache_root)
                if existing.empty:
                    combined = batch_rows.copy()
                else:
                    combined = pd.concat([existing, batch_rows], ignore_index=True, sort=False)
                save_combined_manifest(cache_root, combined)
                return load_combined_manifest(cache_root)


            def build_manifest_for_extracted_roots(active: pd.DataFrame, extract_root: Path) -> pd.DataFrame:
                active = active.copy()
                if "snapshot_name" not in active.columns:
                    active["snapshot_name"] = active["root_path"].astype(str).map(snapshot_name)
                frames: list[pd.DataFrame] = []
                for solver_root in find_solver_roots(extract_root):
                    snap = solver_root.name.replace("snapshot=", "", 1)
                    part = active[active["snapshot_name"].astype(str).eq(snap)].copy()
                    if part.empty:
                        continue
                    scenario_root = matching_sidecar_root(extract_root, "scenario", snap)
                    topology_root = matching_sidecar_root(extract_root, "topology", snap)
                    required = [
                        solver_root / "labels.parquet",
                        solver_root / "pf_node_labels.parquet",
                        solver_root / "pf_edge_labels.parquet",
                        solver_root / "per_step_summary.parquet",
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
                    return pd.DataFrame(columns=active.columns)
                return pd.concat(frames, ignore_index=True, sort=False)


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


            def cache_status(cache_root: Path, active: pd.DataFrame) -> dict[str, Any]:
                combined = load_combined_manifest(cache_root)
                valid = active[active["sequence_valid_for_training"].astype(bool)].copy()
                cached_ids = set(combined["sequence_id"].astype(str)) if not combined.empty and "sequence_id" in combined else set()
                requested_ids = set(valid["sequence_id"].astype(str))
                return {
                    "requested_valid_sequences": len(requested_ids),
                    "cached_sequences": len(cached_ids & requested_ids),
                    "missing_sequences": len(requested_ids - cached_ids),
                    "cache_size_gb": round(sum(path.stat().st_size for path in (cache_root / "sequences").glob("*.pt")) / 1024**3, 3)
                    if (cache_root / "sequences").exists()
                    else 0.0,
                }


            def write_json(path: Path, payload: dict[str, Any]) -> None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


            def build_cache(args: argparse.Namespace, package_root: Path) -> pd.DataFrame:
                os.environ.setdefault("HF_HOME", str(Path(args.temp_root) / "hf_home"))
                os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(args.temp_root) / "hf_home" / "hub"))
                from huggingface_hub import hf_hub_download

                sys.path.insert(0, str(package_root))
                from implementation_root.surrogate.pf_opf_v2.temporal_dataset import build_temporal_cache

                active = pd.read_csv(package_root / "data" / "active_temporal_sequence_manifest.csv")
                active["snapshot_name"] = active["root_path"].astype(str).map(snapshot_name)
                plan = pd.read_csv(package_root / "data" / "matched_hf_zip_plan.csv")
                if args.max_zips is not None:
                    plan = plan.head(int(args.max_zips)).copy()
                cache_root = Path(args.cache_root)
                temp_root = Path(args.temp_root)
                zip_root = temp_root / "hf_zip_stage"
                extract_root = temp_root / "hf_extract_stage"
                progress_root = Path(args.output_root) / "cache_progress"
                progress_root.mkdir(parents=True, exist_ok=True)
                processed_path = progress_root / "processed_hf_paths.json"
                if processed_path.exists():
                    processed = set(json.loads(processed_path.read_text(encoding="utf-8")).get("processed_remote_paths", []))
                else:
                    processed = set()
                if args.restart_cache_plan:
                    processed = set()

                remaining = plan[~plan["remote_path"].astype(str).isin(processed)].copy()
                batches = build_batches(remaining, float(args.max_batch_compressed_gb))
                if args.max_batches is not None:
                    batches = batches[: int(args.max_batches)]
                token = resolve_hf_token()
                if token is None:
                    print("No HF token found in env/Kaggle secrets; continuing unauthenticated.", flush=True)

                for batch_index, batch in enumerate(batches, start=1):
                    cleanup_paths(zip_root, extract_root, Path(os.environ["HF_HOME"]))
                    zip_root.mkdir(parents=True, exist_ok=True)
                    extract_root.mkdir(parents=True, exist_ok=True)
                    batch_size_gb = float(batch["size_bytes"].sum() / 1024**3)
                    print(json.dumps({"batch": batch_index, "zip_count": len(batch), "compressed_gb": round(batch_size_gb, 3)}), flush=True)
                    local_zips: list[Path] = []
                    for item_no, row in enumerate(batch.to_dict(orient="records"), start=1):
                        remote_path = str(row["remote_path"])
                        print(json.dumps({"download": item_no, "of": len(batch), "remote_path": remote_path}), flush=True)
                        local_zip = Path(
                            hf_hub_download(
                                repo_id=REPO_ID,
                                repo_type=REPO_TYPE,
                                revision=REVISION,
                                filename=remote_path,
                                token=token,
                                local_dir=zip_root,
                            )
                        )
                        local_zips.append(local_zip)
                    for local_zip in local_zips:
                        print(json.dumps({"extract": str(local_zip.name)}), flush=True)
                        safe_extract_zip(local_zip, extract_root)

                    batch_manifest = build_manifest_for_extracted_roots(active, extract_root)
                    combined_before = load_combined_manifest(cache_root)
                    existing_ids = set(combined_before["sequence_id"].astype(str)) if not combined_before.empty and "sequence_id" in combined_before else set()
                    if not batch_manifest.empty:
                        batch_manifest = batch_manifest[~batch_manifest["sequence_id"].astype(str).isin(existing_ids)].copy()
                    if batch_manifest.empty:
                        print(json.dumps({"batch": batch_index, "cache_action": "skip_no_new_matching_sequences"}), flush=True)
                    else:
                        print(json.dumps({"batch": batch_index, "new_sequences": int(len(batch_manifest))}), flush=True)
                        cache_manifest, report = build_temporal_cache(
                            batch_manifest,
                            cache_root,
                            expected_steps=int(args.expected_steps),
                            force_rebuild=False,
                            progress_every=int(args.cache_progress_every),
                            checkpoint_every=int(args.cache_checkpoint_every),
                        )
                        combined = append_batch_manifest(cache_root, cache_manifest)
                        write_json(progress_root / f"cache_batch_{batch_index:04d}_report.json", {"report": report, "combined_rows": len(combined)})

                    processed.update(batch["remote_path"].astype(str).tolist())
                    write_json(processed_path, {"updated_at_utc": utc_stamp(), "processed_remote_paths": sorted(processed)})
                    write_json(progress_root / "cache_status.json", cache_status(cache_root, active))
                    cleanup_paths(zip_root, extract_root, Path(os.environ["HF_HOME"]))

                combined = load_combined_manifest(cache_root)
                status = cache_status(cache_root, active)
                write_json(progress_root / "cache_status.json", status)
                print(json.dumps({"final_cache_status": status}, indent=2), flush=True)
                return combined


            def train(args: argparse.Namespace, package_root: Path, cache_manifest: pd.DataFrame | None = None) -> None:
                sys.path.insert(0, str(package_root))
                import torch
                from implementation_root.surrogate.pf_opf_v2.temporal_training import train_torch_temporal_models

                cache_root = Path(args.cache_root)
                if cache_manifest is None or cache_manifest.empty:
                    cache_manifest = load_combined_manifest(cache_root)
                if cache_manifest.empty:
                    raise RuntimeError("Cache manifest is empty; build cache before training.")
                run_root = Path(args.output_root) / f"temporal_pfnet_hf_stream_{'_'.join(split_models(args.models))}_{utc_stamp()}"
                run_root.mkdir(parents=True, exist_ok=True)
                config = {
                    "models": split_models(args.models),
                    "epochs": int(args.epochs),
                    "hidden_dim": int(args.hidden_dim),
                    "learning_rate": float(args.learning_rate),
                    "checkpoint_every_epochs": int(args.checkpoint_every_epochs),
                    "device": "cuda" if torch.cuda.is_available() else "cpu",
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_device_count": int(torch.cuda.device_count()),
                    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                }
                write_json(run_root / "kaggle_hf_stream_training_config.json", config)
                print(json.dumps(config, indent=2), flush=True)
                metrics, predictions, skipped = train_torch_temporal_models(
                    cache_manifest,
                    run_root,
                    model_names=split_models(args.models),
                    epochs=int(args.epochs),
                    hidden_dim=int(args.hidden_dim),
                    learning_rate=float(args.learning_rate),
                    device=config["device"],
                    max_train_sequences_per_epoch=args.max_train_sequences_per_epoch,
                    max_eval_sequences=args.max_eval_sequences,
                    progress_every=int(args.train_progress_every),
                    checkpoint_every_epochs=int(args.checkpoint_every_epochs),
                    resume_from_checkpoint=True,
                    use_progress_bar=True,
                    run_state_path=run_root / "last_temporal_training_run.json",
                )
                metrics.to_csv(run_root / "temporal_torch_model_metrics.csv", index=False)
                predictions.to_csv(run_root / "temporal_torch_model_predictions.csv", index=False)
                write_json(run_root / "skipped_models.json", skipped)
                print(f"Run root: {run_root}", flush=True)


            def prepare_kaggle_dataset_metadata(args: argparse.Namespace) -> None:
                if not args.kaggle_dataset_id:
                    return
                cache_root = Path(args.cache_root)
                metadata = {
                    "title": args.kaggle_dataset_id.split("/")[-1].replace("-", " ").title(),
                    "id": args.kaggle_dataset_id,
                    "licenses": [{"name": "CC0-1.0"}],
                }
                write_json(cache_root / "dataset-metadata.json", metadata)
                print(f"Wrote Kaggle dataset metadata: {cache_root / 'dataset-metadata.json'}", flush=True)
                if args.kaggle_dataset_upload:
                    cmd = ["kaggle", "datasets", "version", "-p", str(cache_root), "-m", args.kaggle_dataset_message]
                    print("Running optional Kaggle dataset upload:", " ".join(cmd), flush=True)
                    subprocess.check_call(cmd)


            def parse_args() -> argparse.Namespace:
                parser = argparse.ArgumentParser(description="Stream HF ZIP batches, build Temporal PFNet cache on Kaggle, then optionally train.")
                parser.add_argument("--package-root")
                parser.add_argument("--temp-root", default="/kaggle/temp/temporal_pfnet_hf_stream")
                parser.add_argument("--cache-root", default="/kaggle/temp/temporal_pfnet_cache")
                parser.add_argument("--output-root", default="/kaggle/working/temporal_pfnet_hf_stream_outputs")
                parser.add_argument("--max-batch-compressed-gb", type=float, default=4.0)
                parser.add_argument("--max-zips", type=int)
                parser.add_argument("--max-batches", type=int)
                parser.add_argument("--expected-steps", type=int, default=48)
                parser.add_argument("--cache-progress-every", type=int, default=250)
                parser.add_argument("--cache-checkpoint-every", type=int, default=250)
                parser.add_argument("--restart-cache-plan", action="store_true")
                parser.add_argument("--cache-only", action="store_true")
                parser.add_argument("--train-only", action="store_true")
                parser.add_argument("--models", default="circuit_resistance_pfnet,resistance_attention_pfnet")
                parser.add_argument("--epochs", type=int, default=30)
                parser.add_argument("--hidden-dim", type=int, default=64)
                parser.add_argument("--learning-rate", type=float, default=1e-3)
                parser.add_argument("--checkpoint-every-epochs", type=int, default=1)
                parser.add_argument("--max-train-sequences-per-epoch", type=int)
                parser.add_argument("--max-eval-sequences", type=int)
                parser.add_argument("--train-progress-every", type=int, default=25)
                parser.add_argument("--kaggle-dataset-id", default="")
                parser.add_argument("--kaggle-dataset-message", default="Temporal PFNet cache built from Hugging Face streamed ZIPs")
                parser.add_argument("--kaggle-dataset-upload", action="store_true")
                return parser.parse_args()


            def main() -> int:
                args = parse_args()
                package_root = find_package_root(args.package_root)
                if args.train_only:
                    cache_manifest = load_combined_manifest(Path(args.cache_root))
                else:
                    cache_manifest = build_cache(args, package_root)
                prepare_kaggle_dataset_metadata(args)
                if not args.cache_only:
                    train(args, package_root, cache_manifest)
                return 0


            if __name__ == "__main__":
                raise SystemExit(main())
            '''
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def _write_notebook(path: Path) -> None:
    import importlib.util

    writer_path = PROJECT_ROOT / "scripts" / "write_kaggle_hf_stream_temporal_notebook.py"
    spec = importlib.util.spec_from_file_location("write_kaggle_hf_stream_temporal_notebook", writer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load notebook writer: {writer_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write_notebook(path, hf_token=os.environ.get(HF_TOKEN_ENV, ''))


def _write_readme(path: Path, matched_plan: pd.DataFrame, active_manifest: pd.DataFrame) -> None:
    valid_count = int(active_manifest["sequence_valid_for_training"].astype(bool).sum())
    path.write_text(
        textwrap.dedent(
            f"""
            # Kaggle HF Streaming Temporal PFNet Bundle

            This is the small Kaggle bundle for building the Temporal PFNet cache from Hugging Face inside Kaggle.
            It avoids uploading the prepared 34+ GiB tensor cache from the local machine.

            ## Contents

            - `notebooks/kaggle_hf_stream_temporal_cache_train.ipynb`: primary Kaggle workflow notebook with visible cells for batch planning, HF download, extraction, cache building, cleanup, optional cache upload, and training.
            - `kaggle_hf_stream_temporal_cache_train.py`: script fallback for the same stream/cache/train workflow.
            - `data/active_temporal_sequence_manifest.csv`: active Notebook 36 manifest with fixed sequence IDs/splits.
            - `data/matched_hf_zip_plan.csv`: exact HF ZIP subset matched to the active manifest.
            - `implementation_root/surrogate/pf_opf_v2/*.py`: minimal PF/OPF temporal training package.

            ## Measured Plan

            - Active valid sequences to cache: `{valid_count}`
            - Matched HF ZIPs: `{len(matched_plan)}`
            - Matched compressed HF size: `{matched_plan["size_bytes"].sum() / 1024**3:.3f} GiB`

            ## Kaggle Defaults

            - Raw/extracted batch workspace: `/kaggle/temp/temporal_pfnet_hf_stream`
            - Final tensor cache: `/kaggle/temp/temporal_pfnet_cache`
            - Training outputs/checkpoints: `/kaggle/working/temporal_pfnet_hf_stream_outputs`
            - Default compressed ZIP batch size: `4.0 GiB`

            This keeps final cache plus one raw/extracted batch under the larger temp area instead of `/kaggle/working`.

            ## Token Handling

            The Kaggle notebook resolves `HF_TOKEN` at runtime from the environment or Kaggle Secrets and passes it to the runner process. Do not print it in notebook outputs.
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def build_bundle(output_root: Path = OUTPUT_ROOT) -> dict:
    if not ACTIVE_SEQUENCE_MANIFEST.exists():
        raise FileNotFoundError(ACTIVE_SEQUENCE_MANIFEST)
    if not HF_BASE_INVENTORY.exists():
        raise FileNotFoundError(HF_BASE_INVENTORY)
    active = pd.read_csv(ACTIVE_SEQUENCE_MANIFEST)
    active["snapshot_name"] = active["root_path"].astype(str).map(_snapshot_name)
    active["snapshot_group"] = active["snapshot_name"].astype(str).map(_snapshot_group)
    hf_inventory = pd.read_csv(HF_BASE_INVENTORY)
    matched = _build_matched_hf_plan(active, hf_inventory)

    if output_root.exists():
        shutil.rmtree(output_root)
    staging = output_root / "staging" / "kaggle_hf_streaming_temporal_pfnet_bundle"
    staging.mkdir(parents=True, exist_ok=True)

    marker = {
        "bundle_name": "kaggle_hf_streaming_temporal_pfnet_bundle",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_valid_sequences": int(active["sequence_valid_for_training"].astype(bool).sum()),
        "matched_hf_zip_count": int(len(matched)),
        "matched_hf_zip_size_gb": float(matched["size_bytes"].sum() / 1024**3),
        "repo_id": "AIsekai/lv-twin-checkpoints",
        "repo_type": "dataset",
    }
    (staging / "kaggle_hf_streaming_temporal_pfnet_marker.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")

    data_dir = staging / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    active.to_csv(data_dir / "active_temporal_sequence_manifest.csv", index=False)
    matched.to_csv(data_dir / "matched_hf_zip_plan.csv", index=False)
    matched.groupby("campaign_prefix").agg(
        zip_count=("remote_path", "count"),
        size_gb=("size_bytes", lambda values: float(values.sum() / 1024**3)),
    ).reset_index().to_csv(data_dir / "matched_hf_zip_plan_by_campaign.csv", index=False)

    _copy_or_create_package_init(PROJECT_ROOT / "implementation_root" / "__init__.py", staging / "implementation_root" / "__init__.py")
    _copy_or_create_package_init(PROJECT_ROOT / "implementation_root" / "surrogate" / "__init__.py", staging / "implementation_root" / "surrogate" / "__init__.py")
    _copy_or_create_package_init(PROJECT_ROOT / "implementation_root" / "solver" / "__init__.py", staging / "implementation_root" / "solver" / "__init__.py")
    _copy_file(PROJECT_ROOT / "implementation_root" / "solver" / "stress_score.py", staging / "implementation_root" / "solver" / "stress_score.py")
    _copy_or_create_package_init(
        PROJECT_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2" / "__init__.py",
        staging / "implementation_root" / "surrogate" / "pf_opf_v2" / "__init__.py",
    )
    _copy_tree(PROJECT_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2", staging / "implementation_root" / "surrogate" / "pf_opf_v2")

    _write_runtime_script(staging / "kaggle_hf_stream_temporal_cache_train.py")
    _write_notebook(staging / "notebooks" / "kaggle_hf_stream_temporal_cache_train.ipynb")
    _write_readme(staging / "README_KAGGLE_HF_STREAMING_TEMPORAL_PFNET.md", matched, active)
    (staging / "requirements_kaggle.txt").write_text("pandas\npyarrow\nscikit-learn\ntqdm\nmatplotlib\nhuggingface_hub\n", encoding="utf-8")

    package_manifest = {
        **marker,
        "staging_root": str(staging),
        "files": [str(path.relative_to(staging)).replace("\\", "/") for path in staging.rglob("*") if path.is_file()],
    }
    (staging / "PACKAGE_MANIFEST.json").write_text(json.dumps(package_manifest, indent=2), encoding="utf-8")

    zip_path = output_root / "kaggle_hf_streaming_temporal_pfnet_bundle.zip"
    _zip_dir(staging, zip_path)
    return {
        "zip_path": str(zip_path),
        "staging_root": str(staging),
        **marker,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the small Kaggle HF-streaming Temporal PFNet bundle.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_bundle(args.output_root)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
