from __future__ import annotations

import argparse
import json
import shutil
import textwrap
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "kaggle_temporal_pfnet_training_bundle"
ANALYSIS_ROOT = PROJECT_ROOT / "outputs" / "analysis" / "kaggle_hf_temporal_training_feasibility_20260628"

ACTIVE_RUN_ROOT = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "surrogate_outputs"
    / "temporal_pf_opf"
    / "runs"
    / "temporal_pf_opf_full_20260627T234403Z"
)
STABLE_CACHE_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "digital_twin_outputs"
    / "surrogate_outputs"
    / "temporal_pf_opf"
    / "cache"
    / "v3_empirical_balanced_plus_older_v3_full_48steps"
    / "temporal_sequence_cache_manifest.csv"
)
ACTIVE_SEQUENCE_MANIFEST = ACTIVE_RUN_ROOT / "temporal_sequence_manifest.csv"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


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


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _selected_cache_manifest() -> pd.DataFrame:
    if not ACTIVE_SEQUENCE_MANIFEST.exists():
        raise FileNotFoundError(ACTIVE_SEQUENCE_MANIFEST)
    if not STABLE_CACHE_MANIFEST.exists():
        raise FileNotFoundError(STABLE_CACHE_MANIFEST)
    active = pd.read_csv(ACTIVE_SEQUENCE_MANIFEST)
    cache = pd.read_csv(STABLE_CACHE_MANIFEST)
    selected = active.drop(columns=["cache_path"], errors="ignore").merge(
        cache[["sequence_id", "cache_path", "node_count", "edge_count", "node_feature_count", "edge_feature_count", "time_steps"]],
        on="sequence_id",
        how="left",
        suffixes=("", "_cache"),
    )
    if selected["cache_path"].isna().any():
        missing = int(selected["cache_path"].isna().sum())
        raise ValueError(f"Selected active manifest has {missing} sequences missing from stable cache manifest")
    selected["cache_file_name"] = selected["sequence_id"].astype(str) + ".pt"
    selected["cache_rel_path"] = "sequences/" + selected["cache_file_name"]
    return selected


def _write_runner_script(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        textwrap.dedent(
            r'''
            from __future__ import annotations

            import argparse
            import json
            import os
            import shutil
            import sys
            import zipfile
            from datetime import datetime, timezone
            from pathlib import Path

            import pandas as pd


            def _find_package_root(explicit: str | None = None) -> Path:
                if explicit:
                    root = Path(explicit).resolve()
                    if (root / "kaggle_temporal_pfnet_runner_marker.json").exists():
                        return root
                    raise FileNotFoundError(f"Marker not found under explicit package root: {root}")
                candidates: list[Path] = []
                if Path("/kaggle/input").exists():
                    candidates.extend(path for path in Path("/kaggle/input").glob("*") if path.is_dir())
                    candidates.extend(path for path in Path("/kaggle/input").glob("*/*") if path.is_dir())
                candidates.append(Path.cwd())
                candidates.extend(path for path in Path.cwd().glob("*") if path.is_dir())
                for candidate in candidates:
                    if (candidate / "kaggle_temporal_pfnet_runner_marker.json").exists():
                        return candidate.resolve()
                raise FileNotFoundError(
                    "Could not find kaggle_temporal_pfnet_runner_marker.json. "
                    "Attach/upload the runner or cache-pack dataset to the notebook."
                )


            def _parse_models(text: str) -> list[str]:
                return [part.strip() for part in text.split(",") if part.strip()]


            def _prepare_manifest(package_root: Path, manifest_path: Path, strict_cache: bool) -> pd.DataFrame:
                df = pd.read_csv(manifest_path)
                if "cache_rel_path" in df.columns:
                    cache_root = package_root / "data" / "temporal_pfnet_cache"
                    df["cache_path"] = df["cache_rel_path"].map(lambda value: str(cache_root / str(value)))
                elif "cache_path" in df.columns:
                    df["cache_path"] = df["cache_path"].map(
                        lambda value: str((package_root / str(value)).resolve()) if not Path(str(value)).is_absolute() else str(value)
                    )
                else:
                    raise ValueError(f"Manifest lacks cache_rel_path/cache_path columns: {manifest_path}")
                if strict_cache:
                    exists = df["cache_path"].map(lambda value: Path(str(value)).exists())
                    missing = int((~exists).sum())
                    if missing:
                        examples = df.loc[~exists, "cache_path"].head(5).tolist()
                        raise FileNotFoundError(
                            f"Cache manifest references {missing} missing tensors. Examples: {examples}. "
                            "Use the data-bearing cache pack, not the small runner-only ZIP."
                        )
                return df


            def _zip_outputs(run_root: Path) -> Path:
                archive_path = run_root.parent / f"{run_root.name}_outputs.zip"
                with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                    for path in run_root.rglob("*"):
                        if path.is_file():
                            archive.write(path, path.relative_to(run_root.parent))
                return archive_path


            def parse_args() -> argparse.Namespace:
                parser = argparse.ArgumentParser(description="Train temporal PFNet models from a Kaggle-mounted prepared tensor cache.")
                parser.add_argument("--package-root")
                parser.add_argument("--models", default="circuit_resistance_pfnet,resistance_attention_pfnet")
                parser.add_argument("--epochs", type=int, default=30)
                parser.add_argument("--hidden-dim", type=int, default=64)
                parser.add_argument("--learning-rate", type=float, default=1e-3)
                parser.add_argument("--checkpoint-every-epochs", type=int, default=1)
                parser.add_argument("--max-train-sequences-per-epoch", type=int)
                parser.add_argument("--max-eval-sequences", type=int)
                parser.add_argument("--progress-every", type=int, default=25)
                parser.add_argument("--strict-cache", action="store_true", default=True)
                parser.add_argument("--no-strict-cache", dest="strict_cache", action="store_false")
                parser.add_argument("--output-root", default="/kaggle/working/temporal_pfnet_runs")
                return parser.parse_args()


            def main() -> int:
                args = parse_args()
                package_root = _find_package_root(args.package_root)
                sys.path.insert(0, str(package_root))

                import torch

                from implementation_root.surrogate.pf_opf_v2.temporal_training import train_torch_temporal_models

                marker = json.loads((package_root / "kaggle_temporal_pfnet_runner_marker.json").read_text(encoding="utf-8"))
                manifest_path = package_root / marker["cache_manifest"]
                cache_manifest = _prepare_manifest(package_root, manifest_path, strict_cache=bool(args.strict_cache))

                output_root = Path(args.output_root)
                output_root.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                model_slug = "_".join(_parse_models(args.models))
                run_root = output_root / f"temporal_pfnet_kaggle_{model_slug}_{stamp}"
                run_root.mkdir(parents=True, exist_ok=True)

                run_config = {
                    "package_root": str(package_root),
                    "manifest_path": str(manifest_path),
                    "models": _parse_models(args.models),
                    "epochs": int(args.epochs),
                    "hidden_dim": int(args.hidden_dim),
                    "learning_rate": float(args.learning_rate),
                    "checkpoint_every_epochs": int(args.checkpoint_every_epochs),
                    "max_train_sequences_per_epoch": args.max_train_sequences_per_epoch,
                    "max_eval_sequences": args.max_eval_sequences,
                    "torch_version": torch.__version__,
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_device_count": int(torch.cuda.device_count()),
                    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                }
                (run_root / "kaggle_run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
                print(json.dumps(run_config, indent=2))

                metrics, predictions, skipped = train_torch_temporal_models(
                    cache_manifest,
                    run_root,
                    model_names=_parse_models(args.models),
                    epochs=int(args.epochs),
                    hidden_dim=int(args.hidden_dim),
                    learning_rate=float(args.learning_rate),
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    max_train_sequences_per_epoch=args.max_train_sequences_per_epoch,
                    max_eval_sequences=args.max_eval_sequences,
                    progress_every=int(args.progress_every),
                    checkpoint_every_epochs=int(args.checkpoint_every_epochs),
                    resume_from_checkpoint=True,
                    use_progress_bar=True,
                    run_state_path=run_root / "last_temporal_training_run.json",
                )
                metrics.to_csv(run_root / "temporal_torch_model_metrics.csv", index=False)
                predictions.to_csv(run_root / "temporal_torch_model_predictions.csv", index=False)
                (run_root / "skipped_models.json").write_text(json.dumps(skipped, indent=2, default=str), encoding="utf-8")
                archive_path = _zip_outputs(run_root)
                print(f"Run root: {run_root}")
                print(f"Output archive: {archive_path}")
                if skipped:
                    print("Skipped:", skipped)
                return 0


            if __name__ == "__main__":
                raise SystemExit(main())
            '''
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def _write_notebook(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def md(source: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}

    def code(source: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.strip() + "\n"}

    notebook = {
        "cells": [
            md(
                """
                # Kaggle Temporal PFNet Training

                Attach the Kaggle dataset that contains this bundle. For a full run without rebuilding cache,
                use the data-bearing cache pack produced by `scripts/build_kaggle_temporal_pfnet_training_bundle.py --include-cache-pack`.
                """
            ),
            code(
                """
                from pathlib import Path
                import os, sys, subprocess, json

                # Edit these before running.
                MODELS = "circuit_resistance_pfnet,resistance_attention_pfnet"
                EPOCHS = 30
                HIDDEN_DIM = 64
                LEARNING_RATE = 1e-3
                CHECKPOINT_EVERY_EPOCHS = 1

                # Set these to small numbers only for a smoke run.
                MAX_TRAIN_SEQUENCES_PER_EPOCH = None
                MAX_EVAL_SEQUENCES = None

                print("Kaggle input exists:", Path("/kaggle/input").exists())
                print("Kaggle working:", Path("/kaggle/working").exists())
                """
            ),
            code(
                """
                import importlib.util, subprocess, sys

                missing = []
                for package in ["pandas", "pyarrow", "sklearn", "tqdm"]:
                    if importlib.util.find_spec(package) is None:
                        missing.append(package)
                if missing:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "scikit-learn", "tqdm"])
                """
            ),
            code(
                """
                import subprocess, sys
                from pathlib import Path

                def find_runner_script():
                    candidates = []
                    if Path("/kaggle/input").exists():
                        candidates.extend(Path("/kaggle/input").glob("*/kaggle_train_temporal_pfnet.py"))
                        candidates.extend(Path("/kaggle/input").glob("*/*/kaggle_train_temporal_pfnet.py"))
                    candidates.append(Path("kaggle_train_temporal_pfnet.py"))
                    for candidate in candidates:
                        if candidate.exists():
                            return candidate
                    raise FileNotFoundError("Could not find kaggle_train_temporal_pfnet.py in /kaggle/input or the current directory")

                runner_script = find_runner_script()
                cmd = [
                    sys.executable,
                    str(runner_script),
                    "--models", MODELS,
                    "--epochs", str(EPOCHS),
                    "--hidden-dim", str(HIDDEN_DIM),
                    "--learning-rate", str(LEARNING_RATE),
                    "--checkpoint-every-epochs", str(CHECKPOINT_EVERY_EPOCHS),
                ]
                if MAX_TRAIN_SEQUENCES_PER_EPOCH is not None:
                    cmd += ["--max-train-sequences-per-epoch", str(MAX_TRAIN_SEQUENCES_PER_EPOCH)]
                if MAX_EVAL_SEQUENCES is not None:
                    cmd += ["--max-eval-sequences", str(MAX_EVAL_SEQUENCES)]
                print("Running:", " ".join(cmd))
                subprocess.check_call(cmd)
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
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def _write_readme(path: Path, include_cache_pack: bool, selected_size_gb: float) -> None:
    path.write_text(
        textwrap.dedent(
            f"""
            # Kaggle Temporal PFNet Training Bundle

            This bundle is for running Notebook 36 temporal PFNet training on Kaggle without exposing a Hugging Face token.

            ## What is included

            - `kaggle_train_temporal_pfnet.py`: Kaggle runner.
            - `notebooks/kaggle_temporal_pfnet_train.ipynb`: notebook wrapper.
            - `implementation_root/surrogate/pf_opf_v2/*.py`: minimal project training/model code.
            - `data/temporal_pfnet_cache/temporal_sequence_cache_manifest.csv`: active full-run manifest rewritten for Kaggle paths.
            - `analysis/`: HF/Kaggle feasibility summaries.

            ## Data status

            Data-bearing cache pack included: `{include_cache_pack}`.

            The exact active Notebook 36 selected tensor cache is approximately `{selected_size_gb:.3f}` GiB.
            If this bundle was built without `--include-cache-pack`, the notebook will fail fast with a missing-cache message.
            That small mode is useful for upload testing and code review, but not for full training.

            ## Kaggle usage

            1. Upload this folder or ZIP as a Kaggle dataset.
            2. Create a Kaggle Notebook and attach the dataset.
            3. Open or copy `notebooks/kaggle_temporal_pfnet_train.ipynb`.
            4. Use GPU P100 first for the current pure-PyTorch trainer. T4 x2 is useful only if you run two independent notebooks/models or add DDP/DataParallel later.
            5. Run all cells. Outputs and checkpoints are written under `/kaggle/working/temporal_pfnet_runs`.

            ## Recommended model split while local EdgeTemporalPFNet is running

            Run these on Kaggle first:

            ```text
            circuit_resistance_pfnet,resistance_attention_pfnet
            ```

            Leave `edge_temporal_pfnet` to the local run unless you want a redundant confirmation run.
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def _write_feasibility_report(path: Path, selected_size: dict, hf_manifest: dict, local_specs: dict) -> None:
    path.write_text(
        textwrap.dedent(
            f"""
            # Kaggle/Hugging Face Temporal PFNet Feasibility Report

            Generated UTC: `{datetime.now(timezone.utc).isoformat()}`

            ## Hugging Face Inventory

            - Repo: `{hf_manifest.get("repo_id", "AIsekai/lv-twin-checkpoints")}`
            - Base prefix: `{hf_manifest.get("base_prefix", "pylovo_backbone_uprn_simbench")}`
            - Total listed files under base prefix: `{hf_manifest.get("total_file_count")}`
            - Total compressed size under base prefix: `{hf_manifest.get("total_size_gb"):.3f} GiB`
            - Target all48 balanced compressed size: `{hf_manifest.get("target_zip_size_gb"):.3f} GiB`
            - Target all48 balanced ZIP count: `{hf_manifest.get("target_zip_count")}`

            ## Local Prepared Data

            - Extracted target campaign measured locally: `52.475 GiB`
            - Full old recovered tensor cache: `63.927 GiB`
            - Active selected tensor cache: `{selected_size.get("active_selected_cache_size_gb"):.3f} GiB`
            - Active selected rows: `{selected_size.get("active_selected_rows")}`
            - Missing selected tensor files: `{selected_size.get("missing_files")}`

            ## Feasibility Verdict

            Kaggle can run this training, but not by rebuilding everything from raw Hugging Face ZIPs inside `/kaggle/working`.
            The raw target campaign plus tensor cache would exceed or dangerously crowd a 70 GiB scratch area.

            The viable Kaggle path is to upload a prepared selected-cache dataset of about
            `{selected_size.get("active_selected_cache_size_gb"):.3f} GiB` and train directly from mounted tensors.

            ## Local Machine Baseline

            - GPU: `{local_specs.get("gpu", "RTX 3070 Ti, 8 GiB VRAM")}`
            - CPU: `{local_specs.get("cpu", "i7-12700KF, 12 cores / 20 threads")}`
            - RAM: `{local_specs.get("ram", "32 GiB")}`

            Kaggle P100 gives 16 GiB VRAM and higher memory bandwidth than the local RTX 3070 Ti, but is older.
            Kaggle T4 x2 gives two 16 GiB GPUs, but the current trainer does not automatically split one model over two GPUs.
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def _zip_dir(source: Path, destination: Path, *, store_large_cache: bool = False) -> None:
    compression = zipfile.ZIP_STORED if store_large_cache else zipfile.ZIP_DEFLATED
    compresslevel = None if store_large_cache else 6
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [path for path in source.rglob("*") if path.is_file()]
    with zipfile.ZipFile(destination, "w", compression=compression, compresslevel=compresslevel) as archive:
        for index, path in enumerate(files, start=1):
            archive.write(path, path.relative_to(source))
            if index == 1 or index % 2000 == 0 or index == len(files):
                print(
                    json.dumps(
                        {
                            "zip_progress": index,
                            "total": len(files),
                            "archive": str(destination),
                        }
                    ),
                    flush=True,
                )


def build_bundle(include_cache_pack: bool, output_root: Path | None = None) -> dict:
    bundle_output_root = output_root or OUTPUT_ROOT
    selected = _selected_cache_manifest()
    selected["cache_size_bytes"] = selected["cache_path"].map(lambda value: Path(str(value)).stat().st_size)
    selected_size_gb = float(selected["cache_size_bytes"].sum() / 1024**3)

    if bundle_output_root.exists():
        shutil.rmtree(bundle_output_root)
    staging = bundle_output_root / "staging" / "kaggle_temporal_pfnet_training_bundle"
    staging.mkdir(parents=True, exist_ok=True)

    marker = {
        "bundle_name": "kaggle_temporal_pfnet_training_bundle",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_manifest": "data/temporal_pfnet_cache/temporal_sequence_cache_manifest.csv",
        "include_cache_pack": bool(include_cache_pack),
        "selected_sequence_count": int(len(selected)),
        "selected_cache_size_gb": selected_size_gb,
    }
    (staging / "kaggle_temporal_pfnet_runner_marker.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")

    # Minimal import package.
    _copy_or_create_package_init(PROJECT_ROOT / "implementation_root" / "__init__.py", staging / "implementation_root" / "__init__.py")
    _copy_or_create_package_init(PROJECT_ROOT / "implementation_root" / "surrogate" / "__init__.py", staging / "implementation_root" / "surrogate" / "__init__.py")
    _copy_or_create_package_init(PROJECT_ROOT / "implementation_root" / "solver" / "__init__.py", staging / "implementation_root" / "solver" / "__init__.py")
    _copy_file(PROJECT_ROOT / "implementation_root" / "solver" / "stress_score.py", staging / "implementation_root" / "solver" / "stress_score.py")
    _copy_or_create_package_init(
        PROJECT_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2" / "__init__.py",
        staging / "implementation_root" / "surrogate" / "pf_opf_v2" / "__init__.py",
    )
    _copy_tree(PROJECT_ROOT / "implementation_root" / "surrogate" / "pf_opf_v2", staging / "implementation_root" / "surrogate" / "pf_opf_v2")

    cache_manifest = selected.copy()
    cache_manifest["cache_path"] = cache_manifest["cache_rel_path"]
    cache_manifest_path = staging / "data" / "temporal_pfnet_cache" / "temporal_sequence_cache_manifest.csv"
    cache_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cache_manifest.to_csv(cache_manifest_path, index=False)

    if include_cache_pack:
        sequence_dir = staging / "data" / "temporal_pfnet_cache" / "sequences"
        sequence_dir.mkdir(parents=True, exist_ok=True)
        copied_bytes = 0
        records = selected.to_dict(orient="records")
        for index, row in enumerate(records, start=1):
            _copy_file(Path(row["cache_path"]), sequence_dir / row["cache_file_name"])
            copied_bytes += int(row["cache_size_bytes"])
            if index == 1 or index % 1000 == 0 or index == len(records):
                print(
                    json.dumps(
                        {
                            "cache_copy_progress": index,
                            "total": len(records),
                            "copied_gb": round(copied_bytes / 1024**3, 3),
                        }
                    ),
                    flush=True,
                )

    _write_runner_script(staging / "kaggle_train_temporal_pfnet.py")
    _write_notebook(staging / "notebooks" / "kaggle_temporal_pfnet_train.ipynb")
    (staging / "requirements_kaggle.txt").write_text("pandas\npyarrow\nscikit-learn\ntqdm\nmatplotlib\n", encoding="utf-8")
    _write_readme(staging / "README_KAGGLE_TEMPORAL_PFNET.md", include_cache_pack, selected_size_gb)

    analysis_dir = staging / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "hf_inventory_manifest.json",
        "hf_campaign_size_summary.csv",
        "hf_zip_campaign_summary.csv",
        "active_selected_temporal_cache_size_summary.json",
        "active_selected_temporal_cache_file_sizes.csv",
    ):
        src = ANALYSIS_ROOT / name
        if src.exists():
            _copy_file(src, analysis_dir / name)

    selected_summary = _read_json(ANALYSIS_ROOT / "active_selected_temporal_cache_size_summary.json")
    hf_manifest = _read_json(ANALYSIS_ROOT / "hf_inventory_manifest.json")
    local_specs = {
        "gpu": "NVIDIA GeForce RTX 3070 Ti, 8 GiB VRAM",
        "cpu": "Intel i7-12700KF, 12 cores / 20 threads",
        "ram": "32 GiB",
    }
    _write_feasibility_report(analysis_dir / "KAGGLE_TEMPORAL_PFNET_FEASIBILITY_REPORT.md", selected_summary, hf_manifest, local_specs)

    package_manifest = {
        **marker,
        "staging_root": str(staging),
        "files": [str(path.relative_to(staging)).replace("\\", "/") for path in staging.rglob("*") if path.is_file()],
    }
    (staging / "PACKAGE_MANIFEST.json").write_text(json.dumps(package_manifest, indent=2), encoding="utf-8")

    zip_name = "kaggle_temporal_pfnet_training_bundle_with_cache.zip" if include_cache_pack else "kaggle_temporal_pfnet_training_runner_only.zip"
    zip_path = bundle_output_root / zip_name
    _zip_dir(staging, zip_path, store_large_cache=include_cache_pack)
    return {
        "zip_path": str(zip_path),
        "staging_root": str(staging),
        "include_cache_pack": bool(include_cache_pack),
        "selected_sequence_count": int(len(selected)),
        "selected_cache_size_gb": selected_size_gb,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Kaggle Temporal PFNet training bundle.")
    parser.add_argument("--include-cache-pack", action="store_true", help="Copy the 34+ GiB selected tensor cache into the bundle.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT, help="Where to stage and write the Kaggle ZIP.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_bundle(include_cache_pack=bool(args.include_cache_pack), output_root=args.output_root)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
