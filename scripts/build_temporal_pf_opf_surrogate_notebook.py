from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "36_Temporal_PF_OPF_Surrogate_GNN_Benchmark.ipynb"
BUILD_REPORT_PATH = PROJECT_ROOT / "implementation_root" / "reports" / "notebook36_temporal_gnn_build_report.json"


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "project": {
            "name": "Temporal PF/OPF surrogate GNN benchmark",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    cells = []
    cells.append(
        md(
            """
            # Notebook 36 - Temporal PF/OPF Surrogate GNN Benchmark

            This notebook starts the true temporal branch. Notebook 29 is a
            legacy static CircuitGNN classifier. Notebook 30 is the current
            static per-graph PF/OPF surrogate trainer. Notebook 36 groups V3
            all48 rows into ordered graph sequences.

            Two targets are supported:

            - **Surrogate sequence:** known 48-step base/EV injection schedule
              -> 48-step PF response.
            - **Forecasting branch:** past timesteps -> future load/PF response
              windows.

            The old research report remains useful because it recommends an
            edge-aware, safety-calibrated PF surrogate. The new correction is
            that V3 all48 data can now support sequence models, so the
            edge-aware idea is lifted into a temporal benchmark.

            **Core time-series idea:** a temporal model does not see one
            static graph only. It sees an ordered sequence. In this notebook,
            one sequence is one scenario for one secondary area/root over 48
            half-hour timesteps. You can imagine it as a short movie of the
            same electrical network: the topology stays mostly fixed, while
            base load, EV load, voltages, edge loading, and stress change from
            frame to frame.
            """
        )
    )
    cells.append(
        md(
            """
            ## Research Map

            | Model family | Source | Why it is here |
            |---|---|---|
            | DCRNN | https://arxiv.org/abs/1707.01926 | diffusion recurrent graph forecasting baseline |
            | STGCN | https://www.ijcai.org/Proceedings/2018/0505 | fast graph+temporal convolution baseline |
            | Graph WaveNet | https://www.ijcai.org/proceedings/2019/264 | adaptive adjacency plus dilated temporal convolution |
            | AGCRN | https://papers.nips.cc/paper/2020/file/ce1aad92b939420fc17005e5461e6f48-Paper.pdf | node-adaptive recurrent graph learning |
            | MTGNN | https://arxiv.org/abs/2005.11650 | multivariate time-series graph learning |
            | ASTGCN | https://ojs.aaai.org/index.php/AAAI/article/view/3881 | attention STGNN reference |
            | GMAN | https://arxiv.org/abs/1911.08415 | graph multi-attention heavy baseline |
            | EvolveGCN | https://ojs.aaai.org/index.php/AAAI/article/view/5984 | dynamic graph reference |
            | PyG Temporal | https://pytorch-geometric-temporal.readthedocs.io/ | requested temporal-GNN library |
            | Energy GNN surrogate | https://portal.fis.tum.de/en/publications/graph-neural-network-surrogates-for-energy-system-modeling/ | closest energy-system temporal surrogate motivation |
            | PV STGNN | https://arxiv.org/abs/2107.13875 | power-system spatio-temporal benchmark style |
            """
        )
    )
    cells.append(
        md(
            """
            ## 0. Configuration

            This cell decides how much of the temporal pipeline runs.

            Important terms:

            - `RUN_MODE` controls data scale and epoch count. `smoke` is a tiny
              debug run, `canary` is a medium confidence run, `cap` is a
              practical capped development run with 2,048 sequences, and
              `full` uses the full strict primary-balanced training manifest.
            - `TEMPORAL_TARGET_MODE` separates two tasks. The readiness
              default is the main surrogate task: 48 known input steps -> 48
              PF output steps. The forecasting branch can be re-enabled after
              the empirical balanced lake passes EDA.
            - `EXPECTED_STEPS = 48` means each sequence should contain 48
              ordered half-hour timesteps, usually one day.
            - `TRAIN_TORCH_TEMPORAL_MODELS = True` is intentional for the
              final run notebook. Run the smoke tests from the repository
              before pressing Run All; the notebook itself is configured for
              the final selected Edge Temporal PFNet run.
            - `full` is now safe for cache preparation because the strict
              manifest is expected to reuse the old full cache plus the new
              recovery pre-cache. A guard blocks the run if more than
              `MAX_NEW_CACHE_SEQUENCES_ALLOWED` sequences would be built.
            - `EXHAUSTIVE_FINAL_TRAINING = True` removes the full-mode training
              and evaluation caps so checkpoint selection and final metrics use
              the full configured strict temporal cache.
            - `TORCH_CHECKPOINT_EVERY_EPOCHS = 5` saves resumable model and
              optimizer checkpoints every five epochs and at the final epoch.
              If the notebook is interrupted, rerunning the cell resumes from
              the last `*_latest.pt` checkpoint when
              `RESUME_TORCH_TEMPORAL_TRAINING = True`.
            - `USE_TQDM_PROGRESS_BARS = True` uses notebook progress bars with
              live loss, per-epoch ETA, and whole-model ETA instead of printing
              a new line every few batches.
            - `AUTO_RESUME_LATEST_INTERRUPTED_RUN = False` prevents Run All
              from silently continuing an unrelated unfinished model. Set
              `RESUME_CANDIDATE_SELECTION` when you intentionally want to
              resume a displayed checkpoint.
            - `RESUME_CANDIDATE_SELECTION` can be set to a candidate id from the
              displayed table when you already know which run/model should
              continue.
            - `RESUME_ONLY_SELECTED_CANDIDATE_MODEL = True` means that if you
              choose the GConvGRU/T-GCN epoch-20 candidate, the torch training
              cell trains only `gconv_gru_tgcn` instead of also finishing a tiny
              interrupted GRU restart.
            - `PROMPT_FOR_TEMPORAL_MODEL_SELECTION = False` keeps the final
              notebook non-interactive. The configured suite is trained without
              a manual prompt.
            - `TEMPORAL_RUN_STATE_PATH` is a tiny JSON pointer that records the
              last temporal training stage, run root, model name, latest
              checkpoint, and interruption/error status. It is safe to keep and
              should be inspected after a restart.

            The final PF run is expected to be expensive. It trains the
            implemented baseline and temporal-GNN suite with a safety-weighted
            objective and uses false-safe rate plus violation recall in
            checkpoint selection.
            """
        )
    )
    cells.append(
        code(
            r'''
            from __future__ import annotations

            from datetime import datetime, timezone
            from pathlib import Path
            import importlib
            import importlib.metadata as metadata
            import json
            import sys

            import pandas as pd
            from implementation_root.surrogate.pf_opf_v2.temporal_dataset import RUN_MODES as TEMPORAL_RUN_MODES
            from implementation_root.surrogate.pf_opf_v2.temporal_training import (
                scan_temporal_training_resume_candidates,
                write_temporal_run_state,
            )

            PROJECT_ROOT = Path(os.environ.get("GEAS_PROJECT_ROOT", "")).expanduser().resolve() if os.environ.get("GEAS_PROJECT_ROOT", "").strip() else next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents) if (p / "implementation_root").exists()), Path.cwd().resolve())
            OLD_RESEARCH_REPORT = Path(os.environ.get("GEAS_RESEARCH_REPORT_PATH") or (PROJECT_ROOT / "docs" / "surrogate_gnn_research_report.md")).expanduser().resolve()
            DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
            OUTPUT_ROOT = DATA_LAKE_ROOT / "surrogate_outputs" / "temporal_pf_opf"
            BALANCED_DATASET_NAME = "v3_empirical_balanced_plus_older_v3"
            BALANCED_DATASET_POINTER_PATH = DATA_LAKE_ROOT / "training_datasets" / BALANCED_DATASET_NAME / "latest_balanced_training_dataset.json"
            USE_BALANCED_DATASET_MANIFEST = True
            BALANCED_DATASET_POINTER = json.loads(BALANCED_DATASET_POINTER_PATH.read_text(encoding="utf-8")) if BALANCED_DATASET_POINTER_PATH.exists() else {}
            BALANCED_DATASET_ROOT = Path(BALANCED_DATASET_POINTER.get("dataset_root", DATA_LAKE_ROOT / "training_datasets" / BALANCED_DATASET_NAME))
            BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH = Path(BALANCED_DATASET_POINTER.get("balanced_temporal_sequence_manifest", BALANCED_DATASET_ROOT / "balanced_temporal_sequence_manifest.parquet"))
            BALANCED_STATIC_GRAPH_MANIFEST_PATH = Path(BALANCED_DATASET_POINTER.get("balanced_static_graph_manifest", BALANCED_DATASET_ROOT / "balanced_static_graph_manifest.parquet"))
            BALANCED_CANDIDATE_ROOT_INDEX_PATH = Path(BALANCED_DATASET_POINTER.get("candidate_root_index", BALANCED_DATASET_ROOT / "candidate_root_index.parquet"))

            RUN_MODE = "full"  # smoke | canary | cap | full
            PF_FINAL_PROFILE = "edge_temporal_circuit_resistance_selected_full_safety"
            TEMPORAL_TARGET_MODE = "surrogate_48_to_48"  # surrogate_48_to_48 | forecast_12_to_12 | both
            HISTORY_LEN = 12
            HORIZON_LEN = 12
            EXPECTED_STEPS = 48
            RANDOM_SEED = 20260527

            TRAIN_STATISTICAL_BASELINES = False
            TRAIN_TORCH_TEMPORAL_MODELS = True
            HIDDEN_DIM = 64
            FORCE_REBUILD_TEMPORAL_CACHE = False
            MAX_NEW_CACHE_SEQUENCES_ALLOWED = 3000
            CACHE_PROGRESS_EVERY = 250
            CACHE_MANIFEST_CHECKPOINT_EVERY = 250
            ALLOW_FULL_TEMPORAL_CACHE_BUILD = False
            TRAIN_PROGRESS_EVERY = 25
            TORCH_CHECKPOINT_EVERY_EPOCHS = 5
            RESUME_TORCH_TEMPORAL_TRAINING = True
            USE_TQDM_PROGRESS_BARS = True
            TEMPORAL_MODEL_SUITE = "selected"  # selected | fast_first | edge_only | all_implemented
            SELECTED_TEMPORAL_MODEL_NAMES = ["edge_temporal_pfnet", "circuit_resistance_pfnet", "resistance_attention_pfnet"]
            MAX_TRAIN_SEQUENCES_PER_EPOCH_BY_MODE = {"smoke": 8, "canary": 160, "cap": 2048, "full": 16802}
            MAX_EVAL_SEQUENCES_BY_MODE = {"smoke": 16, "canary": 160, "cap": 2048, "full": None}
            EXHAUSTIVE_FINAL_TRAINING = True
            SAFETY_LOSS_WEIGHT = 0.35
            FALSE_SAFE_LOSS_WEIGHT = 3.0
            THERMAL_UNDERPREDICTION_WEIGHT = 0.35
            VALIDATION_FALSE_SAFE_WEIGHT = 2.5
            VALIDATION_VIOLATION_RECALL_WEIGHT = 0.75
            TEMPORAL_RUN_STATE_PATH = OUTPUT_ROOT / "run_state" / "last_temporal_training_run.json"
            PROMPT_TO_RESUME_INTERRUPTED_RUN = False
            AUTO_RESUME_LATEST_INTERRUPTED_RUN = False
            RESUME_CANDIDATE_SELECTION = None  # Candidate id from the displayed resume table, or None.
            RESUME_ONLY_SELECTED_CANDIDATE_MODEL = True
            RESUME_RUN_ROOT_OVERRIDE = None  # Path to a previous RUN_ROOT, or None.
            RESUME_MODEL_NAME_OVERRIDE = None  # Optional model name to train when RESUME_RUN_ROOT_OVERRIDE is used.
            RESUME_CANDIDATE_LIMIT = 12
            PROMPT_FOR_TEMPORAL_MODEL_SELECTION = False
            ALLOW_NONINTERACTIVE_TEMPORAL_TRAINING = True
            if EXHAUSTIVE_FINAL_TRAINING:
                MAX_TRAIN_SEQUENCES_PER_EPOCH_BY_MODE["full"] = None
                MAX_EVAL_SEQUENCES_BY_MODE["full"] = None

            if RUN_MODE not in TEMPORAL_RUN_MODES:
                raise KeyError(f"Unknown RUN_MODE={RUN_MODE!r}. Available: {sorted(TEMPORAL_RUN_MODES)}")
            TARGET_TORCH_EPOCHS = int(TEMPORAL_RUN_MODES[RUN_MODE].epochs)
            TEMPORAL_RUN_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

            def write_json(path: Path, payload: dict) -> None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

            resume_candidates = scan_temporal_training_resume_candidates(
                OUTPUT_ROOT,
                total_epochs=TARGET_TORCH_EPOCHS,
                limit=RESUME_CANDIDATE_LIMIT,
            )
            for candidate_id, candidate in enumerate(resume_candidates, start=1):
                candidate["candidate_id"] = candidate_id
            selected_resume_candidate = None
            if RESUME_RUN_ROOT_OVERRIDE is not None:
                override = Path(RESUME_RUN_ROOT_OVERRIDE)
                if not override.exists():
                    raise FileNotFoundError(f"RESUME_RUN_ROOT_OVERRIDE does not exist: {override}")
                selected_resume_candidate = {
                    "candidate_id": "manual",
                    "run_root": str(override),
                    "model_name": RESUME_MODEL_NAME_OVERRIDE,
                    "reason": "manual RESUME_RUN_ROOT_OVERRIDE",
                }
            elif RESUME_TORCH_TEMPORAL_TRAINING and resume_candidates:
                print("Resumable temporal training candidates found:")
                preview = pd.DataFrame(resume_candidates)
                preview_cols = [
                    "candidate_id",
                    "run_name",
                    "model_name",
                    "checkpoint_epoch",
                    "history_last_epoch",
                    "target_epochs",
                    "latest_checkpoint_name",
                    "reason",
                    "checkpoint_mtime_utc",
                ]
                try:
                    display(preview[[col for col in preview_cols if col in preview.columns]])
                except Exception:
                    print(preview[[col for col in preview_cols if col in preview.columns]].to_string(index=False))
                if RESUME_CANDIDATE_SELECTION is not None:
                    chosen = int(RESUME_CANDIDATE_SELECTION)
                    matches = [row for row in resume_candidates if int(row["candidate_id"]) == chosen]
                    if not matches:
                        raise ValueError(f"RESUME_CANDIDATE_SELECTION={chosen} was not in displayed candidates.")
                    selected_resume_candidate = matches[0]
                elif AUTO_RESUME_LATEST_INTERRUPTED_RUN:
                    selected_resume_candidate = resume_candidates[0]
                elif PROMPT_TO_RESUME_INTERRUPTED_RUN:
                    try:
                        answer = input(
                            "Enter candidate_id to resume, or press Enter/type 'new' for a new run: "
                        ).strip().lower()
                        if answer and answer not in {"n", "no", "new", "none"}:
                            chosen = int(answer)
                            matches = [row for row in resume_candidates if int(row["candidate_id"]) == chosen]
                            if not matches:
                                raise ValueError(f"candidate_id={chosen} was not in displayed candidates.")
                            selected_resume_candidate = matches[0]
                    except Exception as exc:
                        print(f"Resume prompt was not available ({type(exc).__name__}: {exc}). Starting a new run root.")

            if selected_resume_candidate is not None:
                RUN_ROOT = Path(selected_resume_candidate["run_root"])
                RUN_ROOT.mkdir(parents=True, exist_ok=True)
                RESUMED_EXISTING_RUN_ROOT = True
                SELECTED_RESUME_MODEL_NAME = selected_resume_candidate.get("model_name")
            else:
                RUN_ROOT = OUTPUT_ROOT / "runs" / f"temporal_pf_opf_{RUN_MODE}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                RESUMED_EXISTING_RUN_ROOT = False
                SELECTED_RESUME_MODEL_NAME = None
            DEFAULT_EXISTING_CACHE_ROOT = OUTPUT_ROOT / "runs" / "temporal_pf_opf_full_20260531T194317Z" / "cache"
            ALLOW_EXTERNAL_TEMPORAL_CACHE_REUSE = False
            EXISTING_CACHE_ROOT = DEFAULT_EXISTING_CACHE_ROOT if ALLOW_EXTERNAL_TEMPORAL_CACHE_REUSE and DEFAULT_EXISTING_CACHE_ROOT.exists() else None
            # To force a brand-new cache, set EXISTING_CACHE_ROOT = None and FORCE_REBUILD_TEMPORAL_CACHE = True.
            USE_STABLE_TEMPORAL_CACHE_ROOT = True
            STABLE_CACHE_ROOT = OUTPUT_ROOT / "cache" / f"{BALANCED_DATASET_NAME}_{RUN_MODE}_{EXPECTED_STEPS}steps"
            CACHE_ROOT = Path(EXISTING_CACHE_ROOT) if EXISTING_CACHE_ROOT else (STABLE_CACHE_ROOT if USE_STABLE_TEMPORAL_CACHE_ROOT else RUN_ROOT / "cache")
            FIGURE_ROOT = RUN_ROOT / "figures"
            for path in (RUN_ROOT, CACHE_ROOT, FIGURE_ROOT):
                path.mkdir(parents=True, exist_ok=True)

            write_temporal_run_state(
                TEMPORAL_RUN_STATE_PATH,
                {
                    "status": "configured",
                    "stage": "notebook_configuration",
                    "run_mode": RUN_MODE,
                    "pf_final_profile": PF_FINAL_PROFILE,
                    "target_torch_epochs": TARGET_TORCH_EPOCHS,
                    "run_root": str(RUN_ROOT),
                    "cache_root": str(CACHE_ROOT),
                    "resumed_existing_run_root": RESUMED_EXISTING_RUN_ROOT,
                    "selected_resume_candidate": selected_resume_candidate,
                    "selected_resume_model_name": SELECTED_RESUME_MODEL_NAME,
                    "temporal_model_suite": TEMPORAL_MODEL_SUITE,
                    "selected_temporal_model_names": SELECTED_TEMPORAL_MODEL_NAMES,
                    "resume_only_selected_candidate_model": RESUME_ONLY_SELECTED_CANDIDATE_MODEL,
                    "resume_candidate_count": len(resume_candidates),
                    "resume_candidates": resume_candidates[:RESUME_CANDIDATE_LIMIT],
                    "safety_loss_weight": SAFETY_LOSS_WEIGHT,
                    "false_safe_loss_weight": FALSE_SAFE_LOSS_WEIGHT,
                    "thermal_underprediction_weight": THERMAL_UNDERPREDICTION_WEIGHT,
                    "validation_false_safe_weight": VALIDATION_FALSE_SAFE_WEIGHT,
                    "validation_violation_recall_weight": VALIDATION_VIOLATION_RECALL_WEIGHT,
                },
            )

            print("Run root:", RUN_ROOT)
            print("PF final profile:", PF_FINAL_PROFILE)
            print("Cache root:", CACHE_ROOT)
            print("Existing cache root:", EXISTING_CACHE_ROOT)
            print("Stable cache root enabled:", USE_STABLE_TEMPORAL_CACHE_ROOT)
            print("Allow full temporal cache build:", ALLOW_FULL_TEMPORAL_CACHE_BUILD)
            print("Max new cache sequences allowed:", MAX_NEW_CACHE_SEQUENCES_ALLOWED)
            print("Sibling cache reuse target:", DEFAULT_EXISTING_CACHE_ROOT)
            print("Temporal model suite:", TEMPORAL_MODEL_SUITE)
            print("Selected temporal model names:", SELECTED_TEMPORAL_MODEL_NAMES)
            print("Exhaustive final training:", EXHAUSTIVE_FINAL_TRAINING)
            print("Train statistical baselines:", TRAIN_STATISTICAL_BASELINES)
            print("Safety loss weights:", SAFETY_LOSS_WEIGHT, FALSE_SAFE_LOSS_WEIGHT, THERMAL_UNDERPREDICTION_WEIGHT)
            print("Validation safety weights:", VALIDATION_FALSE_SAFE_WEIGHT, VALIDATION_VIOLATION_RECALL_WEIGHT)
            print("Use balanced dataset manifest:", USE_BALANCED_DATASET_MANIFEST)
            print("Balanced dataset pointer:", BALANCED_DATASET_POINTER_PATH)
            print("Balanced temporal manifest:", BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH)
            print("Temporal run state path:", TEMPORAL_RUN_STATE_PATH)
            print("Resumed existing run root:", RESUMED_EXISTING_RUN_ROOT)
            print("Selected resume model:", SELECTED_RESUME_MODEL_NAME)
            '''
        )
    )
    cells.append(
        md(
            """
            ## 1. Environment Check

            This cell protects the CUDA/Torch environment before any training
            begins. Earlier, adding Torch directly to dependency resolution
            risked replacing the CUDA build with a CPU build. Here we assert
            that Torch is still the CUDA 13.0 build (`+cu130`) and record the
            state of PyTorch Geometric and PyTorch Geometric Temporal.

            PyG Temporal is useful as a reference library, but the Windows
            CUDA 13 stack may not have every compiled dependency available
            (`torch_sparse` is the common blocker). When that happens, this
            notebook uses the local fallback temporal models instead of failing
            the whole run.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.pf_opf_v2.temporal_models import pyg_temporal_status

            env_report = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version,
                "run_mode": RUN_MODE,
                "temporal_target_mode": TEMPORAL_TARGET_MODE,
            }
            def package_status(import_name: str, dist_name: str | None = None) -> dict:
                dist_name = dist_name or import_name.replace("_", "-")
                try:
                    module = importlib.import_module(import_name)
                    version = getattr(module, "__version__", None)
                    if version is None:
                        version = metadata.version(dist_name)
                    return {"available": True, "version": version}
                except Exception as exc:
                    try:
                        version = metadata.version(dist_name)
                        return {"available": False, "installed": True, "version": version, "reason": f"{type(exc).__name__}: {str(exc)[:250]}"}
                    except Exception:
                        return {"available": False, "installed": False, "reason": f"{type(exc).__name__}: {str(exc)[:250]}"}

            package_names = {
                "torch": "torch",
                "torch_geometric": "torch-geometric",
                "torch_geometric_temporal": "torch-geometric-temporal",
                "pyg_lib": "pyg-lib",
                "torch_sparse": "torch-sparse",
                "torch_scatter": "torch-scatter",
                "xgboost": "xgboost",
                "sklearn": "scikit-learn",
                "pandas": "pandas",
                "pyarrow": "pyarrow",
            }
            for import_name, dist_name in package_names.items():
                env_report[import_name] = package_status(import_name, dist_name)

            torch_report = env_report.get("torch", {})
            if torch_report.get("available"):
                import torch
                env_report["torch"]["cuda_available"] = bool(torch.cuda.is_available())
                env_report["torch"]["cuda_version"] = getattr(torch.version, "cuda", None)
                env_report["torch"]["cuda130_ok"] = "+cu130" in torch.__version__
                assert "+cu130" in torch.__version__, f"Torch CUDA 13.0 build required, got {torch.__version__}"

            env_report["pyg_temporal_import_status"] = pyg_temporal_status()
            env_report["pyg_temporal_note"] = (
                "torch-geometric-temporal is installed, but on Windows Torch 2.11+cu130 the official PyG wheel index "
                "does not provide torch_sparse win_amd64 wheels. Notebook 36 therefore uses custom Torch/PyG fallback "
                "models when the PyG Temporal top-level import is blocked by torch_sparse."
            )
            write_json(RUN_ROOT / "env_report.json", env_report)
            print(json.dumps(env_report, indent=2, default=str)[:5000])
            '''
        )
    )
    cells.append(
        md(
            """
            ## 2. Research Context From Old Report

            This cell reads the older research report only as prior context.
            It does not train anything. The purpose is to keep the research
            trail visible: the earlier conclusion was that the final surrogate
            should be edge-aware and safety-aware. Notebook 36 updates that
            idea for temporal data by making the model predict an ordered
            48-step PF response, not just one static class.
            """
        )
    )
    cells.append(
        code(
            r'''
            if OLD_RESEARCH_REPORT.exists():
                old_report_text = OLD_RESEARCH_REPORT.read_text(encoding="utf-8", errors="replace")
                old_report_headings = [line for line in old_report_text.splitlines() if line.startswith("#")]
                print("Old report:", OLD_RESEARCH_REPORT)
                print("Characters:", len(old_report_text))
                print("Headings:")
                print("\n".join(old_report_headings[:40]))
            else:
                old_report_text = ""
                print("Old report not found:", OLD_RESEARCH_REPORT)
            '''
        )
    )
    cells.append(
        md(
            """
            ## 3. Data Discovery

            A **root** is one completed solver/scenario/topology output bundle
            on disk. A root is not one training example. One root can contain
            many secondary areas and many scenarios.

            This cell discovers the current V3 all48 roots, then validates that
            each root has the required temporal files:

            - scenario metadata,
            - injection time series,
            - PF node labels,
            - PF edge labels,
            - per-step graph summaries,
            - electrical node and edge topology tables.

            Only roots that satisfy this contract become temporal-ready.
            """
        )
    )
    cells.append(
        code(
            r'''
            import importlib
            import zipfile
            import implementation_root.surrogate.pf_opf_v2.temporal_dataset as temporal_dataset

            temporal_dataset = importlib.reload(temporal_dataset)
            RUN_MODES = temporal_dataset.RUN_MODES
            assign_area_splits = temporal_dataset.assign_area_splits
            build_temporal_sequence_manifest = temporal_dataset.build_temporal_sequence_manifest
            discover_current_v3_all48_roots = temporal_dataset.discover_current_v3_all48_roots
            leakage_report = temporal_dataset.leakage_report
            validate_temporal_roots = temporal_dataset.validate_temporal_roots

            print("Available temporal run modes:", sorted(RUN_MODES))

            mode = RUN_MODES[RUN_MODE]
            if USE_BALANCED_DATASET_MANIFEST:
                if not BALANCED_DATASET_POINTER_PATH.exists():
                    raise FileNotFoundError(
                        f"Balanced dataset pointer not found: {BALANCED_DATASET_POINTER_PATH}. "
                        "Run Notebook 38 first to create the balanced static and temporal manifests."
                    )
                if not BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH.exists():
                    raise FileNotFoundError(f"Balanced temporal sequence manifest not found: {BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH}")
                sequence_manifest_balanced = pd.read_parquet(BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH)
                if sequence_manifest_balanced.empty:
                    raise RuntimeError(
                        "Balanced temporal sequence manifest is empty. Inspect Notebook 38's balanced_dataset_report.md "
                        "to see which subclass buckets are missing."
                    )
                if BALANCED_CANDIDATE_ROOT_INDEX_PATH.exists():
                    root_index = pd.read_parquet(BALANCED_CANDIDATE_ROOT_INDEX_PATH)
                else:
                    root_index = discover_current_v3_all48_roots(PROJECT_ROOT, max_roots=None)
                balanced_root_paths = set(sequence_manifest_balanced["root_path"].astype(str))
                balanced_root_names = {Path(root).name for root in balanced_root_paths}
                root_text = root_index["root_path"].astype(str) if "root_path" in root_index else pd.Series(dtype=str)
                root_names = root_text.map(lambda value: Path(value).name)
                root_index = root_index[root_text.isin(balanced_root_paths) | root_names.isin(balanced_root_names)].copy()
                if mode.max_roots is not None:
                    keep_names = set(root_index.head(int(mode.max_roots))["root_path"].astype(str).map(lambda value: Path(value).name))
                    root_index = root_index[root_index["root_path"].astype(str).map(lambda value: Path(value).name).isin(keep_names)].copy()
                root_validation_source = "balanced_dataset_manifest"
            else:
                sequence_manifest_balanced = pd.DataFrame()
                root_index = discover_current_v3_all48_roots(PROJECT_ROOT, max_roots=mode.max_roots)
                root_validation_source = "discovered_current_v3_all48"
            validated_roots, root_validation_report = validate_temporal_roots(root_index)
            root_validation_report["source"] = root_validation_source
            root_validation_report["balanced_dataset_pointer_path"] = str(BALANCED_DATASET_POINTER_PATH)
            root_validation_report["balanced_temporal_sequence_manifest_path"] = str(BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH)
            temporal_roots = validated_roots[validated_roots["temporal_ready"].astype(bool)].copy()
            temporal_roots.to_csv(RUN_ROOT / "temporal_root_manifest.csv", index=False)
            write_json(RUN_ROOT / "temporal_root_validation_report.json", root_validation_report)
            print("Temporal roots:", len(temporal_roots))
            print(json.dumps(root_validation_report, indent=2, default=str))
            '''
        )
    )
    cells.append(
        md(
            """
            ## 4. Temporal Sequence Manifest And EDA

            A **sequence** is the actual temporal training unit. In this
            notebook, one sequence is:

            `root + secondary_area_id + scenario_id + time_index 0..47`

            That means a sequence is one 48-step story of a grid area under one
            load/EV scenario. The model input is the ordered injection schedule
            and graph features. The target is the ordered PF response: voltage,
            thermal loading, graph stress, and feasibility/risk information.

            This cell also assigns area-held-out splits. The same
            `secondary_area_id` must stay in one split only, so the model is
            tested on areas it did not fit on. That is much stricter than
            randomly splitting individual timesteps.
            """
        )
    )
    cells.append(
        code(
            r'''
            if USE_BALANCED_DATASET_MANIFEST:
                sequence_manifest = pd.read_parquet(BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH)
                ready_root_names = set(temporal_roots["root_path"].astype(str).map(lambda value: Path(value).name)) if not temporal_roots.empty else set()
                sequence_manifest = sequence_manifest[
                    sequence_manifest["root_path"].astype(str).map(lambda value: Path(value).name).isin(ready_root_names)
                ].copy()
                if "split" not in sequence_manifest.columns:
                    sequence_manifest = assign_area_splits(sequence_manifest, seed=RANDOM_SEED)
                sequence_report = {
                    "sequence_count": int(len(sequence_manifest)),
                    "valid_sequence_count": int(sequence_manifest.get("sequence_valid_for_training", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
                    "area_count": int(sequence_manifest["secondary_area_id"].nunique()) if not sequence_manifest.empty else 0,
                    "expected_steps": EXPECTED_STEPS,
                    "source": "balanced_dataset_manifest",
                    "balanced_temporal_sequence_manifest_path": str(BALANCED_TEMPORAL_SEQUENCE_MANIFEST_PATH),
                    "subclass_counts": sequence_manifest.get("worst_primary_subclass", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
                }
            else:
                sequence_manifest, sequence_report = build_temporal_sequence_manifest(
                    temporal_roots,
                    expected_steps=EXPECTED_STEPS,
                    allow_incomplete=(RUN_MODE == "smoke"),
                )
                sequence_manifest = assign_area_splits(sequence_manifest, seed=RANDOM_SEED)
            leak_report = leakage_report(sequence_manifest)
            sequence_manifest.to_csv(RUN_ROOT / "temporal_sequence_manifest.csv", index=False)
            write_json(RUN_ROOT / "temporal_sequence_manifest_report.json", sequence_report)
            write_json(RUN_ROOT / "temporal_split_leakage_report.json", leak_report)
            display(sequence_manifest.head())
            print(json.dumps({**sequence_report, "leakage": leak_report}, indent=2, default=str)[:4000])
            assert leak_report["passed"], leak_report
            '''
        )
    )
    cells.append(
        md(
            """
            ## 5. Temporal Cache Builder

            The manifest is metadata. The cache is the tensor dataset.

            For each valid sequence, this cell writes one `.pt` file containing
            the tensors used by training:

            - static node features, such as node type and electrical path
              features,
            - static edge features, such as line/transformer electrical
              properties,
            - time-varying injection summaries for 48 steps,
            - node targets such as `vm_pu`,
            - edge targets such as `loading_percent`,
            - graph targets such as minimum voltage and maximum loading.

            Building this cache from raw parquet files is expensive. Once a
            complete cache exists, the notebook should reuse it. If you see
            `Temporal cache reuse`, the notebook is doing the right thing. If
            you see a large cache miss count, stop and check the cache
            configuration. With the current strict primary-balanced manifest,
            the expected missing count after recovery pre-cache is about 199
            old V3 NEAR sequences, not tens of thousands.
            """
        )
    )
    cells.append(
        code(
            r'''
            import importlib
            import implementation_root.surrogate.pf_opf_v2.temporal_dataset as temporal_dataset

            temporal_dataset = importlib.reload(temporal_dataset)
            build_temporal_cache = temporal_dataset.build_temporal_cache
            validate_cache_manifest = temporal_dataset.validate_cache_manifest

            def _cache_manifest_candidates(cache_root: Path) -> list[Path]:
                cache_root = Path(cache_root).resolve()
                candidates = []
                temporal_root = OUTPUT_ROOT
                candidates.extend((temporal_root / "runs").glob("*/cache/temporal_sequence_cache_manifest.csv"))
                candidates.extend((temporal_root / "cache").glob("*/temporal_sequence_cache_manifest.csv"))
                current = (cache_root / "temporal_sequence_cache_manifest.csv").resolve()
                unique = {}
                for path in candidates:
                    try:
                        resolved = path.resolve()
                    except Exception:
                        continue
                    if resolved.exists() and resolved != current:
                        unique[str(resolved)] = resolved
                return sorted(unique.values(), key=lambda path: path.stat().st_mtime, reverse=True)

            def _sequence_keys(frame: pd.DataFrame) -> pd.Series:
                return frame["root_path"].astype(str) + "||" + frame["scenario_id"].astype(str)

            def _cache_file_usable(value) -> bool:
                try:
                    path = Path(str(value))
                    return path.exists() and path.is_file() and path.stat().st_size > 0 and zipfile.is_zipfile(path)
                except Exception:
                    return False

            def _cache_reuse_preview(selected_manifest: pd.DataFrame, cache_root: Path, max_sequences: int | None) -> dict:
                selected = selected_manifest[selected_manifest["sequence_valid_for_training"].fillna(False).astype(bool)].copy()
                if max_sequences is not None and len(selected) > int(max_sequences):
                    selected = selected.head(int(max_sequences)).copy()
                ids = set()
                keys = set()
                manifests = []
                current_manifest = Path(cache_root) / "temporal_sequence_cache_manifest.csv"
                if current_manifest.exists():
                    manifests.append(current_manifest)
                manifests.extend(_cache_manifest_candidates(cache_root))
                used = []
                for manifest_path in manifests:
                    try:
                        cache = pd.read_csv(manifest_path, usecols=lambda col: col in {"sequence_id", "root_path", "scenario_id", "cache_path"})
                    except Exception:
                        continue
                    if "cache_path" in cache:
                        cache = cache[cache["cache_path"].map(_cache_file_usable)].copy()
                    if cache.empty:
                        continue
                    used.append(str(manifest_path))
                    if "sequence_id" in cache:
                        ids.update(cache["sequence_id"].astype(str).tolist())
                    if {"root_path", "scenario_id"}.issubset(cache.columns):
                        keys.update(_sequence_keys(cache).tolist())
                hits = selected["sequence_id"].astype(str).isin(ids) | _sequence_keys(selected).isin(keys)
                missing = selected.loc[~hits].copy()
                return {
                    "selected_sequences": int(len(selected)),
                    "cache_hit_sequences": int(hits.sum()),
                    "missing_sequences": int((~hits).sum()),
                    "missing_by_class": missing.get("worst_primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
                    "missing_by_source_group": missing.get("source_group", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
                    "candidate_cache_manifest_count": len(used),
                    "candidate_cache_manifests": used[:20],
                }

            cache_preflight_report = _cache_reuse_preview(sequence_manifest, CACHE_ROOT, mode.max_sequences)
            write_json(RUN_ROOT / "temporal_cache_reuse_preflight.json", cache_preflight_report)
            print(json.dumps(cache_preflight_report, indent=2, default=str)[:5000])

            if (
                RUN_MODE == "full"
                and mode.max_sequences is None
                and not ALLOW_FULL_TEMPORAL_CACHE_BUILD
                and int(cache_preflight_report["missing_sequences"]) > int(MAX_NEW_CACHE_SEQUENCES_ALLOWED)
            ):
                raise RuntimeError(
                    "RUN_MODE='full' is allowed only when most selected sequences are already cached. "
                    f"Cache preflight found {cache_preflight_report['missing_sequences']} missing sequences, "
                    f"which is above MAX_NEW_CACHE_SEQUENCES_ALLOWED={MAX_NEW_CACHE_SEQUENCES_ALLOWED}. "
                    "Do not continue until the old full cache and recovery pre-cache are visible."
                )

            cache_manifest, cache_report = build_temporal_cache(
                sequence_manifest,
                CACHE_ROOT,
                max_sequences=mode.max_sequences,
                expected_steps=EXPECTED_STEPS,
                force_rebuild=FORCE_REBUILD_TEMPORAL_CACHE,
                progress_every=CACHE_PROGRESS_EVERY,
                checkpoint_every=CACHE_MANIFEST_CHECKPOINT_EVERY,
            )
            cache_schema_report = validate_cache_manifest(cache_manifest)
            write_json(RUN_ROOT / "temporal_cache_build_report.json", cache_report)
            write_json(RUN_ROOT / "temporal_cache_schema_report.json", cache_schema_report)
            display(cache_manifest.head())
            print(json.dumps({**cache_report, "schema": cache_schema_report}, indent=2, default=str)[:5000])
            '''
        )
    )
    cells.append(
        md(
            """
            ## 6. Baseline And Model Registry

            This cell records the model families being compared. A benchmark is
            only meaningful if the GNN is compared against simpler temporal
            models too.

            The baselines answer questions like:

            - does the model beat a simple time-of-day average?
            - does a non-graph sequence model already explain most of the
              signal?
            - does message passing over the electrical graph improve voltage
              and thermal predictions?

            The final target can still be a temporal GNN, but these baselines
            are the sanity checks.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.pf_opf_v2.temporal_models import temporal_research_table

            research_table = pd.DataFrame(temporal_research_table())
            research_table.to_csv(RUN_ROOT / "temporal_research_model_comparison.csv", index=False)
            display(research_table)
            '''
        )
    )
    cells.append(
        md(
            """
            ## 6A. Circuit-Inspired Temporal Architectures

            The temporal PF cache already contains the physical quantities a
            circuit-inspired GNN needs: node load and path impedance features
            plus edge length, resistance, reactance, and current rating. The
            new models use those fields as inductive bias rather than as
            hard-coded solver equations.

            **CircuitResistancePFNet** builds an artificial resistance feature
            per directed edge:

            `R_artificial = log(1 + length * sqrt(r^2 + x^2) / max_i)`

            The model embeds node load/path-impedance features and edge
            impedance/current-limit features, then gates edge messages by this
            artificial resistance signal. This is the direct CircuitGNN-inspired
            branch: circuit parameters modulate message passing, and the
            temporal GRU learns how the graph-level voltage/loading trajectory
            evolves over the 48 time steps.

            **ResistanceAttentionPFNet** is the stronger research candidate.
            It keeps the same artificial-resistance term but uses it as a
            negative attention bias, so high-impedance/low-capacity paths can
            reduce or redirect message flow while the injection summary supplies
            time-varying context. This borrows the useful parts of circuit
            graphs, diffusion/recurrent temporal GNNs, STGCN-style
            spatio-temporal processing, and adaptive graph models without
            requiring unavailable PyG Temporal sparse dependencies on Windows.

            All three selected final candidates emit graph, node, and edge
            heads. That means checkpoint selection remains safety-first at the
            graph level while auxiliary voltage and loading heads keep the
            model physically grounded.
            """
        )
    )
    cells.append(
        md(
            """
            ## 7. Statistical Baselines

            These models do not do neural message passing. They are fast
            reference points:

            - **Persistence / last value:** predicts a simple repeated profile.
            - **Time-index mean:** learns the average response at timestep 0,
              timestep 1, and so on.
            - **Ridge sequence:** linear regression over time features.
            - **Histogram gradient boosting:** tree-based nonlinear baseline.

            If a complicated GNN cannot beat these, the GNN is not yet earning
            its complexity. In controlled runs, the baseline evaluation uses
            the same evaluation sequence cap as the torch models so the
            scoreboard is comparable.
            """
        )
    )
    cells.append(
        code(
            r'''
            import importlib
            import implementation_root.surrogate.pf_opf_v2.temporal_training as temporal_training

            temporal_training = importlib.reload(temporal_training)
            train_statistical_baselines = temporal_training.train_statistical_baselines

            if TRAIN_STATISTICAL_BASELINES:
                baseline_metrics, baseline_predictions, baseline_skipped = train_statistical_baselines(
                    cache_manifest,
                    RUN_ROOT,
                    max_eval_sequences=MAX_EVAL_SEQUENCES_BY_MODE.get(RUN_MODE),
                )
                display(baseline_metrics)
                print("Skipped:", baseline_skipped)
            else:
                baseline_metrics, baseline_predictions, baseline_skipped = pd.DataFrame(), pd.DataFrame(), []
            '''
        )
    )
    cells.append(
        md(
            """
            ## 8. Temporal Torch/GNN Models

            This is the main neural training cell.

            Final-run behavior:

            - `TEMPORAL_MODEL_SUITE = "selected"` and
              `SELECTED_TEMPORAL_MODEL_NAMES = ["edge_temporal_pfnet", "circuit_resistance_pfnet", "resistance_attention_pfnet"]`
              train the project Edge Temporal PFNet, the new
              circuit-inspired artificial-resistance model, and the stronger
              resistance-attention PFNet candidate.
            - `EXHAUSTIVE_FINAL_TRAINING = True` removes the full-mode training
              and evaluation caps while preserving that selected model list.
            - Checkpoint selection uses voltage/loading MAE, false-safe rate,
              violation recall, and near-class F1.
            - The safety-weighted loss penalizes unsafe labels predicted as
              safe and under-predicted thermal stress.

            For development only, switch `RUN_MODE` to `smoke`, `canary`, or
            `cap`. Those modes keep their bounded training/evaluation limits.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.pf_opf_v2.temporal_training import (
                scan_temporal_training_resume_candidates,
                train_torch_temporal_models,
            )

            if TRAIN_TORCH_TEMPORAL_MODELS:
                if SELECTED_RESUME_MODEL_NAME and RESUME_ONLY_SELECTED_CANDIDATE_MODEL:
                    selected_models = [SELECTED_RESUME_MODEL_NAME]
                elif TEMPORAL_MODEL_SUITE == "selected":
                    selected_models = SELECTED_TEMPORAL_MODEL_NAMES
                elif TEMPORAL_MODEL_SUITE == "fast_first":
                    selected_models = ["gru_seq2seq", "temporal_cnn_tcn", "gconv_gru_tgcn", "edge_temporal_pfnet", "circuit_resistance_pfnet", "resistance_attention_pfnet"]
                elif TEMPORAL_MODEL_SUITE == "edge_only":
                    selected_models = ["edge_temporal_pfnet"]
                elif TEMPORAL_MODEL_SUITE == "all_implemented" or RUN_MODE == "canary":
                    selected_models = ["mlp_flattened_sequence", "gru_seq2seq", "lstm_seq2seq", "temporal_cnn_tcn", "gconv_gru_tgcn", "gconv_lstm_gclstm", "dcrnn", "stgcn", "graph_wavenet_style", "agcrn_style", "edge_temporal_pfnet", "circuit_resistance_pfnet", "resistance_attention_pfnet"]
                else:
                    selected_models = ["edge_temporal_pfnet"]
                default_selected_models = list(selected_models)
                print("Training sequence cap per epoch:", MAX_TRAIN_SEQUENCES_PER_EPOCH_BY_MODE.get(RUN_MODE))
                print("Evaluation sequence cap:", MAX_EVAL_SEQUENCES_BY_MODE.get(RUN_MODE))
                print("Checkpoint every epochs:", TORCH_CHECKPOINT_EVERY_EPOCHS)
                print("Resume from checkpoint:", RESUME_TORCH_TEMPORAL_TRAINING)
                resume_preflight = scan_temporal_training_resume_candidates(
                    OUTPUT_ROOT,
                    total_epochs=mode.epochs,
                    model_names=selected_models,
                    limit=RESUME_CANDIDATE_LIMIT,
                )
                for candidate_id, candidate in enumerate(resume_preflight, start=1):
                    candidate["candidate_id"] = candidate_id
                write_json(RUN_ROOT / "temporal_training_resume_preflight.json", {"candidates": resume_preflight})
                if resume_preflight:
                    resume_df = pd.DataFrame(resume_preflight)
                    resume_cols = [
                        "run_name",
                        "model_name",
                        "checkpoint_epoch",
                        "history_last_epoch",
                        "target_epochs",
                        "latest_checkpoint_name",
                        "reason",
                    ]
                    print("Resume preflight candidates:")
                    display(resume_df[[col for col in resume_cols if col in resume_df.columns]])
                    gconv_resume = resume_df[resume_df["model_name"].astype(str).eq("gconv_gru_tgcn")].copy()
                    if not gconv_resume.empty:
                        gconv_resume = gconv_resume.sort_values(["checkpoint_epoch", "history_last_epoch"], ascending=[False, False])
                        recommended_id = int(gconv_resume.iloc[0]["candidate_id"])
                        print(f"Recommended GConvGRU/T-GCN resume choice: candidate_id={recommended_id}")
                    matching = resume_df[resume_df["run_root"].astype(str).eq(str(RUN_ROOT))]
                    if matching.empty:
                        print(
                            "Warning: resumable checkpoints exist in another run root. "
                            "Use RESUME_RUN_ROOT_OVERRIDE or answer yes in the configuration prompt "
                            "if you want to continue one of them."
                        )
                    else:
                        print("This RUN_ROOT has resumable checkpoints and will resume per model where possible.")
                if PROMPT_FOR_TEMPORAL_MODEL_SELECTION:
                    print("")
                    print("Choose temporal training action before any model starts:")
                    print("- Type a candidate_id number to resume exactly that checkpoint/model only.")
                    print("- Type 'gconv' to train/resume only gconv_gru_tgcn.")
                    print("- Type 'edge' to train only edge_temporal_pfnet.")
                    print("- Type 'remaining' to assume GRU, TCN, and GConv are done enough, then train only edge_temporal_pfnet.")
                    print("- Type 'suite' to train the configured suite:", default_selected_models)
                    print("- Type 'skip' to skip torch model training.")
                    try:
                        answer = input("Training choice: ").strip().lower()
                    except Exception as exc:
                        if not ALLOW_NONINTERACTIVE_TEMPORAL_TRAINING:
                            raise RuntimeError(
                                f"Model-selection prompt is required before training, but input() failed: {type(exc).__name__}: {exc}"
                            ) from exc
                        answer = "suite"
                    if not answer:
                        raise RuntimeError(
                            "No temporal model was selected. Training stopped intentionally to avoid restarting the wrong model."
                        )
                    if answer in {"skip", "stop", "none", "no"}:
                        selected_models = []
                    elif answer in {"suite", "all"}:
                        selected_models = default_selected_models
                    elif answer in {"gconv", "gconv_gru", "tgcn", "gconv_gru_tgcn"}:
                        gconv_matches = [row for row in resume_preflight if str(row.get("model_name")) == "gconv_gru_tgcn"]
                        if gconv_matches:
                            gconv_matches = sorted(
                                gconv_matches,
                                key=lambda row: (
                                    int(row.get("checkpoint_epoch") or -1),
                                    int(row.get("history_last_epoch") or -1),
                                    str(row.get("checkpoint_mtime_utc") or ""),
                                ),
                                reverse=True,
                            )
                            chosen = gconv_matches[0]
                            RUN_ROOT = Path(chosen["run_root"])
                            RUN_ROOT.mkdir(parents=True, exist_ok=True)
                            print("Auto-selected best GConvGRU/T-GCN resume candidate:")
                            print(json.dumps(chosen, indent=2, default=str))
                        selected_models = ["gconv_gru_tgcn"]
                    elif answer in {"edge", "edge_temporal_pfnet", "remaining"}:
                        selected_models = ["edge_temporal_pfnet"]
                    elif answer.isdigit():
                        candidate_id = int(answer)
                        matches = [row for row in resume_preflight if int(row.get("candidate_id", -1)) == candidate_id]
                        if not matches:
                            raise ValueError(f"candidate_id={candidate_id} was not in the displayed resume candidates.")
                        chosen = matches[0]
                        RUN_ROOT = Path(chosen["run_root"])
                        RUN_ROOT.mkdir(parents=True, exist_ok=True)
                        selected_models = [str(chosen["model_name"])]
                        print("Resuming selected candidate:")
                        print(json.dumps(chosen, indent=2, default=str))
                    else:
                        selected_models = [item.strip() for item in answer.split(",") if item.strip()]
                        if not selected_models:
                            raise RuntimeError("Model selection parsed to an empty list. Training stopped.")
                print("Selected temporal models:", selected_models)
                if not selected_models:
                    torch_metrics, torch_predictions, torch_skipped = pd.DataFrame(), pd.DataFrame(), [
                        {"section": "torch_temporal_training", "reason": "user skipped model training"}
                    ]
                    display(torch_metrics)
                    print("Skipped:", torch_skipped)
                else:
                    torch_metrics, torch_predictions, torch_skipped = train_torch_temporal_models(
                        cache_manifest,
                        RUN_ROOT,
                        model_names=selected_models,
                        epochs=mode.epochs,
                        hidden_dim=HIDDEN_DIM,
                        max_train_sequences_per_epoch=MAX_TRAIN_SEQUENCES_PER_EPOCH_BY_MODE.get(RUN_MODE),
                        max_eval_sequences=MAX_EVAL_SEQUENCES_BY_MODE.get(RUN_MODE),
                        progress_every=TRAIN_PROGRESS_EVERY,
                        checkpoint_every_epochs=TORCH_CHECKPOINT_EVERY_EPOCHS,
                        resume_from_checkpoint=RESUME_TORCH_TEMPORAL_TRAINING,
                        use_progress_bar=USE_TQDM_PROGRESS_BARS,
                        run_state_path=TEMPORAL_RUN_STATE_PATH,
                        safety_loss_weight=SAFETY_LOSS_WEIGHT,
                        false_safe_loss_weight=FALSE_SAFE_LOSS_WEIGHT,
                        thermal_underprediction_weight=THERMAL_UNDERPREDICTION_WEIGHT,
                        validation_false_safe_weight=VALIDATION_FALSE_SAFE_WEIGHT,
                        validation_violation_recall_weight=VALIDATION_VIOLATION_RECALL_WEIGHT,
                    )
                    display(torch_metrics)
                    print("Skipped:", torch_skipped)
            else:
                torch_metrics, torch_predictions, torch_skipped = pd.DataFrame(), pd.DataFrame(), []
            '''
        )
    )
    cells.append(
        md(
            """
            ## 9. Evaluation And Error Slices

            This cell combines metrics and prediction exports.

            For temporal PF, accuracy is not only classification accuracy.
            The important regression errors are voltage MAE/RMSE and loading
            MAE/RMSE across the 48-step horizon. The important safety metrics
            ask whether the model misses risky states:

            - **false safe rate:** the model says safe when the PF labels show
              risk or violation.
            - **violation recall:** how often risky/violating cases are
              detected.
            - **horizon metrics:** whether error grows at later timesteps.

            Error slices group failures by area, scenario family, public-EV
            status, severity band, and similar fields so we can see where the
            surrogate is weak.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.pf_opf_v2.metrics import prediction_error_slices

            metric_frames = []
            if not baseline_metrics.empty:
                metric_frames.append(baseline_metrics)
            if not torch_metrics.empty:
                metric_frames.append(torch_metrics)
            all_metrics = pd.concat(metric_frames, ignore_index=True, sort=False) if metric_frames else pd.DataFrame()
            all_metrics.to_csv(RUN_ROOT / "temporal_all_model_metrics.csv", index=False)
            prediction_frames = []
            if not baseline_predictions.empty:
                prediction_frames.append(baseline_predictions)
            if not torch_predictions.empty:
                prediction_frames.append(torch_predictions)
            all_predictions = pd.concat(prediction_frames, ignore_index=True, sort=False) if prediction_frames else pd.DataFrame()
            all_predictions.to_csv(RUN_ROOT / "temporal_all_model_predictions.csv", index=False)
            error_slices = prediction_error_slices(all_predictions) if not all_predictions.empty else pd.DataFrame()
            error_slices.to_csv(RUN_ROOT / "temporal_error_slices.csv", index=False)
            display(all_metrics.sort_values(["false_safe_rate", "graph_v_min_pu_mae"], ascending=[True, True]) if not all_metrics.empty else all_metrics)
            display(error_slices.head(50))
            '''
        )
    )
    cells.append(
        md(
            """
            ## 10. Model Outputs And Model Card

            This final cell writes the artifacts that make the run usable later:

            - model checkpoints under the run `checkpoints` folder,
            - metrics CSVs,
            - prediction CSVs,
            - skipped-model diagnostics,
            - a temporal model card,
            - a machine-readable model output manifest.

            The model card is not just documentation. It records what was
            trained, on which cache, with which safety caveats, so later runs
            can be compared without guessing.
            """
        )
    )
    cells.append(
        code(
            r'''
            from implementation_root.surrogate.pf_opf_v2.temporal_training import write_model_output_manifest

            skipped = []
            skipped.extend(baseline_skipped)
            skipped.extend(torch_skipped)
            output_manifest = write_model_output_manifest(RUN_ROOT, all_metrics, skipped)
            model_card_lines = [
                "# Temporal PF/OPF Surrogate Model Card",
                "",
                f"Generated: {datetime.now(timezone.utc).isoformat()}",
                "",
                "## Selected Training Parameters",
                f"- PF final profile: `{PF_FINAL_PROFILE}`",
                f"- Run mode: `{RUN_MODE}`",
                f"- Temporal model suite: `{TEMPORAL_MODEL_SUITE}`",
                f"- Selected temporal models: `{selected_models}`",
                f"- Epochs: `{mode.epochs}`",
                f"- Hidden dimension: `{HIDDEN_DIM}`",
                f"- Train sequence cap per epoch: `{MAX_TRAIN_SEQUENCES_PER_EPOCH_BY_MODE.get(RUN_MODE)}`",
                f"- Evaluation sequence cap: `{MAX_EVAL_SEQUENCES_BY_MODE.get(RUN_MODE)}`",
                f"- Checkpoint every epochs: `{TORCH_CHECKPOINT_EVERY_EPOCHS}`",
                f"- Resume from checkpoint: `{RESUME_TORCH_TEMPORAL_TRAINING}`",
                f"- Safety loss weight: `{SAFETY_LOSS_WEIGHT}`",
                f"- False-safe loss weight: `{FALSE_SAFE_LOSS_WEIGHT}`",
                f"- Thermal-underprediction loss weight: `{THERMAL_UNDERPREDICTION_WEIGHT}`",
                f"- Validation false-safe weight: `{VALIDATION_FALSE_SAFE_WEIGHT}`",
                f"- Validation violation-recall weight: `{VALIDATION_VIOLATION_RECALL_WEIGHT}`",
                "",
                "## Dataset",
                f"- Root manifest: `{RUN_ROOT / 'temporal_root_manifest.csv'}`",
                f"- Sequence manifest: `{RUN_ROOT / 'temporal_sequence_manifest.csv'}`",
                f"- Cache manifest: `{CACHE_ROOT / 'temporal_sequence_cache_manifest.csv'}`",
                "",
                "## Targets",
                "- Surrogate sequence: known 48-step injections -> 48-step PF response.",
                "- Forecast branch: past windows -> future response windows; implemented as benchmark scaffold in this first notebook.",
                "",
                "## Safety",
                "- Final claims require area-held-out test metrics, low false-safe rate, and solver escalation near boundaries.",
                "",
            ]
            if not all_metrics.empty:
                try:
                    model_card_lines.append(all_metrics.to_markdown(index=False))
                except Exception:
                    model_card_lines.append(all_metrics.to_csv(index=False))
            else:
                model_card_lines.append("No model metrics were produced.")
            (RUN_ROOT / "temporal_model_card.md").write_text("\n".join(model_card_lines) + "\n", encoding="utf-8")
            print(json.dumps(output_manifest, indent=2, default=str))
            print("Model card:", RUN_ROOT / "temporal_model_card.md")
            '''
        )
    )
    nb["cells"] = cells
    return nb


def main() -> None:
    nb = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    loaded = nbf.read(NOTEBOOK_PATH, as_version=4)
    compile_errors = []
    for idx, cell in enumerate(loaded.cells):
        if cell.cell_type == "code":
            try:
                compile(cell.source, f"{NOTEBOOK_PATH.name}:cell_{idx}", "exec")
            except SyntaxError as exc:
                compile_errors.append({"cell": idx, "error": str(exc)})
    if compile_errors:
        raise RuntimeError(f"Notebook compile errors: {compile_errors}")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "notebook_path": str(NOTEBOOK_PATH),
        "cell_count": len(loaded.cells),
        "compile_check_passed": True,
    }
    BUILD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUILD_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
