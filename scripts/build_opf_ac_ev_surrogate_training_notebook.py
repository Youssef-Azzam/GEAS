from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "45_OPF_AC_EV_Surrogate_Training_Benchmark.ipynb"
BUILD_REPORT_PATH = PROJECT_ROOT / "implementation_root" / "reports" / "notebook45_opf_ac_ev_surrogate_build_report.json"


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
            "name": "OPF AC-EV surrogate training benchmark",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    cells = []
    cells.append(
        md(
            """
            # Notebook 45 - OPF AC-EV Surrogate Training Benchmark

            This notebook is now **training-only**. It does not inventory,
            download, or extract Hugging Face files. Run Notebook 45A first to
            build the prepared OPF AC-EV training dataset, then run this
            notebook to train the selected OPF surrogate model.

            Local project context:

            - `docs/obsidian/smart_grid_ev_load_integration_rebuild/42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md`
            - `docs/obsidian/smart_grid_ev_load_integration_rebuild/37_Temporal GNN Research and Notebook Plan.md`
            - `docs/obsidian/smart_grid_ev_load_integration_rebuild/38_Temporal GNN Research And Notebook 36 Recommendation.md`
            - `docs/obsidian/smart_grid_ev_load_integration_rebuild/49_Final_Real_AC_OPF_EV_All48_Workflow_Plan.md`
            - `docs/obsidian/smart_grid_ev_load_integration_rebuild/50_Final_Real_AC_OPF_EV_All48_Implementation_Record.md`
            - `docs/obsidian/smart_grid_ev_load_integration_rebuild/51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md`
            """
        )
    )
    cells.append(
        md(
            """
            ## Research Backbone

            The selected model defaults to `edge_temporal_opfnet`, the
            project-specific OPF surrogate slot inspired by:

            - radial branch-flow SOCP labels with exactness caveats
              (Farivar-Low; Gan-Low),
            - solver-backed OPF learning targets,
            - DC3-style feasibility/correction thinking,
            - OPF-HGNN/heterogeneous electrical message-passing ideas,
            - temporal graph families such as DCRNN, STGCN, Graph WaveNet, and
              MTGNN.
            """
        )
    )
    cells.append(
        md(
            """
            ## 0. Configuration

            Default mode trains the selected final candidate. Baseline and full
            suites remain available for comparison, but this notebook no longer
            prepares or downloads data.
            """
        )
    )
    cells.append(
        code(
            r'''
            from __future__ import annotations

            import json
            import os
            import sys
            from datetime import datetime, timezone
            from pathlib import Path

            import pandas as pd

            PROJECT_ROOT = Path(os.environ.get("GEAS_PROJECT_ROOT", "")).expanduser().resolve() if os.environ.get("GEAS_PROJECT_ROOT", "").strip() else next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents) if (p / "implementation_root").exists()), Path.cwd().resolve())
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            from implementation_root.surrogate.opf_ac_ev.training import scan_opf_training_resume_candidates

            RUN_MODE = "full"  # "smoke" | "canary" | "full"
            OPF_FINAL_PROFILE = "edge_temporal_conservative_repair_guarded"
            TRAIN_MODEL_SUITE = "selected"  # "selected" | "smoke" | "baselines" | "advanced" | "all"
            SELECTED_MODEL_NAMES = ["edge_temporal_opfnet"]

            DATASET_POINTER_PATH = PROJECT_ROOT / "data" / "digital_twin_outputs" / "training_datasets" / "opf_ac_ev_surrogate" / "latest_opf_ac_ev_dataset_pointer.json"
            OPF_DATASET_ROOT = None  # set to a prepared dataset path to override the pointer

            # Hard RAM guard: never load the full terminal-time table into pandas.
            # The current OPF lake can exceed 50M terminal rows. Full mode means a
            # larger bounded training sample, not unrestricted RAM loading.
            MAX_TERMINAL_ROWS_BY_MODE = {"smoke": 10000, "canary": 100000, "full": 4800000}
            FULL_RUN_MIN_TERMINAL_ROWS = 4_600_000
            ALLOW_SMALL_FULL_TERMINAL_SAMPLE = False
            TERMINAL_SAMPLE_STRATEGY = "part_stratified"
            TERMINAL_SAMPLE_MAX_PARTS_BY_MODE = {"smoke": 250, "canary": 2000, "full": 0}
            SAMPLE_ONLY_REGRESSION_ELIGIBLE = True
            PREFER_INFORMATIVE_TERMINAL_ROWS = True
            NEURAL_EPOCHS_BY_MODE = {"smoke": 1, "canary": 5, "full": 150}
            TORCH_BATCH_SIZE_BY_MODE = {"smoke": 1024, "canary": 2048, "full": 100000}
            TORCH_EVAL_BATCH_SIZE_BY_MODE = {"smoke": 4096, "canary": 8192, "full": 100000}
            RAM_GUARD_MIN_AVAILABLE_GB_BY_MODE = {"smoke": 1.0, "canary": 3.0, "full": 8.0}
            DIAGNOSTIC_PREDICTION_MAX_ROWS_BY_MODE = {"smoke": 25000, "canary": 100000, "full": 250000}
            TRAINING_SAMPLE_STRATEGY = "bounded_part_stratified_regression_valid_terminal_sample"
            TERMINAL_TARGET_MODE = "delta_from_original"  # "delta_from_original" | "optimized_absolute"
            LOSS_WEIGHT_MODE = "repair_aware"  # "repair_aware" | "uniform"
            CHANGED_THRESHOLD_KW = 1.0
            CHANGE_PROBABILITY_THRESHOLDS = [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99]
            CHANGED_POSITIVE_WEIGHT_MAX = 50.0
            OVER_SERVE_PENALTY_WEIGHT = 10.0
            CHANGED_HEAD_LOSS_WEIGHT = 0.5
            EARLY_STOPPING_PATIENCE_BY_MODE = {"smoke": None, "canary": 4, "full": 40}
            MIN_TRAIN_BATCHES_PER_EPOCH = 24
            TORCH_LEARNING_RATE = 3e-4
            TORCH_DROPOUT = 0.15
            LR_SCHEDULER_FACTOR = 0.5
            LR_SCHEDULER_PATIENCE = 5
            LR_SCHEDULER_MIN_LR = 1e-5

            # Keep the proven conservative schedule while retaining V2
            # checkpointing, diagnostics, and architecture metadata.
            USE_COSINE_SCHEDULE = False
            COSINE_T0 = 20
            COSINE_T_MULT = 2
            STRATIFIED_BATCH_SAMPLING = False
            USE_LOGCOSH_LOSS = False
            OPF_CHECKPOINT_EVERY_EPOCHS = 5
            RESUME_TORCH_OPF_TRAINING = True
            OPF_RESUME_RUN_ROOT_OVERRIDE = None  # Path to an existing RUN_ROOT, or None.
            OPF_RESUME_CANDIDATE_SELECTION = None  # Candidate id from the displayed table, or None.
            OPF_RESUME_CANDIDATE_LIMIT = 12
            AUTO_RESUME_LATEST_INTERRUPTED_OPF_RUN = False
            PROMPT_TO_RESUME_INTERRUPTED_OPF_RUN = False
            RESUME_ONLY_SELECTED_OPF_MODEL = True

            RUN_STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            OPF_OUTPUT_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "surrogate_outputs" / "opf_ac_ev"
            OPF_RUNS_ROOT = OPF_OUTPUT_ROOT / "runs"
            resume_candidates = scan_opf_training_resume_candidates(
                OPF_RUNS_ROOT,
                total_epochs=NEURAL_EPOCHS_BY_MODE[RUN_MODE],
                limit=OPF_RESUME_CANDIDATE_LIMIT,
            )
            for candidate_id, candidate in enumerate(resume_candidates, start=1):
                candidate["candidate_id"] = candidate_id
            selected_resume_candidate = None
            if OPF_RESUME_RUN_ROOT_OVERRIDE is not None:
                selected_resume_candidate = {
                    "candidate_id": "manual",
                    "run_root": str(Path(OPF_RESUME_RUN_ROOT_OVERRIDE)),
                    "model_name": None,
                    "reason": "manual OPF_RESUME_RUN_ROOT_OVERRIDE",
                }
            elif RESUME_TORCH_OPF_TRAINING and resume_candidates:
                print("Resumable OPF torch checkpoints found:")
                preview = pd.DataFrame(resume_candidates)
                preview_cols = [
                    "candidate_id",
                    "run_name",
                    "model_name",
                    "checkpoint_epoch",
                    "target_epochs",
                    "latest_checkpoint_name",
                    "checkpoint_mtime_utc",
                    "reason",
                ]
                try:
                    display(preview[[col for col in preview_cols if col in preview.columns]])
                except Exception:
                    print(preview[[col for col in preview_cols if col in preview.columns]].to_string(index=False))
                if OPF_RESUME_CANDIDATE_SELECTION is not None:
                    chosen = int(OPF_RESUME_CANDIDATE_SELECTION)
                    matches = [row for row in resume_candidates if int(row["candidate_id"]) == chosen]
                    if not matches:
                        raise ValueError(f"OPF_RESUME_CANDIDATE_SELECTION={chosen} was not in displayed candidates.")
                    selected_resume_candidate = matches[0]
                elif AUTO_RESUME_LATEST_INTERRUPTED_OPF_RUN:
                    unfinished = [row for row in resume_candidates if int(row.get("checkpoint_epoch") or 0) < int(row.get("target_epochs") or NEURAL_EPOCHS_BY_MODE[RUN_MODE])]
                    selected_resume_candidate = unfinished[0] if unfinished else resume_candidates[0]
                elif PROMPT_TO_RESUME_INTERRUPTED_OPF_RUN:
                    try:
                        answer = input("Enter OPF candidate_id to resume, or press Enter/type 'new' for a new run: ").strip().lower()
                        if answer and answer not in {"n", "no", "new", "none"}:
                            chosen = int(answer)
                            matches = [row for row in resume_candidates if int(row["candidate_id"]) == chosen]
                            if not matches:
                                raise ValueError(f"candidate_id={chosen} was not in displayed candidates.")
                            selected_resume_candidate = matches[0]
                    except Exception as exc:
                        print(f"Resume prompt was not available ({type(exc).__name__}: {exc}). Starting a new OPF run root.")
            if selected_resume_candidate is not None:
                RUN_ROOT = Path(selected_resume_candidate["run_root"])
                RUN_ROOT.mkdir(parents=True, exist_ok=True)
                SELECTED_OPF_RESUME_MODEL_NAME = selected_resume_candidate.get("model_name")
            else:
                RUN_ROOT = OPF_RUNS_ROOT / f"opf_ac_ev_surrogate_{RUN_MODE}_{RUN_STAMP}"
                SELECTED_OPF_RESUME_MODEL_NAME = None
            TENSORBOARD_LOG_DIR = RUN_ROOT / "tensorboard"

            PROJECT_CONTEXT_DOCS = [
                PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "42_Training_Methodology_Results_And_Resource_Cost_Thesis_Record_2026_06_03.md",
                PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "37_Temporal GNN Research and Notebook Plan.md",
                PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "38_Temporal GNN Research And Notebook 36 Recommendation.md",
                PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "49_Final_Real_AC_OPF_EV_All48_Workflow_Plan.md",
                PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "50_Final_Real_AC_OPF_EV_All48_Implementation_Record.md",
                PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "51_OPF_Kaggle_Readiness_Implementation_Record_2026_06_11.md",
            ]

            print("RUN_MODE:", RUN_MODE)
            print("OPF final profile:", OPF_FINAL_PROFILE)
            print("TRAIN_MODEL_SUITE:", TRAIN_MODEL_SUITE)
            print("Terminal row budget:", MAX_TERMINAL_ROWS_BY_MODE[RUN_MODE])
            print("Full-run minimum terminal rows:", FULL_RUN_MIN_TERMINAL_ROWS)
            print("Allow small full terminal sample:", ALLOW_SMALL_FULL_TERMINAL_SAMPLE)
            print("Terminal sample strategy:", TERMINAL_SAMPLE_STRATEGY)
            print("Terminal max parts scanned:", TERMINAL_SAMPLE_MAX_PARTS_BY_MODE[RUN_MODE])
            print("Sample only regression eligible:", SAMPLE_ONLY_REGRESSION_ELIGIBLE)
            print("Prefer informative terminal rows:", PREFER_INFORMATIVE_TERMINAL_ROWS)
            print("Torch batch size:", TORCH_BATCH_SIZE_BY_MODE[RUN_MODE])
            print("Torch eval batch size:", TORCH_EVAL_BATCH_SIZE_BY_MODE[RUN_MODE])
            print("Minimum free RAM before training:", RAM_GUARD_MIN_AVAILABLE_GB_BY_MODE[RUN_MODE], "GB")
            print("Diagnostic prediction export cap:", DIAGNOSTIC_PREDICTION_MAX_ROWS_BY_MODE[RUN_MODE])
            print("Training sample strategy:", TRAINING_SAMPLE_STRATEGY)
            print("Terminal target mode:", TERMINAL_TARGET_MODE)
            print("Loss weight mode:", LOSS_WEIGHT_MODE)
            print("Changed threshold kW:", CHANGED_THRESHOLD_KW)
            print("Change-probability threshold search:", CHANGE_PROBABILITY_THRESHOLDS)
            print("Maximum changed-positive class weight:", CHANGED_POSITIVE_WEIGHT_MAX)
            print("Over-serve penalty weight:", OVER_SERVE_PENALTY_WEIGHT)
            print("Changed-head loss weight:", CHANGED_HEAD_LOSS_WEIGHT)
            print("Early stopping patience:", EARLY_STOPPING_PATIENCE_BY_MODE[RUN_MODE])
            print("Minimum optimizer batches per epoch:", MIN_TRAIN_BATCHES_PER_EPOCH)
            print("Torch learning rate:", TORCH_LEARNING_RATE)
            print("Torch dropout:", TORCH_DROPOUT)
            print("Use cosine LR schedule:", USE_COSINE_SCHEDULE)
            print("Cosine T0:", COSINE_T0, "T_mult:", COSINE_T_MULT)
            print("Stratified batch sampling:", STRATIFIED_BATCH_SAMPLING)
            print("Use log-cosh loss:", USE_LOGCOSH_LOSS)
            print("LR scheduler min_lr:", LR_SCHEDULER_MIN_LR)
            print("OPF checkpoint every epochs:", OPF_CHECKPOINT_EVERY_EPOCHS)
            print("Resume OPF torch training:", RESUME_TORCH_OPF_TRAINING)
            print("OPF resume candidates:", len(resume_candidates))
            print("Selected OPF resume model:", SELECTED_OPF_RESUME_MODEL_NAME)
            print("RUN_ROOT:", RUN_ROOT)
            print("TensorBoard log dir:", TENSORBOARD_LOG_DIR)
            print("Dataset pointer:", DATASET_POINTER_PATH)
            print("Context docs present:", sum(path.exists() for path in PROJECT_CONTEXT_DOCS), "/", len(PROJECT_CONTEXT_DOCS))
            '''
        )
    )
    cells.append(md("## 1. Environment Check"))
    cells.append(
        code(
            r'''
            import importlib

            modules = ["pandas", "numpy", "sklearn", "pyarrow", "matplotlib", "tensorboard"]
            env_report = {}
            for name in modules:
                try:
                    mod = importlib.import_module(name)
                    env_report[name] = getattr(mod, "__version__", "imported")
                except Exception as exc:
                    env_report[name] = f"missing: {type(exc).__name__}: {exc}"
            try:
                import torch
                env_report["torch"] = torch.__version__
                env_report["cuda_available"] = bool(torch.cuda.is_available())
            except Exception as exc:
                env_report["torch"] = f"optional missing: {type(exc).__name__}: {exc}"

            RUN_ROOT.mkdir(parents=True, exist_ok=True)
            (RUN_ROOT / "env_report.json").write_text(json.dumps(env_report, indent=2), encoding="utf-8")
            env_report
            '''
        )
    )
    cells.append(
        md(
            """
            ## 2. Load Prepared OPF Training Dataset

            This cell reads only prepared OPF learning tables:

            - `scenario_learning_table.parquet`
            - `terminal_learning_table.parquet`

            If the pointer is missing, run Notebook 45A or set
            `OPF_DATASET_ROOT` manually.
            """
        )
    )
    cells.append(
        code(
            r'''
            import pandas as pd
            from implementation_root.surrogate.opf_ac_ev.data import (
                build_terminal_learning_sample_from_aggregated_root,
                read_parquet_dataset_sample,
                terminal_learning_table_has_required_columns,
            )

            if OPF_DATASET_ROOT is None:
                if not DATASET_POINTER_PATH.exists():
                    raise FileNotFoundError(
                        f"No prepared OPF dataset pointer found at {DATASET_POINTER_PATH}. "
                        "Run Notebook 45A first, or set OPF_DATASET_ROOT to a prepared dataset directory."
                    )
                dataset_pointer = json.loads(DATASET_POINTER_PATH.read_text(encoding="utf-8"))
                DATASET_ROOT = Path(dataset_pointer["dataset_root"])
            else:
                DATASET_ROOT = Path(OPF_DATASET_ROOT)
                dataset_pointer = {"dataset_root": str(DATASET_ROOT), "source": "manual_override"}

            scenario_path = DATASET_ROOT / "scenario_learning_table.parquet"
            terminal_path = DATASET_ROOT / "terminal_learning_table.parquet"
            if not scenario_path.exists():
                raise FileNotFoundError(f"Prepared OPF scenario table missing under {DATASET_ROOT}")

            scenario_table = pd.read_parquet(scenario_path)
            aggregated_root = Path(dataset_pointer.get("aggregated_root", DATASET_ROOT / "aggregated"))

            def _load_aggregated_terminal_sample(reason):
                print(reason + "; using aggregated OPF terminal labels as recovery source.")
                print("Aggregated root:", aggregated_root)
                recovered_terminal_table = build_terminal_learning_sample_from_aggregated_root(
                    aggregated_root,
                    scenario_table,
                    max_rows=MAX_TERMINAL_ROWS_BY_MODE[RUN_MODE],
                    batch_size=50_000,
                    sample_strategy=TERMINAL_SAMPLE_STRATEGY,
                    filter_regression_eligible=SAMPLE_ONLY_REGRESSION_ELIGIBLE,
                    prefer_informative=PREFER_INFORMATIVE_TERMINAL_ROWS,
                    max_parts=TERMINAL_SAMPLE_MAX_PARTS_BY_MODE[RUN_MODE],
                )
                recovery_path = RUN_ROOT / "terminal_learning_recovery_sample.parquet"
                recovered_terminal_table.to_parquet(recovery_path, index=False)
                (RUN_ROOT / "terminal_learning_recovery_report.json").write_text(
                    json.dumps(
                        {
                            "reason": reason,
                            "aggregated_root": str(aggregated_root),
                            "sample_rows": int(len(recovered_terminal_table)),
                            "sample_strategy": TERMINAL_SAMPLE_STRATEGY,
                            "max_parts": TERMINAL_SAMPLE_MAX_PARTS_BY_MODE[RUN_MODE],
                            "sample_only_regression_eligible": SAMPLE_ONLY_REGRESSION_ELIGIBLE,
                            "prefer_informative_terminal_rows": PREFER_INFORMATIVE_TERMINAL_ROWS,
                            "recovery_sample_path": str(recovery_path),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                return recovered_terminal_table

            terminal_source = "prepared_terminal_learning_table"
            if terminal_learning_table_has_required_columns(terminal_path):
                terminal_table = read_parquet_dataset_sample(
                    terminal_path,
                    max_rows=MAX_TERMINAL_ROWS_BY_MODE[RUN_MODE],
                    batch_size=50_000,
                    sample_strategy=TERMINAL_SAMPLE_STRATEGY,
                    filter_regression_eligible=SAMPLE_ONLY_REGRESSION_ELIGIBLE,
                    prefer_informative=PREFER_INFORMATIVE_TERMINAL_ROWS,
                    max_parts=TERMINAL_SAMPLE_MAX_PARTS_BY_MODE[RUN_MODE],
                )
                if (
                    RUN_MODE == "full"
                    and not ALLOW_SMALL_FULL_TERMINAL_SAMPLE
                    and len(terminal_table) < FULL_RUN_MIN_TERMINAL_ROWS
                    and aggregated_root.exists()
                ):
                    terminal_table = _load_aggregated_terminal_sample(
                        "prepared terminal_learning_table.parquet loaded "
                        f"{len(terminal_table):,} rows below the full-run floor "
                        f"{FULL_RUN_MIN_TERMINAL_ROWS:,}"
                    )
                    terminal_source = "aggregated_opf_terminal_labels_full_recovery_sample"
            else:
                terminal_table = _load_aggregated_terminal_sample(
                    "prepared terminal_learning_table.parquet is missing required OPF target columns"
                )
                terminal_source = "aggregated_opf_terminal_labels_recovery_sample"

            missing_terminal_columns = [col for col in ["optimized_ev_p_kw", "original_ev_p_kw"] if col not in terminal_table.columns]
            if missing_terminal_columns:
                raise ValueError(f"OPF AC-EV terminal training columns still missing after recovery: {missing_terminal_columns}")

            print("DATASET_ROOT:", DATASET_ROOT)
            print("Terminal source:", terminal_source)
            print("Scenario table:", scenario_table.shape)
            print("Terminal table:", terminal_table.shape)
            if {"original_ev_p_kw", "optimized_ev_p_kw"}.issubset(terminal_table.columns):
                terminal_delta = (terminal_table["optimized_ev_p_kw"].astype(float) - terminal_table["original_ev_p_kw"].astype(float)).abs()
                print("Terminal unique scenarios:", terminal_table["scenario_id"].nunique() if "scenario_id" in terminal_table else "unknown")
                print("Terminal unique areas:", terminal_table["secondary_area_id"].nunique() if "secondary_area_id" in terminal_table else "unknown")
                print("Terminal nonzero original EV rows:", int(terminal_table["original_ev_p_kw"].astype(float).abs().gt(1e-6).sum()))
                print("Terminal changed rows > 1e-4 kW:", int(terminal_delta.gt(1e-4).sum()))
                print("Terminal changed rows > 0.01 kW:", int(terminal_delta.gt(1e-2).sum()))
            terminal_memory_gb = terminal_table.memory_usage(deep=True).sum() / (1024 ** 3)
            print("Terminal table in-memory size:", round(float(terminal_memory_gb), 3), "GB")
            if RUN_MODE == "full" and not ALLOW_SMALL_FULL_TERMINAL_SAMPLE and len(terminal_table) < FULL_RUN_MIN_TERMINAL_ROWS:
                raise ValueError(
                    "Full OPF training loaded too few terminal rows: "
                    f"{len(terminal_table):,} < {FULL_RUN_MIN_TERMINAL_ROWS:,}. "
                    "This protects against repeating the reduced-sample run that changed the test distribution. "
                    "If this smaller sample is intentional, set ALLOW_SMALL_FULL_TERMINAL_SAMPLE=True."
                )
            display(scenario_table.head())
            display(terminal_table.head())
            '''
        )
    )
    cells.append(
        md(
            """
            ## 3. Training Data Sanity Checks

            This is a light training-time check, not the full intake EDA. Full
            EDA is produced by Notebook 45A.
            """
        )
    )
    cells.append(
        code(
            r'''
            sanity = {
                "dataset_root": str(DATASET_ROOT),
                "opf_final_profile": OPF_FINAL_PROFILE,
                "training_sample_strategy": TRAINING_SAMPLE_STRATEGY,
                "terminal_sample_strategy": TERMINAL_SAMPLE_STRATEGY,
                "terminal_sample_max_parts": TERMINAL_SAMPLE_MAX_PARTS_BY_MODE[RUN_MODE],
                "full_run_min_terminal_rows": FULL_RUN_MIN_TERMINAL_ROWS,
                "allow_small_full_terminal_sample": ALLOW_SMALL_FULL_TERMINAL_SAMPLE,
                "diagnostic_prediction_max_rows": DIAGNOSTIC_PREDICTION_MAX_ROWS_BY_MODE[RUN_MODE],
                "sample_only_regression_eligible": SAMPLE_ONLY_REGRESSION_ELIGIBLE,
                "prefer_informative_terminal_rows": PREFER_INFORMATIVE_TERMINAL_ROWS,
                "terminal_target_mode": TERMINAL_TARGET_MODE,
                "loss_weight_mode": LOSS_WEIGHT_MODE,
                "changed_threshold_kw": CHANGED_THRESHOLD_KW,
                "change_probability_thresholds": CHANGE_PROBABILITY_THRESHOLDS,
                "changed_positive_weight_max": CHANGED_POSITIVE_WEIGHT_MAX,
                "over_serve_penalty_weight": OVER_SERVE_PENALTY_WEIGHT,
                "changed_head_loss_weight": CHANGED_HEAD_LOSS_WEIGHT,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE_BY_MODE[RUN_MODE],
                "min_train_batches_per_epoch": MIN_TRAIN_BATCHES_PER_EPOCH,
                "lr_scheduler_factor": LR_SCHEDULER_FACTOR,
                "lr_scheduler_patience": LR_SCHEDULER_PATIENCE,
                "lr_scheduler_min_lr": LR_SCHEDULER_MIN_LR,
                "opf_checkpoint_every_epochs": OPF_CHECKPOINT_EVERY_EPOCHS,
                "resume_torch_opf_training": RESUME_TORCH_OPF_TRAINING,
                "selected_opf_resume_model_name": SELECTED_OPF_RESUME_MODEL_NAME,
                "selected_model_names": SELECTED_MODEL_NAMES,
                "resume_candidate_count": len(resume_candidates),
                "scenario_rows": int(len(scenario_table)),
                "terminal_rows": int(len(terminal_table)),
                "terminal_unique_scenarios": int(terminal_table["scenario_id"].nunique()) if "scenario_id" in terminal_table else None,
                "terminal_unique_areas": int(terminal_table["secondary_area_id"].nunique()) if "secondary_area_id" in terminal_table else None,
                "scenario_regression_rows": int(scenario_table.get("regression_eligible", pd.Series(dtype=bool)).fillna(False).sum()) if "regression_eligible" in scenario_table else None,
                "terminal_regression_rows": int(terminal_table.get("regression_eligible", pd.Series(dtype=bool)).fillna(False).sum()) if "regression_eligible" in terminal_table else None,
                "terminal_time_indices": sorted(terminal_table["time_index"].dropna().astype(int).unique().tolist())[:60] if "time_index" in terminal_table else [],
                "post_control_classes": scenario_table.get("post_control_primary_class_canonical", pd.Series(dtype=str)).value_counts(dropna=False).to_dict() if "post_control_primary_class_canonical" in scenario_table else {},
            }
            if {"original_ev_p_kw", "optimized_ev_p_kw"}.issubset(terminal_table.columns):
                terminal_delta = (terminal_table["optimized_ev_p_kw"].astype(float) - terminal_table["original_ev_p_kw"].astype(float)).abs()
                sanity.update(
                    {
                        "terminal_nonzero_original_ev_rows": int(terminal_table["original_ev_p_kw"].astype(float).abs().gt(1e-6).sum()),
                        "terminal_changed_rows_gt_1e_4_kw": int(terminal_delta.gt(1e-4).sum()),
                        "terminal_changed_rows_gt_1e_2_kw": int(terminal_delta.gt(1e-2).sum()),
                        "terminal_delta_kw_mean": float(terminal_delta.mean()) if len(terminal_delta) else None,
                        "terminal_delta_kw_p95": float(terminal_delta.quantile(0.95)) if len(terminal_delta) else None,
                    }
                )
            sanity["terminal_memory_gb"] = float(terminal_table.memory_usage(deep=True).sum() / (1024 ** 3))
            try:
                import psutil

                vm = psutil.virtual_memory()
                available_gb = vm.available / (1024 ** 3)
                sanity["available_ram_gb_before_training"] = float(available_gb)
                sanity["total_ram_gb"] = float(vm.total / (1024 ** 3))
                min_available = RAM_GUARD_MIN_AVAILABLE_GB_BY_MODE[RUN_MODE]
                if available_gb < min_available:
                    raise MemoryError(
                        f"Available RAM is {available_gb:.2f} GB, below the {min_available:.2f} GB guard for RUN_MODE={RUN_MODE}. "
                        "Lower MAX_TERMINAL_ROWS_BY_MODE for this run or close other applications before training."
                    )
            except ImportError:
                sanity["available_ram_gb_before_training"] = "psutil not installed"
            (RUN_ROOT / "training_data_sanity.json").write_text(json.dumps(sanity, indent=2, default=str), encoding="utf-8")
            sanity
            '''
        )
    )
    cells.append(
        md(
            """
            ## 4. Train Selected OPF Surrogate

            Default: full comparison run. The suite includes no-op/time-family
            references, sklearn baselines, conservative quantile repair, and
            the implemented neural OPF candidates.
            """
        )
    )
    cells.append(
        code(
            r'''
            import importlib
            import implementation_root.surrogate.opf_ac_ev.metrics as opf_metrics_module
            import implementation_root.surrogate.opf_ac_ev.training as opf_training_module

            opf_metrics_module = importlib.reload(opf_metrics_module)
            opf_training_module = importlib.reload(opf_training_module)

            DEFAULT_MODEL_NAMES = opf_training_module.DEFAULT_MODEL_NAMES
            MODEL_RESEARCH_TABLE = opf_training_module.MODEL_RESEARCH_TABLE
            train_opf_ac_ev_surrogate_models = opf_training_module.train_opf_ac_ev_surrogate_models
            '''
        )
    )
    cells.append(
        code(
            r'''
            # The import/reload block above keeps long-lived notebook kernels
            # from silently using old metric or training code.
            from implementation_root.surrogate.opf_ac_ev.training import (
                DEFAULT_MODEL_NAMES,
                MODEL_RESEARCH_TABLE,
                train_opf_ac_ev_surrogate_models,
            )

            if TRAIN_MODEL_SUITE == "selected":
                selected_models = SELECTED_MODEL_NAMES
            elif TRAIN_MODEL_SUITE == "smoke":
                selected_models = [
                    "noop_original_schedule",
                    "time_family_mean",
                    "ridge_multioutput",
                    "mlp_flattened_sequence",
                ]
            elif TRAIN_MODEL_SUITE == "baselines":
                selected_models = DEFAULT_MODEL_NAMES[:6]
            elif TRAIN_MODEL_SUITE == "advanced":
                selected_models = DEFAULT_MODEL_NAMES[6:]
            else:
                selected_models = DEFAULT_MODEL_NAMES
            if SELECTED_OPF_RESUME_MODEL_NAME and RESUME_ONLY_SELECTED_OPF_MODEL:
                selected_models = [SELECTED_OPF_RESUME_MODEL_NAME]

            print("Selected models:", selected_models)
            display(MODEL_RESEARCH_TABLE[MODEL_RESEARCH_TABLE["model_name"].isin(selected_models)])

            metrics, predictions, skipped = train_opf_ac_ev_surrogate_models(
                scenario_table,
                terminal_table,
                RUN_ROOT,
                model_names=selected_models,
                max_terminal_rows=MAX_TERMINAL_ROWS_BY_MODE[RUN_MODE],
                neural_epochs=NEURAL_EPOCHS_BY_MODE[RUN_MODE],
                torch_batch_size=TORCH_BATCH_SIZE_BY_MODE[RUN_MODE],
                torch_eval_batch_size=TORCH_EVAL_BATCH_SIZE_BY_MODE[RUN_MODE],
                tensorboard_log_dir=TENSORBOARD_LOG_DIR,
                run_context=RUN_MODE,
                terminal_target_mode=TERMINAL_TARGET_MODE,
                loss_weight_mode=LOSS_WEIGHT_MODE,
                changed_threshold_kw=CHANGED_THRESHOLD_KW,
                change_probability_thresholds=CHANGE_PROBABILITY_THRESHOLDS,
                changed_positive_weight_max=CHANGED_POSITIVE_WEIGHT_MAX,
                over_serve_penalty_weight=OVER_SERVE_PENALTY_WEIGHT,
                changed_head_loss_weight=CHANGED_HEAD_LOSS_WEIGHT,
                early_stopping_patience=EARLY_STOPPING_PATIENCE_BY_MODE[RUN_MODE],
                min_train_batches_per_epoch=MIN_TRAIN_BATCHES_PER_EPOCH,
                torch_learning_rate=TORCH_LEARNING_RATE,
                torch_dropout=TORCH_DROPOUT,
                lr_scheduler_factor=LR_SCHEDULER_FACTOR,
                lr_scheduler_patience=LR_SCHEDULER_PATIENCE,
                lr_scheduler_min_lr=LR_SCHEDULER_MIN_LR,
                use_cosine_schedule=USE_COSINE_SCHEDULE,
                cosine_t0=COSINE_T0,
                cosine_t_mult=COSINE_T_MULT,
                stratified_batch_sampling=STRATIFIED_BATCH_SAMPLING,
                use_logcosh_loss=USE_LOGCOSH_LOSS,
                diagnostic_prediction_max_rows=DIAGNOSTIC_PREDICTION_MAX_ROWS_BY_MODE[RUN_MODE],
                torch_checkpoint_every_epochs=OPF_CHECKPOINT_EVERY_EPOCHS,
                resume_torch_from_checkpoint=RESUME_TORCH_OPF_TRAINING,
            )
            display(metrics)
            display(predictions.head())
            print("Skipped:", skipped)
            print("ETA progress log:", RUN_ROOT / "eta_progress.jsonl")
            print("ETA summary:", RUN_ROOT / "eta_summary.json")
            '''
        )
    )
    cells.append(
        md(
            """
            ## 5. Training Diagnostics And Plots

            These plots are written to `RUN_ROOT/figures` and are also shown
            inline. TensorBoard is optional; if the package is installed, it
            reads the neural training curves from `RUN_ROOT/tensorboard`.
            """
        )
    )
    cells.append(
        code(
            r'''
            import importlib
            from IPython.display import Image, display
            import implementation_root.surrogate.opf_ac_ev.diagnostics as opf_diagnostics_module

            opf_diagnostics_module = importlib.reload(opf_diagnostics_module)
            generate_opf_training_diagnostics = opf_diagnostics_module.generate_opf_training_diagnostics

            diagnostics_report = generate_opf_training_diagnostics(RUN_ROOT)
            (RUN_ROOT / "notebook45_diagnostics_summary.json").write_text(
                json.dumps(diagnostics_report, indent=2, default=str),
                encoding="utf-8",
            )
            print("Diagnostic figures:", diagnostics_report["figure_count"])
            for figure in diagnostics_report["figures"]:
                print(figure["title"], "->", figure["path"])
                display(Image(filename=figure["path"]))
            '''
        )
    )
    cells.append(
        md(
            """
            ## 6. Optional TensorBoard

            If TensorBoard is available in the environment, this cell opens the
            run log directory. Otherwise, use the CSV history files and figures
            generated above.
            """
        )
    )
    cells.append(
        code(
            r'''
            if TENSORBOARD_LOG_DIR.exists():
                try:
                    from tensorboard import notebook as tb_notebook

                    print("Starting TensorBoard for:", TENSORBOARD_LOG_DIR)
                    tb_notebook.start(f"--logdir \"{TENSORBOARD_LOG_DIR}\" --host 127.0.0.1")
                except Exception as exc:
                    print("TensorBoard could not start inside this notebook:", type(exc).__name__, exc)
                    print("Manual command:")
                    print(f"tensorboard --logdir \"{TENSORBOARD_LOG_DIR}\"")
            else:
                print("No TensorBoard log directory exists yet. Neural training may have been skipped or tensorboard is not installed.")
            '''
        )
    )
    cells.append(md("## 7. Final Summary"))
    cells.append(
        code(
            r'''
            final_summary = {
                "run_mode": RUN_MODE,
                "opf_final_profile": OPF_FINAL_PROFILE,
                "train_model_suite": TRAIN_MODEL_SUITE,
                "selected_models": selected_models,
                "dataset_root": str(DATASET_ROOT),
                "run_root": str(RUN_ROOT),
                "scenario_rows": int(len(scenario_table)),
                "terminal_rows": int(len(terminal_table)),
                "terminal_target_mode": TERMINAL_TARGET_MODE,
                "loss_weight_mode": LOSS_WEIGHT_MODE,
                "changed_threshold_kw": CHANGED_THRESHOLD_KW,
                "change_probability_thresholds": CHANGE_PROBABILITY_THRESHOLDS,
                "changed_positive_weight_max": CHANGED_POSITIVE_WEIGHT_MAX,
                "over_serve_penalty_weight": OVER_SERVE_PENALTY_WEIGHT,
                "changed_head_loss_weight": CHANGED_HEAD_LOSS_WEIGHT,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE_BY_MODE[RUN_MODE],
                "neural_epochs": NEURAL_EPOCHS_BY_MODE[RUN_MODE],
                "torch_batch_size": TORCH_BATCH_SIZE_BY_MODE[RUN_MODE],
                "torch_eval_batch_size": TORCH_EVAL_BATCH_SIZE_BY_MODE[RUN_MODE],
                "min_train_batches_per_epoch": MIN_TRAIN_BATCHES_PER_EPOCH,
                "use_cosine_schedule": USE_COSINE_SCHEDULE,
                "stratified_batch_sampling": STRATIFIED_BATCH_SAMPLING,
                "use_logcosh_loss": USE_LOGCOSH_LOSS,
                "metric_rows": int(len(metrics)) if "metrics" in globals() else 0,
                "diagnostic_figure_count": int(diagnostics_report.get("figure_count", 0)) if "diagnostics_report" in globals() else 0,
                "tensorboard_log_dir": str(TENSORBOARD_LOG_DIR),
                "skipped": skipped if "skipped" in globals() else [],
            }
            (RUN_ROOT / "notebook45_final_summary.json").write_text(json.dumps(final_summary, indent=2, default=str), encoding="utf-8")
            final_summary
            '''
        )
    )
    nb["cells"] = cells
    return nb


def main() -> int:
    nb = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    BUILD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUILD_REPORT_PATH.write_text(
        json.dumps(
            {
                "notebook_path": str(NOTEBOOK_PATH),
                "cell_count": len(nb["cells"]),
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
