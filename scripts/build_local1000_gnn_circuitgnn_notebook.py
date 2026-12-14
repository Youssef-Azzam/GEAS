"""Build the local1000 GNN/CircuitGNN training notebook.

The generated notebook is intentionally self-contained and editable.  It is
not executed by this builder; it is validated as JSON and all code cells are
compiled for syntax.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb"
REPORT_MD_PATH = PROJECT_ROOT / "implementation_root" / "reports" / "local1000_gnn_circuitgnn_notebook_build_report.md"
REPORT_JSON_PATH = PROJECT_ROOT / "implementation_root" / "reports" / "local1000_gnn_circuitgnn_notebook_build_report.json"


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
            "name": "UKPN/LPN LV digital twin EV demand-response GNN surrogate",
            "active_chain": "pylovo_backbone_uprn_simbench_fix1_sleep1000_local1000",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }

    cells = []

    cells.append(md(
        """
        # Notebook 29 - Legacy CircuitGNN Static Classifier

        This notebook is the historical CircuitGNN/static-classifier branch for
        the `pylovo_backbone_uprn_simbench_fix1_sleep1000` local1000 run. It is
        useful for understanding the first graph-classification MVP and the
        circuit-inspired architecture, but it is not the current V3 all48
        training interface and it is not a temporal GNN.

        Legacy data chain used by the original cells:

        - Topology batches:
          `implementation_root/topology/phase3_9/snapshot=pylovo_backbone_uprn_simbench_100area_fix1_sleep1000_batch###_offset###`
        - Scenario batches:
          `implementation_root/scenario_factory/snapshot=pylovo_backbone_uprn_simbench_scenarios_100area_fix1_sleep1000_batch###_offset###`
        - PF label batches:
          `implementation_root/solver/snapshot=pylovo_backbone_uprn_simbench_pf_labels_100area_fix1_sleep1000_batch###_offset###`
        - State audit:
          `implementation_root/reports/local1000_completion_analysis.json`

        Current-data position as of 2026-05-27:

        - Current PF/OPF surrogate training uses Notebook 30 and the canonical
          V3 all48 data lake under `data/digital_twin_outputs`.
        - Notebook 31 generates or validates V3 all48 data; it does not train.
        - Notebook 29 remains a legacy CircuitGNN comparison branch unless its
          custom dataset exporter is ported to the Notebook 30 graph-cache
          contract.
        - A true temporal GNN is not trained here. The 48-step time-series
          data exists, but this notebook collapses each scenario to a graph at
          the selected critical time.

        Legacy stages:

        1. Recover and validate local1000 artifacts.
        2. Run EDA and data quality checks before modelling.
        3. Clean labels using the QA/PF gates already produced by the pipeline.
        4. Split by `secondary_area_id` to prevent area leakage.
        5. Export a graph dataset snapshot.
        6. Train classical tabular baselines, graph-pooled baselines,
           edge-aware GNN baselines, and a circuit-inspired GNN.
        7. Compare models using safety-oriented metrics, especially violation
           recall and false-safe rate.

        Important interpretation: this is representative synthetic LV topology
        anchored to UKPN/LPN assets and UK spatial evidence. It is not hidden
        UKPN cable truth, and the old 91%+ accuracy in this notebook is an old
        static class-label result, not the current V3 temporal surrogate claim.
        """
    ))

    cells.append(md(
        """
        ## Current Notebook Roles

        | Notebook | Role now | Temporal GNN? | Main data |
        |---|---|---:|---|
        | 20 | Scenario/PF generation utilities and historical solver work | No | pilot/legacy scenario outputs |
        | 29 | Legacy Local1000 CircuitGNN static graph classifier | No | Local1000 V2-style batches |
        | 30 | Current PF/OPF surrogate training interface | No, static per graph/timestep | V3 all48 data lake, optionally V2 boundary curriculum |
        | 31 | V3 scenario factory/data generation and model-output handoff | No | V3 all48 generation inputs/outputs |

        The temporal model you are thinking of should be a new training path
        that groups records by `(root, secondary_area_id, scenario_id)` and
        predicts 48-step node/edge/graph trajectories. Notebook 20/31 can
        create temporal data, and Notebook 30 can consume all48 samples, but
        none of these notebooks currently trains a sequence GNN.
        """
    ))

    cells.append(md(
        """
        ## Current Local1000 Verdict

        The latest recovery report says the local1000 run is usable for the
        modelling pipeline, but it is not a final London-wide coverage claim.

        Known aggregate statistics from the recovery audit:

        - Areas: 1000.
        - Total PF labels: 10000.
        - PF converged labels: 9815.
        - GNN-valid labels: 9595.
        - GNN-valid rate: 95.95%.
        - Overall class distribution: SAFE 6479, NEAR 456, VIOLATION 2880,
          INFEASIBLE 185.
        - GNN-valid class distribution: SAFE 6361, NEAR 428, VIOLATION 2806.
        - Production proxy labels: 5000.
        - Stress-training labels: 5000.
        - Synthetic stress labels: 5000.
        - Synthetic EV session labels: 4000.
        - Visual hard areas: 0.
        - Density hard areas: 11.
        - Topology hard areas: 0.

        Practical answer: local1000 is enough to build the GNN
        training/export/evaluation pipeline and train first baselines. It is
        not enough for a final London-scale model claim; after this pipeline is
        stable, rerun it over the remaining roughly 5700-6000 areas.
        """
    ))

    cells.append(md(
        """
        ## Literature Rationale

        The modelling stack uses a ladder of baselines rather than jumping
        straight to the most complex GNN. We need to know whether graph
        structure adds value beyond area-level and graph-pooled features.

        | Decision | Supporting papers | How it is used here |
        |---|---|---|
        | Include graph convolution and message-passing baselines | Kipf and Welling, [GCN](https://arxiv.org/abs/1609.02907), introduced efficient graph convolutions that scale with graph edges. Gilmer et al., [MPNN](https://arxiv.org/abs/1704.01212), framed many GNNs as message-passing networks. | Train a simple mean MPNN and an edge-aware MPNN. |
        | Keep an inductive unseen-area split | Hamilton et al., [GraphSAGE](https://arxiv.org/abs/1706.02216), emphasizes learning aggregation functions that can generalize to unseen nodes/graphs. | Split by `secondary_area_id`, so validation/test areas are unseen during training. |
        | Test learned neighbor weighting and edge/device attributes cautiously | Velickovic et al., [GAT](https://arxiv.org/abs/1710.10903), motivates learned neighbor weighting. Zhang et al., [Circuit-GNN](https://proceedings.mlr.press/v97/zhang19e.html), and Wu and Savidis, [transistor-level Circuit-GNN](https://confcats-event-sessions.s3.amazonaws.com/iscas23/papers/2179.pdf), show that edge/device attributes matter in circuit graphs. | The circuit-inspired model uses electrical edge features, residual message passing, and load-aware graph readout. |
        | Use power-system-specific GNN precedents | Donon et al., [Graph neural solver](https://www.sciencedirect.com/science/article/pii/S0378779620303515), typed GNN PF work such as [Power flow analysis via typed GNNs](https://www.sciencedirect.com/science/article/pii/S0952197622005577), and Lin et al., [PowerFlowNet](https://arxiv.org/abs/2311.03415), motivate graph models for PF approximation. | Predict PF stress class and continuous PF margins from graph topology plus node injections. |
        | Do not overclaim hard physics enforcement yet | KCLNet, [KCL projection](https://arxiv.org/abs/2506.12902), argues for hard KCL projection when the model predicts node/edge PF states. Power-GNN, [physics-informed graphical NN](https://arxiv.org/abs/2102.06349), reconstructs interpretable power-flow parameters. | This notebook implements a circuit-inspired GNN now. A hard KCL projection is left as an extension because local1000 labels are graph-level stress labels, not full node-voltage/edge-current labels. |
        | Preserve OPF/advisory path | Owerko et al., [OPF using GNNs](https://arxiv.org/abs/1910.09658), uses localized scalable graph parametrizations to approximate OPF decisions. | Save feature schemas and split artifacts so OPF/advisory labels can be added later without changing leakage policy. |

        Practical consequences:

        - Train in a hierarchy: dummy/tabular baselines, graph-pooled MLP,
          simple GNN, edge-aware GNN, then circuit-inspired GNN.
        - Safety metrics matter as much as aggregate accuracy. A model that
          predicts SAFE for true VIOLATION cases is operationally worse than a
          model with lower headline accuracy but better violation recall.
        """
    ))

    cells.append(md(
        """
        ## Notebook Map

        - **0. Configuration**: paths, switches, split ratios, modelling knobs.
        - **1. Artifact Recovery**: find the 10 batches and check the manifest.
        - **2. EDA and QA**: label distributions, PF convergence, QA flags,
          scenario families, topology shape.
        - **3. Cleaning Gates**: build the modelling label set and retain
          excluded labels for audit.
        - **4. Split and Leakage Audit**: area-level splits, train-only stats.
        - **5. Graph Dataset Export**: materialize
          `graphs/nodes/edges/labels/splits` parquet.
        - **6. Classical Baselines**: dummy, logistic, random forest, gradient
          boosting, graph-pooled MLP.
        - **7. GNN Baselines**: mean MPNN and edge-aware MPNN.
        - **8. Circuit-Inspired GNN**: electrical edge-conditioned message
          passing.
        - **9. Evaluation and Model Card**: compare metrics and write outputs.

        Default switches run EDA, dataset export, and tabular baselines. GNN
        training switches are explicit so you can review EDA outputs before
        launching the heavier model runs.
        """
    ))

    cells.append(md("## 0. Configuration"))
    cells.append(code(
        r'''
        from __future__ import annotations

        from collections import Counter
        from dataclasses import dataclass
        from datetime import datetime, timezone
        from pathlib import Path
        import json
        import math
        import os
        import random
        import warnings

        import numpy as np
        import pandas as pd

        import matplotlib.pyplot as plt
        import seaborn as sns

        from sklearn.compose import ColumnTransformer
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            mean_absolute_error,
        )
        from sklearn.model_selection import StratifiedShuffleSplit
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        try:
            import networkx as nx
        except Exception as exc:
            nx = None
            print(f"networkx unavailable: {exc}")

        # PyTorch is imported lazily by ensure_torch().  Some Windows CUDA
        # builds load large DLLs at import time, so EDA/export should not depend
        # on importing torch.
        torch = None
        nn = None
        DataLoader = None
        Dataset = object

        pd.set_option("display.max_columns", 160)
        pd.set_option("display.width", 220)
        sns.set_theme(style="whitegrid", context="notebook")
        warnings.filterwarnings("ignore", category=FutureWarning)

        PROJECT_ROOT = Path(os.environ.get("GEAS_PROJECT_ROOT", "")).expanduser().resolve() if os.environ.get("GEAS_PROJECT_ROOT", "").strip() else next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents) if (p / "implementation_root").exists()), Path.cwd().resolve())
        IMPLEMENTATION_ROOT = PROJECT_ROOT / "implementation_root"
        REPORTS_ROOT = IMPLEMENTATION_ROOT / "reports"
        TOPOLOGY_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
        SCENARIO_ROOT = IMPLEMENTATION_ROOT / "scenario_factory"
        SOLVER_ROOT = IMPLEMENTATION_ROOT / "solver"
        DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"

        LOCAL1000_REPORT = REPORTS_ROOT / "local1000_completion_analysis.json"
        BATCH_PATTERN = "100area_fix1_sleep1000_batch*_offset*"
        ACTIVE_CHAIN_PREFIX = "pylovo_backbone_uprn_simbench"
        DATASET_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "datasets" / "pylovo_backbone_uprn_simbench_local1000_fix1"
        RUN_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "runs" / "pylovo_backbone_uprn_simbench_local1000_fix1"
        FIGURE_ROOT = DATASET_ROOT / "figures"

        NOTEBOOK29_ROLE = "legacy_local1000_static_circuit_classifier"
        NOTEBOOK30_CURRENT_TRAINING_NOTEBOOK = PROJECT_ROOT / "notebooks" / "30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.ipynb"
        NOTEBOOK31_V3_FACTORY_NOTEBOOK = PROJECT_ROOT / "notebooks" / "31_Scenario_Factory_V3_End_To_End_Digital_Twin_Pipeline.ipynb"
        TEMPORAL_GNN_STATUS = "not_implemented_in_notebooks_20_29_30_31"
        CURRENT_PRIMARY_DATA_MODE = "v3_all48_static_graph_samples_for_notebook30"
        CURRENT_V3_ROOT_CANDIDATES = [
            DATA_LAKE_ROOT / "v3",
            DATA_LAKE_ROOT / "hf_downloads",
            DATA_LAKE_ROOT / "simulation_jobs",
        ]
        CURRENT_V3_ACCEPTED_SUITES = ("pf_surrogate_v3",)
        CURRENT_V3_ACCEPTED_DETAIL_MODES = ("all",)
        CURRENT_V3_INCLUDE_PATTERN = "v3b_all48|all48_b50|remaining3446_v3b_all48|eligible4395_v3b_all48"
        CURRENT_V3_EXCLUDE_PATTERN = "sampled6|critical|canary|smoke|integration20"
        CURRENT_DATA_REPORT_DIR = DATA_LAKE_ROOT / "surrogate_outputs" / "notebook29_current_data_preflight"

        RUN_DATASET_EXPORT = True
        RUN_TABULAR_BASELINES = True
        RUN_GNN_BASELINES = False
        RUN_CIRCUIT_GNN = False
        FORCE_REBUILD_DATASET = False

        MAX_AREAS_FOR_DEV = None
        MAX_GRAPHS_FOR_DEV = None

        RANDOM_SEED = 42
        SPLIT_GROUP_COLUMN = "secondary_area_id"
        SPLIT_RATIOS = {"train": 0.70, "validation": 0.10, "calibration": 0.10, "test": 0.10}
        CLASS_ORDER = ["SAFE", "NEAR", "VIOLATION"]
        CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_ORDER)}
        INDEX_TO_CLASS = {idx: name for name, idx in CLASS_TO_INDEX.items()}

        TABULAR_RANDOM_FOREST_TREES = 300
        MLP_MAX_ITER = 250
        GNN_BATCH_SIZE = 24
        GNN_EPOCHS = 40
        GNN_PATIENCE = 8
        GNN_LEARNING_RATE = 1e-3
        GNN_WEIGHT_DECAY = 1e-4
        GNN_HIDDEN_DIM = 96
        GNN_LAYERS = 4
        GNN_DROPOUT = 0.10

        for path in [DATASET_ROOT, RUN_ROOT, FIGURE_ROOT]:
            path.mkdir(parents=True, exist_ok=True)

        np.random.seed(RANDOM_SEED)
        random.seed(RANDOM_SEED)
        print("Project root:", PROJECT_ROOT)
        print("Dataset root:", DATASET_ROOT)
        print("Run root:", RUN_ROOT)
        print("Notebook 29 role:", NOTEBOOK29_ROLE)
        print("Current primary data mode:", CURRENT_PRIMARY_DATA_MODE)
        print("Temporal GNN status:", TEMPORAL_GNN_STATUS)
        '''
    ))

    cells.append(md(
        """
        ## 0A. Current Data Preflight

        Run this cell first. It answers the practical question "what data are
        we working with now?" without launching the legacy Local1000 training
        branch. The rest of this notebook remains the old static CircuitGNN
        branch; for the current V3 all48 PF/OPF MVP, train from Notebook 30.
        """
    ))

    cells.append(code(
        r'''
        def write_current_data_preflight() -> dict:
            generated_at = datetime.now(timezone.utc).isoformat()
            try:
                from implementation_root.surrogate.pf_opf_v2.discovery import discover_completed_roots
            except Exception as exc:
                report = {
                    "generated_at_utc": generated_at,
                    "notebook29_role": NOTEBOOK29_ROLE,
                    "current_primary_data_mode": CURRENT_PRIMARY_DATA_MODE,
                    "temporal_gnn_status": TEMPORAL_GNN_STATUS,
                    "status": "failed_import",
                    "error": repr(exc),
                }
            else:
                root_index = discover_completed_roots(
                    PROJECT_ROOT,
                    CURRENT_V3_ROOT_CANDIDATES,
                    CURRENT_V3_ACCEPTED_SUITES,
                    CURRENT_V3_ACCEPTED_DETAIL_MODES,
                )
                eligible = root_index[root_index["status"].eq("eligible")].copy() if not root_index.empty else root_index.copy()
                current = eligible[
                    eligible["root_path"].astype(str).str.contains(CURRENT_V3_INCLUDE_PATTERN, case=False, na=False)
                    & ~eligible["root_path"].astype(str).str.contains(CURRENT_V3_EXCLUDE_PATTERN, case=False, na=False)
                ].copy()
                report = {
                    "generated_at_utc": generated_at,
                    "notebook29_role": NOTEBOOK29_ROLE,
                    "current_training_notebook": str(NOTEBOOK30_CURRENT_TRAINING_NOTEBOOK),
                    "v3_factory_notebook": str(NOTEBOOK31_V3_FACTORY_NOTEBOOK),
                    "current_primary_data_mode": CURRENT_PRIMARY_DATA_MODE,
                    "temporal_gnn_status": TEMPORAL_GNN_STATUS,
                    "discovered_roots": int(len(root_index)),
                    "eligible_roots": int((root_index["status"] == "eligible").sum()) if "status" in root_index else 0,
                    "current_v3_all48_roots": int(len(current)),
                    "current_v3_all48_label_rows": int(current["actual_label_count"].sum()) if len(current) else 0,
                    "current_v3_all48_area_count_sum": int(current["actual_area_count"].sum()) if len(current) else 0,
                    "pf_detail_modes": current["pf_detail_mode"].value_counts(dropna=False).to_dict() if len(current) else {},
                    "scenario_suites": current["scenario_suite"].value_counts(dropna=False).to_dict() if len(current) else {},
                    "include_pattern": CURRENT_V3_INCLUDE_PATTERN,
                    "exclude_pattern": CURRENT_V3_EXCLUDE_PATTERN,
                    "first_roots": current["root_path"].head(10).tolist() if len(current) else [],
                    "interpretation": (
                        "Notebook 29 is not the current training notebook. It is the legacy static CircuitGNN "
                        "classifier. Use Notebook 30 for current V3 all48 static PF/OPF surrogate training. "
                        "A real temporal GNN still needs a sequence dataset/trainer."
                    ),
                }
                CURRENT_DATA_REPORT_DIR.mkdir(parents=True, exist_ok=True)
                current.to_csv(CURRENT_DATA_REPORT_DIR / "current_v3_all48_roots.csv", index=False)

            CURRENT_DATA_REPORT_DIR.mkdir(parents=True, exist_ok=True)
            (CURRENT_DATA_REPORT_DIR / "notebook29_current_data_preflight.json").write_text(
                json.dumps(report, indent=2, default=str),
                encoding="utf-8",
            )
            (CURRENT_DATA_REPORT_DIR / "notebook29_current_data_preflight.md").write_text(
                "\n".join([
                    "# Notebook 29 Current Data Preflight",
                    "",
                    f"Generated: {report.get('generated_at_utc')}",
                    "",
                    f"- Notebook 29 role: `{report.get('notebook29_role')}`",
                    f"- Current primary data mode: `{report.get('current_primary_data_mode')}`",
                    f"- Temporal GNN status: `{report.get('temporal_gnn_status')}`",
                    f"- Current V3 all48 roots: `{report.get('current_v3_all48_roots', 0)}`",
                    f"- Current V3 all48 label rows: `{report.get('current_v3_all48_label_rows', 0)}`",
                    f"- Current V3 all48 area-count sum: `{report.get('current_v3_all48_area_count_sum', 0)}`",
                    "",
                    "Interpretation:",
                    report.get("interpretation", ""),
                    "",
                ]),
                encoding="utf-8",
            )
            return report


        current_data_preflight = write_current_data_preflight()
        print(json.dumps(current_data_preflight, indent=2, default=str)[:4000])
        '''
    ))

    cells.append(md("## Utility Functions"))
    cells.append(code(
        r'''
        def utc_now() -> str:
            return datetime.now(timezone.utc).isoformat()


        def ensure_torch() -> None:
            global torch, nn, DataLoader, Dataset
            torch_ok = (
                torch is not None
                and hasattr(torch, "Tensor")
                and nn is not None
                and hasattr(nn, "Module")
                and DataLoader is not None
                and Dataset is not object
            )
            if torch_ok:
                return
            try:
                import torch as _torch
                from torch import nn as _nn
                from torch.utils.data import DataLoader as _DataLoader, Dataset as _Dataset
            except Exception as exc:
                raise RuntimeError(
                    "PyTorch could not be imported. On this Windows machine this may be "
                    "a paging-file/CUDA-DLL issue. EDA/export can run without torch; "
                    "enable GNN training after freeing memory or using a CPU-only torch build."
                ) from exc
            torch = _torch
            nn = _nn
            DataLoader = _DataLoader
            Dataset = _Dataset
            torch.manual_seed(RANDOM_SEED)
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))


        def reset_torch_handles() -> None:
            """Clear accidental manual assignments before lazy importing torch."""
            global torch, nn, DataLoader, Dataset
            torch = None
            nn = None
            DataLoader = None
            Dataset = object


        def read_json(path: Path) -> dict:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)


        def write_json(path: Path, payload: dict) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, default=str)


        def savefig(name: str) -> Path:
            FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
            path = FIGURE_ROOT / name
            plt.tight_layout()
            plt.savefig(path, dpi=160, bbox_inches="tight")
            plt.show()
            return path


        def batch_suffix_from_path(path: Path, prefix: str) -> str:
            name = path.name
            if not name.startswith(prefix):
                raise ValueError(f"Unexpected snapshot name: {name}")
            return name[len(prefix):]


        def numeric_missingness(df: pd.DataFrame) -> pd.DataFrame:
            rows = []
            for col in df.columns:
                rows.append({
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "missing": int(df[col].isna().sum()),
                    "missing_rate": float(df[col].isna().mean()),
                    "unique": int(df[col].nunique(dropna=True)),
                })
            return pd.DataFrame(rows).sort_values(["missing_rate", "column"], ascending=[False, True])


        def bool_sum(df: pd.DataFrame, column: str) -> int:
            if column not in df.columns:
                return 0
            return int(df[column].fillna(False).astype(bool).sum())


        def coerce_bool(series: pd.Series) -> pd.Series:
            if series.dtype == bool:
                return series.fillna(False)
            return series.fillna(False).astype(str).str.lower().isin(["1", "true", "yes", "y"])


        def safe_zohm(length_km: pd.Series, r_per_km: pd.Series, x_per_km: pd.Series) -> pd.Series:
            length = pd.to_numeric(length_km, errors="coerce").fillna(0.0).clip(lower=0.0)
            r = pd.to_numeric(r_per_km, errors="coerce").fillna(0.0)
            x = pd.to_numeric(x_per_km, errors="coerce").fillna(0.0)
            return np.sqrt((r * length) ** 2 + (x * length) ** 2)


        def false_safe_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            true_violation = y_true == CLASS_TO_INDEX["VIOLATION"]
            if true_violation.sum() == 0:
                return 0.0
            return float(((y_pred == CLASS_TO_INDEX["SAFE"]) & true_violation).sum() / true_violation.sum())


        def violation_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            true_violation = y_true == CLASS_TO_INDEX["VIOLATION"]
            if true_violation.sum() == 0:
                return 0.0
            return float(((y_pred == CLASS_TO_INDEX["VIOLATION"]) & true_violation).sum() / true_violation.sum())


        def classifier_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict:
            return {
                "model": label,
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
                "violation_recall": violation_recall(y_true, y_pred),
                "false_safe_rate": false_safe_rate(y_true, y_pred),
            }
        '''
    ))

    cells.append(md("## 1. Artifact Recovery"))
    cells.append(code(
        r'''
        if not LOCAL1000_REPORT.exists():
            raise FileNotFoundError(f"Missing local1000 report: {LOCAL1000_REPORT}")

        local1000_report = read_json(LOCAL1000_REPORT)
        print("Recovered report generated at:", local1000_report.get("generated_at_utc"))
        print("Completion verdict:", local1000_report.get("completion_verdict"))
        print("Can use for GNN:", local1000_report.get("can_use_for_gnn_pipeline", {}).get("short_answer"))

        solver_dirs = sorted(SOLVER_ROOT.glob(f"snapshot={ACTIVE_CHAIN_PREFIX}_pf_labels_{BATCH_PATTERN}"))
        scenario_dirs = sorted(SCENARIO_ROOT.glob(f"snapshot={ACTIVE_CHAIN_PREFIX}_scenarios_{BATCH_PATTERN}"))
        topology_dirs = sorted(TOPOLOGY_ROOT.glob(f"snapshot={ACTIVE_CHAIN_PREFIX}_{BATCH_PATTERN}"))

        print("Solver batches:", len(solver_dirs))
        print("Scenario batches:", len(scenario_dirs))
        print("Topology batches:", len(topology_dirs))

        batch_rows = []
        for solver_dir in solver_dirs:
            suffix = batch_suffix_from_path(solver_dir, f"snapshot={ACTIVE_CHAIN_PREFIX}_pf_labels_")
            topology_dir = TOPOLOGY_ROOT / f"snapshot={ACTIVE_CHAIN_PREFIX}_{suffix}"
            scenario_dir = SCENARIO_ROOT / f"snapshot={ACTIVE_CHAIN_PREFIX}_scenarios_{suffix}"
            labels_path = solver_dir / "labels.parquet"
            batch_rows.append({
                "suffix": suffix,
                "topology_dir": topology_dir,
                "scenario_dir": scenario_dir,
                "solver_dir": solver_dir,
                "has_topology": topology_dir.exists(),
                "has_scenario": scenario_dir.exists(),
                "has_solver_labels": labels_path.exists(),
                "mtime_solver": datetime.fromtimestamp(labels_path.stat().st_mtime).isoformat() if labels_path.exists() else None,
            })

        batch_index = pd.DataFrame(batch_rows).sort_values("suffix").reset_index(drop=True)
        display(batch_index[["suffix", "has_topology", "has_scenario", "has_solver_labels", "mtime_solver"]])

        assert len(batch_index) == 10, "Expected 10 local1000 solver batches."
        assert batch_index[["has_topology", "has_scenario", "has_solver_labels"]].all().all(), "A required batch artifact is missing."
        '''
    ))

    cells.append(code(
        r'''
        def read_batch_table(batch_index: pd.DataFrame, family: str, filename: str) -> pd.DataFrame:
            parts = []
            for row in batch_index.itertuples(index=False):
                root = getattr(row, f"{family}_dir")
                path = Path(root) / filename
                if not path.exists():
                    raise FileNotFoundError(path)
                frame = pd.read_parquet(path)
                frame["batch_suffix"] = row.suffix
                parts.append(frame)
            return pd.concat(parts, ignore_index=True)

        labels_raw = read_batch_table(batch_index, "solver", "labels.parquet")
        scenarios_raw = read_batch_table(batch_index, "scenario", "scenario_manifest.parquet")
        topology_candidates = read_batch_table(batch_index, "topology", "topology_candidates.parquet")
        topology_qa = read_batch_table(batch_index, "topology", "topology_qa.parquet")

        print("labels_raw", labels_raw.shape)
        print("scenarios_raw", scenarios_raw.shape)
        print("topology_candidates", topology_candidates.shape)
        print("topology_qa", topology_qa.shape)

        quick_counts = {
            "labels": len(labels_raw),
            "scenarios": len(scenarios_raw),
            "areas_labels": labels_raw["secondary_area_id"].nunique(),
            "areas_topology": topology_candidates["secondary_area_id"].nunique(),
            "duplicate_scenario_ids": int(labels_raw["scenario_id"].duplicated().sum()),
            "gnn_valid": bool_sum(labels_raw, "label_valid_for_gnn"),
            "pf_converged": bool_sum(labels_raw, "pf_converged"),
        }
        quick_counts
        '''
    ))

    cells.append(md("## 2. EDA and Data Quality"))
    cells.append(code(
        r'''
        critical_label_columns = [
            "scenario_id", "secondary_area_id", "primary_class", "scenario_family",
            "pf_converged", "label_valid_for_gnn", "production_proxy", "stress_training",
            "synthetic_stress", "synthetic_ev_session", "visual_hard", "density_hard",
            "topology_hard", "production_base_invalid", "v_min_pu", "max_line_loading_percent",
            "max_trafo_loading_percent", "stress_score", "critical_time_index", "pf_mode_used",
        ]
        missing_critical = [col for col in critical_label_columns if col not in labels_raw.columns]
        if missing_critical:
            raise RuntimeError(f"Missing critical label columns: {missing_critical}")

        label_dq = {
            "row_count": int(len(labels_raw)),
            "scenario_count": int(labels_raw["scenario_id"].nunique()),
            "duplicate_scenario_id_count": int(labels_raw["scenario_id"].duplicated().sum()),
            "area_count": int(labels_raw["secondary_area_id"].nunique()),
            "pf_converged_count": bool_sum(labels_raw, "pf_converged"),
            "gnn_valid_count": bool_sum(labels_raw, "label_valid_for_gnn"),
            "visual_hard_label_count": bool_sum(labels_raw, "visual_hard"),
            "density_hard_label_count": bool_sum(labels_raw, "density_hard"),
            "topology_hard_label_count": bool_sum(labels_raw, "topology_hard"),
            "production_base_invalid_label_count": bool_sum(labels_raw, "production_base_invalid"),
        }
        label_dq["pf_failure_count"] = label_dq["row_count"] - label_dq["pf_converged_count"]
        label_dq["not_gnn_valid_count"] = label_dq["row_count"] - label_dq["gnn_valid_count"]
        label_dq
        '''
    ))

    cells.append(code(
        r'''
        display(numeric_missingness(labels_raw[critical_label_columns + ["reason_if_not_valid", "pf_error"]]))

        class_distribution = labels_raw["primary_class"].value_counts(dropna=False).rename_axis("primary_class").reset_index(name="count")
        class_distribution["share"] = class_distribution["count"] / class_distribution["count"].sum()
        display(class_distribution)

        gnn_class_distribution = (
            labels_raw[labels_raw["label_valid_for_gnn"].fillna(False)]
            ["primary_class"].value_counts(dropna=False).rename_axis("primary_class").reset_index(name="count")
        )
        gnn_class_distribution["share"] = gnn_class_distribution["count"] / gnn_class_distribution["count"].sum()
        display(gnn_class_distribution)
        '''
    ))

    cells.append(code(
        r'''
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.countplot(data=labels_raw, x="primary_class", order=["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"], ax=axes[0])
        axes[0].set_title("All PF labels")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("labels")

        sns.countplot(
            data=labels_raw[labels_raw["label_valid_for_gnn"].fillna(False)],
            x="primary_class",
            order=CLASS_ORDER,
            ax=axes[1],
        )
        axes[1].set_title("GNN-valid labels only")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("labels")
        savefig("01_class_distribution.png")
        '''
    ))

    cells.append(code(
        r'''
        family_summary = (
            labels_raw.groupby("scenario_family")
            .agg(
                labels=("scenario_id", "count"),
                areas=("secondary_area_id", "nunique"),
                gnn_valid=("label_valid_for_gnn", lambda x: int(x.fillna(False).sum())),
                pf_converged=("pf_converged", lambda x: int(x.fillna(False).sum())),
                production_proxy=("production_proxy", "max"),
                stress_training=("stress_training", "max"),
                synthetic_stress=("synthetic_stress", "max"),
                synthetic_ev_session=("synthetic_ev_session", "max"),
            )
            .reset_index()
        )
        family_summary["gnn_valid_rate"] = family_summary["gnn_valid"] / family_summary["labels"]
        family_summary["pf_convergence_rate"] = family_summary["pf_converged"] / family_summary["labels"]
        display(family_summary.sort_values("scenario_family"))

        family_class = pd.crosstab(labels_raw["scenario_family"], labels_raw["primary_class"])
        display(family_class)

        plt.figure(figsize=(10, 5))
        sns.heatmap(family_class.reindex(columns=["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"], fill_value=0), annot=True, fmt="d", cmap="Blues")
        plt.title("Class distribution by scenario family")
        plt.ylabel("scenario family")
        plt.xlabel("PF class")
        savefig("02_family_class_heatmap.png")
        '''
    ))

    cells.append(code(
        r'''
        labels_for_ranges = labels_raw.copy()
        labels_for_ranges["label_valid_for_gnn"] = labels_for_ranges["label_valid_for_gnn"].fillna(False)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        sns.histplot(data=labels_for_ranges, x="v_min_pu", hue="label_valid_for_gnn", bins=60, multiple="stack", ax=axes[0])
        axes[0].axvline(0.95, color="red", linestyle="--", linewidth=1)
        axes[0].set_title("Minimum voltage")

        sns.histplot(data=labels_for_ranges, x="max_line_loading_percent", hue="label_valid_for_gnn", bins=60, multiple="stack", ax=axes[1])
        axes[1].axvline(100, color="red", linestyle="--", linewidth=1)
        axes[1].set_title("Max line loading")

        sns.histplot(data=labels_for_ranges, x="stress_score", hue="label_valid_for_gnn", bins=60, multiple="stack", ax=axes[2])
        axes[2].set_title("Stress score")
        savefig("03_pf_margin_distributions.png")
        '''
    ))

    cells.append(code(
        r'''
        qa_area = topology_qa.drop_duplicates(["secondary_area_id", "batch_suffix"]).copy()
        qa_counts = {
            "areas": int(qa_area["secondary_area_id"].nunique()),
            "visual_hard_areas": bool_sum(qa_area, "visual_hard"),
            "density_hard_areas": bool_sum(qa_area, "density_hard"),
            "topology_hard_areas": bool_sum(qa_area, "topology_hard"),
            "visual_warning_areas": bool_sum(qa_area, "visual_warning"),
        }
        display(qa_counts)

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        plot_specs = [
            ("service_terminal_count", "Service terminals per area"),
            ("uprn_count", "UPRN count per area"),
            ("root_degree", "Transformer/root degree"),
            ("terminal_depth_mean", "Mean terminal depth"),
            ("p95_service_lateral_length_m", "P95 service lateral length, m"),
            ("p95_backbone_segment_length_m", "P95 backbone segment length, m"),
        ]
        for ax, (col, title) in zip(axes.ravel(), plot_specs):
            if col in qa_area.columns:
                sns.histplot(data=qa_area, x=col, bins=50, ax=ax)
                ax.set_title(title)
            else:
                ax.set_visible(False)
        savefig("04_topology_qa_histograms.png")
        '''
    ))

    cells.append(code(
        r'''
        per_batch = (
            labels_raw.groupby("batch_suffix")
            .agg(
                labels=("scenario_id", "count"),
                areas=("secondary_area_id", "nunique"),
                gnn_valid=("label_valid_for_gnn", lambda x: int(x.fillna(False).sum())),
                pf_converged=("pf_converged", lambda x: int(x.fillna(False).sum())),
                violations=("primary_class", lambda x: int((x == "VIOLATION").sum())),
                infeasible=("primary_class", lambda x: int((x == "INFEASIBLE").sum())),
            )
            .reset_index()
        )
        per_batch["gnn_valid_rate"] = per_batch["gnn_valid"] / per_batch["labels"]
        per_batch["pf_failure_rate"] = 1.0 - per_batch["pf_converged"] / per_batch["labels"]
        display(per_batch)

        plt.figure(figsize=(12, 4))
        sns.lineplot(data=per_batch, x="batch_suffix", y="gnn_valid_rate", marker="o", label="GNN valid rate")
        sns.lineplot(data=per_batch, x="batch_suffix", y="pf_failure_rate", marker="o", label="PF failure rate")
        plt.xticks(rotation=60, ha="right")
        plt.title("Batch-level validity and PF failure rates")
        plt.xlabel("")
        plt.ylabel("rate")
        savefig("05_batch_validity_rates.png")
        '''
    ))

    cells.append(md(
        """
        ## 3. Cleaning Gates

        Cleaning here means respecting the data-generation gates. It does not
        mean removing hard cases just because they are difficult.

        Excluded from model training:

        - `INFEASIBLE` labels.
        - Nonconverged PF labels.
        - `visual_hard`, `density_hard`, or `topology_hard` labels.
        - Labels where `label_valid_for_gnn == False`.
        - Production base invalid cases.

        Retained:

        - Stress-training labels, including synthetic stress, when converged
          and gate-valid.
        - Public-EV production proxy labels.
        - NEAR and VIOLATION cases.
        """
    ))

    cells.append(code(
        r'''
        labels_enriched = labels_raw.merge(
            scenarios_raw[[
                "scenario_id", "base_multiplier", "ev_multiplier", "scenario_category",
                "profile_source", "base_profile_source", "ev_profile_source", "timesteps",
            ]].drop_duplicates("scenario_id"),
            on="scenario_id",
            how="left",
            suffixes=("", "_scenario"),
        )

        qa_cols = [
            "secondary_area_id", "service_terminal_count", "uprn_count", "building_count",
            "customers_per_terminal_p50", "customers_per_terminal_p95", "uprn_coverage_ratio",
            "building_fallback_ratio", "service_terminal_density_per_km2", "root_degree",
            "terminal_depth_mean", "terminal_depth_max", "p50_service_lateral_length_m",
            "p95_service_lateral_length_m", "max_service_lateral_length_m", "p95_backbone_segment_length_m",
            "chord_crossing_count", "road_alignment_score", "visual_warning", "batch_suffix",
        ]
        labels_enriched = labels_enriched.merge(
            topology_qa[[c for c in qa_cols if c in topology_qa.columns]].drop_duplicates(["secondary_area_id", "batch_suffix"]),
            on=["secondary_area_id", "batch_suffix"],
            how="left",
        )

        clean_mask = (
            labels_enriched["label_valid_for_gnn"].fillna(False).astype(bool)
            & labels_enriched["pf_converged"].fillna(False).astype(bool)
            & labels_enriched["primary_class"].isin(CLASS_ORDER)
            & ~labels_enriched["visual_hard"].fillna(False).astype(bool)
            & ~labels_enriched["density_hard"].fillna(False).astype(bool)
            & ~labels_enriched["topology_hard"].fillna(False).astype(bool)
            & ~labels_enriched["production_base_invalid"].fillna(False).astype(bool)
        )
        labels_clean = labels_enriched[clean_mask].copy().reset_index(drop=True)
        labels_rejected = labels_enriched[~clean_mask].copy().reset_index(drop=True)
        labels_clean["graph_id"] = labels_clean["scenario_id"].astype(str)
        labels_clean["class_idx"] = labels_clean["primary_class"].map(CLASS_TO_INDEX).astype(int)
        labels_clean["sigma_max"] = labels_clean[["max_line_loading_percent", "max_trafo_loading_percent"]].max(axis=1)
        labels_clean["voltage_drop_severity"] = (0.95 - pd.to_numeric(labels_clean["v_min_pu"], errors="coerce")).clip(lower=0.0)

        clean_summary = {
            "raw_labels": int(len(labels_enriched)),
            "clean_labels": int(len(labels_clean)),
            "rejected_labels": int(len(labels_rejected)),
            "clean_area_count": int(labels_clean["secondary_area_id"].nunique()),
            "clean_class_distribution": labels_clean["primary_class"].value_counts().to_dict(),
            "rejected_reason_distribution": labels_rejected["reason_if_not_valid"].replace("", "not_encoded_or_multiple").value_counts(dropna=False).head(20).to_dict(),
        }
        clean_summary
        '''
    ))

    cells.append(code(
        r'''
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.countplot(data=labels_clean, x="primary_class", order=CLASS_ORDER, ax=axes[0])
        axes[0].set_title("Clean modelling labels")
        axes[0].set_xlabel("")

        family_clean_class = pd.crosstab(labels_clean["scenario_family"], labels_clean["primary_class"])
        sns.heatmap(family_clean_class.reindex(columns=CLASS_ORDER, fill_value=0), annot=True, fmt="d", cmap="Greens", ax=axes[1])
        axes[1].set_title("Clean labels by family")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("")
        savefig("06_clean_label_distribution.png")
        '''
    ))

    cells.append(md("## 4. Split and Leakage Audit"))
    cells.append(code(
        r'''
        def make_area_portfolio(labels: pd.DataFrame) -> pd.DataFrame:
            area = labels.groupby("secondary_area_id").agg(
                labels=("graph_id", "count"),
                safe=("primary_class", lambda x: int((x == "SAFE").sum())),
                near=("primary_class", lambda x: int((x == "NEAR").sum())),
                violation=("primary_class", lambda x: int((x == "VIOLATION").sum())),
                production_proxy=("production_proxy", lambda x: int(x.fillna(False).sum())),
                stress_training=("stress_training", lambda x: int(x.fillna(False).sum())),
                service_terminal_count=("service_terminal_count", "max"),
                root_degree=("root_degree", "max"),
            ).reset_index()
            area["worst_class"] = np.where(area["violation"] > 0, "VIOLATION", np.where(area["near"] > 0, "NEAR", "SAFE"))
            area["topology_size_bin"] = pd.qcut(area["service_terminal_count"].rank(method="first"), q=4, labels=False, duplicates="drop").astype(str)
            area["strata"] = area["worst_class"] + "_q" + area["topology_size_bin"]
            return area


        def assign_area_splits(labels: pd.DataFrame, ratios: dict[str, float], seed: int) -> pd.DataFrame:
            area = make_area_portfolio(labels)
            strata = area["strata"].to_numpy()

            def split_indices(indices: np.ndarray, holdout_size: float, local_seed: int) -> tuple[np.ndarray, np.ndarray]:
                sub_strata = strata[indices]
                counts = pd.Series(sub_strata).value_counts()
                can_stratify = (counts.min() >= 2) and (len(counts) > 1)
                if can_stratify:
                    splitter = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=local_seed)
                    train_idx, test_idx = next(splitter.split(indices, sub_strata))
                    return indices[train_idx], indices[test_idx]
                rng = np.random.default_rng(local_seed)
                shuffled = indices.copy()
                rng.shuffle(shuffled)
                n_test = int(round(len(indices) * holdout_size))
                return shuffled[n_test:], shuffled[:n_test]

            all_idx = np.arange(len(area))
            train_idx, temp_idx = split_indices(all_idx, 1.0 - ratios["train"], seed)
            temp_ratio_total = ratios["validation"] + ratios["calibration"] + ratios["test"]
            validation_fraction = ratios["validation"] / temp_ratio_total
            calibration_fraction = ratios["calibration"] / (ratios["calibration"] + ratios["test"])
            remaining_idx, validation_idx = split_indices(temp_idx, validation_fraction, seed + 1)
            test_idx, calibration_idx = split_indices(remaining_idx, calibration_fraction, seed + 2)

            area["split"] = "unassigned"
            area.loc[train_idx, "split"] = "train"
            area.loc[validation_idx, "split"] = "validation"
            area.loc[calibration_idx, "split"] = "calibration"
            area.loc[test_idx, "split"] = "test"
            return area

        area_splits = assign_area_splits(labels_clean, SPLIT_RATIOS, RANDOM_SEED)
        labels_clean = labels_clean.merge(area_splits[["secondary_area_id", "split"]], on="secondary_area_id", how="left")

        if MAX_AREAS_FOR_DEV is not None:
            kept_areas = area_splits.query("split == 'train'").head(MAX_AREAS_FOR_DEV)["secondary_area_id"].tolist()
            kept_areas += area_splits.query("split != 'train'").head(max(1, MAX_AREAS_FOR_DEV // 5))["secondary_area_id"].tolist()
            labels_clean = labels_clean[labels_clean["secondary_area_id"].isin(set(kept_areas))].copy()

        if MAX_GRAPHS_FOR_DEV is not None:
            labels_clean = labels_clean.sample(n=min(MAX_GRAPHS_FOR_DEV, len(labels_clean)), random_state=RANDOM_SEED).copy()

        split_counts = labels_clean.groupby("split").agg(graphs=("graph_id", "count"), areas=("secondary_area_id", "nunique")).reset_index()
        class_by_split = pd.crosstab(labels_clean["split"], labels_clean["primary_class"]).reindex(columns=CLASS_ORDER, fill_value=0)
        area_split_leakage = labels_clean.groupby("secondary_area_id")["split"].nunique().max()

        print("Max split count per area:", area_split_leakage)
        display(split_counts)
        display(class_by_split)
        assert area_split_leakage == 1, "Area leakage detected."
        '''
    ))

    cells.append(code(
        r'''
        plt.figure(figsize=(8, 4))
        class_by_split.plot(kind="bar", stacked=True, ax=plt.gca())
        plt.title("Clean class distribution by split")
        plt.xlabel("split")
        plt.ylabel("graphs")
        plt.xticks(rotation=0)
        savefig("07_class_by_split.png")
        '''
    ))

    cells.append(md(
        """
        ## 5. Graph Dataset Export

        This exports a reusable snapshot:

        - `graphs.parquet`: one row per clean scenario graph.
        - `nodes.parquet`: one row per graph-node at the critical PF timestep.
        - `edges.parquet`: one row per graph-edge.
        - `labels.parquet`: one row per graph target.
        - `splits.parquet`: graph and area split assignment.
        - `feature_schema.json`, `label_schema.json`, `feature_stats.json`,
          `leakage_audit.json`, `dataset_readiness_report.json/md`.

        Node injection features are taken at each label's `critical_time_index`.
        This is therefore a static graph snapshot dataset. It does not train
        over the full 48-step sequence. A temporal GNN must preserve the
        ordered time axis and build sequence targets for node voltage, edge
        loading, and graph-level PF/OPF quantities.
        """
    ))

    cells.append(code(
        r'''
        NODE_STATIC_NUMERIC = [
            "vn_kv", "x", "y", "p_base_kw", "q_base_kvar", "p_ev_capacity_kw",
            "customer_count_proxy", "uprn_count_proxy", "building_count_proxy",
            "road_snap_distance_m", "cluster_radius_m", "degree",
        ]
        NODE_SCENARIO_NUMERIC = [
            "base_p_kw", "base_q_kvar", "ev_p_kw", "ev_q_kvar", "total_p_kw", "total_q_kvar",
            "load_fraction_of_area_base", "ev_fraction_of_area_base",
        ]
        NODE_BOOL_FEATURES = [
            "is_transformer", "is_backbone", "is_branch", "is_service_terminal", "is_public_ev", "synthetic_ev_flag",
        ]
        EDGE_NUMERIC_FEATURES = [
            "length_m", "length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka",
            "z_ohm_est", "admittance_est", "downstream_service_terminal_count", "downstream_customer_count",
            "downstream_base_kw", "estimated_current_a", "planning_current_a",
        ]
        EDGE_BOOL_FEATURES = [
            "is_transformer_link", "is_backbone_edge", "is_branch_edge", "is_service_lateral", "is_public_ev_lateral", "is_feeder_source_link_flag",
        ]
        GRAPH_NUMERIC_FEATURES = [
            "base_multiplier", "ev_multiplier", "admd_kw_per_customer", "service_terminal_count",
            "uprn_count", "building_count", "root_degree", "terminal_depth_mean", "p95_service_lateral_length_m",
            "graph_total_base_p_kw", "graph_total_ev_p_kw", "graph_total_p_kw",
        ]
        GRAPH_CATEGORICAL_FEATURES = ["scenario_family", "admd_mode", "pf_mode_used", "scenario_category"]
        TARGET_COLUMNS = ["class_idx", "primary_class", "v_min_pu", "v_max_pu", "max_line_loading_percent", "max_trafo_loading_percent", "sigma_max", "stress_score"]
        '''
    ))

    cells.append(code(
        r'''
        def load_topology_for_suffix(suffix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
            topology_dir = TOPOLOGY_ROOT / f"snapshot={ACTIVE_CHAIN_PREFIX}_{suffix}"
            nodes = pd.read_parquet(topology_dir / "electrical_nodes.parquet")
            edges = pd.read_parquet(topology_dir / "electrical_edges.parquet")
            nodes["batch_suffix"] = suffix
            edges["batch_suffix"] = suffix
            return nodes, edges


        def prepare_nodes(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
            nodes = nodes.copy()
            degree_counts = pd.concat([
                edges[["from_node_id"]].rename(columns={"from_node_id": "electrical_node_id"}),
                edges[["to_node_id"]].rename(columns={"to_node_id": "electrical_node_id"}),
            ], ignore_index=True).value_counts("electrical_node_id").rename("degree").reset_index()
            nodes = nodes.merge(degree_counts, on="electrical_node_id", how="left")
            nodes["degree"] = nodes["degree"].fillna(0).astype(float)
            node_type = nodes.get("node_type", pd.Series("", index=nodes.index)).fillna("").astype(str).str.lower()
            bus_role = nodes.get("bus_role", pd.Series("", index=nodes.index)).fillna("").astype(str).str.lower()
            nodes["is_transformer"] = bus_role.str.contains("transformer") | node_type.str.contains("transformer")
            nodes["is_backbone"] = node_type.str.contains("backbone") | bus_role.str.contains("backbone")
            nodes["is_branch"] = node_type.str.contains("branch") | bus_role.str.contains("branch")
            nodes["is_service_terminal"] = node_type.str.contains("service") | nodes["electrical_node_id"].astype(str).str.contains("service_terminal")
            nodes["is_public_ev"] = nodes.get("station_id", pd.Series(None, index=nodes.index)).notna() | node_type.str.contains("ev")
            nodes["synthetic_ev_flag"] = coerce_bool(nodes.get("synthetic_ev", pd.Series(False, index=nodes.index)))
            return nodes


        def prepare_edges(edges: pd.DataFrame) -> pd.DataFrame:
            edges = edges.copy()
            edges["z_ohm_est"] = safe_zohm(edges["length_km"], edges["r_ohm_per_km"], edges["x_ohm_per_km"])
            edges["admittance_est"] = 1.0 / edges["z_ohm_est"].replace(0, np.nan)
            edges["admittance_est"] = edges["admittance_est"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            edge_type = edges.get("edge_type", pd.Series("", index=edges.index)).fillna("").astype(str).str.lower()
            edges["is_transformer_link"] = edge_type.str.contains("transformer")
            edges["is_backbone_edge"] = edge_type.str.contains("backbone")
            edges["is_branch_edge"] = edge_type.str.contains("branch")
            edges["is_service_lateral"] = edge_type.str.contains("service_lateral")
            edges["is_public_ev_lateral"] = edge_type.str.contains("public_ev")
            edges["is_feeder_source_link_flag"] = coerce_bool(edges.get("is_feeder_source_link", pd.Series(False, index=edges.index)))
            return edges


        def critical_injections_for_batch(suffix: str, clean_labels_batch: pd.DataFrame) -> pd.DataFrame:
            scenario_dir = SCENARIO_ROOT / f"snapshot={ACTIVE_CHAIN_PREFIX}_scenarios_{suffix}"
            injections = pd.read_parquet(scenario_dir / "injection_timeseries.parquet")
            keep = clean_labels_batch[["scenario_id", "critical_time_index"]].drop_duplicates()
            merged = injections.merge(keep, on="scenario_id", how="inner")
            merged = merged[merged["time_index"].astype(int) == merged["critical_time_index"].astype(int)].copy()
            merged["is_ev_injection"] = merged["injection_type"].fillna("").astype(str).str.lower().str.contains("ev")
            group_cols = ["scenario_id", "secondary_area_id", "electrical_node_id"]
            base = (
                merged[~merged["is_ev_injection"]]
                .groupby(group_cols, as_index=False)
                .agg(base_p_kw=("p_kw", "sum"), base_q_kvar=("q_kvar", "sum"))
            )
            ev = (
                merged[merged["is_ev_injection"]]
                .groupby(group_cols, as_index=False)
                .agg(ev_p_kw=("p_kw", "sum"), ev_q_kvar=("q_kvar", "sum"))
            )
            out = base.merge(ev, on=group_cols, how="outer")
            for col in ["base_p_kw", "base_q_kvar", "ev_p_kw", "ev_q_kvar"]:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
            out["total_p_kw"] = out["base_p_kw"] + out["ev_p_kw"]
            out["total_q_kvar"] = out["base_q_kvar"] + out["ev_q_kvar"]
            return out.rename(columns={"scenario_id": "graph_id", "electrical_node_id": "node_id"})
        '''
    ))

    cells.append(code(
        r'''
        def compute_feature_stats(graphs: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame, train_graphs: set[str]) -> dict:
            stats = {"generated_at_utc": utc_now(), "policy": "fit on train split only; p01/p99 supplied for optional clipping"}

            def frame_stats(frame: pd.DataFrame, cols: list[str], graph_filter: bool = True) -> dict:
                work = frame[frame["graph_id"].isin(train_graphs)].copy() if graph_filter and "graph_id" in frame.columns else frame.copy()
                out = {}
                for col in cols:
                    if col not in work.columns:
                        continue
                    s = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                    out[col] = {
                        "mean": float(s.mean()) if s.notna().any() else 0.0,
                        "std": float(s.std(ddof=0)) if s.notna().any() else 1.0,
                        "median": float(s.median()) if s.notna().any() else 0.0,
                        "p01": float(s.quantile(0.01)) if s.notna().any() else 0.0,
                        "p99": float(s.quantile(0.99)) if s.notna().any() else 0.0,
                        "missing_rate": float(s.isna().mean()),
                    }
                    if not np.isfinite(out[col]["std"]) or out[col]["std"] == 0.0:
                        out[col]["std"] = 1.0
                return out

            stats["graph_numeric"] = frame_stats(graphs, GRAPH_NUMERIC_FEATURES)
            stats["node_numeric"] = frame_stats(nodes, NODE_STATIC_NUMERIC + NODE_SCENARIO_NUMERIC)
            stats["edge_numeric"] = frame_stats(edges, EDGE_NUMERIC_FEATURES)
            return stats


        def build_leakage_audit(graphs: pd.DataFrame, labels: pd.DataFrame, splits: pd.DataFrame) -> dict:
            split_per_area = splits.groupby("secondary_area_id")["split"].nunique()
            graph_ids = set(graphs["graph_id"].astype(str))
            label_graph_ids = set(labels["graph_id"].astype(str))
            split_graph_ids = set(splits["graph_id"].astype(str))
            checks = {
                "no_secondary_area_split_leakage": bool(split_per_area.max() == 1),
                "graphs_match_labels": graph_ids == label_graph_ids,
                "graphs_match_splits": graph_ids == split_graph_ids,
                "no_duplicate_graph_ids": bool(graphs["graph_id"].duplicated().sum() == 0),
                "only_gnn_classes": set(labels["primary_class"].unique()).issubset(set(CLASS_ORDER)),
            }
            return {
                "generated_at_utc": utc_now(),
                "checks": checks,
                "passed": bool(all(checks.values())),
                "split_area_counts": splits.groupby("split")["secondary_area_id"].nunique().to_dict(),
                "split_graph_counts": splits["split"].value_counts().to_dict(),
            }


        def format_readiness_markdown(readiness: dict, leakage_audit: dict) -> str:
            lines = [
                "# Local1000 GNN Dataset Readiness Report",
                "",
                f"Generated: {readiness['generated_at_utc']}",
                f"Verdict: {readiness['final_verdict']}",
                "",
                "## Counts",
                f"- Graphs: {readiness['graph_count']}",
                f"- Areas: {readiness['area_count']}",
                f"- Node rows: {readiness['node_rows']}",
                f"- Edge rows: {readiness['edge_rows']}",
                f"- Label rows: {readiness['label_rows']}",
                "",
                "## Class Distribution",
            ]
            for key, value in readiness["class_distribution"].items():
                lines.append(f"- {key}: {value}")
            lines.extend(["", "## Leakage Checks"])
            for key, value in leakage_audit["checks"].items():
                lines.append(f"- {key}: {value}")
            return "\n".join(lines) + "\n"
        '''
    ))

    cells.append(code(
        r'''
        def export_graph_dataset(clean_labels: pd.DataFrame, force: bool = False) -> dict:
            required_outputs = [
                "graphs.parquet", "nodes.parquet", "edges.parquet", "labels.parquet",
                "splits.parquet", "feature_schema.json", "feature_stats.json", "leakage_audit.json",
            ]
            if not force and all((DATASET_ROOT / name).exists() for name in required_outputs):
                print("Dataset already exists; set FORCE_REBUILD_DATASET=True to rebuild.")
                return read_json(DATASET_ROOT / "dataset_readiness_report.json")

            for name in required_outputs + ["label_schema.json", "dataset_readiness_report.json", "dataset_readiness_report.md"]:
                path = DATASET_ROOT / name
                if path.exists():
                    path.unlink()

            graph_parts, node_parts, edge_parts, label_parts, split_parts = [], [], [], [], []

            for suffix, labels_batch in clean_labels.groupby("batch_suffix", sort=True):
                print(f"Exporting {suffix}: {len(labels_batch)} clean graphs")
                topo_nodes, topo_edges = load_topology_for_suffix(suffix)
                topo_nodes = prepare_nodes(topo_nodes, topo_edges)
                topo_edges = prepare_edges(topo_edges)
                critical_inj = critical_injections_for_batch(suffix, labels_batch)
                labels_batch = labels_batch.copy()
                labels_batch["graph_id"] = labels_batch["scenario_id"].astype(str)

                nodes_by_area = {area: frame.copy() for area, frame in topo_nodes.groupby("secondary_area_id")}
                edges_by_area = {area: frame.copy() for area, frame in topo_edges.groupby("secondary_area_id")}
                injections_by_graph = {gid: frame.copy() for gid, frame in critical_inj.groupby("graph_id")}

                for label in labels_batch.itertuples(index=False):
                    graph_id = str(label.graph_id)
                    area_id = str(label.secondary_area_id)
                    nodes = nodes_by_area[area_id].copy().rename(columns={"electrical_node_id": "node_id"})
                    edges = edges_by_area[area_id].copy().rename(columns={"electrical_edge_id": "edge_id"})
                    inj = injections_by_graph.get(graph_id, pd.DataFrame(columns=["graph_id", "node_id", "base_p_kw", "base_q_kvar", "ev_p_kw", "ev_q_kvar", "total_p_kw", "total_q_kvar"]))

                    nodes.insert(0, "graph_id", graph_id)
                    nodes = nodes.merge(inj.drop(columns=["secondary_area_id"], errors="ignore"), on=["graph_id", "node_id"], how="left")
                    for col in NODE_SCENARIO_NUMERIC:
                        if col not in nodes.columns:
                            nodes[col] = 0.0
                    for col in ["base_p_kw", "base_q_kvar", "ev_p_kw", "ev_q_kvar", "total_p_kw", "total_q_kvar"]:
                        nodes[col] = pd.to_numeric(nodes[col], errors="coerce").fillna(0.0)
                    area_base = float(getattr(label, "area_base_kw", np.nan)) if hasattr(label, "area_base_kw") else np.nan
                    if not np.isfinite(area_base) or area_base <= 0:
                        area_base = float(nodes["p_base_kw"].sum()) if "p_base_kw" in nodes.columns else 0.0
                    denom = max(area_base, 1e-6)
                    nodes["load_fraction_of_area_base"] = nodes["base_p_kw"] / denom
                    nodes["ev_fraction_of_area_base"] = nodes["ev_p_kw"] / denom
                    nodes["split"] = label.split
                    nodes["primary_class"] = label.primary_class
                    node_parts.append(nodes[["graph_id", "secondary_area_id", "node_id", "split", "primary_class", "bus_role", "node_type"] + NODE_STATIC_NUMERIC + NODE_SCENARIO_NUMERIC + NODE_BOOL_FEATURES].copy())

                    edges.insert(0, "graph_id", graph_id)
                    edges["split"] = label.split
                    edge_keep = ["graph_id", "secondary_area_id", "edge_id", "from_node_id", "to_node_id", "split", "edge_type", "element_type"] + EDGE_NUMERIC_FEATURES + EDGE_BOOL_FEATURES
                    for col in edge_keep:
                        if col not in edges.columns:
                            edges[col] = 0.0 if col in EDGE_NUMERIC_FEATURES else False
                    edge_parts.append(edges[edge_keep].copy())

                    graph_total_base = float(nodes["base_p_kw"].sum())
                    graph_total_ev = float(nodes["ev_p_kw"].sum())
                    graph_parts.append({
                        "graph_id": graph_id,
                        "secondary_area_id": area_id,
                        "batch_suffix": suffix,
                        "split": label.split,
                        "scenario_family": label.scenario_family,
                        "admd_mode": label.admd_mode,
                        "pf_mode_used": label.pf_mode_used,
                        "scenario_category": getattr(label, "scenario_category", None),
                        "production_proxy": bool(label.production_proxy),
                        "stress_training": bool(label.stress_training),
                        "synthetic_stress": bool(label.synthetic_stress),
                        "synthetic_ev_session": bool(label.synthetic_ev_session),
                        "base_multiplier": float(getattr(label, "base_multiplier", np.nan)),
                        "ev_multiplier": float(getattr(label, "ev_multiplier", np.nan)),
                        "admd_kw_per_customer": float(label.admd_kw_per_customer),
                        "service_terminal_count": float(getattr(label, "service_terminal_count", np.nan)),
                        "uprn_count": float(getattr(label, "uprn_count", np.nan)),
                        "building_count": float(getattr(label, "building_count", np.nan)),
                        "root_degree": float(getattr(label, "root_degree", np.nan)),
                        "terminal_depth_mean": float(getattr(label, "terminal_depth_mean", np.nan)),
                        "p95_service_lateral_length_m": float(getattr(label, "p95_service_lateral_length_m", np.nan)),
                        "node_count": int(len(nodes)),
                        "edge_count": int(len(edges)),
                        "graph_total_base_p_kw": graph_total_base,
                        "graph_total_ev_p_kw": graph_total_ev,
                        "graph_total_p_kw": graph_total_base + graph_total_ev,
                    })

                    label_parts.append({
                        "graph_id": graph_id,
                        "secondary_area_id": area_id,
                        "split": label.split,
                        "primary_class": label.primary_class,
                        "class_idx": int(label.class_idx),
                        "v_min_pu": float(label.v_min_pu),
                        "v_max_pu": float(label.v_max_pu),
                        "max_line_loading_percent": float(label.max_line_loading_percent),
                        "max_trafo_loading_percent": float(label.max_trafo_loading_percent),
                        "sigma_max": float(label.sigma_max),
                        "stress_score": float(label.stress_score),
                        "scenario_family": label.scenario_family,
                        "production_proxy": bool(label.production_proxy),
                        "stress_training": bool(label.stress_training),
                        "synthetic_stress": bool(label.synthetic_stress),
                        "synthetic_ev_session": bool(label.synthetic_ev_session),
                        "critical_time_index": int(label.critical_time_index),
                        "label_valid_for_gnn": bool(label.label_valid_for_gnn),
                    })
                    split_parts.append({"graph_id": graph_id, "secondary_area_id": area_id, "split": label.split})

            graphs = pd.DataFrame(graph_parts)
            nodes = pd.concat(node_parts, ignore_index=True)
            edges = pd.concat(edge_parts, ignore_index=True)
            labels = pd.DataFrame(label_parts)
            splits = pd.DataFrame(split_parts).drop_duplicates("graph_id")

            for frame, numeric_cols in [(nodes, NODE_STATIC_NUMERIC + NODE_SCENARIO_NUMERIC), (edges, EDGE_NUMERIC_FEATURES), (graphs, GRAPH_NUMERIC_FEATURES)]:
                for col in numeric_cols:
                    if col in frame.columns:
                        frame[col] = pd.to_numeric(frame[col], errors="coerce")

            graphs.to_parquet(DATASET_ROOT / "graphs.parquet", index=False)
            nodes.to_parquet(DATASET_ROOT / "nodes.parquet", index=False)
            edges.to_parquet(DATASET_ROOT / "edges.parquet", index=False)
            labels.to_parquet(DATASET_ROOT / "labels.parquet", index=False)
            splits.to_parquet(DATASET_ROOT / "splits.parquet", index=False)

            feature_schema = {
                "graph_numeric_features": GRAPH_NUMERIC_FEATURES,
                "graph_categorical_features": GRAPH_CATEGORICAL_FEATURES,
                "node_static_numeric_features": NODE_STATIC_NUMERIC,
                "node_scenario_numeric_features": NODE_SCENARIO_NUMERIC,
                "node_bool_features": NODE_BOOL_FEATURES,
                "edge_numeric_features": EDGE_NUMERIC_FEATURES,
                "edge_bool_features": EDGE_BOOL_FEATURES,
                "split_group_column": SPLIT_GROUP_COLUMN,
                "critical_timestep_policy": "node injections are sampled at each label critical_time_index",
            }
            label_schema = {"class_order": CLASS_ORDER, "target_columns": TARGET_COLUMNS}

            train_graphs = set(splits.loc[splits["split"] == "train", "graph_id"])
            feature_stats = compute_feature_stats(graphs, nodes, edges, train_graphs)
            leakage_audit = build_leakage_audit(graphs, labels, splits)
            readiness = {
                "generated_at_utc": utc_now(),
                "dataset_root": str(DATASET_ROOT),
                "source_chain": "pylovo_backbone_uprn_simbench_fix1_sleep1000_local1000",
                "graph_count": int(len(graphs)),
                "node_rows": int(len(nodes)),
                "edge_rows": int(len(edges)),
                "label_rows": int(len(labels)),
                "area_count": int(graphs["secondary_area_id"].nunique()),
                "class_distribution": labels["primary_class"].value_counts().to_dict(),
                "split_counts": splits["split"].value_counts().to_dict(),
                "leakage_passed": bool(leakage_audit["passed"]),
                "final_verdict": "LOCAL1000_GNN_DATASET_EXPORT_PASS" if leakage_audit["passed"] else "LOCAL1000_GNN_DATASET_EXPORT_BLOCKED_LEAKAGE",
            }

            write_json(DATASET_ROOT / "feature_schema.json", feature_schema)
            write_json(DATASET_ROOT / "label_schema.json", label_schema)
            write_json(DATASET_ROOT / "feature_stats.json", feature_stats)
            write_json(DATASET_ROOT / "leakage_audit.json", leakage_audit)
            write_json(DATASET_ROOT / "dataset_readiness_report.json", readiness)
            (DATASET_ROOT / "dataset_readiness_report.md").write_text(format_readiness_markdown(readiness, leakage_audit), encoding="utf-8")
            return readiness

        if RUN_DATASET_EXPORT:
            readiness = export_graph_dataset(labels_clean, force=FORCE_REBUILD_DATASET)
            display(readiness)
        else:
            readiness = read_json(DATASET_ROOT / "dataset_readiness_report.json")
            display(readiness)
        '''
    ))

    cells.append(code(
        r'''
        graphs = pd.read_parquet(DATASET_ROOT / "graphs.parquet")
        nodes = pd.read_parquet(DATASET_ROOT / "nodes.parquet")
        edges = pd.read_parquet(DATASET_ROOT / "edges.parquet")
        labels = pd.read_parquet(DATASET_ROOT / "labels.parquet")
        splits = pd.read_parquet(DATASET_ROOT / "splits.parquet")
        feature_schema = read_json(DATASET_ROOT / "feature_schema.json")
        feature_stats = read_json(DATASET_ROOT / "feature_stats.json")
        leakage_audit = read_json(DATASET_ROOT / "leakage_audit.json")

        print("graphs", graphs.shape)
        print("nodes", nodes.shape)
        print("edges", edges.shape)
        print("labels", labels.shape)
        print("leakage passed", leakage_audit["passed"])
        assert leakage_audit["passed"], leakage_audit
        '''
    ))

    cells.append(md("## 6. Classical and Graph-Pooled Baselines"))
    cells.append(code(
        r'''
        def build_graph_level_frame(graphs: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
            graph_features = graphs.merge(labels[[
                "graph_id", "primary_class", "class_idx", "v_min_pu",
                "max_line_loading_percent", "max_trafo_loading_percent", "sigma_max", "stress_score",
            ]], on="graph_id", how="inner")
            graph_features["is_production_proxy"] = graph_features["production_proxy"].astype(bool).astype(int)
            graph_features["is_stress_training"] = graph_features["stress_training"].astype(bool).astype(int)
            graph_features["is_synthetic_stress"] = graph_features["synthetic_stress"].astype(bool).astype(int)
            graph_features["is_synthetic_ev_session"] = graph_features["synthetic_ev_session"].astype(bool).astype(int)
            return graph_features

        model_frame = build_graph_level_frame(graphs, labels)
        TABULAR_NUMERIC = [c for c in GRAPH_NUMERIC_FEATURES + ["node_count", "edge_count", "is_production_proxy", "is_stress_training", "is_synthetic_stress", "is_synthetic_ev_session"] if c in model_frame.columns]
        TABULAR_CATEGORICAL = [c for c in GRAPH_CATEGORICAL_FEATURES if c in model_frame.columns]

        train_df = model_frame[model_frame["split"] == "train"].copy()
        validation_df = model_frame[model_frame["split"] == "validation"].copy()
        test_df = model_frame[model_frame["split"] == "test"].copy()

        preprocess = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), TABULAR_NUMERIC),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), TABULAR_CATEGORICAL),
            ],
            remainder="drop",
        )

        X_train = train_df[TABULAR_NUMERIC + TABULAR_CATEGORICAL]
        y_train = train_df["class_idx"].to_numpy()
        X_val = validation_df[TABULAR_NUMERIC + TABULAR_CATEGORICAL]
        y_val = validation_df["class_idx"].to_numpy()
        X_test = test_df[TABULAR_NUMERIC + TABULAR_CATEGORICAL]
        y_test = test_df["class_idx"].to_numpy()

        print("Tabular numeric features:", TABULAR_NUMERIC)
        print("Tabular categorical features:", TABULAR_CATEGORICAL)
        print("Train/validation/test:", len(train_df), len(validation_df), len(test_df))
        '''
    ))

    cells.append(code(
        r'''
        baseline_rows = []
        fitted_baselines = {}

        if RUN_TABULAR_BASELINES:
            baseline_models = {
                "dummy_prior": DummyClassifier(strategy="prior"),
                "balanced_logistic": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED),
                "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, random_state=RANDOM_SEED),
                "random_forest": RandomForestClassifier(n_estimators=TABULAR_RANDOM_FOREST_TREES, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_SEED),
                "graph_pooled_mlp": MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=MLP_MAX_ITER, random_state=RANDOM_SEED, early_stopping=True),
            }
            for name, estimator in baseline_models.items():
                print(f"Training {name}")
                pipe = Pipeline([("preprocess", preprocess), ("model", estimator)])
                pipe.fit(X_train, y_train)
                pred_val = pipe.predict(X_val)
                pred_test = pipe.predict(X_test)
                row = classifier_metrics(y_test, pred_test, name)
                row.update({"validation_macro_f1": float(f1_score(y_val, pred_val, average="macro", zero_division=0))})
                baseline_rows.append(row)
                fitted_baselines[name] = pipe

            baseline_metrics = pd.DataFrame(baseline_rows).sort_values(["false_safe_rate", "macro_f1"], ascending=[True, False])
            baseline_metrics.to_csv(RUN_ROOT / "tabular_baseline_metrics.csv", index=False)
            display(baseline_metrics)
        else:
            baseline_metrics = pd.DataFrame()
            print("RUN_TABULAR_BASELINES is False")
        '''
    ))

    cells.append(code(
        r'''
        if RUN_TABULAR_BASELINES and len(baseline_metrics):
            best_name = baseline_metrics.iloc[0]["model"]
            best_model = fitted_baselines[best_name]
            test_pred = best_model.predict(X_test)
            cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
            plt.title(f"Test confusion matrix: {best_name}")
            plt.xlabel("predicted")
            plt.ylabel("true")
            savefig("08_best_tabular_confusion_matrix.png")
            print(classification_report(y_test, test_pred, target_names=CLASS_ORDER, zero_division=0))
        '''
    ))

    cells.append(md("## 7. GNN Dataset Loader"))
    cells.append(code(
        r'''
        def normalize_frame(frame: pd.DataFrame, columns: list[str], stats_group: dict) -> np.ndarray:
            values = []
            for col in columns:
                if col not in frame.columns:
                    values.append(np.zeros(len(frame), dtype=np.float32))
                    continue
                s = pd.to_numeric(frame[col], errors="coerce")
                stat = stats_group.get(col, {"median": 0.0, "mean": 0.0, "std": 1.0, "p01": -np.inf, "p99": np.inf})
                s = s.replace([np.inf, -np.inf], np.nan).fillna(stat.get("median", 0.0))
                p01, p99 = stat.get("p01", -np.inf), stat.get("p99", np.inf)
                if np.isfinite(p01) and np.isfinite(p99) and p01 < p99:
                    s = s.clip(lower=p01, upper=p99)
                values.append(((s - stat.get("mean", 0.0)) / max(stat.get("std", 1.0), 1e-6)).to_numpy(dtype=np.float32))
            return np.vstack(values).T if values else np.zeros((len(frame), 0), dtype=np.float32)


        def bool_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
            values = []
            for col in columns:
                if col in frame.columns:
                    values.append(frame[col].fillna(False).astype(bool).astype(np.float32).to_numpy())
                else:
                    values.append(np.zeros(len(frame), dtype=np.float32))
            return np.vstack(values).T if values else np.zeros((len(frame), 0), dtype=np.float32)


        if RUN_GNN_BASELINES or RUN_CIRCUIT_GNN:
            ensure_torch()


        @dataclass
        class GraphSample:
            graph_id: str
            secondary_area_id: str
            split: str
            x: object
            edge_index: object
            edge_attr: object
            y_class: int
            y_reg: object


        class Local1000GraphDataset(Dataset):
            def __init__(self, graphs: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame, labels: pd.DataFrame, split: str, feature_stats: dict):
                if torch is None:
                    raise RuntimeError("PyTorch is required for the GNN dataset.")
                split_graphs = graphs.loc[graphs["split"] == split, ["graph_id", "secondary_area_id", "split"]].copy()
                self.graph_rows = split_graphs.reset_index(drop=True)
                self.nodes_by_graph = {gid: frame.copy() for gid, frame in nodes[nodes["graph_id"].isin(split_graphs["graph_id"])].groupby("graph_id")}
                self.edges_by_graph = {gid: frame.copy() for gid, frame in edges[edges["graph_id"].isin(split_graphs["graph_id"])].groupby("graph_id")}
                self.labels_by_graph = labels.set_index("graph_id").to_dict(orient="index")
                self.feature_stats = feature_stats
                self.node_numeric = NODE_STATIC_NUMERIC + NODE_SCENARIO_NUMERIC
                self.node_bool = NODE_BOOL_FEATURES
                self.edge_numeric = EDGE_NUMERIC_FEATURES
                self.edge_bool = EDGE_BOOL_FEATURES

            def __len__(self) -> int:
                return len(self.graph_rows)

            def __getitem__(self, idx: int) -> GraphSample:
                row = self.graph_rows.iloc[idx]
                graph_id = str(row.graph_id)
                node_df = self.nodes_by_graph[graph_id].copy().reset_index(drop=True)
                edge_df = self.edges_by_graph[graph_id].copy().reset_index(drop=True)
                label = self.labels_by_graph[graph_id]
                node_id_to_idx = {str(node_id): i for i, node_id in enumerate(node_df["node_id"].astype(str).tolist())}

                node_num = normalize_frame(node_df, self.node_numeric, self.feature_stats["node_numeric"])
                node_bool = bool_matrix(node_df, self.node_bool)
                x = torch.tensor(np.hstack([node_num, node_bool]), dtype=torch.float32)

                src = edge_df["from_node_id"].astype(str).map(node_id_to_idx)
                dst = edge_df["to_node_id"].astype(str).map(node_id_to_idx)
                ok = src.notna() & dst.notna()
                src = src[ok].astype(int).to_numpy()
                dst = dst[ok].astype(int).to_numpy()
                edge_df = edge_df.loc[ok].copy()
                edge_num = normalize_frame(edge_df, self.edge_numeric, self.feature_stats["edge_numeric"])
                edge_bool = bool_matrix(edge_df, self.edge_bool)
                edge_attr_one_way = np.hstack([edge_num, edge_bool]).astype(np.float32)

                edge_index = np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])
                edge_attr = np.vstack([edge_attr_one_way, edge_attr_one_way])
                y_reg = np.array([label["v_min_pu"], label["max_line_loading_percent"], label["max_trafo_loading_percent"], label["stress_score"]], dtype=np.float32)
                return GraphSample(
                    graph_id=graph_id,
                    secondary_area_id=str(row.secondary_area_id),
                    split=str(row.split),
                    x=x,
                    edge_index=torch.tensor(edge_index, dtype=torch.long),
                    edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
                    y_class=int(label["class_idx"]),
                    y_reg=torch.tensor(y_reg, dtype=torch.float32),
                )


        def collate_graph_samples(samples: list[GraphSample]) -> dict:
            xs, edge_indices, edge_attrs, batch = [], [], [], []
            y_class, y_reg = [], []
            graph_ids, area_ids, splits_out = [], [], []
            node_offset = 0
            for graph_idx, sample in enumerate(samples):
                xs.append(sample.x)
                if sample.edge_index.numel() > 0:
                    edge_indices.append(sample.edge_index + node_offset)
                    edge_attrs.append(sample.edge_attr)
                batch.append(torch.full((sample.x.shape[0],), graph_idx, dtype=torch.long))
                y_class.append(sample.y_class)
                y_reg.append(sample.y_reg)
                graph_ids.append(sample.graph_id)
                area_ids.append(sample.secondary_area_id)
                splits_out.append(sample.split)
                node_offset += sample.x.shape[0]
            return {
                "x": torch.cat(xs, dim=0),
                "edge_index": torch.cat(edge_indices, dim=1) if edge_indices else torch.zeros((2, 0), dtype=torch.long),
                "edge_attr": torch.cat(edge_attrs, dim=0) if edge_attrs else torch.zeros((0, samples[0].edge_attr.shape[1]), dtype=torch.float32),
                "batch": torch.cat(batch, dim=0),
                "y_class": torch.tensor(y_class, dtype=torch.long),
                "y_reg": torch.stack(y_reg),
                "graph_ids": graph_ids,
                "secondary_area_ids": area_ids,
                "splits": splits_out,
            }

        if torch is not None:
            train_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "train", feature_stats)
            validation_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "validation", feature_stats)
            calibration_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "calibration", feature_stats)
            test_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "test", feature_stats)
            print("Graph dataset sizes:", len(train_dataset), len(validation_dataset), len(calibration_dataset), len(test_dataset))
            sample = train_dataset[0]
            print("Sample node features:", sample.x.shape, "edge features:", sample.edge_attr.shape, "class:", INDEX_TO_CLASS[sample.y_class])
        else:
            print("Torch not loaded yet. Set RUN_GNN_BASELINES=True or RUN_CIRCUIT_GNN=True, then rerun this cell.")
        '''
    ))

    cells.append(md("## 8. GNN Baselines"))
    cells.append(code(
        r'''
        if torch is not None:
            class MeanPool(nn.Module):
                def forward(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
                    graph_count = int(batch.max().item()) + 1 if batch.numel() else 1
                    pooled = torch.zeros(graph_count, h.shape[1], dtype=h.dtype, device=h.device)
                    pooled.index_add_(0, batch, h)
                    counts = torch.zeros(graph_count, dtype=h.dtype, device=h.device)
                    counts.index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
                    return pooled / counts.clamp_min(1.0).unsqueeze(-1)


            class MultiTaskHead(nn.Module):
                def __init__(self, hidden_dim: int, num_classes: int, dropout: float):
                    super().__init__()
                    self.shared = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
                    self.class_head = nn.Linear(hidden_dim, num_classes)
                    self.reg_head = nn.Linear(hidden_dim, 4)

                def forward(self, pooled):
                    z = self.shared(pooled)
                    return {"class_logits": self.class_head(z), "regression": self.reg_head(z)}


            class GraphMeanMLP(nn.Module):
                def __init__(self, node_dim: int, hidden_dim: int, dropout: float, num_classes: int = 3):
                    super().__init__()
                    self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
                    self.pool = MeanPool()
                    self.head = MultiTaskHead(hidden_dim, num_classes, dropout)

                def forward(self, x, edge_index, edge_attr, batch):
                    h = self.node_encoder(x)
                    return self.head(self.pool(h, batch))


            class MeanMessageLayer(nn.Module):
                def __init__(self, hidden_dim: int, edge_dim: int = 0, dropout: float = 0.0):
                    super().__init__()
                    self.use_edge = edge_dim > 0
                    message_dim = hidden_dim + (edge_dim if self.use_edge else 0)
                    self.message = nn.Sequential(nn.Linear(message_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
                    self.update = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
                    self.norm = nn.LayerNorm(hidden_dim)

                def forward(self, h, edge_index, edge_attr=None):
                    if edge_index.numel() == 0:
                        agg = torch.zeros_like(h)
                    else:
                        src, dst = edge_index
                        msg_input = h[src] if not self.use_edge else torch.cat([h[src], edge_attr], dim=-1)
                        msg = self.message(msg_input)
                        agg = torch.zeros_like(h)
                        agg.index_add_(0, dst, msg)
                        deg = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)
                        deg.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
                        agg = agg / deg.clamp_min(1.0).unsqueeze(-1)
                    return self.norm(h + self.update(torch.cat([h, agg], dim=-1)))


            class MPNNClassifier(nn.Module):
                def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, layers: int, dropout: float, use_edges: bool, num_classes: int = 3):
                    super().__init__()
                    self.node_encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
                    self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU()) if use_edges and edge_dim > 0 else None
                    layer_edge_dim = hidden_dim if self.edge_encoder is not None else 0
                    self.layers = nn.ModuleList([MeanMessageLayer(hidden_dim, layer_edge_dim, dropout) for _ in range(layers)])
                    self.pool = MeanPool()
                    self.head = MultiTaskHead(hidden_dim, num_classes, dropout)

                def forward(self, x, edge_index, edge_attr, batch):
                    h = self.node_encoder(x)
                    e = self.edge_encoder(edge_attr) if self.edge_encoder is not None and edge_attr.numel() else None
                    for layer in self.layers:
                        h = layer(h, edge_index, e)
                    return self.head(self.pool(h, batch))
        '''
    ))

    cells.append(code(
        r'''
        def class_weights_from_labels(labels: pd.DataFrame, split: str = "train") -> torch.Tensor:
            counts = labels.loc[labels["split"] == split, "class_idx"].value_counts().reindex([0, 1, 2], fill_value=1).astype(float)
            inv = counts.sum() / (len(counts) * counts)
            weights = inv / inv.mean()
            return torch.tensor(weights.to_numpy(), dtype=torch.float32)


        def evaluate_gnn_model(model: nn.Module, loader: DataLoader, device: torch.device, collect_predictions: bool = False) -> dict:
            model.eval()
            y_true_all, y_pred_all = [], []
            reg_true_all, reg_pred_all = [], []
            rows = []
            with torch.no_grad():
                for batch in loader:
                    out = model(batch["x"].to(device), batch["edge_index"].to(device), batch["edge_attr"].to(device), batch["batch"].to(device))
                    pred = out["class_logits"].argmax(dim=-1).cpu().numpy()
                    y_true = batch["y_class"].numpy()
                    y_true_all.append(y_true)
                    y_pred_all.append(pred)
                    reg_true_all.append(batch["y_reg"].numpy())
                    reg_pred_all.append(out["regression"].cpu().numpy())
                    if collect_predictions:
                        for gid, area, split, true_idx, pred_idx in zip(batch["graph_ids"], batch["secondary_area_ids"], batch["splits"], y_true, pred):
                            rows.append({
                                "graph_id": gid,
                                "secondary_area_id": area,
                                "split": split,
                                "true_class": INDEX_TO_CLASS[int(true_idx)],
                                "pred_class": INDEX_TO_CLASS[int(pred_idx)],
                                "true_class_idx": int(true_idx),
                                "pred_class_idx": int(pred_idx),
                            })
            y_true = np.concatenate(y_true_all)
            y_pred = np.concatenate(y_pred_all)
            reg_true = np.vstack(reg_true_all)
            reg_pred = np.vstack(reg_pred_all)
            metrics = classifier_metrics(y_true, y_pred, "gnn")
            metrics.update({
                "v_min_mae": float(mean_absolute_error(reg_true[:, 0], reg_pred[:, 0])),
                "line_loading_mae": float(mean_absolute_error(reg_true[:, 1], reg_pred[:, 1])),
                "trafo_loading_mae": float(mean_absolute_error(reg_true[:, 2], reg_pred[:, 2])),
                "stress_score_mae": float(mean_absolute_error(reg_true[:, 3], reg_pred[:, 3])),
            })
            if collect_predictions:
                metrics["predictions"] = rows
            return metrics


        def train_gnn_model(model: nn.Module, train_dataset: Dataset, val_dataset: Dataset, test_dataset: Dataset, run_name: str) -> dict:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            train_loader = DataLoader(train_dataset, batch_size=GNN_BATCH_SIZE, shuffle=True, collate_fn=collate_graph_samples)
            val_loader = DataLoader(val_dataset, batch_size=GNN_BATCH_SIZE, shuffle=False, collate_fn=collate_graph_samples)
            test_loader = DataLoader(test_dataset, batch_size=GNN_BATCH_SIZE, shuffle=False, collate_fn=collate_graph_samples)
            weights = class_weights_from_labels(labels).to(device)
            ce_loss = nn.CrossEntropyLoss(weight=weights)
            reg_loss = nn.SmoothL1Loss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=GNN_LEARNING_RATE, weight_decay=GNN_WEIGHT_DECAY)

            best_val = -np.inf
            best_state = None
            patience_left = GNN_PATIENCE
            history = []

            for epoch in range(1, GNN_EPOCHS + 1):
                model.train()
                train_losses = []
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    out = model(batch["x"].to(device), batch["edge_index"].to(device), batch["edge_attr"].to(device), batch["batch"].to(device))
                    y_class = batch["y_class"].to(device)
                    y_reg = batch["y_reg"].to(device)
                    loss = ce_loss(out["class_logits"], y_class) + 0.15 * reg_loss(out["regression"], y_reg)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                    optimizer.step()
                    train_losses.append(float(loss.detach().cpu()))

                val_metrics = evaluate_gnn_model(model, val_loader, device)
                row = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), **{f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (float, int))}}
                history.append(row)
                print(f"{run_name} epoch {epoch:03d}: loss={row['train_loss']:.4f}, val_macro_f1={row['val_macro_f1']:.4f}, val_false_safe={row['val_false_safe_rate']:.4f}")

                score = val_metrics["macro_f1"] - val_metrics["false_safe_rate"]
                if score > best_val:
                    best_val = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience_left = GNN_PATIENCE
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        print("Early stopping")
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            test_metrics = evaluate_gnn_model(model, test_loader, device, collect_predictions=True)
            run_dir = RUN_ROOT / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "run_name": run_name, "feature_schema": feature_schema, "class_order": CLASS_ORDER}, run_dir / "model.pt")
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            write_json(run_dir / "test_metrics.json", {k: v for k, v in test_metrics.items() if k != "predictions"})
            pd.DataFrame(test_metrics["predictions"]).to_csv(run_dir / "test_predictions.csv", index=False)
            result = {k: v for k, v in test_metrics.items() if k != "predictions"}
            result["model"] = run_name
            return result
        '''
    ))

    cells.append(code(
        r'''
        gnn_rows = []
        if RUN_GNN_BASELINES:
            ensure_torch()
            if torch is None:
                raise RuntimeError("PyTorch is required for GNN training.")
            required_dataset_names = ["train_dataset", "validation_dataset", "test_dataset"]
            missing_datasets = [name for name in required_dataset_names if name not in globals()]
            if missing_datasets:
                print(f"Rebuilding missing graph datasets: {missing_datasets}")
                train_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "train", feature_stats)
                validation_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "validation", feature_stats)
                calibration_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "calibration", feature_stats)
                test_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "test", feature_stats)
            node_dim = train_dataset[0].x.shape[1]
            edge_dim = train_dataset[0].edge_attr.shape[1]
            gnn_specs = {
                "graph_mean_mlp": GraphMeanMLP(node_dim=node_dim, hidden_dim=GNN_HIDDEN_DIM, dropout=GNN_DROPOUT),
                "mean_mpnn": MPNNClassifier(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=GNN_HIDDEN_DIM, layers=GNN_LAYERS, dropout=GNN_DROPOUT, use_edges=False),
                "edge_mpnn": MPNNClassifier(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=GNN_HIDDEN_DIM, layers=GNN_LAYERS, dropout=GNN_DROPOUT, use_edges=True),
            }
            for name, model in gnn_specs.items():
                gnn_rows.append(train_gnn_model(model, train_dataset, validation_dataset, test_dataset, name))
            gnn_metrics = pd.DataFrame(gnn_rows).sort_values(["false_safe_rate", "macro_f1"], ascending=[True, False])
            gnn_metrics.to_csv(RUN_ROOT / "gnn_baseline_metrics.csv", index=False)
            display(gnn_metrics)
        else:
            gnn_metrics = pd.DataFrame()
            print("RUN_GNN_BASELINES is False. Review EDA/export first, then set it True.")
        '''
    ))

    cells.append(md(
        """
        ## 9. Circuit-Inspired GNN Algorithm

        The source Circuit-GNN papers are about RF/distributed circuits and
        analog IC hierarchy, not LV feeders. The transferable idea is that
        circuit graphs need edge/device attributes and local relational
        structure, not just untyped adjacency.

        For this LV dataset the circuit-inspired model uses:

        1. Node state: bus role, topology type, base load, EV load, customer
           proxy, coordinates, and degree.
        2. Electrical edge state: length, resistance, reactance, estimated
           impedance magnitude, admittance proxy, ampacity/current proxies,
           downstream customer/load proxies, and edge type.
        3. Bidirectional message passing: downstream load affects upstream
           stress and upstream source stiffness affects downstream voltage risk.
        4. Residual updates and layer normalization over long LV branches.
        5. Load-aware graph readout: mean, max, and learned weighted node
           summaries.
        6. Multi-task targets: class plus voltage/loading/stress margins.

        Algorithm sketch:

        ```text
        Input: graph G=(V,E), node features X, electrical edge features Z
        Encode nodes: h_i^0 = MLP_node(x_i)
        Encode edges: e_ij = MLP_edge(z_ij)
        For k = 1..K:
            message m_ij = gate(e_ij) * MLP_msg([h_i, h_j, e_ij])
            aggregate a_j = mean/sum_{i in N(j)} m_ij
            update h_j = LayerNorm(h_j + MLP_update([h_j, a_j]))
        Readout g = concat(mean(h), max(h), load_weighted_mean(h))
        Predict class logits and continuous PF margins
        Optimize CE(class) + SmoothL1(PF margins)
        ```

        Hard KCL projection is intentionally not asserted here. KCLNet-style
        hard projection needs node/edge PF state predictions or current-balance
        targets. Local1000 currently stores graph-level PF labels, so this is
        a circuit-inspired architecture now and a projection extension later.
        """
    ))

    cells.append(code(
        r'''
        if torch is not None:
            class CircuitMessageLayer(nn.Module):
                def __init__(self, hidden_dim: int, edge_hidden_dim: int, dropout: float = 0.0):
                    super().__init__()
                    self.gate = nn.Sequential(nn.Linear(edge_hidden_dim, hidden_dim), nn.Sigmoid())
                    self.message = nn.Sequential(
                        nn.Linear(hidden_dim * 2 + edge_hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                    self.update = nn.Sequential(
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                    self.norm = nn.LayerNorm(hidden_dim)

                def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_h: torch.Tensor) -> torch.Tensor:
                    if edge_index.numel() == 0:
                        return h
                    src, dst = edge_index
                    msg_input = torch.cat([h[src], h[dst], edge_h], dim=-1)
                    msg = self.message(msg_input) * self.gate(edge_h)
                    agg = torch.zeros_like(h)
                    agg.index_add_(0, dst, msg)
                    deg = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)
                    deg.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
                    agg = agg / deg.clamp_min(1.0).unsqueeze(-1)
                    return self.norm(h + self.update(torch.cat([h, agg], dim=-1)))


            class CircuitReadout(nn.Module):
                def __init__(self, hidden_dim: int):
                    super().__init__()
                    self.load_score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))
                    self.out_dim = hidden_dim * 3

                def forward(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
                    graph_count = int(batch.max().item()) + 1 if batch.numel() else 1
                    mean = torch.zeros(graph_count, h.shape[1], dtype=h.dtype, device=h.device)
                    mean.index_add_(0, batch, h)
                    counts = torch.zeros(graph_count, dtype=h.dtype, device=h.device)
                    counts.index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
                    mean = mean / counts.clamp_min(1.0).unsqueeze(-1)

                    max_pool = torch.full((graph_count, h.shape[1]), -1e9, dtype=h.dtype, device=h.device)
                    for graph_idx in range(graph_count):
                        mask = batch == graph_idx
                        max_pool[graph_idx] = h[mask].max(dim=0).values

                    score = self.load_score(h).squeeze(-1)
                    weighted = torch.zeros_like(mean)
                    for graph_idx in range(graph_count):
                        mask = batch == graph_idx
                        weights = torch.softmax(score[mask], dim=0).unsqueeze(-1)
                        weighted[graph_idx] = (weights * h[mask]).sum(dim=0)
                    return torch.cat([mean, max_pool, weighted], dim=-1)


            class CircuitInspiredGNN(nn.Module):
                def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, layers: int, dropout: float, num_classes: int = 3):
                    super().__init__()
                    self.node_encoder = nn.Sequential(
                        nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim),
                    )
                    self.edge_encoder = nn.Sequential(
                        nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim),
                    )
                    self.layers = nn.ModuleList([CircuitMessageLayer(hidden_dim, hidden_dim, dropout) for _ in range(layers)])
                    self.readout = CircuitReadout(hidden_dim)
                    self.head = MultiTaskHead(self.readout.out_dim, num_classes, dropout)

                def forward(self, x, edge_index, edge_attr, batch):
                    h = self.node_encoder(x)
                    edge_h = self.edge_encoder(edge_attr) if edge_attr.numel() else torch.zeros((0, h.shape[1]), dtype=h.dtype, device=h.device)
                    for layer in self.layers:
                        h = layer(h, edge_index, edge_h)
                    return self.head(self.readout(h, batch))
        '''
    ))

    cells.append(code(
        r'''
        circuit_rows = []
        if RUN_CIRCUIT_GNN:
            ensure_torch()
            if torch is None:
                raise RuntimeError("PyTorch is required for CircuitGNN training.")
            required_dataset_names = ["train_dataset", "validation_dataset", "test_dataset"]
            missing_datasets = [name for name in required_dataset_names if name not in globals()]
            if missing_datasets:
                print(f"Rebuilding missing graph datasets: {missing_datasets}")
                train_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "train", feature_stats)
                validation_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "validation", feature_stats)
                calibration_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "calibration", feature_stats)
                test_dataset = Local1000GraphDataset(graphs, nodes, edges, labels, "test", feature_stats)
            node_dim = train_dataset[0].x.shape[1]
            edge_dim = train_dataset[0].edge_attr.shape[1]
            circuit_grid = [
                {"name": "circuit_gnn_h96_l4", "hidden_dim": 96, "layers": 4, "dropout": 0.10},
                {"name": "circuit_gnn_h128_l5", "hidden_dim": 128, "layers": 5, "dropout": 0.12},
            ]
            for spec in circuit_grid:
                model = CircuitInspiredGNN(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=spec["hidden_dim"], layers=spec["layers"], dropout=spec["dropout"])
                circuit_rows.append(train_gnn_model(model, train_dataset, validation_dataset, test_dataset, spec["name"]))
                pd.DataFrame(circuit_rows).sort_values(["false_safe_rate", "macro_f1"], ascending=[True, False]).to_csv(RUN_ROOT / "circuit_gnn_metrics.csv", index=False)
            circuit_metrics = pd.DataFrame(circuit_rows).sort_values(["false_safe_rate", "macro_f1"], ascending=[True, False])
            circuit_metrics.to_csv(RUN_ROOT / "circuit_gnn_metrics.csv", index=False)
            display(circuit_metrics)
        else:
            circuit_metrics = pd.DataFrame()
            print("RUN_CIRCUIT_GNN is False. Turn it on after the GNN baseline has passed sanity checks.")
        '''
    ))

    cells.append(md("## 10. Evaluation Dashboard and Model Card"))
    cells.append(code(
        r'''
        metric_frames = []
        if "baseline_metrics" in globals() and len(baseline_metrics):
            metric_frames.append(baseline_metrics.assign(family="tabular"))
        if "gnn_metrics" in globals() and len(gnn_metrics):
            metric_frames.append(gnn_metrics.assign(family="gnn"))
        if "circuit_metrics" in globals() and len(circuit_metrics):
            metric_frames.append(circuit_metrics.assign(family="circuit_gnn"))

        if metric_frames:
            all_metrics = pd.concat(metric_frames, ignore_index=True, sort=False)
            all_metrics.to_csv(RUN_ROOT / "all_model_metrics.csv", index=False)
            display(all_metrics.sort_values(["false_safe_rate", "macro_f1"], ascending=[True, False]))
        else:
            print("No model metrics yet. Run baseline/GNN training cells after reviewing EDA.")
        '''
    ))

    cells.append(code(
        r'''
        def write_model_card() -> Path:
            readiness = read_json(DATASET_ROOT / "dataset_readiness_report.json")
            leakage = read_json(DATASET_ROOT / "leakage_audit.json")
            metrics_path = RUN_ROOT / "all_model_metrics.csv"
            lines = [
                "# Notebook 29 Legacy CircuitGNN PF Surrogate Model Card",
                "",
                f"Generated: {utc_now()}",
                "",
                "## Role",
                f"- Notebook role: `{NOTEBOOK29_ROLE}`",
                f"- Current primary data mode: `{CURRENT_PRIMARY_DATA_MODE}`",
                f"- Temporal GNN status: `{TEMPORAL_GNN_STATUS}`",
                "- This model card describes the legacy static Local1000 branch, not the current V3 all48 Notebook 30 run.",
                "",
                "## Dataset",
                f"- Dataset root: `{DATASET_ROOT}`",
                f"- Source chain: {readiness.get('source_chain')}",
                f"- Graphs: {readiness.get('graph_count')}",
                f"- Areas: {readiness.get('area_count')}",
                f"- Class distribution: {readiness.get('class_distribution')}",
                f"- Leakage passed: {leakage.get('passed')}",
                "",
                "## Intended Use",
                "- Historical PF stress classifier comparison on local1000.",
                "- Circuit-inspired GNN architecture reference for a future Notebook 30/temporal port.",
                "",
                "## Not Intended Use",
                "- Current V3 all48 PF/OPF MVP claims.",
                "- Temporal 48-step surrogate claims.",
                "- Final London-wide advisory claims before held-out V3 validation.",
                "- Replacement for PF/OPF solvers on out-of-distribution topology without OOD checks.",
                "",
                "## Safety Metrics",
            ]
            if metrics_path.exists():
                metrics = pd.read_csv(metrics_path)
                try:
                    lines.append(metrics.to_markdown(index=False))
                except Exception:
                    lines.append(metrics.to_csv(index=False))
            else:
                lines.append("No training metrics have been written yet.")
            lines.extend([
                "",
                "## Next Steps",
                "- Use Notebook 30 for current V3 all48 PF/OPF training.",
                "- Port CircuitInspiredGNN into the Notebook 30 architecture registry if it should compete on the current graph cache.",
                "- Build a separate temporal dataset/trainer before claiming 48-step temporal GNN performance.",
                "- Add node-voltage/edge-current sequence labels if hard KCL/Kirchhoff projection is required.",
            ])
            path = RUN_ROOT / "model_card.md"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path

        model_card_path = write_model_card()
        print("Model card:", model_card_path)
        '''
    ))

    cells.append(code(
        r'''
        def write_model_output_manifest() -> Path:
            model_files = sorted(RUN_ROOT.glob("*/model.pt"))
            metric_files = sorted(RUN_ROOT.glob("*/*metrics*.json")) + sorted(RUN_ROOT.glob("*/*metrics*.csv"))
            manifest = {
                "generated_at_utc": utc_now(),
                "notebook": "29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb",
                "notebook29_role": NOTEBOOK29_ROLE,
                "current_primary_data_mode": CURRENT_PRIMARY_DATA_MODE,
                "temporal_gnn_status": TEMPORAL_GNN_STATUS,
                "run_root": str(RUN_ROOT),
                "model_files": [str(path) for path in model_files],
                "model_count": len(model_files),
                "metric_files": [str(path) for path in metric_files],
                "interpretation": (
                    "Notebook 29 checkpoints, when present, are legacy static graph-classifier checkpoints. "
                    "Current V3 all48 PF/OPF checkpoints are produced by Notebook 30."
                ),
            }
            write_json(RUN_ROOT / "model_output_manifest.json", manifest)
            lines = [
                "# Notebook 29 Model Output Manifest",
                "",
                f"Generated: {manifest['generated_at_utc']}",
                "",
                f"- Run root: `{RUN_ROOT}`",
                f"- Model count: `{manifest['model_count']}`",
                f"- Temporal GNN status: `{TEMPORAL_GNN_STATUS}`",
                "",
                "Model files:",
            ]
            if model_files:
                lines.extend(f"- `{path}`" for path in model_files)
            else:
                lines.append("- No Notebook 29 model checkpoints found yet. Run the legacy GNN/CircuitGNN cells only if you need this comparison.")
            lines.extend(["", manifest["interpretation"], ""])
            (RUN_ROOT / "model_output_manifest.md").write_text("\n".join(lines), encoding="utf-8")
            return RUN_ROOT / "model_output_manifest.json"


        model_output_manifest_path = write_model_output_manifest()
        print("Model output manifest:", model_output_manifest_path)
        '''
    ))

    cells.append(md(
        """
        ## 11. Current V3 And Temporal Rerun Hook

        This notebook should not be treated as the main current-data rerun hook
        anymore. The old guidance was to point `BATCH_PATTERN` at a larger
        batch. The current guidance is different:

        - Use Notebook 30 for V3 all48 static PF/OPF surrogate training.
        - Keep Notebook 29 as the legacy CircuitGNN/static-classifier record.
        - Port `CircuitInspiredGNN` into the Notebook 30 registry if we want it
          to compete fairly on the current V3 graph cache.
        - Build a new temporal GNN notebook/path for true 48-step sequence
          prediction.

        Acceptance before claiming a current V3 model:

        - No false resume from local1000 or legacy V2 paths.
        - No duplicate scenario IDs.
        - No area leakage across train/calibration/validation/test.
        - Current data roots match the V3 all48 preflight report.
        - Static PF/OPF models save checkpoints and model cards from Notebook 30.
        - Temporal claims are made only after sequence labels, sequence splits,
          and temporal metrics exist.
        """
    ))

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
        "markdown_cells": sum(1 for c in loaded.cells if c.cell_type == "markdown"),
        "code_cells": sum(1 for c in loaded.cells if c.cell_type == "code"),
        "compile_check_passed": True,
        "default_switches": {
            "RUN_DATASET_EXPORT": True,
            "RUN_TABULAR_BASELINES": True,
            "RUN_GNN_BASELINES": False,
            "RUN_CIRCUIT_GNN": False,
        },
        "dataset_root": str(PROJECT_ROOT / "implementation_root" / "surrogate" / "datasets" / "pylovo_backbone_uprn_simbench_local1000_fix1"),
        "run_root": str(PROJECT_ROOT / "implementation_root" / "surrogate" / "runs" / "pylovo_backbone_uprn_simbench_local1000_fix1"),
        "sources": [
            "https://arxiv.org/abs/1609.02907",
            "https://arxiv.org/abs/1706.02216",
            "https://arxiv.org/abs/1710.10903",
            "https://arxiv.org/abs/1704.01212",
            "https://proceedings.mlr.press/v97/zhang19e.html",
            "https://confcats-event-sessions.s3.amazonaws.com/iscas23/papers/2179.pdf",
            "https://www.sciencedirect.com/science/article/pii/S0378779620303515",
            "https://www.sciencedirect.com/science/article/pii/S0952197622005577",
            "https://arxiv.org/abs/2311.03415",
            "https://arxiv.org/abs/2506.12902",
            "https://arxiv.org/abs/2102.06349",
            "https://arxiv.org/abs/1910.09658",
        ],
    }

    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    REPORT_MD_PATH.write_text(
        "# Local1000 GNN/CircuitGNN Notebook Build Report\n\n"
        f"Generated: {report['generated_at_utc']}\n\n"
        f"Notebook: `{report['notebook_path']}`\n\n"
        f"Cells: {report['cell_count']} ({report['markdown_cells']} markdown, {report['code_cells']} code)\n\n"
        "Compile check: passed.\n\n"
        "Default behavior: EDA, dataset export, and tabular baselines are enabled; "
        "GNN and CircuitGNN training switches are off until EDA review.\n\n"
        f"Dataset root: `{report['dataset_root']}`\n\n"
        f"Run root: `{report['run_root']}`\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
