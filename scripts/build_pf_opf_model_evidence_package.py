from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "model_evidence"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOCAL1000_ROOT = (
    ROOT
    / "implementation_root"
    / "surrogate"
    / "runs"
    / "pylovo_backbone_uprn_simbench_local1000_fix1"
)
STATIC_SMOKE_ROOT = (
    ROOT
    / "data"
    / "digital_twin_outputs"
    / "surrogate_outputs"
    / "pf_opf_v2"
    / "runs"
    / "pf_opf_surrogate_v3_empirical_balanced_smoke_20260531T170933Z"
)
PF_RUN_ROOT = (
    ROOT
    / "data"
    / "digital_twin_outputs"
    / "surrogate_outputs"
    / "temporal_pf_opf"
    / "runs"
    / "temporal_pf_opf_full_20260604T030957Z"
)
PF_RUNS_ROOT = PF_RUN_ROOT.parent
PF_REGISTRY_ROOT = (
    ROOT
    / "outputs"
    / "advisory"
    / "model_registry"
    / "edge_temporal_pfnet_20260604_provisional"
)
BALANCED_ROOT = (
    ROOT
    / "data"
    / "digital_twin_outputs"
    / "training_datasets"
    / "v3_empirical_balanced_plus_older_v3"
    / "20260603T_strict_primary_20942"
)
OPF_DATASET_ROOT = (
    ROOT
    / "data"
    / "digital_twin_outputs"
    / "training_datasets"
    / "opf_ac_ev_surrogate"
    / "full_20260616T031533Z"
)
OPF_RUNS_ROOT = (
    ROOT
    / "data"
    / "digital_twin_outputs"
    / "surrogate_outputs"
    / "opf_ac_ev"
    / "runs"
)
OPF_CONSERVATIVE_ROOT = OPF_RUNS_ROOT / "opf_ac_ev_surrogate_full_20260618T035344Z"
OPF_REPAIR_ROOT = OPF_RUNS_ROOT / "opf_ac_ev_surrogate_full_20260618T023747Z"
Q1_PF_ROOT = ROOT / "outputs" / "ai_validation" / "pf_surrogate_q1"
Q1_OPF_ROOT = ROOT / "outputs" / "ai_validation" / "opf_surrogate_q1"

FOLDERS = [
    "00_run_registry",
    "01_data_inventory",
    "02_eda",
    "03_feature_target_schema",
    "04_splits_and_leakage",
    "05_model_architectures",
    "06_training_logs",
    "07_metrics_pf",
    "08_metrics_opf",
    "09_calibration_uq_ood",
    "10_failure_analysis",
    "11_ablation_and_comparison",
    "12_runtime_evidence",
    "13_model_cards",
    "14_presentation_ready_exports",
]

CLASS_ORDER = ["SAFE", "NEAR", "VIOLATION", "INFEASIBLE"]
COLORS = {
    "SAFE": "#2a9d8f",
    "NEAR": "#f4a261",
    "VIOLATION": "#d62828",
    "INFEASIBLE": "#6c757d",
    "blue": "#247ba0",
    "navy": "#14213d",
    "cyan": "#70c1b3",
    "orange": "#f77f00",
}

NOTEBOOK_ROLES = {
    "13_dashboard_presentation_smoke_test_v3.ipynb": (
        "dashboard_smoke",
        "Early dashboard payload/presentation smoke test. It is not an AI training notebook.",
    ),
    "29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb": (
        "proof_model_training",
        "Static Local1000 proof workflow: tabular baselines, graph baselines, edge-aware GNNs, and CircuitGNN.",
    ),
    "30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.executed.ipynb": (
        "static_v3_training",
        "Static V3 multi-architecture PF surrogate smoke/baseline branch.",
    ),
    "32_Data_Lake_Organizer_Standalone.ipynb": (
        "data_lake_ingestion",
        "Registers and stages downloaded V3 roots into the data-lake contract.",
    ),
    "33_PF_OPF_Data_EDA_Cleaning_Audit.ipynb": (
        "data_quality",
        "EDA, label cleaning, and training-readiness audit.",
    ),
    "34_V2_V3_Curriculum_Class_Balance_Experiments.ipynb": (
        "class_balance",
        "Curriculum and class-balancing experiments.",
    ),
    "35_GNN_Config_Selector_8GB.ipynb": (
        "resource_configuration",
        "Architecture/configuration selection for limited GPU memory.",
    ),
    "36_Temporal_PF_OPF_Surrogate_GNN_Benchmark.ipynb": (
        "temporal_pf_training",
        "48-step temporal PF surrogate baselines and temporal/GNN benchmark.",
    ),
    "37_HF_Empirical_Balanced_V3_All48_Download.ipynb": (
        "data_lake_download",
        "Hugging Face inventory/download/registration for empirical-balanced all48 data.",
    ),
    "38_Balanced_V3_Training_Dataset_Builder.ipynb": (
        "balanced_dataset_build",
        "Builds the strict balanced static and temporal training manifests.",
    ),
    "41_Kaggle_HF_Full_Scenario_Warehouse_Inventory.ipynb": (
        "warehouse_inventory",
        "Remote/local full-scenario warehouse inventory.",
    ),
    "44_Grid_Digital_Twin_Data_Inventory_And_Dashboard_Readiness.executed.ipynb": (
        "data_readiness",
        "Whole-project data inventory and dashboard-readiness audit.",
    ),
    "45A_OPF_AC_EV_HF_Label_Intake_And_Dataset_Builder.ipynb": (
        "opf_dataset_build",
        "OPF label intake, contract validation, aggregation, EDA, and dataset pointer.",
    ),
    "45_OPF_AC_EV_Surrogate_Training_Benchmark.ipynb": (
        "opf_training",
        "OPF repair-surrogate training, diagnostics, threshold selection, and model card.",
    ),
    "46_PF_Surrogate_Q1_AI_Validity_Atlas.ipynb": (
        "pf_posthoc_validation",
        "Executed publication-style post-hoc PF validity atlas.",
    ),
    "47_OPF_Surrogate_Q1_AI_Validity_Atlas.ipynb": (
        "opf_posthoc_validation",
        "Executed publication-style post-hoc OPF validity atlas.",
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
        }
    )


def render_table(frame: pd.DataFrame, title: str, max_rows: int = 28) -> plt.Figure:
    view = frame.head(max_rows).copy()
    fig_height = max(3.2, 1.7 + 0.42 * (len(view) + 1))
    fig_width = max(12.0, 2.1 * max(2, len(view.columns)))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, loc="left", pad=18)
    table = ax.table(
        cellText=view.fillna("").astype(str).values,
        colLabels=view.columns,
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("#d9e2ec")
        if row == 0:
            cell.set_facecolor(COLORS["navy"])
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#eef3f8")
    fig.tight_layout()
    return fig


def require_sources(paths: Iterable[Path]) -> None:
    missing = [rel(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required source artifacts:\n- " + "\n- ".join(missing))


def prepare_output(output: Path) -> dict[str, Path]:
    output.mkdir(parents=True, exist_ok=True)
    folders = {}
    for name in FOLDERS:
        folders[name] = output / name
        folders[name].mkdir(parents=True, exist_ok=True)
    return folders


def inspect_notebook(path: Path) -> dict[str, Any]:
    payload = read_json(path, {})
    cells = payload.get("cells", [])
    error_count = 0
    output_count = 0
    headings: list[str] = []
    for cell in cells:
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown":
            headings.extend(
                line.strip()
                for line in source.splitlines()
                if line.lstrip().startswith("#")
            )
        for item in cell.get("outputs", []):
            output_count += 1
            if item.get("output_type") == "error":
                error_count += 1
    role, explanation = NOTEBOOK_ROLES[path.name]
    return {
        "notebook_name": path.name,
        "role": role,
        "exists": path.exists(),
        "cell_count": len(cells),
        "output_count": output_count,
        "error_count": error_count,
        "executed_evidence": output_count > 0 and error_count == 0,
        "first_heading": headings[0] if headings else "",
        "audit_explanation": explanation,
        "path": rel(path),
    }


def notebook_audit(folder: Path) -> pd.DataFrame:
    rows = [inspect_notebook(ROOT / "notebooks" / name) for name in NOTEBOOK_ROLES]
    frame = pd.DataFrame(rows)
    write_csv(folder / "notebook_lineage_audit.csv", frame)
    write_md(
        folder / "notebook_lineage_audit.md",
        "# Notebook Lineage Audit\n\n"
        "Notebook 13 is not a model-training notebook. The model evidence chain is "
        "Notebook 29/30 for proof and static baselines, Notebook 32-38 and 41/44 "
        "for data-lake preparation and audit, Notebook 36 for the temporal PF "
        "surrogate, and Notebook 45A/45 for OPF labels and repair-surrogate training.\n\n"
        + frame[
            ["notebook_name", "role", "executed_evidence", "audit_explanation"]
        ].to_markdown(index=False),
    )
    return frame


def git_snapshot() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                list(args), cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return ""

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "branch", "--show-current"),
        "status_short": run("git", "status", "--short"),
        "note": "The repository contains a large untracked workspace; hashes of evidence artifacts are the primary reproducibility anchor.",
    }


def environment_report() -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    return {
        "generated_at_utc": utc_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "seaborn": sns.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def safe_load_metrics(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def build_run_registry(folder: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    local_metrics = pd.read_csv(LOCAL1000_ROOT / "all_model_metrics.csv")
    for row in local_metrics.to_dict(orient="records"):
        rows.append(
            {
                "run_id": LOCAL1000_ROOT.name,
                "notebook_name": "29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb",
                "model_name": row["model"],
                "model_family": row.get("family", "tabular"),
                "task_type": "static_graph_classification",
                "dataset_version": "local1000_fix1",
                "dataset_path": "implementation_root/topology/phase3_9 local1000 artifacts",
                "feature_schema_hash": "",
                "target_schema_hash": sha256_json(["SAFE", "NEAR", "VIOLATION"]),
                "split_policy": "area-held-out proof split",
                "train_rows_or_sequences": "",
                "val_rows_or_sequences": "",
                "test_rows_or_sequences": "",
                "seed": 20260526,
                "target_mode": "three_class",
                "loss_name": "model-specific baseline",
                "optimizer": "model-specific",
                "learning_rate": "",
                "batch_size": "",
                "epochs_requested": "",
                "epochs_trained": "",
                "best_epoch": "",
                "checkpoint_path": "",
                "training_time_seconds": "",
                "status": "complete",
                "promotion_decision": "baseline_only",
                **{
                    key: row.get(key)
                    for key in [
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "violation_recall",
                        "false_safe_rate",
                    ]
                },
            }
        )

    for model_dir in sorted(path for path in LOCAL1000_ROOT.iterdir() if path.is_dir()):
        metrics = read_json(model_dir / "test_metrics.json")
        if not metrics:
            continue
        history = safe_load_metrics(model_dir / "history.csv")
        rows.append(
            {
                "run_id": LOCAL1000_ROOT.name,
                "notebook_name": "29_Local1000_GNN_CircuitGNN_Training_Pipeline.ipynb",
                "model_name": model_dir.name,
                "model_family": "circuit_gnn" if "circuit" in model_dir.name else "gnn",
                "task_type": "static_graph_multitask",
                "dataset_version": "local1000_fix1",
                "dataset_path": "implementation_root/topology/phase3_9 local1000 artifacts",
                "feature_schema_hash": "",
                "target_schema_hash": sha256_json(
                    ["SAFE", "NEAR", "VIOLATION", "v_min", "line_loading", "trafo_loading"]
                ),
                "split_policy": "area-held-out proof split",
                "train_rows_or_sequences": "",
                "val_rows_or_sequences": "",
                "test_rows_or_sequences": 946,
                "seed": 20260526,
                "target_mode": "classification_plus_graph_regression",
                "loss_name": "weighted_multitask",
                "optimizer": "AdamW",
                "learning_rate": "",
                "batch_size": "",
                "epochs_requested": 20,
                "epochs_trained": int(history["epoch"].max()) if not history.empty else "",
                "best_epoch": "",
                "checkpoint_path": rel(model_dir / "model.pt"),
                "training_time_seconds": "",
                "status": "complete",
                "promotion_decision": "research_evidence"
                if model_dir.name != "circuit_gnn_h96_l4"
                else "proof_model",
                **metrics,
            }
        )

    if (STATIC_SMOKE_ROOT / "pyg_smoke_metrics.csv").exists():
        static = pd.read_csv(STATIC_SMOKE_ROOT / "pyg_smoke_metrics.csv")
        for row in static.to_dict(orient="records"):
            rows.append(
                {
                    "run_id": STATIC_SMOKE_ROOT.name,
                    "notebook_name": "30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.executed.ipynb",
                    "model_name": row.get("model_name"),
                    "model_family": "static_graph_smoke",
                    "task_type": "static_graph_multitask",
                    "dataset_version": "v3_empirical_balanced_smoke",
                    "dataset_path": rel(STATIC_SMOKE_ROOT),
                    "split_policy": "area-held-out smoke",
                    "status": "smoke_complete",
                    "promotion_decision": "baseline_only",
                    **row,
                }
            )

    for run_root in sorted(path for path in PF_RUNS_ROOT.iterdir() if path.is_dir()):
        metrics_path = run_root / "temporal_all_model_metrics.csv"
        if not metrics_path.exists():
            continue
        metrics = safe_load_metrics(metrics_path)
        if metrics.empty:
            continue
        split_report = read_json(run_root / "temporal_split_leakage_report.json", {})
        for row in metrics.to_dict(orient="records"):
            model = str(row.get("model_name"))
            history_path = run_root / f"{model}_history.csv"
            history = safe_load_metrics(history_path)
            checkpoint = run_root / "checkpoints" / f"{model}_best.pt"
            rows.append(
                {
                    "run_id": run_root.name,
                    "notebook_name": "36_Temporal_PF_OPF_Surrogate_GNN_Benchmark.ipynb",
                    "model_name": model,
                    "model_family": row.get("family"),
                    "task_type": "temporal_pf_regression_plus_derived_classification",
                    "dataset_version": "v3_empirical_balanced_plus_older_v3",
                    "dataset_path": rel(BALANCED_ROOT),
                    "feature_schema_hash": read_json(
                        PF_REGISTRY_ROOT / "model_manifest.json", {}
                    ).get("feature_schema_hash", ""),
                    "target_schema_hash": sha256_json(
                        ["v_min_pu", "max_line_loading", "max_trafo_loading", "stress", "risk_class"]
                    ),
                    "split_policy": "area-held-out train/validation/calibration/test",
                    "train_rows_or_sequences": split_report.get("split_sequence_counts", {}).get(
                        "train", ""
                    ),
                    "val_rows_or_sequences": split_report.get("split_sequence_counts", {}).get(
                        "validation", ""
                    ),
                    "test_rows_or_sequences": split_report.get("split_sequence_counts", {}).get(
                        "test", ""
                    ),
                    "seed": 20260531,
                    "target_mode": "48_step_graph_response",
                    "loss_name": "weighted temporal regression and safety loss"
                    if row.get("family") == "temporal_torch"
                    else "baseline objective",
                    "optimizer": "AdamW" if row.get("family") == "temporal_torch" else "",
                    "learning_rate": "",
                    "batch_size": "",
                    "epochs_requested": 30 if row.get("family") == "temporal_torch" else "",
                    "epochs_trained": int(history["epoch"].max()) if not history.empty else "",
                    "best_epoch": "",
                    "checkpoint_path": rel(checkpoint) if checkpoint.exists() else "",
                    "training_time_seconds": "",
                    "status": "complete",
                    "promotion_decision": "provisional_checkpoint"
                    if model == "edge_temporal_pfnet"
                    else "research_evidence",
                    **row,
                }
            )

    for run_root in sorted(path for path in OPF_RUNS_ROOT.iterdir() if path.is_dir()):
        metrics_path = run_root / "opf_ac_ev_model_metrics.csv"
        if not metrics_path.exists():
            continue
        metrics = safe_load_metrics(metrics_path)
        if metrics.empty:
            continue
        manifest = read_json(run_root / "model_output_manifest.json", {})
        split = read_json(run_root / "split_report.json", {})
        for row in metrics.to_dict(orient="records"):
            model = str(row.get("model_name"))
            checkpoint = run_root / "checkpoints" / f"{model}.pt"
            rows.append(
                {
                    "run_id": run_root.name,
                    "notebook_name": "45_OPF_AC_EV_Surrogate_Training_Benchmark.ipynb",
                    "model_name": model,
                    "model_family": "repair_aware_residual_mlp",
                    "task_type": "opf_delta_regression_plus_change_classification",
                    "dataset_version": OPF_DATASET_ROOT.name,
                    "dataset_path": rel(OPF_DATASET_ROOT),
                    "feature_schema_hash": sha256_json(manifest.get("terminal_features", [])),
                    "target_schema_hash": sha256_json(
                        ["optimized_ev_p_kw", "delta_kw", "changed_flag"]
                    ),
                    "split_policy": "secondary_area_id held out",
                    "train_rows_or_sequences": split.get("terminal_split_counts", {}).get(
                        "train", ""
                    ),
                    "val_rows_or_sequences": split.get("terminal_split_counts", {}).get(
                        "validation", ""
                    ),
                    "test_rows_or_sequences": split.get("terminal_split_counts", {}).get(
                        "test", ""
                    ),
                    "seed": 20260615,
                    "target_mode": manifest.get("terminal_target_mode", ""),
                    "loss_name": "repair-aware SmoothL1 + focal/BCE change head + over-serve penalty",
                    "optimizer": "AdamW",
                    "learning_rate": manifest.get("torch_learning_rate", ""),
                    "batch_size": manifest.get("torch_batch_size", ""),
                    "epochs_requested": manifest.get("neural_epochs", ""),
                    "epochs_trained": row.get("best_epoch", ""),
                    "best_epoch": row.get("best_epoch", ""),
                    "checkpoint_path": rel(checkpoint) if checkpoint.exists() else "",
                    "training_time_seconds": row.get("model_runtime_seconds", ""),
                    "status": "complete",
                    "promotion_decision": "repair_candidate"
                    if run_root.name in {OPF_CONSERVATIVE_ROOT.name, OPF_REPAIR_ROOT.name}
                    else "research_evidence",
                    **row,
                }
            )

    frame = pd.DataFrame(rows)
    preferred = [
        "run_id",
        "notebook_name",
        "model_name",
        "model_family",
        "task_type",
        "dataset_version",
        "dataset_path",
        "feature_schema_hash",
        "target_schema_hash",
        "split_policy",
        "train_rows_or_sequences",
        "val_rows_or_sequences",
        "test_rows_or_sequences",
        "seed",
        "target_mode",
        "loss_name",
        "optimizer",
        "learning_rate",
        "batch_size",
        "epochs_requested",
        "epochs_trained",
        "best_epoch",
        "checkpoint_path",
        "training_time_seconds",
        "status",
        "promotion_decision",
    ]
    frame = frame[[*preferred, *[column for column in frame if column not in preferred]]]
    write_csv(folder / "run_registry.csv", frame)
    write_json(folder / "run_registry.json", frame.replace({np.nan: None}).to_dict(orient="records"))
    return frame


def build_data_inventory(folders: dict[str, Path]) -> dict[str, pd.DataFrame]:
    out = folders["01_data_inventory"]
    root_manifest = pd.read_csv(PF_RUN_ROOT / "temporal_root_manifest.csv")
    sequence_usecols = [
        "sequence_id",
        "root_id",
        "scenario_id",
        "secondary_area_id",
        "scenario_family",
        "source_group",
        "split",
        "step_count",
        "expected_steps",
        "missing_step_count",
        "pf_converged_all",
        "label_valid_for_gnn",
        "sequence_valid_for_training",
        "worst_primary_class",
        "max_stress_score",
    ]
    sequences = pd.read_csv(
        PF_RUN_ROOT / "temporal_sequence_manifest.csv", usecols=sequence_usecols
    )
    root_inventory = pd.DataFrame(
        {
            "source_root": root_manifest["root_path"],
            "source_version": root_manifest["scenario_suite"],
            "root_id": root_manifest["root_id"],
            "area_id": "",
            "scenario_id": "",
            "has_scenario_manifest": root_manifest["temporal_ready"].fillna(False),
            "has_injection_timeseries": root_manifest["temporal_ready"].fillna(False),
            "has_pf_node_labels": root_manifest["node_label_row_count"].fillna(0).gt(0),
            "has_pf_edge_labels": root_manifest["edge_label_row_count"].fillna(0).gt(0),
            "has_electrical_nodes": root_manifest["temporal_ready"].fillna(False),
            "has_electrical_edges": root_manifest["temporal_ready"].fillna(False),
            "has_opf_labels": False,
            "training_eligible": root_manifest["status"].eq("eligible")
            & root_manifest["temporal_ready"].fillna(False),
            "temporal_eligible": root_manifest["temporal_ready"].fillna(False),
            "dashboard_eligible": root_manifest["status"].eq("eligible"),
            "rejection_reason": root_manifest["temporal_missing_files"].fillna(
                root_manifest["quarantine_reason"]
            ),
            "source_group": root_manifest["source_group"],
            "actual_label_count": root_manifest["actual_label_count"],
            "node_label_row_count": root_manifest["node_label_row_count"],
            "edge_label_row_count": root_manifest["edge_label_row_count"],
        }
    )
    write_csv(out / "data_lake_inventory.csv", root_inventory)
    write_csv(out / "dataset_inventory.csv", root_inventory)
    write_csv(out / "root_eligibility_report.csv", root_inventory)
    required = root_inventory[
        [
            "root_id",
            "has_scenario_manifest",
            "has_injection_timeseries",
            "has_pf_node_labels",
            "has_pf_edge_labels",
            "has_electrical_nodes",
            "has_electrical_edges",
        ]
    ].copy()
    write_csv(out / "required_files_presence.csv", required)

    source_counts = (
        root_manifest.groupby(["scenario_suite", "source_group"], dropna=False)
        .size()
        .reset_index(name="root_count")
        .rename(columns={"scenario_suite": "source_version"})
    )
    write_csv(out / "source_version_counts.csv", source_counts)
    scenario_source = (
        sequences.groupby("source_group", dropna=False)
        .agg(
            scenario_count=("scenario_id", "nunique"),
            sequence_count=("sequence_id", "size"),
            area_count=("secondary_area_id", "nunique"),
        )
        .reset_index()
    )
    write_csv(out / "scenario_count_by_source.csv", scenario_source)
    scenario_family = (
        sequences.groupby("scenario_family", dropna=False)
        .agg(
            scenario_count=("scenario_id", "nunique"),
            sequence_count=("sequence_id", "size"),
            area_count=("secondary_area_id", "nunique"),
        )
        .reset_index()
        .sort_values("sequence_count", ascending=False)
    )
    write_csv(out / "scenario_count_by_family.csv", scenario_family)
    readiness = pd.DataFrame(
        [
            {
                "category": "training_eligible",
                "count": int(root_inventory["training_eligible"].sum()),
            },
            {
                "category": "temporal_eligible",
                "count": int(root_inventory["temporal_eligible"].sum()),
            },
            {
                "category": "dashboard_eligible",
                "count": int(root_inventory["dashboard_eligible"].sum()),
            },
            {
                "category": "rejected_or_not_ready",
                "count": int((~root_inventory["training_eligible"]).sum()),
            },
        ]
    )
    write_csv(out / "readiness_category_counts.csv", readiness)
    eligible_rejected = pd.DataFrame(
        {
            "status": ["eligible", "rejected"],
            "root_count": [
                int(root_inventory["training_eligible"].sum()),
                int((~root_inventory["training_eligible"]).sum()),
            ],
        }
    )
    write_csv(out / "training_eligible_vs_rejected.csv", eligible_rejected)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=readiness, x="category", y="count", color=COLORS["blue"], ax=ax)
    ax.set_title("Data-lake readiness funnel")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out / "data_lake_funnel")

    fig, ax = plt.subplots(figsize=(14, 7))
    top = scenario_source.sort_values("sequence_count", ascending=False)
    sns.barplot(data=top, x="source_group", y="sequence_count", color=COLORS["cyan"], ax=ax)
    ax.set_title("Temporal sequence count by source group")
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, out / "source_version_timeline")

    pointer = read_json(
        BALANCED_ROOT.parent / "latest_balanced_training_dataset.json", {}
    )
    write_json(
        out / "dataset_pointer.json",
        {
            "pf_balanced_dataset": pointer,
            "opf_dataset": read_json(OPF_DATASET_ROOT / "dataset_pointer.json", {}),
            "generated_at_utc": utc_now(),
        },
    )

    cache_root = (
        ROOT
        / "data"
        / "digital_twin_outputs"
        / "surrogate_outputs"
        / "temporal_pf_opf"
        / "cache"
    )
    cache_source_report = read_json(PF_RUN_ROOT / "temporal_cache_build_report.json", {})
    cache_files = []
    if cache_root.exists():
        for path in sorted(p for p in cache_root.rglob("*") if p.is_file()):
            cache_files.append(
                {
                    "cache_name": path.parent.name,
                    "cache_path": rel(path),
                    "file_name": path.name,
                    "file_size_bytes": path.stat().st_size,
                    "modified_utc": datetime.fromtimestamp(
                        path.stat().st_mtime, timezone.utc
                    ).isoformat(),
                }
            )
    cache_manifest = pd.DataFrame(cache_files)
    write_csv(out / "cache_file_manifest.csv", cache_manifest)
    cache_hashes = cache_manifest.copy()
    if not cache_hashes.empty:
        cache_hashes["sha256"] = [
            sha256_file(ROOT / path) for path in cache_hashes["cache_path"]
        ]
        cache_hashes["valid"] = True
    write_csv(out / "cache_integrity_hashes.csv", cache_hashes)
    cache_report = {
        "source_report": cache_source_report,
        "cache_root": rel(cache_root),
        "file_count": len(cache_manifest),
        "size_bytes": int(cache_manifest["file_size_bytes"].sum())
        if not cache_manifest.empty
        else 0,
        "dataset_version": BALANCED_ROOT.name,
        "time_indices": list(range(48)),
        "node_feature_count": 31,
        "edge_feature_count": 26,
        "graph_feature_count": 6,
        "target_count": 3,
        "valid": bool(not cache_hashes.empty and cache_hashes["valid"].all()),
    }
    write_json(out / "cache_build_report.json", cache_report)
    write_md(
        out / "cache_build_report.md",
        "# Temporal Cache Build Evidence\n\n"
        f"- Cache root: `{cache_report['cache_root']}`\n"
        f"- Files indexed: {cache_report['file_count']:,}\n"
        f"- Size: {cache_report['size_bytes'] / 2**20:.2f} MiB\n"
        f"- Schema: 48 steps, 31 node features, 26 edge features, 6 graph summaries\n"
        f"- Integrity hashes generated: {'yes' if cache_report['valid'] else 'no'}\n\n"
        "The cache is an engineering acceleration layer. It does not alter labels or split "
        "membership; its value is avoiding repeated graph/tensor construction.",
    )
    write_csv(
        out / "cache_build_time_by_stage.csv",
        pd.DataFrame(
            [
                {
                    "stage": key,
                    "value": value,
                    "note": "Preserved source cache report field",
                }
                for key, value in cache_source_report.items()
                if isinstance(value, (int, float, str, bool))
            ]
        ),
    )
    write_csv(
        out / "dataloader_timing_report.csv",
        pd.DataFrame(
            [
                {
                    "status": "not historically logged",
                    "required_action": "instrument cache read and dataloader wait time in future training",
                }
            ]
        ),
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    if not cache_manifest.empty:
        sizes = cache_manifest["file_size_bytes"] / 2**20
        sns.histplot(sizes, bins=50, color=COLORS["blue"], ax=ax)
        ax.set_xlabel("cache file size (MiB)")
        ax.set_title("Temporal cache file-size distribution")
    else:
        ax.text(0.5, 0.5, "Cache files unavailable", ha="center", va="center")
        ax.axis("off")
    save_figure(fig, out / "cache_read_speed")
    return {
        "root_manifest": root_manifest,
        "sequences": sequences,
        "root_inventory": root_inventory,
    }


def outlier_summary(frame: pd.DataFrame, units: dict[str, str]) -> pd.DataFrame:
    rows = []
    for column, unit in units.items():
        values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        finite = values.dropna()
        if finite.empty:
            continue
        q1, q3 = finite.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        physical = {
            "graph_v_min_pu_true": (finite < 0.5) | (finite > 1.2),
            "graph_max_line_loading_percent_true": finite < 0,
            "graph_max_trafo_loading_percent_true": finite < 0,
            "original_ev_p_kw": finite < 0,
            "optimized_ev_p_kw_true": finite < 0,
        }.get(column, pd.Series(False, index=finite.index))
        rows.append(
            {
                "column": column,
                "unit": unit,
                "min": finite.min(),
                "p01": finite.quantile(0.01),
                "p05": finite.quantile(0.05),
                "median": finite.median(),
                "p95": finite.quantile(0.95),
                "p99": finite.quantile(0.99),
                "max": finite.max(),
                "num_nan": int(values.isna().sum()),
                "num_inf": int(np.isinf(pd.to_numeric(frame[column], errors="coerce")).sum()),
                "num_outliers_iqr": int(((finite < low) | (finite > high)).sum()),
                "num_outliers_physical_rule": int(physical.sum()),
                "action_taken": "kept_and_flagged; no silent deletion",
            }
        )
    return pd.DataFrame(rows)
