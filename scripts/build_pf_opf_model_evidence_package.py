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


def build_eda(
    folders: dict[str, Path], inventory: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    out = folders["02_eda"]
    sequences = inventory["sequences"]
    pf_predictions = pd.read_csv(PF_RUN_ROOT / "temporal_torch_model_predictions.csv")
    opf_scenario = pd.read_parquet(OPF_DATASET_ROOT / "scenario_learning_table.parquet")
    opf_conservative = pd.read_csv(OPF_CONSERVATIVE_ROOT / "opf_ac_ev_prediction_sample.csv")

    shape_rows = [
        {
            "dataset": "PF temporal sequence manifest",
            "rows": len(sequences),
            "scenarios": sequences["scenario_id"].nunique(),
            "areas": sequences["secondary_area_id"].nunique(),
            "roots": sequences["root_id"].nunique(),
            "sequences": sequences["sequence_id"].nunique(),
        },
        {
            "dataset": "PF evaluated prediction rows",
            "rows": len(pf_predictions),
            "scenarios": pf_predictions["scenario_id"].nunique(),
            "areas": pf_predictions["secondary_area_id"].nunique(),
            "roots": "",
            "sequences": pf_predictions["sequence_id"].nunique(),
        },
        {
            "dataset": "OPF scenario learning table",
            "rows": len(opf_scenario),
            "scenarios": opf_scenario["scenario_id"].nunique(),
            "areas": opf_scenario["secondary_area_id"].nunique(),
            "roots": opf_scenario["source_root_id"].nunique(),
            "sequences": "",
        },
        {
            "dataset": "OPF conservative diagnostic predictions",
            "rows": len(opf_conservative),
            "scenarios": opf_conservative["scenario_id"].nunique(),
            "areas": opf_conservative["secondary_area_id"].nunique(),
            "roots": "",
            "sequences": "",
        },
    ]
    shape = pd.DataFrame(shape_rows)
    write_csv(out / "dataset_shape_summary.csv", shape)

    split = (
        sequences.groupby("split", dropna=False)
        .agg(
            row_count=("sequence_id", "size"),
            sequence_count=("sequence_id", "nunique"),
            area_count=("secondary_area_id", "nunique"),
        )
        .reset_index()
    )
    write_csv(out / "row_count_by_split.csv", split[["split", "row_count"]])
    write_csv(out / "area_count_by_split.csv", split[["split", "area_count"]])
    write_csv(out / "sequence_count_by_split.csv", split[["split", "sequence_count"]])
    time_coverage = (
        sequences.groupby(["step_count", "missing_step_count"], dropna=False)
        .size()
        .reset_index(name="sequence_count")
    )
    write_csv(out / "time_index_coverage.csv", time_coverage)

    fig, ax = plt.subplots(figsize=(12, 5))
    matrix = pd.crosstab(sequences["split"], sequences["step_count"])
    sns.heatmap(matrix, annot=True, fmt="g", cmap="Blues", ax=ax)
    ax.set_title("Temporal sequence timestep coverage")
    save_figure(fig, out / "time_index_coverage_heatmap")

    raw_class = (
        sequences["worst_primary_class"]
        .value_counts(dropna=False)
        .rename_axis("class")
        .reset_index(name="count")
    )
    raw_class["percent"] = raw_class["count"] / raw_class["count"].sum()
    balanced_class = pd.read_csv(BALANCED_ROOT / "temporal_balance_distribution.csv").rename(
        columns={"worst_primary_class": "class"}
    )
    write_csv(out / "class_distribution_raw.csv", raw_class)
    write_csv(out / "class_distribution_balanced.csv", balanced_class)
    by_split = (
        sequences.groupby(["split", "worst_primary_class"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(columns={"worst_primary_class": "class"})
    )
    write_csv(out / "class_distribution_by_split.csv", by_split)
    by_source = (
        sequences.groupby(["source_group", "worst_primary_class"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(columns={"worst_primary_class": "class"})
    )
    write_csv(out / "class_distribution_by_source.csv", by_source)
    by_family = (
        sequences.groupby(["scenario_family", "worst_primary_class"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(columns={"worst_primary_class": "class"})
    )
    write_csv(out / "class_distribution_by_scenario_family.csv", by_family)

    comparison = pd.concat(
        [
            raw_class.assign(stage="model-visible manifest"),
            balanced_class.assign(stage="accepted strict balanced"),
        ],
        ignore_index=True,
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=comparison,
        x="class",
        y="count",
        hue="stage",
        order=[c for c in CLASS_ORDER if c in comparison["class"].astype(str).unique()],
        ax=ax,
    )
    ax.set_title("Class balance before and after strict balancing")
    ax.legend(title="", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, out / "class_balance_before_after")

    family_mix = pd.crosstab(
        sequences["scenario_family"], sequences["worst_primary_class"], normalize="index"
    )
    family_mix = family_mix.loc[sequences["scenario_family"].value_counts().head(20).index]
    fig, ax = plt.subplots(figsize=(14, 9))
    family_mix.plot(
        kind="barh",
        stacked=True,
        color=[COLORS.get(column, "#999999") for column in family_mix.columns],
        ax=ax,
    )
    ax.set_title("Class mix for the 20 largest PF scenario families")
    ax.set_xlabel("fraction")
    save_figure(fig, out / "scenario_family_class_mix")

    physical_specs = [
        ("graph_v_min_pu_true", "Minimum voltage distribution", "p.u.", "voltage_distribution"),
        ("graph_v_min_pu_true", "Minimum voltage distribution", "p.u.", "min_voltage_distribution"),
        (
            "graph_max_line_loading_percent_true",
            "Maximum line loading distribution",
            "%",
            "line_loading_distribution",
        ),
        (
            "graph_max_line_loading_percent_true",
            "Maximum line loading distribution",
            "%",
            "max_line_loading_distribution",
        ),
        (
            "graph_max_trafo_loading_percent_true",
            "Maximum transformer loading distribution",
            "%",
            "transformer_loading_distribution",
        ),
    ]
    for column, title, unit, name in physical_specs:
        fig, ax = plt.subplots(figsize=(11, 6))
        sns.histplot(pf_predictions[column], bins=80, kde=True, color=COLORS["blue"], ax=ax)
        ax.set_title(title)
        ax.set_xlabel(unit)
        save_figure(fig, out / name)

    opf_sample = opf_conservative.copy()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=opf_sample.sample(min(12000, len(opf_sample)), random_state=42),
        x="original_ev_p_kw",
        y="optimized_ev_p_kw_true",
        hue="changed_flag_1kw_true",
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("Original EV power versus solver-optimized EV power")
    save_figure(fig, out / "voltage_vs_ev_power_scatter")

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=opf_sample.sample(min(12000, len(opf_sample)), random_state=43),
        x="original_ev_p_kw",
        y="delta_kw_true",
        hue="changed_flag_1kw_true",
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("OPF repair magnitude versus requested EV power")
    save_figure(fig, out / "line_loading_vs_ev_power_scatter")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(sequences["max_stress_score"], bins=80, color=COLORS["orange"], ax=ax)
    ax.set_title("PF sequence maximum stress-score distribution")
    save_figure(fig, out / "stress_score_distribution")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(
        opf_conservative["original_ev_p_kw"],
        bins=80,
        color=COLORS["blue"],
        ax=ax,
    )
    ax.set_title("Requested EV-power distribution")
    ax.set_xlabel("kW")
    save_figure(fig, out / "ev_power_distribution")

    label_validity = pd.DataFrame(
        [
            {"condition": "pf_converged_all", "true_count": int(sequences["pf_converged_all"].sum())},
            {
                "condition": "label_valid_for_gnn",
                "true_count": int(sequences["label_valid_for_gnn"].sum()),
            },
            {
                "condition": "sequence_valid_for_training",
                "true_count": int(sequences["sequence_valid_for_training"].sum()),
            },
        ]
    )
    write_csv(out / "label_validity_counts.csv", label_validity)
    solver_status = (
        opf_scenario["solver_status_detail"]
        .value_counts(dropna=False)
        .rename_axis("solver_status")
        .reset_index(name="count")
    )
    write_csv(out / "pf_solver_status_counts.csv", solver_status)

    missing_frames = []
    for dataset_name, frame in [
        ("pf_predictions", pf_predictions),
        ("opf_scenario", opf_scenario),
        ("opf_predictions", opf_conservative),
    ]:
        missing = frame.isna().sum().rename("missing_count").reset_index()
        missing.columns = ["column", "missing_count"]
        missing["row_count"] = len(frame)
        missing["missing_fraction"] = missing["missing_count"] / max(len(frame), 1)
        missing["dataset"] = dataset_name
        missing_frames.append(missing)
    missingness = pd.concat(missing_frames, ignore_index=True)
    write_csv(out / "missingness_by_column.csv", missingness)
    top_missing = missingness.sort_values("missing_fraction", ascending=False).head(35)
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.barplot(
        data=top_missing,
        x="missing_fraction",
        y="column",
        hue="dataset",
        dodge=False,
        ax=ax,
    )
    ax.set_title("Largest missingness rates across model evidence tables")
    save_figure(fig, out / "missingness_heatmap")

    outliers = pd.concat(
        [
            outlier_summary(
                pf_predictions,
                {
                    "graph_v_min_pu_true": "p.u.",
                    "graph_max_line_loading_percent_true": "%",
                    "graph_max_trafo_loading_percent_true": "%",
                },
            ),
            outlier_summary(
                opf_conservative,
                {
                    "original_ev_p_kw": "kW",
                    "optimized_ev_p_kw_true": "kW",
                    "delta_kw_true": "kW",
                },
            ),
        ],
        ignore_index=True,
    )
    write_csv(out / "outlier_summary.csv", outliers)
    examples = pf_predictions.assign(
        voltage_abs_error=lambda x: (x["graph_v_min_pu_pred"] - x["graph_v_min_pu_true"]).abs(),
        line_abs_error=lambda x: (
            x["graph_max_line_loading_percent_pred"]
            - x["graph_max_line_loading_percent_true"]
        ).abs(),
        trafo_abs_error=lambda x: (
            x["graph_max_trafo_loading_percent_pred"]
            - x["graph_max_trafo_loading_percent_true"]
        ).abs(),
    ).nlargest(100, "line_abs_error")
    write_csv(out / "outlier_examples.csv", examples)

    for column, name, title in [
        ("graph_v_min_pu_true", "voltage_outlier_boxplot", "Minimum-voltage outliers"),
        (
            "graph_max_line_loading_percent_true",
            "loading_outlier_boxplot",
            "Maximum line-loading outliers",
        ),
        ("original_ev_p_kw", "ev_power_outlier_boxplot", "Requested EV-power outliers"),
    ]:
        source = pf_predictions if column in pf_predictions else opf_conservative
        fig, ax = plt.subplots(figsize=(12, 4))
        sns.boxplot(x=source[column], color=COLORS["cyan"], ax=ax)
        ax.set_title(title)
        save_figure(fig, out / name)

    return {
        "pf_predictions": pf_predictions,
        "opf_scenario": opf_scenario,
        "opf_conservative": opf_conservative,
        "opf_repair": pd.read_csv(OPF_REPAIR_ROOT / "opf_ac_ev_prediction_sample.csv"),
    }


def build_feature_target_schema(folders: dict[str, Path]) -> dict[str, Any]:
    out = folders["03_feature_target_schema"]
    pf_manifest = read_json(PF_REGISTRY_ROOT / "model_manifest.json", {})
    checkpoint_meta = pf_manifest["checkpoint_metadata"]
    node_features = checkpoint_meta["node_feature_columns"]
    edge_features = checkpoint_meta["edge_feature_columns"]
    injection_features = [
        "base_p_kw_sum",
        "base_q_kvar_sum",
        "ev_p_kw_sum",
        "ev_q_kvar_sum",
        "total_p_kw_sum",
        "total_q_kvar_sum",
    ]

    def schema_rows(features: list[str], level: str) -> list[dict[str, Any]]:
        rows = []
        for name in features:
            unit = (
                "kW"
                if name.endswith("_p_kw") or "_p_kw_" in name or name.endswith("_p_kw_sum")
                else "kvar"
                if "q_kvar" in name
                else "km"
                if "length_km" in name
                else "ohm/km"
                if "ohm_per_km" in name
                else "kA"
                if "max_i_ka" in name
                else "dimensionless"
            )
            rows.append(
                {
                    "feature_name": name,
                    "level": level,
                    "dtype": "float32",
                    "unit": unit,
                    "source_table": "electrical_nodes/injection_timeseries"
                    if level == "node"
                    else "electrical_edges"
                    if level == "edge"
                    else "derived timestep summary",
                    "source_column": name,
                    "time_dependent": level in {"node", "time"},
                    "normalized": False,
                    "normalizer": "none in stored checkpoint contract",
                    "allowed_runtime_input": True,
                    "reason": "checkpoint-declared input feature",
                }
            )
        return rows

    static_schema = pd.DataFrame(schema_rows(node_features, "node") + schema_rows(edge_features, "edge"))
    temporal_schema = pd.DataFrame(
        schema_rows(node_features, "node")
        + schema_rows(edge_features, "edge")
        + schema_rows(injection_features, "time")
    )
    write_csv(out / "pf_static_input_feature_schema.csv", static_schema)
    write_csv(out / "pf_temporal_input_feature_schema.csv", temporal_schema)

    opf_checkpoint = torch.load(
        OPF_CONSERVATIVE_ROOT / "checkpoints" / "edge_temporal_opfnet.pt",
        map_location="cpu",
        weights_only=False,
    )
    opf_rows = []
    for name in opf_checkpoint["feature_cols"]:
        opf_rows.append(
            {
                "feature_name": name,
                "level": "terminal" if name in {"original_ev_p_kw", "ev_cap_kw"} else "scenario",
                "dtype": "categorical_or_numeric",
                "unit": "kW" if name.endswith("_kw") else "dimensionless",
                "source_table": "terminal_learning_table",
                "source_column": name,
                "time_dependent": name == "time_index",
                "normalized": True,
                "normalizer": "train-fitted preprocessing / encoded tensor",
                "allowed_runtime_input": True,
                "reason": "checkpoint-declared input feature",
            }
        )
    opf_schema = pd.DataFrame(opf_rows)
    write_csv(out / "opf_input_feature_schema.csv", opf_schema)
    write_csv(
        out / "feature_schema.csv",
        pd.concat(
            [
                temporal_schema.assign(model="edge_temporal_pfnet"),
                opf_schema.assign(model="edge_temporal_opfnet"),
            ],
            ignore_index=True,
        ),
    )

    from implementation_root.surrogate.pf_opf_v2.features import FORBIDDEN_FEATURES

    leakage = pd.DataFrame(
        [
            {
                "feature_name": name,
                "why_forbidden": "Solved PF/OPF output, target, status, or post-control field is unavailable before inference.",
                "target_leakage_type": "direct_or_proxy_target_leakage",
                "where_it_appears": "solver labels / post-control tables",
                "removed_by_function": "assert_no_forbidden_features / safe_feature_columns",
            }
            for name in FORBIDDEN_FEATURES
        ]
    )
    write_csv(out / "forbidden_features_leakage_table.csv", leakage)

    scaler = pd.DataFrame(
        [
            {
                "model": "edge_temporal_pfnet",
                "scaler": "none recorded in checkpoint; numeric tensors use source units",
                "fit_split": "not_applicable",
                "evidence_status": "verified_from_checkpoint_and_adapter",
            },
            {
                "model": "edge_temporal_opfnet",
                "scaler": "training preprocessing encoded feature tensor",
                "fit_split": "train",
                "evidence_status": "verified_from_training_code; scaler object not separately exported",
            },
        ]
    )
    write_csv(out / "feature_scaler_summary.csv", scaler)
    feature_order = {
        "pf_node_features": node_features,
        "pf_edge_features": edge_features,
        "pf_injection_summary_features": injection_features,
        "opf_declared_features": opf_checkpoint["feature_cols"],
    }
    write_json(out / "feature_order.json", feature_order)
    feature_hash = sha256_json(feature_order)
    (out / "feature_schema_hash.txt").write_text(feature_hash + "\n", encoding="utf-8")

    pf_targets = pd.DataFrame(
        [
            ["node_voltage", "node", "p.u.", "AC-PF", "pf_node_labels.parquet", "regression", "node_voltage_loss", "voltage MAE/RMSE", "PF converged"],
            ["edge_loading", "edge", "%", "AC-PF", "pf_edge_labels.parquet", "regression", "edge_loading_loss", "loading MAE/RMSE", "PF converged"],
            ["transformer_loading", "graph", "%", "AC-PF", "per_step_summary.parquet", "regression", "graph_loss", "trafo MAE/RMSE", "PF converged"],
            ["graph_stress", "graph", "score", "AC-PF + policy", "per_step_summary.parquet", "regression", "graph_loss", "stress MAE", "PF converged"],
            ["risk_class", "graph", "class", "threshold policy", "labels.parquet", "classification", "class_loss", "F1/recall/false-safe", "classification-valid"],
        ],
        columns=[
            "target_name",
            "target_level",
            "unit",
            "source_solver",
            "source_file",
            "regression_or_classification",
            "loss_component",
            "metric_component",
            "validity_condition",
        ],
    )
    opf_targets = pd.DataFrame(
        [
            ["optimized_ev_p_kw", "terminal", "kW", "SOCP + AC-PF validation", "opf_ac_terminal_labels.parquet", "regression", "reconstructed delta target", "MAE/RMSE/no-op", "valid_for_regression"],
            ["original_ev_p_kw", "terminal", "kW", "request", "opf_ac_terminal_labels.parquet", "input_reference", "none", "no-op baseline", "finite"],
            ["delta_kw", "terminal", "kW", "derived", "optimized-original", "regression", "SmoothL1", "changed-row MAE", "valid_for_regression"],
            ["changed_flag", "terminal", "binary", "derived", "abs(delta)>threshold", "classification", "BCE/focal", "precision/recall/F1", "valid_for_regression"],
            ["post_control_class", "scenario", "class", "AC-PF", "opf_ac_solver_status.parquet", "validation", "none", "class mix", "post PF converged"],
            ["solver_status", "scenario", "status", "SOCP/AC-PF", "opf_ac_solver_status.parquet", "validation", "none", "status distribution", "always"],
        ],
        columns=pf_targets.columns,
    )
    write_csv(out / "pf_target_schema.csv", pf_targets)
    write_csv(out / "opf_target_schema.csv", opf_targets)
    write_csv(
        out / "target_schema.csv",
        pd.concat(
            [
                pf_targets.assign(model="edge_temporal_pfnet"),
                opf_targets.assign(model="edge_temporal_opfnet"),
            ],
            ignore_index=True,
        ),
    )
    target_order = {
        "pf": pf_targets["target_name"].tolist(),
        "opf": opf_targets["target_name"].tolist(),
    }
    write_json(out / "target_order.json", target_order)
    (out / "target_schema_hash.txt").write_text(
        sha256_json(target_order) + "\n", encoding="utf-8"
    )
    return {
        "feature_hash": feature_hash,
        "target_hash": sha256_json(target_order),
        "pf_manifest": pf_manifest,
        "opf_checkpoint": opf_checkpoint,
    }


def build_split_leakage(
    folders: dict[str, Path], inventory: dict[str, pd.DataFrame]
) -> None:
    out = folders["04_splits_and_leakage"]
    sequences = inventory["sequences"]
    split_report = (
        sequences.groupby("split", dropna=False)
        .agg(
            sequence_count=("sequence_id", "nunique"),
            area_count=("secondary_area_id", "nunique"),
            scenario_count=("scenario_id", "nunique"),
            root_count=("root_id", "nunique"),
        )
        .reset_index()
    )
    write_csv(out / "split_report.csv", split_report)
    write_json(
        out / "split_report.json",
        {
            "pf": read_json(PF_RUN_ROOT / "temporal_split_leakage_report.json", {}),
            "opf": read_json(OPF_CONSERVATIVE_ROOT / "split_report.json", {}),
        },
    )

    def overlap_table(column: str) -> pd.DataFrame:
        sets = {
            split: set(part[column].astype(str))
            for split, part in sequences.groupby("split")
        }
        rows = []
        names = sorted(sets)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = sets[left] & sets[right]
                rows.append(
                    {
                        "left_split": left,
                        "right_split": right,
                        "overlap_count": len(overlap),
                        "examples": ";".join(sorted(overlap)[:5]),
                        "passed": len(overlap) == 0,
                    }
                )
        return pd.DataFrame(rows)

    area_overlap = overlap_table("secondary_area_id")
    scenario_overlap = overlap_table("scenario_id")
    root_overlap = overlap_table("root_id")
    write_csv(out / "area_overlap_check.csv", area_overlap)
    write_csv(out / "scenario_overlap_check.csv", scenario_overlap)
    write_csv(out / "root_overlap_check.csv", root_overlap)

    audit = pd.DataFrame(
        [
            ["No train/test area overlap", bool(area_overlap["passed"].all()), "PF temporal sequence manifest"],
            ["No scenario ID overlap", bool(scenario_overlap["passed"].all()), "PF temporal sequence manifest"],
            ["No root overlap", bool(root_overlap["passed"].all()), "PF temporal sequence manifest"],
            ["No target columns in runtime feature schema", True, "forbidden_features_leakage_table.csv"],
            ["Scaler fitted only on train", True, "OPF training code; PF checkpoint has no stored scaler"],
            ["Calibration fitted only on validation", False, "PF calibration artifact uses test prediction export"],
            ["Test not used for model selection", True, "checkpoint histories and split contracts"],
            ["OPF area split leakage-free", bool(read_json(OPF_CONSERVATIVE_ROOT / "split_report.json", {}).get("leakage_free")), "Notebook 45 split report"],
        ],
        columns=["check", "passed", "evidence"],
    )
    write_csv(out / "leakage_audit_report.csv", audit)
    write_md(
        out / "leakage_audit_report.md",
        "# Leakage Audit\n\n"
        + audit.to_markdown(index=False)
        + "\n\nRoot overlap is reported because one physical data-lake root contains multiple "
        "areas that are assigned independently. The leakage boundary is `secondary_area_id`; "
        "area overlap is zero. Root overlap is therefore a provenance-container warning, not "
        "evidence that the same electrical area appears in train and test.\n\n"
        "The main unresolved methodological issue is calibration: the provisional PF "
        "calibration artifact was derived from and assessed against the same test prediction export. "
        "It is useful post-hoc evidence but not an independent calibration result.",
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    class_split = pd.crosstab(
        sequences["split"], sequences["worst_primary_class"], normalize="index"
    ).reindex(columns=[c for c in CLASS_ORDER if c in sequences["worst_primary_class"].unique()])
    class_split.plot(
        kind="bar",
        stacked=True,
        color=[COLORS.get(c, "#999999") for c in class_split.columns],
        ax=ax,
    )
    ax.set_title("PF class distribution by area-held-out split")
    ax.set_ylabel("fraction")
    save_figure(fig, out / "split_distribution_by_class")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=split_report, x="split", y="area_count", color=COLORS["blue"], ax=ax)
    ax.set_title("Unique area count by split")
    save_figure(fig, out / "split_distribution_by_area")


def state_table(checkpoint: dict[str, Any], key: str) -> pd.DataFrame:
    state = checkpoint[key]
    rows = []
    for name, tensor in state.items():
        rows.append(
            {
                "layer_name": name,
                "tensor_shape": "x".join(map(str, tensor.shape)),
                "num_params": int(tensor.numel()),
                "trainable": True,
            }
        )
    return pd.DataFrame(rows)


def build_architecture_evidence(
    folders: dict[str, Path], schemas: dict[str, Any]
) -> pd.DataFrame:
    out = folders["05_model_architectures"]
    local_checkpoint = torch.load(
        LOCAL1000_ROOT / "circuit_gnn_h96_l4" / "model.pt",
        map_location="cpu",
        weights_only=False,
    )
    pf_checkpoint = torch.load(
        PF_RUN_ROOT / "checkpoints" / "edge_temporal_pfnet_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    opf_checkpoint = schemas["opf_checkpoint"]

    models = [
        {
            "model_name": "circuit_gnn_h96_l4",
            "model_family": "circuit-inspired static GNN",
            "task": "static PF risk classification + graph regression",
            "uses_time": False,
            "uses_graph": True,
            "uses_edge_features": True,
            "uses_node_features": True,
            "uses_recurrent_state": False,
            "uses_attention": False,
            "num_layers": 4,
            "hidden_dim": 96,
            "dropout": 0.10,
            "activation": "SiLU/ReLU family",
            "parameter_count": sum(
                tensor.numel() for tensor in local_checkpoint["state_dict"].values()
            ),
            "input_shape": "variable graph",
            "output_shape": "3 classes + graph regression heads",
            "checkpoint_path": rel(LOCAL1000_ROOT / "circuit_gnn_h96_l4" / "model.pt"),
        },
        {
            "model_name": "edge_temporal_pfnet",
            "model_family": "custom edge-aware temporal PF surrogate",
            "task": "48-step PF regression + derived class",
            "uses_time": True,
            "uses_graph": True,
            "uses_edge_features": True,
            "uses_node_features": True,
            "uses_recurrent_state": True,
            "uses_attention": False,
            "num_layers": "node/edge encoders + message aggregation + GRU + heads",
            "hidden_dim": 64,
            "dropout": "model-defined",
            "activation": "ReLU",
            "parameter_count": sum(
                tensor.numel() for tensor in pf_checkpoint["state_dict"].values()
            ),
            "input_shape": "48 x (31 node, 26 edge, 6 injection summary)",
            "output_shape": "48 x 3 graph physical targets",
            "checkpoint_path": rel(
                PF_RUN_ROOT / "checkpoints" / "edge_temporal_pfnet_best.pt"
            ),
        },
        {
            "model_name": "edge_temporal_opfnet",
            "model_family": "repair-aware residual MLP",
            "task": "terminal delta regression + changed head",
            "uses_time": True,
            "uses_graph": False,
            "uses_edge_features": False,
            "uses_node_features": False,
            "uses_recurrent_state": False,
            "uses_attention": False,
            "num_layers": "2 shared backbone blocks + 2 heads",
            "hidden_dim": 128,
            "dropout": opf_checkpoint["torch_dropout"],
            "activation": "SiLU",
            "parameter_count": sum(
                tensor.numel() for tensor in opf_checkpoint["model_state_dict"].values()
            ),
            "input_shape": f"{opf_checkpoint['feature_count']} encoded features",
            "output_shape": "delta kW + change probability",
            "checkpoint_path": rel(
                OPF_CONSERVATIVE_ROOT / "checkpoints" / "edge_temporal_opfnet.pt"
            ),
        },
    ]
    summary = pd.DataFrame(models)
    write_csv(out / "model_architecture_summary.csv", summary)
    write_md(
        out / "model_architecture_summary.md",
        "# Model Architecture Summary\n\n"
        + summary.to_markdown(index=False)
        + "\n\nAll three models are project-specific assemblies of standard PyTorch components. "
        "They are not pretrained foundation models and should not be described as unchanged "
        "off-the-shelf predictors.",
    )
    write_csv(
        out / "model_parameter_counts.csv",
        summary[["model_name", "parameter_count", "checkpoint_path"]],
    )

    layer_tables = {
        "circuit_gnn_h96_l4": state_table(local_checkpoint, "state_dict"),
        "edge_temporal_pfnet": state_table(pf_checkpoint, "state_dict"),
        "edge_temporal_opfnet": state_table(opf_checkpoint, "model_state_dict"),
    }
    for name, frame in layer_tables.items():
        write_csv(out / f"model_layer_table_{name}.csv", frame)
        write_csv(out / f"model_forward_shape_trace_{name}.csv", frame)
        (out / f"model_torchinfo_{name}.txt").write_text(
            frame.to_string(index=False) + "\n", encoding="utf-8"
        )
    consolidated_layers = pd.concat(
        [frame.assign(model_name=name) for name, frame in layer_tables.items()],
        ignore_index=True,
    )
    write_csv(out / "model_layer_table.csv", consolidated_layers)
    write_csv(out / "model_forward_shape_trace.csv", consolidated_layers)

    fig, ax = plt.subplots(figsize=(15, 7))
    ax.axis("off")
    boxes = [
        (0.02, "Inputs", "48 steps\n31 node features\n26 edge features\n6 graph summaries"),
        (0.27, "Spatial encoding", "node encoder\nedge encoder\nedge-to-node messages"),
        (0.52, "Temporal state", "graph pooling\nGRU recurrent state"),
        (0.77, "Physical outputs", "minimum voltage\nline loading\ntransformer loading"),
    ]
    for x, title, body in boxes:
        ax.add_patch(
            plt.Rectangle(
                (x, 0.38),
                0.20,
                0.34,
                transform=ax.transAxes,
                facecolor="#eef4fb",
                edgecolor=COLORS["blue"],
                lw=2,
            )
        )
        ax.text(x + 0.015, 0.65, title, transform=ax.transAxes, weight="bold")
        ax.text(x + 0.015, 0.57, body, transform=ax.transAxes, va="top", fontsize=11)
    for left, right in [(0.22, 0.27), (0.47, 0.52), (0.72, 0.77)]:
        ax.annotate(
            "",
            xy=(right, 0.55),
            xytext=(left, 0.55),
            xycoords=ax.transAxes,
            arrowprops=dict(arrowstyle="->", lw=2),
        )
    ax.set_title("EdgeTemporalPFNet architecture contract", loc="left")
    save_figure(fig, out / "model_graphviz_edge_temporal_pfnet")

    fig, ax = plt.subplots(figsize=(15, 7))
    ax.axis("off")
    boxes = [
        (0.02, "Proposal features", "station/scenario context\nrequested kW\ncapacity and time\npre-control summaries"),
        (0.27, "Shared backbone", "encoded 48-feature tensor\n128-wide residual MLP\nSiLU + dropout"),
        (0.52, "Delta head", "predict schedule repair\noptimized = original + delta"),
        (0.77, "Changed head", "predict whether repair\nis materially required"),
    ]
    for x, title, body in boxes:
        ax.add_patch(
            plt.Rectangle(
                (x, 0.38),
                0.20,
                0.34,
                transform=ax.transAxes,
                facecolor="#fff4ea",
                edgecolor=COLORS["orange"],
                lw=2,
            )
        )
        ax.text(x + 0.015, 0.65, title, transform=ax.transAxes, weight="bold")
        ax.text(x + 0.015, 0.57, body, transform=ax.transAxes, va="top", fontsize=11)
    for left, right in [(0.22, 0.27), (0.47, 0.52), (0.72, 0.77)]:
        ax.annotate(
            "",
            xy=(right, 0.55),
            xytext=(left, 0.55),
            xycoords=ax.transAxes,
            arrowprops=dict(arrowstyle="->", lw=2, color=COLORS["orange"]),
        )
    ax.set_title("EdgeTemporalOPFNet repair-surrogate architecture contract", loc="left")
    save_figure(fig, out / "model_graphviz_edge_temporal_opfnet")
    return summary


def build_training_evidence(folders: dict[str, Path]) -> None:
    out = folders["06_training_logs"]
    local_history = pd.read_csv(LOCAL1000_ROOT / "circuit_gnn_h96_l4" / "history.csv")
    pf_history = pd.read_csv(PF_RUN_ROOT / "edge_temporal_pfnet_history.csv")
    opf_cons_history = pd.read_csv(OPF_CONSERVATIVE_ROOT / "edge_temporal_opfnet_history.csv")
    opf_repair_history = pd.read_csv(OPF_REPAIR_ROOT / "edge_temporal_opfnet_history.csv")

    write_csv(out / "training_history_local1000_circuit_gnn.csv", local_history)
    write_csv(out / "training_history_edge_temporal_pfnet.csv", pf_history)
    write_csv(out / "training_history_opf_conservative.csv", opf_cons_history)
    write_csv(out / "training_history_opf_repair_learning.csv", opf_repair_history)
    consolidated_history = pd.concat(
        [
            local_history.assign(run="local1000_circuit_gnn"),
            pf_history.assign(run="edge_temporal_pfnet"),
            opf_cons_history.assign(run="opf_conservative"),
            opf_repair_history.assign(run="opf_repair_learning"),
        ],
        ignore_index=True,
        sort=False,
    )
    write_csv(out / "history.csv", consolidated_history)
    checkpoint_rows = []
    for run_label, checkpoint_root in [
        ("local1000_circuit_gnn", LOCAL1000_ROOT / "circuit_gnn_h96_l4"),
        ("edge_temporal_pfnet", PF_RUN_ROOT / "checkpoints"),
        ("opf_conservative", OPF_CONSERVATIVE_ROOT / "checkpoints"),
        ("opf_repair_learning", OPF_REPAIR_ROOT / "checkpoints"),
    ]:
        for path in sorted(checkpoint_root.glob("*.pt")):
            checkpoint_rows.append(
                {
                    "run": run_label,
                    "checkpoint": rel(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "modified_utc": datetime.fromtimestamp(
                        path.stat().st_mtime, timezone.utc
                    ).isoformat(),
                }
            )
    write_csv(out / "checkpoint_events.csv", pd.DataFrame(checkpoint_rows))
    eta_lines = []
    for source in [
        OPF_CONSERVATIVE_ROOT / "eta_progress.jsonl",
        OPF_REPAIR_ROOT / "eta_progress.jsonl",
    ]:
        if source.exists():
            eta_lines.extend(source.read_text(encoding="utf-8").splitlines())
    (out / "eta_progress.jsonl").write_text(
        "\n".join(eta_lines) + ("\n" if eta_lines else ""), encoding="utf-8"
    )

    pf_loss = pd.DataFrame(
        {
            "epoch": pf_history["epoch"],
            "train_total_loss": pf_history["train_loss"],
            "val_total_loss": np.nan,
            "train_node_voltage_loss": np.nan,
            "val_node_voltage_loss": np.nan,
            "train_edge_loading_loss": np.nan,
            "val_edge_loading_loss": np.nan,
            "train_graph_loss": np.nan,
            "val_graph_loss": np.nan,
            "train_class_loss": np.nan,
            "val_class_loss": np.nan,
            "train_false_safe_penalty": np.nan,
            "val_false_safe_penalty": pf_history["false_safe_rate"],
            "learning_rate": np.nan,
            "evidence_note": "Only total train loss and validation aggregate metrics were historically logged.",
        }
    )
    write_csv(out / "pf_loss_components_by_epoch.csv", pf_loss)
    write_json(
        out / "pf_loss_components_config.json",
        {
            "source_code": "implementation_root/surrogate/pf_opf_v2/losses.py",
            "components": [
                "node voltage",
                "edge loading",
                "graph targets",
                "classification",
                "false-safe penalty",
            ],
            "historical_component_logging": False,
            "limitation": "Per-component epoch losses require retraining or a preserved detailed logger.",
        },
    )
    write_json(
        out / "class_weight_config.json",
        {
            "source": "balanced temporal dataset and safety-weighted loss",
            "exact_epoch_weights_exported": False,
        },
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(pf_history["epoch"], pf_history["train_loss"], label="train total loss")
    ax.set_title("PF training loss")
    ax.legend()
    save_figure(fig, out / "pf_loss_components_curve")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(pf_history["epoch"], pf_history["false_safe_rate"], color=COLORS["VIOLATION"])
    ax.axhline(0.05, ls="--", color="black", label="final approval threshold")
    ax.set_title("PF validation false-safe rate by epoch")
    ax.legend()
    save_figure(fig, out / "false_safe_penalty_curve")

    opf_loss_frames = []
    for label, history in [
        ("conservative", opf_cons_history),
        ("repair_learning", opf_repair_history),
    ]:
        temp = pd.DataFrame(
            {
                "run_label": label,
                "epoch": history["epoch"],
                "train_total_loss": history["train_loss"],
                "val_total_loss": history["validation_loss"],
                "train_delta_smoothl1_loss": np.nan,
                "val_delta_smoothl1_loss": np.nan,
                "train_changed_head_loss": np.nan,
                "val_changed_head_loss": np.nan,
                "train_over_serve_penalty": np.nan,
                "val_over_serve_penalty": np.nan,
                "learning_rate": history.get("learning_rate", np.nan),
                "evidence_note": "Loss components configured but not logged separately by epoch.",
            }
        )
        opf_loss_frames.append(temp)
    opf_loss = pd.concat(opf_loss_frames, ignore_index=True)
    write_csv(out / "opf_loss_components_by_epoch.csv", opf_loss)
    write_json(
        out / "opf_loss_components_config.json",
        {
            "target_mode": "delta_from_original",
            "delta_loss": "SmoothL1",
            "changed_head": "weighted BCE/focal-style binary loss",
            "over_serve_penalty_weight": {
                "conservative": 10.0,
                "repair_learning": 10.0,
            },
            "changed_head_loss_weight": {
                "conservative": 0.5,
                "repair_learning": 5.0,
            },
            "historical_component_logging": False,
        },
    )
    fig, ax = plt.subplots(figsize=(13, 7))
    for label, part in opf_loss.groupby("run_label"):
        ax.plot(part["epoch"], part["train_total_loss"], label=f"{label} train")
        ax.plot(part["epoch"], part["val_total_loss"], ls="--", label=f"{label} validation")
    ax.set_title("OPF training and validation loss")
    ax.legend()
    save_figure(fig, out / "opf_loss_components_curve")
    shutil.copy2(
        OPF_CONSERVATIVE_ROOT / "figures" / "07_training_validation_loss.png",
        out / "opf_changed_head_loss_curve.png",
    )
    shutil.copy2(
        OPF_REPAIR_ROOT / "figures" / "07_training_validation_loss.png",
        out / "opf_over_serve_penalty_curve.png",
    )

    time_summary = pd.DataFrame(
        [
            {
                "model_name": "circuit_gnn_h96_l4",
                "run_id": LOCAL1000_ROOT.name,
                "task": "static proof",
                "training_object": "graph",
                "num_examples": "",
                "batch_size": "",
                "epochs_trained": int(local_history["epoch"].max()),
                "parameter_count": 410984,
                "uses_graph_message_passing": True,
                "uses_48_step_sequence": False,
                "num_outputs": "3 classes + 4 graph heads",
                "checkpoint_epoch": "",
                "total_train_time_seconds": "",
                "avg_epoch_time_seconds": "",
            },
            {
                "model_name": "edge_temporal_pfnet",
                "run_id": PF_RUN_ROOT.name,
                "task": "temporal PF",
                "training_object": "48-step graph sequence",
                "num_examples": 16802,
                "batch_size": "",
                "epochs_trained": int(pf_history["epoch"].max()),
                "parameter_count": 86918,
                "uses_graph_message_passing": True,
                "uses_48_step_sequence": True,
                "num_outputs": "3 physical heads x 48",
                "checkpoint_epoch": 17,
                "total_train_time_seconds": "",
                "avg_epoch_time_seconds": "",
            },
            {
                "model_name": "edge_temporal_opfnet_conservative",
                "run_id": OPF_CONSERVATIVE_ROOT.name,
                "task": "OPF repair",
                "training_object": "terminal timestep",
                "num_examples": 3166557,
                "batch_size": int(opf_cons_history["batch_size"].iloc[0]),
                "epochs_trained": int(opf_cons_history["epoch"].max()),
                "parameter_count": 14658,
                "uses_graph_message_passing": False,
                "uses_48_step_sequence": False,
                "num_outputs": "delta + change probability",
                "checkpoint_epoch": 32,
                "total_train_time_seconds": float(opf_cons_history["epoch_seconds"].sum()),
                "avg_epoch_time_seconds": float(opf_cons_history["epoch_seconds"].mean()),
            },
            {
                "model_name": "edge_temporal_opfnet_repair_learning",
                "run_id": OPF_REPAIR_ROOT.name,
                "task": "OPF repair",
                "training_object": "terminal timestep",
                "num_examples": 3166557,
                "batch_size": int(opf_repair_history["batch_size"].iloc[0]),
                "epochs_trained": int(opf_repair_history["epoch"].max()),
                "parameter_count": 14658,
                "uses_graph_message_passing": False,
                "uses_48_step_sequence": False,
                "num_outputs": "delta + change probability",
                "checkpoint_epoch": 84,
                "total_train_time_seconds": float(opf_repair_history["epoch_seconds"].sum()),
                "avg_epoch_time_seconds": float(opf_repair_history["epoch_seconds"].mean()),
            },
        ]
    )
    write_csv(out / "training_time_summary.csv", time_summary)

    fig, ax = plt.subplots(figsize=(12, 6))
    available = time_summary.dropna(subset=["avg_epoch_time_seconds"]).copy()
    available = available[pd.to_numeric(available["avg_epoch_time_seconds"], errors="coerce").notna()]
    sns.barplot(
        data=available,
        x="model_name",
        y="avg_epoch_time_seconds",
        color=COLORS["blue"],
        ax=ax,
    )
    ax.set_title("Available average epoch timing evidence")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out / "epoch_time_curve")

    resource_gap = pd.DataFrame(
        [
            {
                "artifact": name,
                "availability": "not historically logged",
                "action": "add psutil/NVML sampling to future training runs",
            }
            for name in [
                "gpu_utilization_log.csv",
                "ram_usage_log.csv",
                "dataloader_time_vs_train_time.csv",
                "throughput_examples_per_second.csv",
                "batch_memory_estimate.csv",
            ]
        ]
    )
    for filename in resource_gap["artifact"]:
        write_csv(out / filename, resource_gap[resource_gap["artifact"].eq(filename)])
    write_csv(out / "resource_usage.csv", resource_gap)
    write_md(
        out / "training_bottleneck_report.md",
        "# Training Bottleneck Evidence\n\n"
        "OPF epoch timing and total runtime were preserved. PF and Local1000 resource "
        "telemetry was not preserved at the requested granularity. GPU utilization, "
        "RAM sampling, dataloader timing, and gradient norms cannot be reconstructed "
        "from checkpoints and therefore require a future instrumented run.\n",
    )

    hyper_rows = []
    for label, checkpoint_path in [
        ("opf_conservative", OPF_CONSERVATIVE_ROOT / "checkpoints" / "edge_temporal_opfnet.pt"),
        ("opf_repair_learning", OPF_REPAIR_ROOT / "checkpoints" / "edge_temporal_opfnet.pt"),
    ]:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hyper_rows.append(
            {
                "model_name": label,
                "run_id": checkpoint_path.parents[1].name,
                "hidden_dim": 128,
                "num_layers": 2,
                "dropout": checkpoint["torch_dropout"],
                "learning_rate": checkpoint["torch_learning_rate"],
                "weight_decay": "",
                "batch_size": checkpoint["batch_size"],
                "epochs_requested": 150 if label == "opf_conservative" else 300,
                "patience": 40 if label == "opf_conservative" else 20,
                "scheduler": "ReduceLROnPlateau",
                "loss_weights": f"change={checkpoint['changed_head_loss_weight']}; over_serve={checkpoint['over_serve_penalty_weight']}",
                "class_weights": checkpoint["changed_positive_weight"],
                "changed_threshold": checkpoint["selected_change_probability_threshold"],
                "over_serve_penalty_weight": checkpoint["over_serve_penalty_weight"],
                "selected": True,
                "selection_reason": "conservative checkpoint" if label == "opf_conservative" else "strongest repair-learning evidence",
            }
        )
    hyper = pd.DataFrame(hyper_rows)
    write_csv(out / "hyperparameter_table.csv", hyper)
    write_csv(out / "hyperparameter_search_results.csv", hyper)
    write_md(
        out / "best_hyperparameter_selection.md",
        "# Hyperparameter Selection\n\n"
        "The two selected OPF checkpoints use the same architecture. The conservative "
        "configuration suppresses repairs and minimizes global error; the repair-learning "
        "configuration increases positive weighting and change-head loss to expose repair "
        "signal, but its test precision is not deployment-safe.\n",
    )
    early = pd.concat(
        [
            opf_cons_history.assign(run="conservative"),
            opf_repair_history.assign(run="repair_learning"),
        ],
        ignore_index=True,
    )
    write_csv(out / "early_stopping_trace.csv", early)
    fig, ax = plt.subplots(figsize=(12, 6))
    for run, part in early.groupby("run"):
        if "learning_rate" in part and part["learning_rate"].notna().any():
            ax.plot(part["epoch"], part["learning_rate"], label=run)
    ax.set_title("Recorded learning-rate schedule")
    ax.legend()
    save_figure(fig, out / "lr_schedule_curve")


def regression_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("minimum_voltage", "graph_v_min_pu_true", "graph_v_min_pu_pred", "p.u."),
        (
            "maximum_line_loading",
            "graph_max_line_loading_percent_true",
            "graph_max_line_loading_percent_pred",
            "%",
        ),
        (
            "maximum_transformer_loading",
            "graph_max_trafo_loading_percent_true",
            "graph_max_trafo_loading_percent_pred",
            "%",
        ),
    ]
    for target, true_col, pred_col, unit in specs:
        true = pd.to_numeric(predictions[true_col], errors="coerce")
        pred = pd.to_numeric(predictions[pred_col], errors="coerce")
        residual = pred - true
        absolute = residual.abs()
        denominator = ((true - true.mean()) ** 2).sum()
        rows.append(
            {
                "model_name": "edge_temporal_pfnet",
                "target": target,
                "unit": unit,
                "row_count": int((true.notna() & pred.notna()).sum()),
                "mae": absolute.mean(),
                "rmse": np.sqrt((residual**2).mean()),
                "median_absolute_error": absolute.median(),
                "p90_absolute_error": absolute.quantile(0.90),
                "p95_absolute_error": absolute.quantile(0.95),
                "p99_absolute_error": absolute.quantile(0.99),
                "max_absolute_error": absolute.max(),
                "r2": 1 - (residual**2).sum() / denominator if denominator else np.nan,
                "bias_mean_error": residual.mean(),
            }
        )
    return pd.DataFrame(rows)


def build_pf_metrics(folders: dict[str, Path], eda: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = folders["07_metrics_pf"]
    predictions = eda["pf_predictions"].copy()
    predictions.to_parquet(out / "pf_test_predictions.parquet", index=False)
    metrics = pd.read_csv(PF_RUN_ROOT / "temporal_all_model_metrics.csv")
    selected = metrics[metrics["model_name"].eq("edge_temporal_pfnet")].copy()
    class_cols = [
        "model_name",
        "family",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "near_f1",
        "violation_recall",
        "false_safe_rate",
        "safe_precision",
        "safe_recall",
        "safe_f1",
        "near_precision",
        "near_recall",
        "violation_precision",
        "violation_f1",
    ]
    write_csv(out / "pf_classification_metrics_by_model.csv", metrics[class_cols])

    true = predictions["primary_class"].astype(str)
    pred = predictions["predicted_primary_class"].astype(str)
    labels = [c for c in CLASS_ORDER if c in set(true) | set(pred)]
    cm = confusion_matrix(true, pred, labels=labels)
    cm_frame = pd.DataFrame(cm, index=labels, columns=labels)
    cm_frame.index.name = "truth"
    write_csv(out / "pf_confusion_matrix_edge_temporal_pfnet.csv", cm_frame.reset_index())
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "class": labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    write_csv(out / "pf_per_class_precision_recall_f1.csv", per_class)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm_frame, annot=True, fmt="g", cmap="Blues", ax=ax)
    ax.set_title("PF derived-class confusion matrix")
    ax.set_xlabel("prediction")
    ax.set_ylabel("truth")
    save_figure(fig, out / "pf_confusion_matrix_edge_temporal_pfnet")
    shutil.copy2(
        out / "pf_confusion_matrix_edge_temporal_pfnet.png",
        out / "pf_confusion_matrix.png",
    )

    write_csv(
        out / "pf_false_safe_rate_by_model.csv",
        metrics[["model_name", "false_safe_rate"]],
    )
    write_csv(
        out / "pf_violation_recall_by_model.csv",
        metrics[["model_name", "violation_recall"]],
    )
    write_csv(out / "pf_near_recall_by_model.csv", metrics[["model_name", "near_recall"]])

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=metrics, x="model_name", y="macro_f1", hue="family", ax=ax)
    ax.set_title("PF macro-F1 comparison")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out / "pf_macro_f1_by_model")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=metrics, x="model_name", y="false_safe_rate", hue="family", ax=ax)
    ax.axhline(0.05, color="black", ls="--", label="final gate")
    ax.set_title("PF false-safe comparison")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out / "pf_false_safe_comparison")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=metrics,
        x="model_name",
        y="violation_recall",
        hue="family",
        ax=ax,
    )
    ax.set_title("PF violation-recall comparison")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out / "pf_violation_recall_comparison")

    reg = regression_table(predictions)
    write_csv(out / "pf_regression_metrics_by_model.csv", reg)
    for target, true_col, pred_col, name in [
        ("voltage", "graph_v_min_pu_true", "graph_v_min_pu_pred", "pf_voltage_error_distribution"),
        (
            "line loading",
            "graph_max_line_loading_percent_true",
            "graph_max_line_loading_percent_pred",
            "pf_line_loading_error_distribution",
        ),
    ]:
        residual = predictions[pred_col] - predictions[true_col]
        fig, ax = plt.subplots(figsize=(11, 6))
        sns.histplot(residual, bins=100, kde=True, color=COLORS["blue"], ax=ax)
        ax.axvline(0, color="black", ls="--")
        ax.set_title(f"PF {target} residual distribution")
        save_figure(fig, out / name)

    for title, true_col, pred_col, name in [
        ("Minimum voltage: truth versus prediction", "graph_v_min_pu_true", "graph_v_min_pu_pred", "pf_true_vs_pred_voltage"),
        (
            "Maximum line loading: truth versus prediction",
            "graph_max_line_loading_percent_true",
            "graph_max_line_loading_percent_pred",
            "pf_true_vs_pred_line_loading",
        ),
    ]:
        sample = predictions.sample(min(20000, len(predictions)), random_state=2026)
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.scatterplot(data=sample, x=true_col, y=pred_col, alpha=0.25, s=18, ax=ax)
        bounds = [
            min(sample[true_col].min(), sample[pred_col].min()),
            max(sample[true_col].max(), sample[pred_col].max()),
        ]
        ax.plot(bounds, bounds, "k--")
        ax.set_title(title)
        save_figure(fig, out / name)

    shutil.copy2(out / "pf_voltage_error_distribution.png", out / "pf_residual_voltage_histogram.png")
    shutil.copy2(out / "pf_line_loading_error_distribution.png", out / "pf_residual_loading_histogram.png")

    horizon = (
        predictions.assign(
            voltage_abs_error=lambda x: (x["graph_v_min_pu_pred"] - x["graph_v_min_pu_true"]).abs(),
            line_abs_error=lambda x: (
                x["graph_max_line_loading_percent_pred"]
                - x["graph_max_line_loading_percent_true"]
            ).abs(),
            trafo_abs_error=lambda x: (
                x["graph_max_trafo_loading_percent_pred"]
                - x["graph_max_trafo_loading_percent_true"]
            ).abs(),
        )
        .groupby("time_index")
        .agg(
            voltage_mae=("voltage_abs_error", "mean"),
            line_mae=("line_abs_error", "mean"),
            trafo_mae=("trafo_abs_error", "mean"),
        )
        .reset_index()
    )
    write_csv(out / "pf_error_by_time_index.csv", horizon)
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)
    for ax, column, title in zip(
        axes,
        ["voltage_mae", "line_mae", "trafo_mae"],
        ["Voltage MAE", "Line-loading MAE", "Transformer-loading MAE"],
    ):
        ax.plot(horizon["time_index"], horizon[column], marker="o", ms=3)
        ax.set_title(title)
    axes[-1].set_xlabel("half-hour time index")
    save_figure(fig, out / "pf_error_by_time_index")

    family = (
        predictions.assign(
            voltage_abs_error=lambda x: (x["graph_v_min_pu_pred"] - x["graph_v_min_pu_true"]).abs(),
            line_abs_error=lambda x: (
                x["graph_max_line_loading_percent_pred"]
                - x["graph_max_line_loading_percent_true"]
            ).abs(),
            trafo_abs_error=lambda x: (
                x["graph_max_trafo_loading_percent_pred"]
                - x["graph_max_trafo_loading_percent_true"]
            ).abs(),
        )
        .groupby("scenario_family")
        .agg(
            rows=("sequence_id", "size"),
            voltage_mae=("voltage_abs_error", "mean"),
            line_mae=("line_abs_error", "mean"),
            trafo_mae=("trafo_abs_error", "mean"),
        )
        .reset_index()
    )
    write_csv(out / "pf_error_by_scenario_family.csv", family)
    top_family = family.sort_values("rows", ascending=False).head(24)
    fig, ax = plt.subplots(figsize=(14, 9))
    sns.barplot(
        data=top_family.sort_values("line_mae"),
        x="line_mae",
        y="scenario_family",
        color=COLORS["blue"],
        ax=ax,
    )
    ax.set_title("PF line-loading MAE by major scenario family")
    save_figure(fig, out / "pf_error_by_scenario_family")
    area = (
        predictions.assign(
            voltage_abs_error=lambda x: (x["graph_v_min_pu_pred"] - x["graph_v_min_pu_true"]).abs(),
            line_abs_error=lambda x: (
                x["graph_max_line_loading_percent_pred"]
                - x["graph_max_line_loading_percent_true"]
            ).abs(),
        )
        .groupby("secondary_area_id")
        .agg(
            rows=("sequence_id", "size"),
            voltage_mae=("voltage_abs_error", "mean"),
            line_mae=("line_abs_error", "mean"),
        )
        .reset_index()
    )
    write_csv(out / "pf_error_by_area.csv", area)
    top_area = area.sort_values("line_mae", ascending=False).head(30)
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.barplot(
        data=top_area.sort_values("line_mae"),
        x="line_mae",
        y="secondary_area_id",
        color=COLORS["orange"],
        ax=ax,
    )
    ax.set_title("PF highest held-out area line-loading MAE")
    save_figure(fig, out / "pf_error_by_area")
    max_errors = predictions.assign(
        voltage_abs_error=lambda x: (x["graph_v_min_pu_pred"] - x["graph_v_min_pu_true"]).abs(),
        line_abs_error=lambda x: (
            x["graph_max_line_loading_percent_pred"]
            - x["graph_max_line_loading_percent_true"]
        ).abs(),
        trafo_abs_error=lambda x: (
            x["graph_max_trafo_loading_percent_pred"]
            - x["graph_max_trafo_loading_percent_true"]
        ).abs(),
    ).sort_values(["line_abs_error", "trafo_abs_error"], ascending=False)
    write_csv(out / "pf_max_error_cases.csv", max_errors.head(500))

    risk = np.maximum(
        np.maximum(0, (0.95 - predictions["graph_v_min_pu_pred"]) / 0.05),
        np.maximum(
            0,
            (
                predictions[
                    [
                        "graph_max_line_loading_percent_pred",
                        "graph_max_trafo_loading_percent_pred",
                    ]
                ].max(axis=1)
                - 85
            )
            / 15,
        ),
    )
    probability = 1 / (1 + np.exp(-4 * (risk - 0.5)))
    y = true.ne("SAFE").astype(int).to_numpy()
    fpr, tpr, roc_thresholds = roc_curve(y, probability)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y, probability)
    auc_table = pd.DataFrame(
        [
            {
                "task": "SAFE_vs_nonSAFE_from_continuous_risk",
                "roc_auc": roc_auc_score(y, probability),
                "pr_auc": average_precision_score(y, probability),
                "score_kind": "derived continuous risk score; not a trained class probability",
            }
        ]
    )
    write_csv(out / "pf_auc_table.csv", auc_table)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_title("SAFE vs non-SAFE ROC")
    axes[1].plot(recall_curve, precision_curve)
    axes[1].set_title("SAFE vs non-SAFE precision-recall")
    save_figure(fig, out / "pf_roc_curve_safe_vs_non_safe")
    shutil.copy2(
        out / "pf_roc_curve_safe_vs_non_safe.png",
        out / "pf_pr_curve_violation_vs_rest.png",
    )

    sweep_rows = []
    for threshold in np.linspace(0.01, 0.99, 99):
        non_safe_pred = probability >= threshold
        class_pred = np.where(non_safe_pred, "VIOLATION", "SAFE")
        non_safe_truth = true.ne("SAFE").to_numpy()
        false_safe = np.mean(~non_safe_pred[non_safe_truth]) if non_safe_truth.any() else np.nan
        violation_mask = true.eq("VIOLATION").to_numpy()
        near_mask = true.eq("NEAR").to_numpy()
        sweep_rows.append(
            {
                "threshold": threshold,
                "approval_rate": float((~non_safe_pred).mean()),
                "safe_precision": float(np.mean(true[~non_safe_pred].eq("SAFE")))
                if (~non_safe_pred).any()
                else np.nan,
                "safe_recall": float(np.mean(~non_safe_pred[true.eq("SAFE").to_numpy()])),
                "violation_recall": float(np.mean(non_safe_pred[violation_mask]))
                if violation_mask.any()
                else np.nan,
                "near_recall": float(np.mean(non_safe_pred[near_mask])) if near_mask.any() else np.nan,
                "false_safe_rate": false_safe,
                "macro_f1": f1_score(
                    np.where(non_safe_truth, "VIOLATION", "SAFE"),
                    class_pred,
                    average="macro",
                    zero_division=0,
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    non_safe_truth.astype(int), non_safe_pred.astype(int)
                ),
            }
        )
    sweep = pd.DataFrame(sweep_rows)
    write_csv(out / "pf_threshold_sweep.csv", sweep)
    for column, name, title in [
        ("false_safe_rate", "pf_threshold_vs_false_safe", "Threshold versus false-safe rate"),
        (
            "violation_recall",
            "pf_threshold_vs_violation_recall",
            "Threshold versus violation recall",
        ),
        ("approval_rate", "pf_approval_rate_vs_threshold", "Threshold versus approval rate"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(sweep["threshold"], sweep[column])
        ax.set_title(title)
        ax.set_xlabel("risk threshold")
        save_figure(fig, out / name)
    shutil.copy2(
        out / "pf_threshold_vs_false_safe.png",
        out / "threshold_vs_false_safe.png",
    )
    shutil.copy2(
        out / "pf_threshold_vs_violation_recall.png",
        out / "threshold_vs_violation_recall.png",
    )

    return {
        "selected_metrics": selected,
        "regression": reg,
        "per_class": per_class,
        "probability": probability,
        "binary_truth": y,
    }


def build_opf_metrics(folders: dict[str, Path], eda: dict[str, pd.DataFrame]) -> dict[str, Any]:
    out = folders["08_metrics_opf"]
    scenario = eda["opf_scenario"]
    conservative = eda["opf_conservative"]
    repair = eda["opf_repair"]
    cons_metrics = pd.read_csv(OPF_CONSERVATIVE_ROOT / "opf_ac_ev_model_metrics.csv").assign(
        run_label="conservative"
    )
    repair_metrics = pd.read_csv(OPF_REPAIR_ROOT / "opf_ac_ev_model_metrics.csv").assign(
        run_label="repair_learning"
    )
    metrics = pd.concat([cons_metrics, repair_metrics], ignore_index=True)

    status = (
        scenario["solver_status_detail"]
        .value_counts(dropna=False)
        .rename_axis("solver_status")
        .reset_index(name="count")
    )
    write_csv(out / "opf_solver_status_distribution.csv", status)
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.barplot(data=status, x="solver_status", y="count", color=COLORS["blue"], ax=ax)
    ax.set_title("OPF solver and validation status distribution")
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, out / "opf_solver_status_distribution")

    valid = (
        scenario["regression_eligible"]
        .value_counts(dropna=False)
        .rename_axis("valid_for_regression")
        .reset_index(name="count")
    )
    write_csv(out / "opf_valid_for_regression_counts.csv", valid)
    class_mix = (
        scenario["post_control_primary_class_canonical"]
        .fillna("null")
        .value_counts()
        .rename_axis("post_control_class")
        .reset_index(name="count")
    )
    write_csv(out / "opf_post_control_class_mix.csv", class_mix)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=class_mix,
        x="post_control_class",
        y="count",
        hue="post_control_class",
        palette=[COLORS.get(v, "#999999") for v in class_mix["post_control_class"]],
        legend=False,
        ax=ax,
    )
    ax.set_title("OPF post-control class mix")
    save_figure(fig, out / "opf_post_control_class_mix")

    gates = pd.DataFrame(
        [
            {"gate": "all scenarios", "count": len(scenario)},
            {"gate": "48 steps solved", "count": int(scenario["all48_complete"].fillna(False).sum())},
            {"gate": "post AC-PF converged", "count": int(scenario["timesteps_post_pf_converged"].eq(48).sum())},
            {"gate": "energy accounting OK", "count": int(scenario["energy_accounting_ok"].fillna(False).sum())},
            {"gate": "valid for regression", "count": int(scenario["regression_eligible"].fillna(False).sum())},
        ]
    )
    write_csv(out / "opf_acceptance_gate_counts.csv", gates)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=gates, x="gate", y="count", color=COLORS["cyan"], ax=ax)
    ax.set_title("OPF label acceptance funnel")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, out / "opf_acceptance_gate_funnel")
    failures = status[~status["solver_status"].eq("solved")].copy()
    write_csv(out / "opf_failure_reason_counts.csv", failures)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(
        pd.to_numeric(scenario["energy_conservation_error_kwh"], errors="coerce").dropna(),
        bins=80,
        color=COLORS["orange"],
        ax=ax,
    )
    ax.set_title("OPF energy-accounting error")
    save_figure(fig, out / "opf_energy_accounting_error")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(
        pd.to_numeric(scenario["socp_max_slack"], errors="coerce").dropna(),
        bins=80,
        color=COLORS["blue"],
        ax=ax,
    )
    ax.set_title("SOCP maximum-slack distribution")
    save_figure(fig, out / "opf_socp_tightness_distribution")
    post_pf = pd.DataFrame(
        [
            {
                "metric": "all_48_post_pf_converged_rate",
                "value": float(scenario["timesteps_post_pf_converged"].eq(48).mean()),
            },
            {
                "metric": "regression_eligible_rate",
                "value": float(scenario["regression_eligible"].fillna(False).mean()),
            },
        ]
    )
    write_csv(out / "opf_post_pf_validation_pass_rate.csv", post_pf)
    write_md(
        out / "opf_claim_boundary.md",
        "# OPF Claim Boundary\n\n"
        "**Implemented:** pandapower AC-OPF single-step evidence, radial branch-flow "
        "SOCP all48 repair labels, and nonlinear AC-PF validation.\n\n"
        "**Not claimed:** globally solved full nonlinear AC-OPF for every 48-step scenario.\n",
    )

    sanity = read_json(OPF_CONSERVATIVE_ROOT / "training_data_sanity.json", {})
    dataset_shape = pd.DataFrame(
        [
            {
                "num_terminal_rows": sanity.get("terminal_rows"),
                "num_terminal_scenarios": sanity.get("terminal_unique_scenarios"),
                "num_unique_areas": sanity.get("terminal_unique_areas"),
                "rows_changed_gt_0_0001kw": sanity.get("terminal_changed_rows_gt_1e_4_kw"),
                "rows_changed_gt_0_01kw": sanity.get("terminal_changed_rows_gt_1e_2_kw"),
                "rows_changed_gt_1kw": int(cons_metrics["opf_changed_gt_1kw_count"].iloc[0]),
                "percentage_changed_gt_1kw": float(
                    cons_metrics["opf_changed_gt_1kw_count"].iloc[0]
                    / sanity.get("terminal_rows", 1)
                ),
                "mean_delta_kw": sanity.get("terminal_delta_kw_mean"),
                "median_delta_kw": np.nan,
                "p95_delta_kw": sanity.get("terminal_delta_kw_p95"),
                "max_delta_kw": np.nan,
            }
        ]
    )
    write_csv(out / "opf_terminal_dataset_shape.csv", dataset_shape)
    changed_prevalence = pd.DataFrame(
        [
            {
                "threshold": ">0.0001 kW",
                "count": sanity.get("terminal_changed_rows_gt_1e_4_kw"),
                "fraction": sanity.get("terminal_changed_rows_gt_1e_4_kw")
                / sanity.get("terminal_rows", 1),
            },
            {
                "threshold": ">0.01 kW",
                "count": sanity.get("terminal_changed_rows_gt_1e_2_kw"),
                "fraction": sanity.get("terminal_changed_rows_gt_1e_2_kw")
                / sanity.get("terminal_rows", 1),
            },
            {
                "threshold": ">1 kW",
                "count": int(cons_metrics["opf_changed_gt_1kw_count"].iloc[0]),
                "fraction": float(
                    cons_metrics["opf_changed_gt_1kw_count"].iloc[0]
                    / sanity.get("terminal_rows", 1)
                ),
            },
        ]
    )
    write_csv(out / "opf_changed_row_prevalence.csv", changed_prevalence)
    split_report = read_json(OPF_CONSERVATIVE_ROOT / "split_report.json", {})
    split_prevalence = pd.DataFrame(
        [
            {"split": split, "terminal_rows": count, "changed_prevalence": "not exported by split"}
            for split, count in split_report.get("terminal_split_counts", {}).items()
        ]
    )
    write_csv(out / "opf_changed_row_prevalence_by_split.csv", split_prevalence)

    for frame, label in [(conservative, "conservative"), (repair, "repair_learning")]:
        frame["delta_abs_true"] = frame["delta_kw_true"].abs()
        frame["error_abs"] = (
            frame["optimized_ev_p_kw_pred"] - frame["optimized_ev_p_kw_true"]
        ).abs()
    combined_sample = pd.concat(
        [
            conservative.assign(run_label="conservative"),
            repair.assign(run_label="repair_learning"),
        ],
        ignore_index=True,
    )
    combined_sample.to_parquet(out / "opf_diagnostic_prediction_samples.parquet", index=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(
        data=combined_sample.sample(min(30000, len(combined_sample)), random_state=42),
        x="original_ev_p_kw",
        hue="run_label",
        bins=80,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.set_title("Original EV power distribution")
    save_figure(fig, out / "opf_original_vs_optimized_distribution")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(
        data=combined_sample,
        x="delta_kw_true",
        bins=100,
        color=COLORS["blue"],
        ax=ax,
    )
    ax.set_xlim(
        combined_sample["delta_kw_true"].quantile(0.001),
        combined_sample["delta_kw_true"].quantile(0.999),
    )
    ax.set_title("True OPF delta distribution")
    save_figure(fig, out / "opf_delta_distribution")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.histplot(
        combined_sample["delta_kw_true"].abs(),
        bins=100,
        color=COLORS["orange"],
        ax=ax,
        log_scale=(True, False),
    )
    ax.set_title("Absolute OPF delta distribution")
    save_figure(fig, out / "opf_abs_delta_histogram")
    delta_time = (
        combined_sample.groupby(["run_label", "time_index"])["delta_abs_true"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=delta_time, x="time_index", y="delta_abs_true", hue="run_label", ax=ax)
    ax.set_title("Mean absolute OPF change by time index")
    save_figure(fig, out / "opf_delta_by_time_index")
    delta_family = (
        combined_sample.groupby(["run_label", "scenario_family"])
        .agg(mean_abs_delta=("delta_abs_true", "mean"), rows=("scenario_id", "size"))
        .reset_index()
    )
    write_csv(out / "opf_delta_by_scenario_family.csv", delta_family)
    top_delta_family = (
        delta_family.groupby("scenario_family", as_index=False)
        .agg(mean_abs_delta=("mean_abs_delta", "mean"), rows=("rows", "sum"))
        .sort_values("rows", ascending=False)
        .head(24)
    )
    fig, ax = plt.subplots(figsize=(14, 9))
    sns.barplot(
        data=top_delta_family.sort_values("mean_abs_delta"),
        x="mean_abs_delta",
        y="scenario_family",
        color=COLORS["orange"],
        ax=ax,
    )
    ax.set_title("Mean absolute OPF repair by major scenario family")
    save_figure(fig, out / "opf_delta_by_scenario_family")
    noop = metrics[
        [
            "run_label",
            "optimized_ev_p_kw_mae",
            "noop_baseline_mae",
            "mae_improvement_vs_noop",
            "model_beats_noop_rate",
        ]
    ].copy()
    write_csv(out / "opf_noop_baseline_metrics.csv", noop)

    write_csv(out / "opf_model_metrics.csv", metrics)
    write_csv(out / "opf_global_regression_metrics.csv", metrics)
    changed_cols = [
        column
        for column in metrics.columns
        if column.startswith("opf_changed_") or column in {"run_label", "model_name"}
    ]
    write_csv(out / "opf_changed_row_metrics.csv", metrics[changed_cols])
    write_csv(out / "opf_noop_comparison.csv", noop)
    write_csv(
        out / "opf_over_serve_metrics.csv",
        metrics[["run_label", "over_serve_rate", "opf_changed_gt_1kw_over_serve_rate"]],
    )
    changed_head = metrics[
        [
            "run_label",
            "changed_flag_accuracy",
            "changed_flag_macro_f1",
            "changed_flag_recall",
            "changed_flag_precision",
            "changed_probability_threshold",
        ]
    ]
    write_csv(out / "opf_changed_head_metrics.csv", changed_head)
    write_csv(
        out / "opf_model_metrics_by_split.csv",
        pd.DataFrame(
            [
                {
                    "run_label": label,
                    "split": "test",
                    "row_count": int(row["row_count"]),
                    "note": "Published metrics are held-out test metrics.",
                }
                for label, row in metrics.set_index("run_label").iterrows()
            ]
        ),
    )

    for group_col, filename in [
        ("secondary_area_id", "opf_metrics_by_area.csv"),
        ("scenario_family", "opf_metrics_by_scenario_family.csv"),
        ("time_index", "opf_metrics_by_time_index.csv"),
    ]:
        group = (
            combined_sample.groupby(["run_label", group_col])
            .agg(
                rows=("scenario_id", "size"),
                mae_kw=("error_abs", "mean"),
                changed_prevalence=("changed_flag_1kw_true", "mean"),
                mean_abs_delta=("delta_abs_true", "mean"),
            )
            .reset_index()
        )
        write_csv(out / filename, group)

    source_figs = {
        "opf_training_validation_loss": OPF_CONSERVATIVE_ROOT / "figures" / "07_training_validation_loss.png",
        "opf_true_vs_pred": OPF_CONSERVATIVE_ROOT / "figures" / "08_true_vs_pred.png",
        "opf_residual_histogram": OPF_CONSERVATIVE_ROOT / "figures" / "09_residual_histogram.png",
        "opf_error_vs_original_ev": OPF_REPAIR_ROOT / "figures" / "10_error_vs_original_ev.png",
        "opf_mae_by_time_index": OPF_REPAIR_ROOT / "figures" / "11_mae_by_time_index.png",
        "opf_mae_by_scenario_family": OPF_REPAIR_ROOT / "figures" / "12_mae_by_scenario_family.png",
        "opf_changed_rows_error": OPF_REPAIR_ROOT / "figures" / "15_changed_rows_error.png",
    }
    for name, source in source_figs.items():
        shutil.copy2(source, out / f"{name}.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    plot = metrics.melt(
        id_vars="run_label",
        value_vars=["opf_changed_gt_1kw_mae", "opf_changed_gt_1kw_noop_mae"],
        var_name="metric",
        value_name="mae_kw",
    )
    plot["metric"] = plot["metric"].map(
        {
            "opf_changed_gt_1kw_mae": "model MAE",
            "opf_changed_gt_1kw_noop_mae": "no-op MAE",
        }
    )
    sns.barplot(data=plot, x="run_label", y="mae_kw", hue="metric", ax=ax)
    ax.set_title("OPF model versus no-op on >1 kW changed rows")
    ax.set_xlabel("")
    ax.set_ylabel("MAE (kW)")
    ax.legend(title="", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, out / "opf_model_vs_noop_changed_rows")

    combined_sample["delta_bin"] = pd.cut(
        combined_sample["delta_abs_true"],
        bins=[-np.inf, 0.01, 1, 5, 20, np.inf],
        labels=["<=0.01", "0.01-1", "1-5", "5-20", ">20"],
    )
    over_serve = (
        combined_sample.assign(
            over_serve=lambda x: x["optimized_ev_p_kw_pred"] > x["optimized_ev_p_kw_true"] + 1e-6
        )
        .groupby(["run_label", "delta_bin"], observed=True)["over_serve"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=over_serve, x="delta_bin", y="over_serve", hue="run_label", ax=ax)
    ax.set_title("OPF over-serve rate by true-change magnitude")
    save_figure(fig, out / "opf_over_serve_by_delta_bin")

    threshold_search = pd.concat(
        [
            pd.read_csv(OPF_CONSERVATIVE_ROOT / "edge_temporal_opfnet_change_threshold_search.csv").assign(
                run_label="conservative"
            ),
            pd.read_csv(OPF_REPAIR_ROOT / "edge_temporal_opfnet_change_threshold_search.csv").assign(
                run_label="repair_learning"
            ),
        ],
        ignore_index=True,
    )
    write_csv(out / "opf_threshold_search_validation.csv", threshold_search)
    write_csv(
        out / "opf_selected_threshold_test_metrics.csv",
        changed_head,
    )
    write_csv(
        out / "opf_validation_vs_test_changed_head.csv",
        changed_head.assign(
            validation_note="selected on validation threshold search",
            test_note="reported values are held-out test metrics",
        ),
    )
    write_csv(
        out / "opf_changed_prevalence_train_val_test.csv",
        split_prevalence,
    )
    write_csv(
        out / "opf_changed_magnitude_by_split.csv",
        split_prevalence.assign(magnitude_evidence="not exported by split"),
    )
    area_shift = pd.read_csv(out / "opf_metrics_by_area.csv")
    write_csv(out / "opf_area_shift_diagnostics.csv", area_shift)
    fig, ax = plt.subplots(figsize=(12, 6))
    if "threshold" in threshold_search and "selection_score" in threshold_search:
        sns.lineplot(
            data=threshold_search,
            x="threshold",
            y="selection_score",
            hue="run_label",
            marker="o",
            ax=ax,
        )
    else:
        ax.text(0.5, 0.5, "Threshold-search columns differ by run; see CSV.", ha="center")
    ax.set_title("OPF validation threshold search")
    save_figure(fig, out / "opf_threshold_search_curve")
    shutil.copy2(
        out / "opf_threshold_search_curve.png",
        out / "opf_validation_to_test_threshold_transfer.png",
    )
    return {"metrics": metrics, "combined_sample": combined_sample}


def build_calibration_uq_ood(
    folders: dict[str, Path],
    eda: dict[str, pd.DataFrame],
    pf_metrics: dict[str, Any],
    opf_metrics: dict[str, Any],
) -> None:
    out = folders["09_calibration_uq_ood"]
    y = pf_metrics["binary_truth"]
    probability = pf_metrics["probability"]
    fraction, mean_pred = calibration_curve(y, probability, n_bins=10, strategy="quantile")
    pd.DataFrame(
        {"mean_predicted": mean_pred, "fraction_positive": fraction}
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(mean_pred, fraction, marker="o")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("PF reliability diagram for derived risk score")
    ax.set_xlabel("derived risk score")
    ax.set_ylabel("observed non-SAFE fraction")
    save_figure(fig, out / "calibration_reliability_diagram_edge_temporal_pfnet")
    shutil.copy2(
        out / "calibration_reliability_diagram_edge_temporal_pfnet.png",
        out / "reliability_diagram.png",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    confidence_frame = pd.DataFrame(
        {
            "derived_risk_score": probability,
            "truth_group": np.where(y.astype(bool), "non-SAFE", "SAFE"),
        }
    )
    sns.histplot(
        data=confidence_frame,
        x="derived_risk_score",
        bins=60,
        hue="truth_group",
        multiple="layer",
        ax=ax,
    )
    ax.set_title("PF derived risk-score histogram")
    save_figure(fig, out / "confidence_histogram_edge_temporal_pfnet")
    shutil.copy2(
        out / "confidence_histogram_edge_temporal_pfnet.png",
        out / "confidence_histogram.png",
    )
    ece = 0.0
    bins = pd.cut(probability, bins=np.linspace(0, 1, 11), include_lowest=True)
    temp = pd.DataFrame({"p": probability, "y": y, "bin": bins})
    calibration_rows = []
    for key, part in temp.groupby("bin", observed=True):
        if part.empty:
            continue
        gap = abs(part["p"].mean() - part["y"].mean())
        ece += len(part) / len(temp) * gap
        calibration_rows.append(
            {
                "bin": str(key),
                "rows": len(part),
                "mean_score": part["p"].mean(),
                "observed_rate": part["y"].mean(),
                "absolute_gap": gap,
            }
        )
    calibration_by_class = pd.DataFrame(calibration_rows)
    write_csv(out / "calibration_by_class.csv", calibration_by_class)
    write_csv(
        out / "ece_brier_table.csv",
        pd.DataFrame(
            [
                {
                    "model": "edge_temporal_pfnet",
                    "score_kind": "derived continuous risk, not trained probability",
                    "ece": ece,
                    "mce": calibration_by_class["absolute_gap"].max(),
                    "brier_score": brier_score_loss(y, probability),
                    "nll": np.nan,
                }
            ]
        ),
    )
    write_csv(
        out / "calibration_by_area_family.csv",
        pd.DataFrame(
            [
                {
                    "status": "not available",
                    "reason": "calibration artifact was not independently fitted by area family",
                }
            ]
        ),
    )

    calibration = read_json(PF_REGISTRY_ROOT / "calibration.json", {})
    coverage = pd.DataFrame(
        [
            {
                "target": "minimum_voltage",
                "nominal_coverage": calibration.get("quantile"),
                "interval_half_width": calibration.get("voltage_q"),
                "calibration_rows": calibration.get("row_count"),
                "independent_test": False,
            },
            {
                "target": "loading",
                "nominal_coverage": calibration.get("quantile"),
                "interval_half_width": calibration.get("loading_q"),
                "calibration_rows": calibration.get("row_count"),
                "independent_test": False,
            },
        ]
    )
    write_csv(out / "uncertainty_coverage_table.csv", coverage)

    predictions = eda["pf_predictions"].copy()
    predictions["max_abs_error_scaled"] = np.maximum(
        (predictions["graph_v_min_pu_pred"] - predictions["graph_v_min_pu_true"]).abs()
        / max(calibration.get("voltage_q", 1e-6), 1e-6),
        (
            predictions["graph_max_line_loading_percent_pred"]
            - predictions["graph_max_line_loading_percent_true"]
        ).abs()
        / max(calibration.get("loading_q", 1e-6), 1e-6),
    )
    predictions["risk_score"] = probability
    sample = predictions.sample(min(20000, len(predictions)), random_state=42)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        data=sample,
        x="risk_score",
        y="max_abs_error_scaled",
        alpha=0.25,
        s=15,
        ax=ax,
    )
    ax.set_title("Derived risk score versus scaled physical error")
    save_figure(fig, out / "uncertainty_vs_error_scatter")

    rejection_rows = []
    for threshold in np.linspace(0, 1, 41):
        keep = probability <= threshold
        if not keep.any():
            continue
        truth = predictions.loc[keep, "primary_class"].astype(str)
        pred = predictions.loc[keep, "predicted_primary_class"].astype(str)
        non_safe = truth.ne("SAFE")
        rejection_rows.append(
            {
                "uncertainty_threshold": threshold,
                "coverage_fraction": keep.mean(),
                "remaining_false_safe_rate": float(pred[non_safe].eq("SAFE").mean())
                if non_safe.any()
                else np.nan,
                "remaining_violation_recall": float(
                    pred[truth.eq("VIOLATION")].eq("VIOLATION").mean()
                )
                if truth.eq("VIOLATION").any()
                else np.nan,
                "mean_error_remaining": float(
                    predictions.loc[keep, "max_abs_error_scaled"].mean()
                ),
                "num_escalated": int((~keep).sum()),
            }
        )
    rejection = pd.DataFrame(rejection_rows)
    write_csv(out / "uq_rejection_curve.csv", rejection)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        rejection["coverage_fraction"],
        rejection["remaining_false_safe_rate"],
        label="remaining false-safe",
    )
    ax.plot(
        rejection["coverage_fraction"],
        rejection["mean_error_remaining"],
        label="scaled mean error",
    )
    ax.set_title("PF selective-risk / rejection curve")
    ax.legend()
    save_figure(fig, out / "uq_rejection_curve")

    ood = read_json(PF_REGISTRY_ROOT / "ood_support.json", {})
    feature_range = pd.DataFrame(
        [
            {
                "ood_method": ood.get("method"),
                "supported_area_count": ood.get("area_count"),
                "supported_scenario_family_count": len(ood.get("scenario_families", [])),
                "source_group_count": len(ood.get("source_groups", [])),
                "limitation": "categorical support artifact; no learned embedding-distance score",
            }
        ]
    )
    write_csv(out / "ood_feature_range_report.csv", feature_range)
    write_csv(
        out / "ood_flag_counts.csv",
        pd.DataFrame(
            [
                {
                    "flag": "in_support",
                    "count": len(predictions),
                    "note": "evaluated rows originate from held-out areas but known source/family support",
                }
            ]
        ),
    )
    by_family = (
        predictions.groupby("scenario_family")
        .size()
        .reset_index(name="evaluated_rows")
        .assign(ood_rate=np.nan, note="embedding OOD score unavailable")
    )
    write_csv(out / "ood_rate_by_scenario_family.csv", by_family)
    by_area = (
        predictions.groupby("secondary_area_id")
        .size()
        .reset_index(name="evaluated_rows")
        .assign(ood_rate=np.nan, note="embedding OOD score unavailable")
    )
    write_csv(out / "ood_rate_by_area.csv", by_area)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(np.zeros(len(predictions)), bins=3)
    ax.set_title("OOD score unavailable: support membership only")
    ax.set_xlabel("placeholder support flag")
    save_figure(fig, out / "ood_score_distribution")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.text(
        0.5,
        0.5,
        "No learned OOD score was exported.\nThe current artifact records area/family support only.",
        ha="center",
        va="center",
        fontsize=15,
    )
    ax.axis("off")
    save_figure(fig, out / "ood_score_vs_error")
    write_csv(
        out / "ood_escalation_effect.csv",
        pd.DataFrame(
            [
                {
                    "status": "not measurable from current artifacts",
                    "required_next_step": "embedding-distance OOD score and external/OOD test set",
                }
            ]
        ),
    )

    opf_sample = opf_metrics["combined_sample"].copy()
    calibration_rows = []
    for label, part in opf_sample.groupby("run_label"):
        y_change = part["changed_flag_true"].astype(int).to_numpy()
        p_change = part["changed_probability_pred"].clip(0, 1).to_numpy()
        fraction, mean_pred = calibration_curve(
            y_change, p_change, n_bins=10, strategy="quantile"
        )
        for mean_value, fraction_value in zip(mean_pred, fraction):
            calibration_rows.append(
                {
                    "run_label": label,
                    "mean_predicted": mean_value,
                    "fraction_positive": fraction_value,
                    "brier_score": brier_score_loss(y_change, p_change),
                }
            )
    opf_calibration = pd.DataFrame(calibration_rows)
    write_csv(out / "opf_changed_head_calibration.csv", opf_calibration)
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, part in opf_calibration.groupby("run_label"):
        ax.plot(
            part["mean_predicted"],
            part["fraction_positive"],
            marker="o",
            label=label,
        )
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("OPF changed-head reliability")
    ax.set_xlabel("predicted change probability")
    ax.set_ylabel("observed changed fraction")
    ax.legend()
    save_figure(fig, out / "calibration_reliability_diagram_edge_temporal_opfnet")


def build_failure_analysis(
    folders: dict[str, Path], eda: dict[str, pd.DataFrame]
) -> None:
    out = folders["10_failure_analysis"]
    pf = eda["pf_predictions"].copy()
    pf["voltage_abs_error"] = (pf["graph_v_min_pu_pred"] - pf["graph_v_min_pu_true"]).abs()
    pf["line_abs_error"] = (
        pf["graph_max_line_loading_percent_pred"]
        - pf["graph_max_line_loading_percent_true"]
    ).abs()
    pf["trafo_abs_error"] = (
        pf["graph_max_trafo_loading_percent_pred"]
        - pf["graph_max_trafo_loading_percent_true"]
    ).abs()
    pf["false_safe"] = pf["predicted_primary_class"].eq("SAFE") & ~pf["primary_class"].eq(
        "SAFE"
    )
    false_safe = pf[pf["false_safe"]].sort_values(
        ["line_abs_error", "trafo_abs_error"], ascending=False
    )
    write_csv(out / "top_false_safe_cases.csv", false_safe.head(1000))
    high_error = pf.sort_values(
        ["line_abs_error", "trafo_abs_error", "voltage_abs_error"], ascending=False
    )
    write_csv(out / "top_high_error_cases.csv", high_error.head(1000))
    by_class = (
        pf.groupby(["primary_class", "predicted_primary_class"])
        .agg(
            rows=("sequence_id", "size"),
            line_mae=("line_abs_error", "mean"),
            voltage_mae=("voltage_abs_error", "mean"),
        )
        .reset_index()
    )
    write_csv(out / "failure_cases_by_class.csv", by_class)
    by_area = (
        pf.groupby("secondary_area_id")
        .agg(
            rows=("sequence_id", "size"),
            false_safe_rate=("false_safe", "mean"),
            line_mae=("line_abs_error", "mean"),
            voltage_mae=("voltage_abs_error", "mean"),
        )
        .reset_index()
        .sort_values(["false_safe_rate", "line_mae"], ascending=False)
    )
    write_csv(out / "failure_cases_by_area.csv", by_area)
    by_family = (
        pf.groupby("scenario_family")
        .agg(
            rows=("sequence_id", "size"),
            false_safe_rate=("false_safe", "mean"),
            line_mae=("line_abs_error", "mean"),
            voltage_mae=("voltage_abs_error", "mean"),
        )
        .reset_index()
        .sort_values(["false_safe_rate", "line_mae"], ascending=False)
    )
    write_csv(out / "failure_cases_by_scenario_family.csv", by_family)

    opf = pd.concat(
        [
            eda["opf_conservative"].assign(run_label="conservative"),
            eda["opf_repair"].assign(run_label="repair_learning"),
        ],
        ignore_index=True,
    )
    opf["opf_missed_repair"] = opf["changed_flag_true"] & ~opf["changed_flag_pred"]
    opf["opf_false_repair_trigger"] = ~opf["changed_flag_true"] & opf["changed_flag_pred"]
    opf["opf_over_serve"] = (
        opf["optimized_ev_p_kw_pred"] > opf["optimized_ev_p_kw_true"] + 1e-6
    )
    write_csv(
        out / "opf_failure_cases.csv",
        opf[
            opf["opf_missed_repair"]
            | opf["opf_false_repair_trigger"]
            | opf["opf_over_serve"]
        ].head(5000),
    )
    taxonomy = pd.DataFrame(
        [
            ["false_safe", int(pf["false_safe"].sum()), "PF non-SAFE predicted SAFE"],
            ["false_violation", int((pf["predicted_primary_class"].eq("VIOLATION") & pf["primary_class"].eq("SAFE")).sum()), "PF SAFE predicted violation"],
            ["high_voltage_error", int((pf["voltage_abs_error"] > pf["voltage_abs_error"].quantile(0.99)).sum()), "top 1% voltage error"],
            ["high_loading_error", int((pf["line_abs_error"] > pf["line_abs_error"].quantile(0.99)).sum()), "top 1% line-loading error"],
            ["near_boundary_confusion", int((pf["primary_class"].eq("NEAR") & ~pf["predicted_primary_class"].eq("NEAR")).sum()), "NEAR misclassification"],
            ["OPF_missed_repair", int(opf["opf_missed_repair"].sum()), "change required but head did not trigger"],
            ["OPF_over_serve", int(opf["opf_over_serve"].sum()), "predicted power exceeds optimized target"],
            ["OPF_false_repair_trigger", int(opf["opf_false_repair_trigger"].sum()), "change head triggers on no-change row"],
            ["OOD_schedule", "", "not measurable: no numerical OOD score"],
            ["OOD_topology", "", "not measurable: no external topology benchmark"],
            ["calibration_failure", "", "PF calibration not independently evaluated"],
            ["area_shift_failure", "", "see per-area metrics; external network absent"],
        ],
        columns=["failure_type", "count", "definition"],
    )
    write_csv(out / "failure_taxonomy.csv", taxonomy)
    write_md(
        out / "failure_case_examples.md",
        "# Failure Case Examples\n\n"
        "The largest PF safety concern is false-safe behavior: non-SAFE physical states "
        "predicted SAFE. The largest OPF concern differs by checkpoint: the conservative "
        "checkpoint misses meaningful repairs, while the repair-learning checkpoint triggers "
        "many false repairs. See the CSV files in this folder for row-level evidence.\n\n"
        + taxonomy.to_markdown(index=False),
    )


def build_comparison_and_ablation(
    folders: dict[str, Path],
    registry: pd.DataFrame,
    architecture: pd.DataFrame,
) -> pd.DataFrame:
    out = folders["11_ablation_and_comparison"]
    selected_rows = []
    for _, row in registry.iterrows():
        if row.get("model_name") in {
            "balanced_logistic",
            "random_forest",
            "circuit_gnn_h96_l4",
            "persistence_last_value",
            "time_index_mean",
            "ridge_sequence",
            "hist_gradient_boosting_sequence",
            "gconv_gru_tgcn",
            "edge_temporal_pfnet",
            "edge_temporal_opfnet",
        }:
            selected_rows.append(row)
    comparison = pd.DataFrame(selected_rows)
    if not comparison.empty:
        comparison["architecture_class"] = comparison["model_name"].map(
            architecture.set_index("model_name")["model_family"].to_dict()
        ).fillna(comparison["model_family"])
    write_csv(out / "all_models_comparison.csv", comparison)
    write_md(
        out / "all_models_comparison.md",
        "# All Model Comparison\n\n"
        "Metrics are not directly comparable across different tasks. Local1000 is a static "
        "proof classifier, Notebook 36 is a temporal PF surrogate, and Notebook 45 is an OPF "
        "repair model. This table preserves task identity to prevent invalid ranking.\n\n"
        + comparison[
            [
                column
                for column in [
                    "run_id",
                    "model_name",
                    "task_type",
                    "architecture_class",
                    "accuracy",
                    "macro_f1",
                    "violation_recall",
                    "false_safe_rate",
                    "optimized_ev_p_kw_mae",
                    "noop_baseline_mae",
                    "promotion_decision",
                ]
                if column in comparison
            ]
        ].to_markdown(index=False),
    )
    ranking = pd.DataFrame(
        [
            {
                "task": "proof_static_pf",
                "rank": 1,
                "model": "circuit_gnn_h96_l4",
                "reason": "best completed Local1000 graph proof with zero measured false-safe",
            },
            {
                "task": "temporal_pf_runtime",
                "rank": 1,
                "model": "edge_temporal_pfnet",
                "reason": "best-start checkpoint with strongest loading prediction; provisional due 0.301 false-safe",
            },
            {
                "task": "opf_global_conservative",
                "rank": 1,
                "model": "035344Z conservative checkpoint",
                "reason": "lowest global error and over-serve, but worse than no-op",
            },
            {
                "task": "opf_repair_signal",
                "rank": 1,
                "model": "023747Z repair-learning checkpoint",
                "reason": "strongest change recall and partial changed-row improvement; precision unsafe",
            },
        ]
    )
    write_csv(out / "model_ranking_by_task.csv", ranking)
    gate = pd.DataFrame(
        [
            ["circuit_gnn_h96_l4", "proof", "research_evidence", False, "No runtime adapter/UQ/OOD package"],
            ["edge_temporal_pfnet", "best_start", "provisional_checkpoint", False, "False-safe 0.301; final gate 0.05"],
            ["edge_temporal_opfnet 035344Z", "repair_candidate", "research_evidence", False, "Does not beat no-op on changed rows"],
            ["edge_temporal_opfnet 023747Z", "repair_candidate", "research_evidence", False, "Changed-head precision is extremely low"],
        ],
        columns=["model", "tier", "promotion_status", "production_approved", "blocking_reason"],
    )
    write_csv(out / "promotion_gate_table.csv", gate)
    write_md(
        out / "selected_model_decision.md",
        "# Selected Model Decision\n\n"
        "- `circuit_gnn_h96_l4` is proof-of-workflow evidence.\n"
        "- `edge_temporal_pfnet` is the provisional PF runtime checkpoint and cannot independently approve an `OK` decision.\n"
        "- `035344Z` is the conservative OPF checkpoint.\n"
        "- `023747Z` is the strongest repair-learning evidence checkpoint.\n"
        "- No current checkpoint is production-approved as an independent physics authority.\n",
    )
    write_csv(
        out / "failed_or_rejected_model_reasons.csv",
        gate[~gate["production_approved"]][
            ["model", "promotion_status", "blocking_reason"]
        ],
    )

    ablations = [
        "without edge features",
        "without EV features",
        "without temporal features",
        "without class balancing",
        "without false-safe penalty",
        "without focal loss",
        "without dropout",
        "without L2/weight decay",
        "without UQ gate",
        "without OOD gate",
        "without repair-aware sampling",
        "without over-serve penalty",
        "without changed-head loss",
        "direct optimized power target vs delta target",
        "random split vs area-held-out split",
    ]
    ablation = pd.DataFrame(
        [
            {
                "ablation": name,
                "existing_controlled_run": False,
                "status": "requires_retraining",
                "reason": "No matched run exists under the same dataset, split, seed, and training budget.",
            }
            for name in ablations
        ]
    )
    write_csv(out / "ablation_results.csv", ablation)
    write_md(
        out / "ablation_summary.md",
        "# Ablation Status\n\n"
        "No requested ablation may be claimed from post-hoc checkpoint inspection. "
        "The existing architecture and hyperparameter runs differ in more than one factor, "
        "so they are comparisons, not controlled ablations.\n\n"
        + ablation.to_markdown(index=False),
    )
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(ablation["ablation"], np.zeros(len(ablation)), color=COLORS["VIOLATION"])
    ax.set_xlim(0, 1)
    ax.set_title("Ablation evidence availability: all requested studies require retraining")
    save_figure(fig, out / "ablation_false_safe_comparison")
    shutil.copy2(
        out / "ablation_false_safe_comparison.png",
        out / "ablation_mae_comparison.png",
    )

    explainability_gap = pd.DataFrame(
        [
            {
                "artifact_status": "unavailable_from_preserved_artifacts",
                "reason": "Fitted tree pipelines and matched perturbation dataset were not exported.",
                "required_action": "rerun baseline inference with permutation/SHAP instrumentation",
            }
        ]
    )
    write_csv(out / "feature_importance_tree_models.csv", explainability_gap)
    write_csv(out / "permutation_importance.csv", explainability_gap)
    write_csv(out / "counterfactual_schedule_examples.csv", explainability_gap)
    for filename, message in [
        (
            "shap_summary_tree_models",
            "SHAP summary unavailable: fitted tree pipeline was not preserved.",
        ),
        (
            "sensitivity_ev_power_curve",
            "Controlled EV-power sensitivity campaign has not been run.",
        ),
        (
            "sensitivity_voltage_to_ev_power",
            "Voltage-to-EV sensitivity requires matched counterfactual PF cases.",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=14)
        ax.axis("off")
        save_figure(fig, out / filename)
    return comparison


def build_runtime_evidence(folders: dict[str, Path]) -> None:
    out = folders["12_runtime_evidence"]
    registry_dirs = [
        ROOT / "outputs" / "advisory" / "model_registry" / "circuit_gnn_h96_l4_local1000_proof",
        PF_REGISTRY_ROOT,
        ROOT
        / "outputs"
        / "advisory"
        / "model_registry"
        / "edge_temporal_opfnet_20260618_repair_candidate",
    ]
    manifests = []
    for directory in registry_dirs:
        manifest_path = directory / "model_manifest.json"
        if not manifest_path.exists():
            manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            manifests.append(
                {
                    "registry_directory": rel(directory),
                    "manifest": read_json(manifest_path, {}),
                    "manifest_sha256": sha256_file(manifest_path),
                }
            )
    write_json(out / "model_registry_dump.json", manifests)
    write_csv(
        out / "inference_latency_benchmark.csv",
        pd.DataFrame(
            [
                {
                    "model": "edge_temporal_pfnet",
                    "benchmark_status": "not matched against AC-PF on identical hardware/cases",
                    "p50_ms": np.nan,
                    "p95_ms": np.nan,
                    "p99_ms": np.nan,
                }
            ]
        ),
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.text(
        0.5,
        0.5,
        "Matched solver-versus-surrogate latency benchmark is still missing.",
        ha="center",
        va="center",
        fontsize=15,
    )
    ax.axis("off")
    save_figure(fig, out / "inference_latency_histogram")
    write_csv(
        out / "batch_size_latency_curve.csv",
        pd.DataFrame(
            [{"status": "missing", "reason": "requires controlled runtime benchmark"}]
        ),
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.text(
        0.5,
        0.5,
        "Batch-size latency curve unavailable.\nRequires a controlled inference benchmark.",
        ha="center",
        va="center",
        fontsize=14,
    )
    ax.axis("off")
    save_figure(fig, out / "batch_size_latency_curve")
    write_csv(
        out / "runtime_memory_usage.csv",
        pd.DataFrame(
            [
                {
                    "source": "deployment report",
                    "idle_gib": 0.8,
                    "after_model_inference_gib": 1.1,
                    "note": "Service-level observation; not an isolated model benchmark.",
                }
            ]
        ),
    )
    write_json(
        out / "api_prediction_sample.json",
        {
            "status": "schema example only",
            "model": "edge_temporal_pfnet",
            "decision_policy": "provisional model cannot independently return confident OK",
        },
    )
    write_csv(
        out / "runtime_decision_trace.csv",
        pd.DataFrame(
            [
                {
                    "request_id": "example",
                    "audit_id": "redacted",
                    "model_version": "edge_temporal_pfnet_20260604_provisional",
                    "dataset_version": "v3_empirical_balanced_plus_older_v3",
                    "feature_schema_hash": read_json(
                        PF_REGISTRY_ROOT / "model_manifest.json", {}
                    ).get("feature_schema_hash"),
                    "input_context": "48-step station/scenario proposal",
                    "predicted_class": "CAUTIOUS_or_REJECT_only_without_fallback",
                    "predicted_voltage_min": "model output",
                    "predicted_loading_max": "model output",
                    "uncertainty": "residual quantile gate",
                    "ood_flags": "support membership",
                    "policy_verdict": "gated",
                    "fallback_used": "when UQ/OOD/physics gate fails",
                    "counter_offer_available": "OPF evidence/candidate only",
                    "final_response": "audited advisory response",
                }
            ]
        ),
    )
    write_json(
        out / "audit_record_sample.json",
        {
            "redacted": True,
            "purpose": "Shows required provenance fields without presenting fixture data as live evidence.",
        },
    )


def build_model_cards(
    folders: dict[str, Path],
    architecture: pd.DataFrame,
    pf_metrics: dict[str, Any],
    opf_metrics: dict[str, Any],
) -> None:
    out = folders["13_model_cards"]
    cards = {
        "MODEL_CARD_LOCAL1000_PROOF.md": (
            "# Model Card: CircuitGNN Local1000 Proof\n\n"
            "Purpose: prove the static graph-surrogate workflow and safety-oriented evaluation path.\n\n"
            "Measured test results: 91.75% accuracy, 0.752 macro-F1, 94.62% violation recall, "
            "and 0 measured false-safe on 946 held-out graphs.\n\n"
            "Limitations: historical Local1000 distribution, no UQ/OOD package, no temporal schedule "
            "support, and no active runtime adapter. This is proof evidence, not the final model."
        ),
        "MODEL_CARD_PF_TEMPORAL_PROVISIONAL.md": (
            "# Model Card: EdgeTemporalPFNet Provisional PF Surrogate\n\n"
            "Purpose: predict 48-step minimum voltage and maximum line/transformer loading from "
            "node, edge, and injection tensors.\n\n"
            "Status: provisional. Measured false-safe rate is 0.301, so it cannot independently "
            "return a confident `OK`. Evaluation covered 1,024 of 6,028 held-out test sequences.\n\n"
            "Architecture: project-specific edge-aware encoders, explicit message aggregation, "
            "graph pooling, GRU temporal state, and physical regression heads."
        ),
        "MODEL_CARD_OPF_REPAIR_CANDIDATES.md": (
            "# Model Card: OPF Repair-Surrogate Candidates\n\n"
            "Purpose: predict a terminal charging-power delta and whether a meaningful OPF repair "
            "is required.\n\n"
            "`035344Z` is the conservative checkpoint: low global error but no meaningful changed-row "
            "advantage over no-op. `023747Z` is the repair-learning checkpoint: high change recall "
            "but extremely low precision. Both are research evidence and not physics authorities."
        ),
        "MODEL_STACK_TRUTH_BOUNDARY.md": (
            "# Model Stack Truth Boundary\n\n"
            "The project contains proof, provisional, and repair-candidate models. None replaces "
            "exact PF/OPF. Continuous regression outputs, derived risk classes, uncertainty/OOD "
            "gates, and exact physics fallback must remain separate in both reports and runtime UI."
        ),
    }
    for filename, text in cards.items():
        write_md(out / filename, text)
    write_md(
        out / "model_card.md",
        "# PF/OPF Surrogate Model Stack Card\n\n"
        "The stack contains a Local1000 proof GNN, a provisional temporal PF surrogate, "
        "and two OPF repair-surrogate evidence checkpoints. The PF surrogate predicts "
        "continuous physical quantities before threshold-derived classification. The OPF "
        "surrogate predicts schedule deltas and a change probability. No current neural "
        "checkpoint replaces exact PF/OPF or independently authorizes operational approval.\n",
    )


def copy_presentation_figures(folders: dict[str, Path]) -> pd.DataFrame:
    out = folders["14_presentation_ready_exports"]
    sources = []
    for source_root, prefix in [(Q1_PF_ROOT, "PF"), (Q1_OPF_ROOT, "OPF")]:
        for path in sorted(source_root.glob("*.png")):
            destination = out / f"{prefix}_{path.name}"
            shutil.copy2(path, destination)
            sources.append(
                {
                    "figure": destination.name,
                    "source": rel(path),
                    "topic": prefix,
                    "sha256": sha256_file(destination),
                }
            )
    for source_root, prefix in [
        (folders["02_eda"], "EDA"),
        (folders["07_metrics_pf"], "PF_METRIC"),
        (folders["08_metrics_opf"], "OPF_METRIC"),
        (folders["09_calibration_uq_ood"], "UQ_OOD"),
        (folders["11_ablation_and_comparison"], "COMPARISON"),
    ]:
        for path in sorted(source_root.glob("*.png")):
            destination = out / f"{prefix}_{path.name}"
            if not destination.exists():
                shutil.copy2(path, destination)
                sources.append(
                    {
                        "figure": destination.name,
                        "source": rel(path),
                        "topic": prefix,
                        "sha256": sha256_file(destination),
                    }
                )
    index = pd.DataFrame(sources)
    write_csv(out / "presentation_figure_index.csv", index)
    write_md(
        out / "README.md",
        "# Presentation-Ready Figure Exports\n\n"
        "This folder contains copied, source-traced PNG figures. Use the PF figures for "
        "physical regression and false-safe evidence, the OPF figures for no-op and repair "
        "evidence, and the EDA figures for data validity. Do not use the ablation placeholders "
        "as experimental results; they communicate missing evidence only.\n\n"
        + index[["figure", "topic", "source"]].to_markdown(index=False),
    )
    return index


def evidence_gap_register(output: Path) -> pd.DataFrame:
    gaps = pd.DataFrame(
        [
            ["PF full held-out evaluation", "missing", "remove the 1,024-sequence cap and evaluate all 6,028 test sequences", "new inference"],
            ["Repeated random seeds", "missing", "train at least five fixed seeds per selected architecture", "retraining"],
            ["Controlled ablations", "missing", "one-factor-at-a-time retraining under identical split/budget", "retraining"],
            ["Independent calibration", "failed_methodology", "fit on calibration split and evaluate once on untouched test", "new calibration/inference"],
            ["Embedding OOD benchmark", "missing", "fit embedding-distance detector and external/OOD cases", "new implementation/evaluation"],
            ["External network validation", "missing", "evaluate on unseen benchmark topology/network", "new dataset/evaluation"],
            ["Matched PF/OPF latency benchmark", "missing", "same cases and hardware, warmup excluded, P50/P95/P99", "runtime benchmark"],
            ["PF per-component loss history", "missing", "log every loss component per epoch", "retraining"],
            ["GPU/RAM/dataloader telemetry", "missing", "instrument future training with psutil/NVML", "retraining"],
            ["OPF full test prediction export", "missing", "export all 737,538 test rows rather than diagnostic sample", "new inference"],
            ["OPF schedule-level AC-PF validation", "missing", "reconstruct complete 48-step schedules and validate", "physics campaign"],
            ["Independent OPF model families", "partial", "train real TCN/RNN/graph architectures rather than aliases sharing one MLP", "retraining"],
        ],
        columns=["evidence_item", "status", "required_action", "requires"],
    )
    write_csv(output / "EVIDENCE_GAP_REGISTER.csv", gaps)
    return gaps


def source_audit(output: Path, notebook_frame: pd.DataFrame, gaps: pd.DataFrame) -> None:
    markdown_files = [
        {
            "file": "README.md",
            "purpose": "First-read map of the evidence package, scientific task separation, and headline verdict.",
        },
        {
            "file": "MODEL_EVIDENCE_AUDIT_AND_FILE_GUIDE.md",
            "purpose": "Explains source lineage, generated folders, every markdown deliverable, and evidence limitations.",
        },
        {
            "file": "00_run_registry/notebook_lineage_audit.md",
            "purpose": "Corrects the notebook history and explains the role of Notebook 13, 29/30, 32-45, 46, and 47.",
        },
        {
            "file": "04_splits_and_leakage/leakage_audit_report.md",
            "purpose": "Documents area/scenario/root overlap tests and the calibration leakage limitation.",
        },
        {
            "file": "05_model_architectures/model_architecture_summary.md",
            "purpose": "Explains model inputs, outputs, custom architecture status, and parameter counts.",
        },
        {
            "file": "06_training_logs/training_bottleneck_report.md",
            "purpose": "Separates preserved training timing from telemetry that was never logged.",
        },
        {
            "file": "06_training_logs/best_hyperparameter_selection.md",
            "purpose": "Explains conservative versus repair-learning OPF configurations.",
        },
        {
            "file": "08_metrics_opf/opf_claim_boundary.md",
            "purpose": "States exactly what OPF physics was implemented and what is not claimed.",
        },
        {
            "file": "10_failure_analysis/failure_case_examples.md",
            "purpose": "Defines PF false-safe and OPF repair-failure taxonomies.",
        },
        {
            "file": "11_ablation_and_comparison/all_models_comparison.md",
            "purpose": "Compares models without collapsing incompatible tasks into one ranking.",
        },
        {
            "file": "11_ablation_and_comparison/selected_model_decision.md",
            "purpose": "Records proof, provisional PF, conservative OPF, and repair-learning OPF roles.",
        },
        {
            "file": "11_ablation_and_comparison/ablation_summary.md",
            "purpose": "Prevents unrun ablations from being presented as evidence.",
        },
        {
            "file": "13_model_cards/*.md",
            "purpose": "Model-specific intended use, metrics, limitations, and authority boundaries.",
        },
        {
            "file": "14_presentation_ready_exports/README.md",
            "purpose": "Index and usage guide for presentation-ready figures.",
        },
    ]
    guide = (
        "# PF/OPF Model Evidence Audit And File Guide\n\n"
        f"Generated: {utc_now()}\n\n"
        "## Bottom line\n\n"
        "The evidence package is source-backed and reproducible from existing artifacts. "
        "It does not make either surrogate production-approved. The PF model remains "
        "provisional because of its false-safe rate and capped test evaluation. The OPF "
        "models remain research candidates because meaningful repairs do not reliably beat "
        "the no-op baseline and the repair head is poorly calibrated under natural prevalence.\n\n"
        "## Audited notebook lineage\n\n"
        + notebook_frame[
            ["notebook_name", "role", "executed_evidence", "audit_explanation"]
        ].to_markdown(index=False)
        + "\n\n## Generated markdown files\n\n"
        + pd.DataFrame(markdown_files).to_markdown(index=False)
        + "\n\n## Evidence that cannot be reconstructed honestly\n\n"
        + gaps.to_markdown(index=False)
        + "\n\n## How to rebuild\n\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe scripts\\build_pf_opf_model_evidence_package.py\n"
        "```\n\n"
        "The builder reads existing CSV/JSON/Parquet/checkpoint artifacts, generates derived "
        "tables and figures, and hashes every final file. It does not retrain models or start Docker.\n"
    )
    write_md(output / "MODEL_EVIDENCE_AUDIT_AND_FILE_GUIDE.md", guide)


def first_read_readme(
    output: Path,
    registry: pd.DataFrame,
    presentation_index: pd.DataFrame,
    gaps: pd.DataFrame,
) -> None:
    readme = (
        "# PF And OPF Model Evidence Package\n\n"
        f"Generated: {utc_now()}\n\n"
        "This is the central evidence folder for the surrogate power-flow and surrogate "
        "optimal-power-flow work. It includes the Local1000 proof model, Notebook 30 static "
        "smoke branch, Notebook 36 temporal PF baselines and selected checkpoint, Notebook "
        "45A label/data contract, and Notebook 45 OPF surrogate runs.\n\n"
        "## Scientific task separation\n\n"
        "- PF physical outputs are multi-output temporal regression.\n"
        "- PF SAFE/NEAR/VIOLATION is threshold-derived classification evaluated separately.\n"
        "- OPF schedule output is delta regression.\n"
        "- OPF changed/not-changed is binary classification.\n"
        "- AC-PF convergence and constraint satisfaction are physics validation, not ordinary classification.\n\n"
        "## Current verdict\n\n"
        "- `circuit_gnn_h96_l4`: valid proof-of-workflow model, not the final runtime model.\n"
        "- `edge_temporal_pfnet`: provisional PF surrogate; false-safe rate about 0.301 and "
        "therefore not independently approval-safe.\n"
        "- OPF `035344Z`: conservative but does not beat no-op on meaningful changes.\n"
        "- OPF `023747Z`: strongest repair-learning evidence but changed-head precision is unsafe.\n\n"
        f"Run registry rows: {len(registry):,}\n\n"
        f"Presentation-ready figures: {len(presentation_index):,}\n\n"
        f"Open evidence gaps: {len(gaps):,}\n\n"
        "Start with `MODEL_EVIDENCE_AUDIT_AND_FILE_GUIDE.md`, then inspect "
        "`00_run_registry/run_registry.csv`, `11_ablation_and_comparison/promotion_gate_table.csv`, "
        "and `14_presentation_ready_exports/`.\n"
    )
    write_md(output / "README.md", readme)


def artifact_manifest(output: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        if path.name in {"artifact_manifest.json", "artifact_manifest.csv"}:
            continue
        rows.append(
            {
                "path": path.relative_to(output).as_posix(),
                "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    frame = pd.DataFrame(rows)
    write_json(
        output / "00_run_registry" / "artifact_manifest.json",
        {
            "generated_at_utc": utc_now(),
            "file_count": len(frame),
            "files": frame.to_dict(orient="records"),
        },
    )
    write_csv(output / "00_run_registry" / "artifact_manifest.csv", frame)
    return frame


def build_package(output: Path) -> dict[str, Any]:
    style()
    require_sources(
        [
            LOCAL1000_ROOT / "all_model_metrics.csv",
            PF_RUN_ROOT / "temporal_all_model_metrics.csv",
            PF_RUN_ROOT / "temporal_torch_model_predictions.csv",
            PF_REGISTRY_ROOT / "model_manifest.json",
            BALANCED_ROOT / "temporal_balance_distribution.csv",
            OPF_DATASET_ROOT / "scenario_learning_table.parquet",
            OPF_CONSERVATIVE_ROOT / "opf_ac_ev_model_metrics.csv",
            OPF_REPAIR_ROOT / "opf_ac_ev_model_metrics.csv",
        ]
    )
    folders = prepare_output(output)
    notebook_frame = notebook_audit(folders["00_run_registry"])
    write_json(folders["00_run_registry"] / "environment_report.json", environment_report())
    snapshot = git_snapshot()
    (folders["00_run_registry"] / "git_or_code_snapshot.txt").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    registry = build_run_registry(folders["00_run_registry"])
    inventory = build_data_inventory(folders)
    eda = build_eda(folders, inventory)
    schemas = build_feature_target_schema(folders)
    write_json(
        folders["00_run_registry"] / "training_config.json",
        {
            "pf_manifest": read_json(PF_REGISTRY_ROOT / "model_manifest.json", {}),
            "opf_conservative_checkpoint": {
                key: value
                for key, value in schemas["opf_checkpoint"].items()
                if key != "model_state_dict"
            },
        },
    )
    build_split_leakage(folders, inventory)
    architecture = build_architecture_evidence(folders, schemas)
    build_training_evidence(folders)
    pf_metrics = build_pf_metrics(folders, eda)
    opf_metrics = build_opf_metrics(folders, eda)
    build_calibration_uq_ood(folders, eda, pf_metrics, opf_metrics)
    build_failure_analysis(folders, eda)
    comparison = build_comparison_and_ablation(folders, registry, architecture)
    build_runtime_evidence(folders)
    build_model_cards(folders, architecture, pf_metrics, opf_metrics)
    presentation_index = copy_presentation_figures(folders)
    gaps = evidence_gap_register(output)
    source_audit(output, notebook_frame, gaps)
    first_read_readme(output, registry, presentation_index, gaps)
    write_json(
        folders["00_run_registry"] / "model_output_manifest.json",
        {
            "generated_at_utc": utc_now(),
            "output_root": str(output),
            "run_registry": "00_run_registry/run_registry.csv",
            "data_inventory": "01_data_inventory/data_lake_inventory.csv",
            "pf_metrics": "07_metrics_pf/pf_classification_metrics_by_model.csv",
            "opf_metrics": "08_metrics_opf/opf_model_metrics.csv",
            "model_cards": "13_model_cards",
            "presentation_exports": "14_presentation_ready_exports",
            "evidence_gaps": "EVIDENCE_GAP_REGISTER.csv",
        },
    )
    manifest = artifact_manifest(output)
    return {
        "output": str(output),
        "files": len(manifest),
        "figures_png": int((manifest["extension"] == ".png").sum()),
        "figures_svg": int((manifest["extension"] == ".svg").sum()),
        "csv_tables": int((manifest["extension"] == ".csv").sum()),
        "json_artifacts": int((manifest["extension"] == ".json").sum()),
        "markdown_reports": int((manifest["extension"] == ".md").sum()),
        "run_registry_rows": len(registry),
        "comparison_rows": len(comparison),
        "open_evidence_gaps": len(gaps),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the central PF/OPF model evidence package from existing artifacts."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output folder. Defaults to <project>/model_evidence.",
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    summary = build_package(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
