from __future__ import annotations

import json
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def _id() -> str:
    return uuid.uuid4().hex[:8]


def _src(text: str) -> list[str]:
    return [line + "\n" for line in text.strip("\n").split("\n")]


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "id": _id(), "metadata": {}, "source": _src(text)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "id": _id(), "metadata": {}, "execution_count": None, "outputs": [], "source": _src(text)}


def _load_notebook(path: Path) -> dict:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return notebook


def _write_notebook(path: Path, notebook: dict) -> None:
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")


def update_notebook_30() -> None:
    path = NB_DIR / "30_PF_OPF_Surrogate_V2_LiveBatch_MultiArchitecture_Training.ipynb"
    nb = _load_notebook(path)
    nb["cells"][2]["source"] = _src(
        """
## 2. Configuration

This is the single most important cell for keeping the GNN run alive on an 8GB GPU. The default preset is `8gb_safe`: it builds a disk-backed graph cache, caps the graph count, and trains only the low/medium-memory models first. Heavy architectures (`GATv2`, `PNA`, `RadialTypedPNA`, `GraphGPS`) stay registered and documented, but they are opt-in.

Use this notebook as the training/evaluation interface. Notebook 31 creates V3 data; notebooks 32-35 help organize, audit, balance, and select configurations. Notebook 30 consumes the canonical data lake at `data/digital_twin_outputs`.
"""
    )
    nb["cells"][3]["source"] = _src(
        r'''
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "implementation_root").exists():
    PROJECT_ROOT = Path(os.environ.get("GEAS_PROJECT_ROOT", "")).expanduser().resolve() if os.environ.get("GEAS_PROJECT_ROOT", "").strip() else next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents) if (p / "implementation_root").exists()), Path.cwd().resolve())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from implementation_root.surrogate.pf_opf_v2.config import ExperimentConfig
from implementation_root.surrogate.pf_opf_v2.reporting import dependency_report, write_json, write_markdown, save_dataframe_all_formats, build_decision
from implementation_root.surrogate.pf_opf_v2.models import architecture_names as registered_architecture_names

DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"

EXPERIMENT_NAME = "pf_opf_surrogate_v3_plus_v2_boundary_curriculum"
STRICT_SCHEMA = True

CANARY_MODE = False
TRAINING_PRESET = "8gb_safe"  # 8gb_safe | balanced_quality | full_research | debug_smoke_cpu
RANDOM_SEED = 20260513

TRAINING_PRESETS = {
    "debug_smoke_cpu": {
        "architectures": ["GraphMLPBaseline", "EdgeMPNN_MultiTask"],
        "max_graphs": 192,
        "epochs": 2,
        "batch_size": 2,
        "eval_batch_size": 2,
        "hidden_dim": 32,
        "layers": 2,
        "rebuild_graph_cache": False,
        "purpose": "debug/import/path validation only; not a thesis result",
    },
    "8gb_safe": {
        "architectures": ["GraphMLPBaseline", "EdgeMPNN_MultiTask", "GraphSAGE_MultiTask", "GINE_MultiTask"],
        "max_graphs": 5000,
        "epochs": 8,
        "batch_size": 2,
        "eval_batch_size": 2,
        "hidden_dim": 48,
        "layers": 2,
        "rebuild_graph_cache": True,
        "purpose": "final-run 8GB-safe training pass with class-balanced graph selection",
    },
    "balanced_quality": {
        "architectures": ["GraphMLPBaseline", "EdgeMPNN_MultiTask", "GraphSAGE_MultiTask", "GINE_MultiTask", "GATv2_MultiTask"],
        "max_graphs": 12000,
        "epochs": 16,
        "batch_size": 4,
        "eval_batch_size": 4,
        "hidden_dim": 64,
        "layers": 3,
        "rebuild_graph_cache": False,
        "purpose": "higher-quality comparison after 8GB-safe pass succeeds",
    },
    "full_research": {
        "architectures": [
            "GraphMLPBaseline", "EdgeMPNN_MultiTask", "GraphSAGE_MultiTask", "GINE_MultiTask",
            "GATv2_MultiTask", "PNA_MultiTask_PFNet", "RadialTypedPNA_PFNet", "GraphGPS_PFNet_Fallback",
        ],
        "max_graphs": None,
        "epochs": 24,
        "batch_size": 8,
        "eval_batch_size": 8,
        "hidden_dim": 96,
        "layers": 3,
        "rebuild_graph_cache": False,
        "purpose": "overnight/research-grade full architecture comparison",
    },
}
if TRAINING_PRESET not in TRAINING_PRESETS:
    raise ValueError(f"Unknown TRAINING_PRESET={TRAINING_PRESET!r}; choose one of {sorted(TRAINING_PRESETS)}")
_preset = TRAINING_PRESETS[TRAINING_PRESET]
SELECTED_GNN_ARCHITECTURES = list(_preset["architectures"])
unknown_arch = sorted(set(SELECTED_GNN_ARCHITECTURES) - set(registered_architecture_names()))
if unknown_arch:
    raise ValueError(f"Notebook requested unknown architectures: {unknown_arch}")

TRAIN_TABULAR_BASELINES = True
TRAIN_GNN_BASELINES = True
TRAIN_PNA = "PNA_MultiTask_PFNet" in SELECTED_GNN_ARCHITECTURES
TRAIN_RADIAL_TYPED_PNA = "RadialTypedPNA_PFNet" in SELECTED_GNN_ARCHITECTURES
TRAIN_GRAPHGPS = "GraphGPS_PFNet_Fallback" in SELECTED_GNN_ARCHITECTURES
TRAIN_PHYSICS_LOSS_ABLATION = False
TRAIN_OPF_PROXY = True

TRAINING_DATASET_MIX_MODE = "v3_primary_plus_v2_boundary_curriculum"
TRAINING_ROOT_NAME_FILTERS = [
    "v3_physical_remaining3446",
    "v3_physical_remaining510",
    "pf_surrogate_v3_physical",
    "full6700_b50",
    "recovery39",
]
TRAINING_ROOT_NAME_FILTER = "|".join(TRAINING_ROOT_NAME_FILTERS)
AREA_SOURCE_POLICY_PATH = DATA_LAKE_ROOT / "hf_downloads" / "intake_registry" / "training_unique_area_source_policy.csv"
V3_HF_HANDOFF_PATH = DATA_LAKE_ROOT / "hf_downloads" / "intake_registry" / "v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas_gnn_handoff.json"
USE_CLEAN_VALID_LABELS_ONLY = True

EDA_NODE_EDGE_SAMPLE_ROOTS = 8
USE_DISK_GRAPH_CACHE = True
REBUILD_GRAPH_CACHE = bool(_preset["rebuild_graph_cache"])
MAX_GNN_GRAPHS = _preset["max_graphs"]
GNN_EPOCHS = int(_preset["epochs"])
GNN_BATCH_SIZE = int(_preset["batch_size"])
GNN_EVAL_BATCH_SIZE = int(_preset["eval_batch_size"])
GNN_HIDDEN_DIM = int(_preset["hidden_dim"])
GNN_LAYERS = int(_preset["layers"])
GNN_NUM_WORKERS = 0
GNN_PIN_MEMORY = None
GRAPH_SELECTION_STRATEGY = "class_balanced"  # first | class_balanced
GNN_LEARNING_RATE = 1e-3
GNN_EARLY_STOPPING_PATIENCE = 4 if TRAINING_PRESET == "8gb_safe" else 8

CANDIDATE_ROOTS = [DATA_LAKE_ROOT]

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

cfg = ExperimentConfig(
    project_root=PROJECT_ROOT,
    experiment_name=EXPERIMENT_NAME,
    strict_schema=STRICT_SCHEMA,
    canary_mode=CANARY_MODE,
    random_seed=RANDOM_SEED,
    train_tabular_baselines=TRAIN_TABULAR_BASELINES,
    train_gnn_baselines=TRAIN_GNN_BASELINES,
    train_pna=TRAIN_PNA,
    train_radial_typed_pna=TRAIN_RADIAL_TYPED_PNA,
    train_graphgps=TRAIN_GRAPHGPS,
    train_physics_loss_ablation=TRAIN_PHYSICS_LOSS_ABLATION,
    train_opf_proxy=TRAIN_OPF_PROXY,
    candidate_roots=CANDIDATE_ROOTS,
)
cfg.make_dirs()

optional_modules = ["pyarrow", "sklearn", "xgboost", "lightgbm", "catboost", "torch", "torch_geometric", "optuna"]
DEPENDENCY_REPORT = dependency_report(optional_modules)
write_json(cfg.run_root / "dependency_report.json", DEPENDENCY_REPORT)
write_json(cfg.run_root / "training_preset.json", {"preset": TRAINING_PRESET, **_preset, "selected_architectures": SELECTED_GNN_ARCHITECTURES})
write_json(cfg.run_root / "final_run_config.json", {
    "experiment_name": EXPERIMENT_NAME,
    "canary_mode": CANARY_MODE,
    "training_preset": TRAINING_PRESET,
    "training_dataset_mix_mode": TRAINING_DATASET_MIX_MODE,
    "graph_selection_strategy": GRAPH_SELECTION_STRATEGY,
    "rebuild_graph_cache": REBUILD_GRAPH_CACHE,
    "max_gnn_graphs": MAX_GNN_GRAPHS,
    "selected_architectures": SELECTED_GNN_ARCHITECTURES,
    "claim_boundary": "Final-run-ready training interface; model validity still depends on held-out V3 metrics and OPF proxy availability.",
})
print("Project root:", PROJECT_ROOT)
print("Data lake root:", DATA_LAKE_ROOT)
print("Run root:", cfg.run_root)
print("Device:", DEVICE)
print("CANARY_MODE:", CANARY_MODE)
print("Training preset:", TRAINING_PRESET)
print("Selected GNN architectures:", SELECTED_GNN_ARCHITECTURES)
print("Training mix mode:", TRAINING_DATASET_MIX_MODE)
print("Training root name filter:", TRAINING_ROOT_NAME_FILTER)
print("V3 HF handoff:", V3_HF_HANDOFF_PATH)
print("USE_DISK_GRAPH_CACHE:", USE_DISK_GRAPH_CACHE)
print("REBUILD_GRAPH_CACHE:", REBUILD_GRAPH_CACHE)
print("MAX_GNN_GRAPHS:", MAX_GNN_GRAPHS)
print("GRAPH_SELECTION_STRATEGY:", GRAPH_SELECTION_STRATEGY)
print("GNN_BATCH_SIZE / EVAL:", GNN_BATCH_SIZE, GNN_EVAL_BATCH_SIZE)
print(json.dumps(DEPENDENCY_REPORT, indent=2, default=str))
'''
    )

    if not any("## 10B. Dataset Mix Diagnostics" in "".join(c.get("source", [])) for c in nb["cells"]):
        nb["cells"][21:21] = [
            _md(
                """
## 10B. Dataset Mix Diagnostics

This cell explains what will actually enter the GNN. It checks the disk graph-cache manifest after the V3/V2 curriculum filter: V3 rows are kept as the primary distribution, and V2 rows are kept only when they are `NEAR` or `VIOLATION` boundary examples. This is how we use the older V2 data without pretending that V2 is the final physical V3 distribution.
"""
            ),
            _code(
                """
if pyg_graph_dataset is not None:
    graph_manifest = pyg_graph_dataset.manifest.copy()
    graph_manifest_summary = {
        "graph_count": int(len(graph_manifest)),
        "split_counts": graph_manifest.get("split", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "class_counts": graph_manifest.get("primary_class", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "detail_mode_counts": graph_manifest.get("pf_detail_mode", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "scenario_suite_counts": graph_manifest.get("scenario_suite", pd.Series(dtype=str)).astype(str).value_counts().head(20).to_dict(),
        "source_root_count": int(graph_manifest.get("source_root", pd.Series(dtype=str)).astype(str).nunique()),
    }
    source_version = graph_manifest.get("source_root", pd.Series(dtype=str)).astype(str).str.extract(r"(pf_surrogate_v3|v3_physical|full6700|recovery39|pf_surrogate_v2)", expand=False).fillna("other")
    graph_manifest_summary["source_version_counts"] = source_version.value_counts().to_dict()
    write_json(cfg.run_root / "gnn_graph_manifest_summary.json", graph_manifest_summary)
    display(pd.DataFrame([graph_manifest_summary]))
    display(graph_manifest[[c for c in ["graph_id", "secondary_area_id", "primary_class", "split", "scenario_family", "pf_detail_mode", "source_root"] if c in graph_manifest.columns]].head(20))
elif HAS_ELIGIBLE_DATA:
    graph_manifest_summary = {"graph_count": 0, "reason": "PyG graph cache was not built or PyG is unavailable."}
    write_json(cfg.run_root / "gnn_graph_manifest_summary.json", graph_manifest_summary)
    print(graph_manifest_summary)
else:
    graph_manifest_summary = {"graph_count": 0, "reason": "No eligible PF roots were discovered."}
    write_json(cfg.run_root / "gnn_graph_manifest_summary.json", graph_manifest_summary)
    print(graph_manifest_summary)
"""
            ),
        ]

    for cell in nb["cells"]:
        text = "".join(cell.get("source", []))
        if text.startswith("## 11. Models Implemented"):
            cell["source"] = _src(
                """
## 11. Models Implemented and Trained

The model list is now explicit and configuration-driven. Notebook 30 no longer silently trains every heavy architecture. The default `8gb_safe` preset trains:

- `GraphMLPBaseline`: no message passing; a sanity baseline for whether topology-aware models add value.
- `EdgeMPNN_MultiTask`: edge-conditioned message passing using electrical edge attributes.
- `GraphSAGE_MultiTask`: a neighborhood/topology baseline.
- `GINE_MultiTask`: an edge-aware graph network.

The registry also documents heavier comparison models (`GATv2`, `PNA`, `RadialTypedPNA`, `GraphGPS`) and the OPF-proxy model. Enable those only after the safe preset completes. Every PF GNN uses the same multi-task heads: node voltage, edge loading, graph regression, graph class, and false-safe penalty. OPF proxy training remains separate and is only valid when OPF proxy tables exist.
"""
            )
        if text.startswith("from implementation_root.surrogate.pf_opf_v2.models import torch_available"):
            cell["source"] = _src(
                """
from implementation_root.surrogate.pf_opf_v2.models import torch_available, pyg_available, architecture_registry

architecture_registry_df = pd.DataFrame(architecture_registry())
model_capabilities = {
    "torch": torch_available(),
    "torch_geometric": pyg_available(),
    "training_preset": TRAINING_PRESET,
    "selected_architectures": SELECTED_GNN_ARCHITECTURES,
    "architecture_registry": architecture_registry_df.to_dict("records"),
    "train_pna_requested": TRAIN_PNA,
    "train_radial_typed_pna_requested": TRAIN_RADIAL_TYPED_PNA,
    "train_graphgps_requested": TRAIN_GRAPHGPS,
    "gnn_epochs": GNN_EPOCHS if not CANARY_MODE else cfg.canary_epochs,
    "gnn_batch_size": GNN_BATCH_SIZE,
    "gnn_eval_batch_size": GNN_EVAL_BATCH_SIZE,
    "gnn_hidden_dim": GNN_HIDDEN_DIM,
    "gnn_layers": GNN_LAYERS,
    "max_gnn_graphs": MAX_GNN_GRAPHS if not CANARY_MODE else cfg.max_canary_graphs,
    "8gb_safety_note": "Use debug_smoke_cpu only for path/import debugging. The thesis-facing default is 8gb_safe. Enable PNA/GraphGPS only after cache and smaller models are stable.",
}
write_json(cfg.run_root / "model_capabilities.json", model_capabilities)
architecture_registry_df.to_csv(cfg.run_root / "model_architecture_registry.csv", index=False)
print(json.dumps(model_capabilities, indent=2, default=str)[:6000])
display(architecture_registry_df)
"""
            )
        if text.startswith("from implementation_root.surrogate.pf_opf_v2.training import train_pyg_architectures"):
            cell["source"] = _src(
                """
from implementation_root.surrogate.pf_opf_v2.training import train_pyg_architectures, train_pyg_architectures_from_disk

active_epochs = cfg.canary_epochs if CANARY_MODE else GNN_EPOCHS
active_hidden_dim = 32 if CANARY_MODE else GNN_HIDDEN_DIM
active_layers = 2 if CANARY_MODE else GNN_LAYERS
active_batch_size = 2 if CANARY_MODE else GNN_BATCH_SIZE
active_eval_batch_size = 2 if CANARY_MODE else GNN_EVAL_BATCH_SIZE

if HAS_ELIGIBLE_DATA and TRAIN_GNN_BASELINES and pyg_graph_dataset is not None:
    gnn_metrics, gnn_predictions, gnn_skips = train_pyg_architectures_from_disk(
        pyg_graph_dataset,
        device=DEVICE,
        epochs=active_epochs,
        architecture_names=SELECTED_GNN_ARCHITECTURES,
        include_pna=TRAIN_PNA,
        include_radial_typed_pna=TRAIN_RADIAL_TYPED_PNA,
        include_graphgps=TRAIN_GRAPHGPS,
        hidden_dim=active_hidden_dim,
        layers=active_layers,
        batch_size=active_batch_size,
        eval_batch_size=active_eval_batch_size,
        num_workers=GNN_NUM_WORKERS,
        pin_memory=GNN_PIN_MEMORY,
        learning_rate=GNN_LEARNING_RATE,
        early_stopping_patience=0 if CANARY_MODE else GNN_EARLY_STOPPING_PATIENCE,
        checkpoint_dir=cfg.run_root / "checkpoints",
    )
    skipped_sections.extend(gnn_skips)
elif HAS_ELIGIBLE_DATA and TRAIN_GNN_BASELINES and pyg_graphs:
    gnn_metrics, gnn_predictions, gnn_skips = train_pyg_architectures(
        pyg_graphs,
        device=DEVICE,
        epochs=active_epochs,
        architecture_names=SELECTED_GNN_ARCHITECTURES,
        include_pna=TRAIN_PNA,
        include_radial_typed_pna=TRAIN_RADIAL_TYPED_PNA,
        include_graphgps=TRAIN_GRAPHGPS,
        hidden_dim=active_hidden_dim,
        layers=active_layers,
        batch_size=active_batch_size,
        eval_batch_size=active_eval_batch_size,
        num_workers=GNN_NUM_WORKERS,
        pin_memory=GNN_PIN_MEMORY,
        learning_rate=GNN_LEARNING_RATE,
        early_stopping_patience=0 if CANARY_MODE else GNN_EARLY_STOPPING_PATIENCE,
        checkpoint_dir=cfg.run_root / "checkpoints",
    )
    skipped_sections.extend(gnn_skips)
else:
    gnn_metrics = pd.DataFrame()
    gnn_predictions = pd.DataFrame()
    skipped_sections.append({"section": "gnn_training", "reason": "disabled, no eligible data, PyG missing, or graph build skipped"})

gnn_metrics.to_csv(cfg.run_root / "gnn_baseline_metrics.csv", index=False)
gnn_metrics.to_json(cfg.run_root / "gnn_baseline_metrics.json", orient="records", indent=2)
if not gnn_predictions.empty:
    gnn_predictions.to_parquet(cfg.run_root / "gnn_baseline_predictions.parquet", index=False)
print("GNN metrics rows:", len(gnn_metrics))
display(gnn_metrics.head(30))
"""
            )
        if text.startswith("from implementation_root.surrogate.pf_opf_v2.graph_disk import build_pyg_graph_cache_from_roots"):
            cell["source"] = _src(
                """
from implementation_root.surrogate.pf_opf_v2.graph_disk import build_pyg_graph_cache_from_roots, load_graph_disk_dataset
from implementation_root.surrogate.pf_opf_v2.graph_build import pyg_available

if HAS_ELIGIBLE_DATA and TRAIN_GNN_BASELINES and USE_DISK_GRAPH_CACHE:
    if CANARY_MODE:
        max_graphs = cfg.max_canary_graphs
    else:
        max_graphs = MAX_GNN_GRAPHS
    pyg_graph_dataset, pyg_build_report = build_pyg_graph_cache_from_roots(
        PASSED_ROOTS,
        splits,
        cfg.cache_dir / "pyg_graph_cache",
        max_graphs=max_graphs,
        rebuild=REBUILD_GRAPH_CACHE,
        area_source_policy=area_source_policy,
        selection_strategy=GRAPH_SELECTION_STRATEGY,
    )
    pyg_graphs = []
elif HAS_ELIGIBLE_DATA and TRAIN_GNN_BASELINES:
    from implementation_root.surrogate.pf_opf_v2.graph_build import build_pyg_graphs
    max_graphs = cfg.max_canary_graphs if CANARY_MODE else MAX_GNN_GRAPHS
    pyg_graphs, pyg_build_report = build_pyg_graphs(labels, nodes, edges, max_graphs=max_graphs, cache_dir=cfg.cache_dir)
    pyg_graph_dataset = None
else:
    pyg_graphs = []
    pyg_graph_dataset = None
    pyg_build_report = {"built": False, "skip_reason": "disabled or no eligible data"}
if TRAINING_DATASET_MIX_MODE == "v3_primary_plus_v2_boundary_curriculum" and pyg_graph_dataset is not None:
    from implementation_root.surrogate.pf_opf_v2.graph_disk import GraphDiskDataset
    manifest = pyg_graph_dataset.manifest.copy()
    source_text = manifest["source_root"].astype(str)
    is_v3 = source_text.str.contains("pf_surrogate_v3|v3_physical", case=False, na=False)
    class_series = manifest.get("primary_class", pd.Series("", index=manifest.index)).astype(str)
    is_v2_boundary = (
        source_text.str.contains("full6700_b50|recovery39", case=False, na=False)
        & class_series.isin(["NEAR", "VIOLATION"])
    )
    keep = is_v3 | is_v2_boundary
    curriculum_report = {
        "mode": TRAINING_DATASET_MIX_MODE,
        "raw_graphs": int(len(manifest)),
        "kept_graphs": int(keep.sum()),
        "dropped_v2_safe_graphs": int((~keep & source_text.str.contains("full6700_b50|recovery39", case=False, na=False)).sum()),
        "kept_class_counts": manifest.loc[keep, "primary_class"].astype(str).value_counts().to_dict() if "primary_class" in manifest else {},
        "policy": "Keep all V3 graphs; keep V2 only for NEAR/VIOLATION boundary curriculum. Final validation must be V3-held-out.",
        "graph_selection_strategy": GRAPH_SELECTION_STRATEGY,
    }
    pyg_graph_dataset = GraphDiskDataset(manifest.loc[keep].copy())
    pyg_build_report["curriculum_filter"] = curriculum_report
    write_json(cfg.run_root / "curriculum_filter_report.json", curriculum_report)
write_json(cfg.run_root / "pyg_dataset_build_report.json", pyg_build_report)
print(json.dumps(pyg_build_report, indent=2, default=str)[:5000])
"""
            )
        if text.startswith("training_report = {"):
            cell["source"] = _src(
                """
training_report = {
    "canary_mode": CANARY_MODE,
    "run_scope": "final_training_run" if not CANARY_MODE else "debug_canary_run",
    "training_preset": TRAINING_PRESET,
    "selected_architectures": SELECTED_GNN_ARCHITECTURES,
    "max_gnn_graphs": MAX_GNN_GRAPHS,
    "gnn_batch_size": GNN_BATCH_SIZE,
    "gnn_eval_batch_size": GNN_EVAL_BATCH_SIZE,
    "gnn_hidden_dim": GNN_HIDDEN_DIM,
    "gnn_layers": GNN_LAYERS,
    "tabular_metrics_rows": int(len(tabular_metrics)),
    "gnn_metrics_rows": int(len(gnn_metrics)),
    "pyg_build_report": pyg_build_report,
    "graph_manifest_summary": graph_manifest_summary,
    "graph_summary_build_report": graph_summary_report,
    "model_capabilities": model_capabilities,
    "skipped_sections": skipped_sections,
}
write_json(cfg.run_root / "training_report.json", training_report)
write_json(cfg.run_root / "final_training_report.json", training_report)
# Backward-compatible alias for old automation. Do not cite this file in thesis text.
write_json(cfg.run_root / "legacy_canary_report_alias.json", training_report)
print(json.dumps(training_report, indent=2, default=str)[:6000])
"""
            )
        if text.startswith("scoreboard_parts = []"):
            cell["source"] = _src(
                """
scoreboard_parts = []
if not tabular_metrics.empty:
    scoreboard_parts.append(tabular_metrics.assign(model_family="tabular"))
if not gnn_metrics.empty:
    scoreboard_parts.append(gnn_metrics.assign(model_family="gnn"))
scoreboard = pd.concat(scoreboard_parts, ignore_index=True, sort=False) if scoreboard_parts else pd.DataFrame()
if not scoreboard.empty:
    if "safety_weighted_score" not in scoreboard:
        from implementation_root.surrogate.pf_opf_v2.metrics import safety_weighted_score
        scoreboard["safety_weighted_score"] = [safety_weighted_score(row) for row in scoreboard.to_dict("records")]
    if "hardware_score" not in scoreboard:
        train_time = pd.to_numeric(scoreboard.get("training_time_seconds", pd.Series(dtype=float)), errors="coerce")
        latency = pd.to_numeric(scoreboard.get("inference_latency_ms_per_graph", pd.Series(dtype=float)), errors="coerce")
        params = pd.to_numeric(scoreboard.get("parameters", pd.Series(dtype=float)), errors="coerce")
        throughput = 1.0 / latency.replace(0, np.nan)
        if throughput.notna().any():
            throughput_norm = throughput / throughput.max()
        else:
            throughput_norm = 1.0 / (1.0 + train_time.fillna(train_time.median() if train_time.notna().any() else 1.0))
            throughput_norm = throughput_norm / throughput_norm.max()
        memory_penalty = 1.0 + params.fillna(0.0) / max(float(params.max()) if params.notna().any() else 1.0, 1.0)
        scoreboard["hardware_score"] = (throughput_norm / memory_penalty).astype(float)
    if "model_name" in scoreboard and not architecture_registry_df.empty:
        scoreboard = scoreboard.merge(
            architecture_registry_df[["model_name", "family", "memory_tier", "recommended_8gb", "description"]],
            on="model_name",
            how="left",
        )
    scoreboard = scoreboard.sort_values("safety_weighted_score", ascending=False)
scoreboard.to_csv(cfg.run_root / "model_scoreboard.csv", index=False)
scoreboard.to_json(cfg.run_root / "model_scoreboard.json", orient="records", indent=2)
if not scoreboard.empty:
    family_summary = scoreboard.groupby(["model_family", "memory_tier"], dropna=False).agg(
        model_count=("model_name", "count"),
        best_safety_weighted_score=("safety_weighted_score", "max"),
        median_hardware_score=("hardware_score", "median"),
    ).reset_index()
    family_summary.to_csv(cfg.run_root / "model_family_comparison.csv", index=False)
    display(family_summary)
print("Scoreboard rows:", len(scoreboard))
display(scoreboard.head(30))
"""
            )
    _write_notebook(path, nb)


def update_notebook_31() -> None:
    path = NB_DIR / "31_Scenario_Factory_V3_End_To_End_Digital_Twin_Pipeline.ipynb"
    nb = _load_notebook(path)
    nb["cells"][0]["source"] = _src(
        """
# 31 Scenario Factory V3 End-To-End Digital Twin Pipeline

This notebook is the operator/developer interface for generating V3 digital-twin data. It writes every scenario, topology, solver, report, and readiness artifact into the canonical data lake at `data/digital_twin_outputs` so Notebook 30 can train from one place.

Use `contract_5` when checking code contracts, `integration_20` when checking physical snapshot wiring, and `physical_100` only when you deliberately want a real pandapower smoke run. The notebook does not claim hidden UKPN underground LV cable truth, full AC OPF, or full daily time-slice PF unless the chosen mode actually produces those artifacts.
"""
    )
    if not any("Notebook 30 Handoff Contract" in "".join(c.get("source", [])) for c in nb["cells"]):
        nb["cells"][-1:-1] = [
            _md(
                """
## 13B. Notebook 30 Handoff Contract

Notebook 31 produces data; Notebook 30 trains models. A root is ready for Notebook 30 when it has `labels.parquet`, `pf_node_labels.parquet`, `pf_edge_labels.parquet`, `per_step_summary.parquet`, `timeseries_margins.parquet`, `boundary_ladder_summary.parquet`, and a run manifest that marks the run complete. Critical-mode roots are useful for boundary/stress surrogate training; sampled/all roots are required for full time-slice PF claims.
"""
            ),
            _code(
                """
notebook30_handoff = {
    "data_lake_root": str(DATA_LAKE_ROOT),
    "scenario_root": str(SCENARIO_ROOT),
    "topology_root": str(TOPOLOGY_ROOT),
    "solver_root": str(SOLVER_ROOT),
    "run_mode": RUN_MODE,
    "pf_campaign_mode": PF_CAMPAIGN_MODE,
    "ready_for_notebook_30_if_solver_files_exist": all((SOLVER_ROOT / name).exists() for name in [
        "labels.parquet", "pf_node_labels.parquet", "pf_edge_labels.parquet", "per_step_summary.parquet", "timeseries_margins.parquet", "boundary_ladder_summary.parquet",
    ]),
    "claim_boundary": "critical is not full time-slice PF; OPF proxy is not full AC OPF; UKPN overhead evidence is not hidden LV cable truth.",
}
(REPORT_ROOT / "notebook31_to_notebook30_handoff.json").write_text(json.dumps(notebook30_handoff, indent=2), encoding="utf-8")
print(json.dumps(notebook30_handoff, indent=2))
"""
            ),
        ]
    _write_notebook(path, nb)


def write_notebook_32() -> None:
    nb = {
        "cells": [
            _md(
                """# 32 Data Lake Organizer Standalone

This notebook is intentionally standalone: it does not import project modules. It helps you take downloaded Kaggle/Hugging Face ZIPs from a holding folder, extract or copy them into `data/digital_twin_outputs`, and write a manifest so Notebook 30 and Notebook 31 know where the outputs live.

Default action is `copy`, not destructive move. Change `ACTION = "move"` only after the dry run shows exactly what will happen."""
            ),
            _code(
                r'''from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_ROOT = PROJECT_ROOT / "implementation_root" / "reports" / "V3_manually_Downloaded"
DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
MANIFEST_ROOT = DATA_LAKE_ROOT / "_manifests"
ACTION = "copy"  # copy | move | extract_only
DRY_RUN = True
OVERWRITE = False

for p in [DATA_LAKE_ROOT, MANIFEST_ROOT]:
    p.mkdir(parents=True, exist_ok=True)
print("Download root:", DOWNLOAD_ROOT)
print("Data lake root:", DATA_LAKE_ROOT)
print("Action:", ACTION, "Dry run:", DRY_RUN)'''
            ),
            _md(
                """## Discover Downloaded ZIPs

The organizer recognizes distributed output ZIPs and leaves unknown files alone. It classifies roots by filename: V3 physical outputs go under `v3`, V2 recovery/full6700 outputs go under `v2`, and unknown legacy material goes under `legacy`."""
            ),
            _code(
                r'''def classify_zip(path: Path) -> tuple[str, str]:
    name = path.name.lower()
    if "v3" in name or "pf_surrogate_v3" in name:
        version = "v3"
    elif "v2" in name or "recovery39" in name or "full6700" in name:
        version = "v2"
    else:
        version = "legacy"
    stage = "solver" if "distributed_output" in name or "pf_labels" in name else "unknown"
    return version, stage

zips = sorted(DOWNLOAD_ROOT.rglob("*.zip")) if DOWNLOAD_ROOT.exists() else []
rows = []
for z in zips:
    version, stage = classify_zip(z)
    rows.append({"zip_path": str(z), "size_mb": round(z.stat().st_size / 1024 / 1024, 2), "version": version, "stage": stage})
print("ZIPs found:", len(rows))
for row in rows[:50]:
    print(row)'''
            ),
            _md(
                """## Extract Or Stage Files

Each ZIP is extracted to a temporary folder first, then recognizable `snapshot=*` folders are copied into the data lake. The notebook records every action in a manifest. If `DRY_RUN=True`, no files are written."""
            ),
            _code(
                r'''def copytree_safe(src: Path, dst: Path) -> str:
    if dst.exists() and not OVERWRITE:
        return "skipped_exists"
    if dst.exists() and OVERWRITE:
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return "copied"

actions = []
for row in rows:
    zip_path = Path(row["zip_path"])
    version = row["version"]
    extract_dir = DATA_LAKE_ROOT / "_staging" / zip_path.stem
    actions.append({"zip_path": str(zip_path), "planned_extract_dir": str(extract_dir), "dry_run": DRY_RUN})
    if DRY_RUN:
        continue
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    for snap in extract_dir.rglob("snapshot=*"):
        if not snap.is_dir():
            continue
        files = {p.name for p in snap.iterdir() if p.is_file() or p.is_dir()}
        if "labels.parquet" in files:
            target = DATA_LAKE_ROOT / version / "solver" / snap.name
        elif "scenario_manifest.parquet" in files or "injection_timeseries.parquet" in files:
            target = DATA_LAKE_ROOT / version / "scenario_factory" / snap.name
        elif "run_manifest.json" in files:
            target = DATA_LAKE_ROOT / version / "topology" / "phase3_9" / snap.name
        else:
            continue
        result = copytree_safe(snap, target)
        actions.append({"source": str(snap), "target": str(target), "result": result})
    if ACTION == "move":
        archive_target = DOWNLOAD_ROOT / "_organized" / zip_path.name
        archive_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(zip_path), str(archive_target))
        actions.append({"source": str(zip_path), "target": str(archive_target), "result": "moved_zip_after_extract"})

stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
manifest_path = MANIFEST_ROOT / f"standalone_organizer_actions_{stamp}.json"
manifest_path.write_text(json.dumps(actions, indent=2), encoding="utf-8")
print("Actions:", len(actions))
print("Manifest:", manifest_path)'''
            ),
            _md(
                """## Notebook 30/31 Data Contract

Notebook 30 expects uncompressed solver roots, not ZIP files. A training-ready solver root must contain `labels.parquet`, `pf_node_labels.parquet`, `pf_edge_labels.parquet`, `per_step_summary.parquet`, `timeseries_margins.parquet`, and `boundary_ladder_summary.parquet`. Notebook 31 writes new roots into the same data lake. ZIP files are just transport containers."""
            ),
            _code(
                r'''required = ["labels.parquet", "pf_node_labels.parquet", "pf_edge_labels.parquet", "per_step_summary.parquet", "timeseries_margins.parquet", "boundary_ladder_summary.parquet"]
summary = []
for root in sorted(DATA_LAKE_ROOT.rglob("snapshot=*")):
    if root.is_dir():
        present = {name: (root / name).exists() for name in required}
        if any(present.values()):
            summary.append({"root": str(root), **present, "training_ready": all(present.values())})
print("Candidate solver roots:", len(summary))
print("Training-ready roots:", sum(1 for r in summary if r["training_ready"]))
print(json.dumps(summary[:20], indent=2))'''
            ),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    _write_notebook(NB_DIR / "32_Data_Lake_Organizer_Standalone.ipynb", nb)


def write_notebook_33() -> None:
    nb = {
        "cells": [
            _md("""# 33 PF/OPF Data EDA, Cleaning, and Training Readiness Audit

This notebook is the data-science audit layer before GNN training. It discovers PF roots in the canonical data lake, summarizes class balance, checks missing/null/outlier patterns, applies the same hard cleaning rules used by Notebook 30, and writes before/after reports."""),
            _code(r'''from __future__ import annotations
import json, sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
RUN_ROOT = DATA_LAKE_ROOT / "surrogate_outputs" / "pf_opf_v2" / "eda_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RUN_ROOT.mkdir(parents=True, exist_ok=True)
print("Data lake:", DATA_LAKE_ROOT)
print("EDA run root:", RUN_ROOT)'''),
            _md("""## Discover Roots

A root is included only if it has the PF solver tables required for training. This notebook does not load every node/edge table into memory; it samples node/edge roots for visualization while loading all graph-level labels."""),
            _code(r'''from implementation_root.surrogate.pf_opf_v2.config import DEFAULT_ACCEPTED_DETAIL_MODES, DEFAULT_ACCEPTED_SUITES
from implementation_root.surrogate.pf_opf_v2.discovery import discover_completed_roots
from implementation_root.surrogate.pf_opf_v2.reporting import write_json, write_markdown

registry = discover_completed_roots(PROJECT_ROOT, [DATA_LAKE_ROOT], DEFAULT_ACCEPTED_SUITES, DEFAULT_ACCEPTED_DETAIL_MODES)
registry.to_csv(RUN_ROOT / "root_registry.csv", index=False)
eligible = registry[registry["status"].eq("eligible")].copy() if not registry.empty else pd.DataFrame()
print("Discovered roots:", len(registry), "Eligible:", len(eligible))
display(eligible.head(20))'''),
            _md("""## Load Labels and Samples

The label table is the graph/scenario-level target table. Node and edge samples are used for EDA plots and schema sanity; full node/edge tensors are streamed later by Notebook 30 when building the graph cache."""),
            _code(r'''from implementation_root.surrogate.pf_opf_v2.live_intake import load_labels_ladder_and_node_edge_samples, clean_labels_only

root_paths = eligible["root_path"].astype(str).tolist() if "root_path" in eligible else []
tables = load_labels_ladder_and_node_edge_samples(root_paths, node_edge_sample_roots=8)
labels = tables["labels"]
nodes = tables["pf_node_labels_sample"]
edges = tables["pf_edge_labels_sample"]
print("Labels:", labels.shape, "Node sample:", nodes.shape, "Edge sample:", edges.shape)
display(labels.head())'''),
            _md("""## Before-Cleaning EDA

This section creates histograms, class charts, correlation heatmaps, missingness summaries, and robust outlier reports. It is intentionally broad: the point is to catch impossible values before they become model targets."""),
            _code(r'''from implementation_root.surrogate.pf_opf_v2.eda import create_eda

eda_report = create_eda(labels, nodes, edges, RUN_ROOT / "before_cleaning_eda")
write_json(RUN_ROOT / "before_cleaning_eda_report.json", eda_report)
print(json.dumps(eda_report, indent=2, default=str)[:4000])'''),
            _md("""## Cleaning Policy

Hard removals include nonconverged PF, invalid GNN labels, missing graph IDs, voltage outside the conservative physical band, extreme thermal loading above 500%, and raw stress values above the legacy hard-outlier threshold. These rows are quarantined, not silently normalized."""),
            _code(r'''clean_labels, cleaning_report = clean_labels_only(labels)
write_json(RUN_ROOT / "cleaning_report.json", cleaning_report)
clean_labels.to_parquet(RUN_ROOT / "clean_labels.parquet", index=False)
clean_labels.to_csv(RUN_ROOT / "clean_labels.csv", index=False)
print(json.dumps(cleaning_report, indent=2, default=str)[:5000])'''),
            _md("""## After-Cleaning Comparison

This cell writes before/after class counts, version counts, detail-mode counts, and area coverage. The output is the quick answer to “what data is actually entering training?”"""),
            _code(r'''def counts(df, col):
    return df[col].astype(str).value_counts().to_dict() if col in df else {}
comparison = {
    "raw_rows": int(len(labels)),
    "clean_rows": int(len(clean_labels)),
    "raw_areas": int(labels["secondary_area_id"].nunique()) if "secondary_area_id" in labels else 0,
    "clean_areas": int(clean_labels["secondary_area_id"].nunique()) if "secondary_area_id" in clean_labels else 0,
    "raw_class_counts": counts(labels, "primary_class"),
    "clean_class_counts": counts(clean_labels, "primary_class"),
    "raw_detail_modes": counts(labels, "pf_detail_mode"),
    "clean_detail_modes": counts(clean_labels, "pf_detail_mode"),
    "claim_boundary": "Critical PF is not full time-slice PF; sampled/all roots are required for daily time-series claims.",
}
write_json(RUN_ROOT / "before_after_training_readiness.json", comparison)
pd.DataFrame([comparison]).to_csv(RUN_ROOT / "before_after_training_readiness.csv", index=False)
print(json.dumps(comparison, indent=2, default=str))'''),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    _write_notebook(NB_DIR / "33_PF_OPF_Data_EDA_Cleaning_Audit.ipynb", nb)


def write_notebook_34() -> None:
    nb = {
        "cells": [
            _md("""# 34 V2/V3 Curriculum and Class-Balance Experiments

V3 all48 outputs are the defensible physical target, but the current completed V3 distribution is SAFE-heavy. V2 contains more boundary examples. This notebook builds explicit training curricula so we can use V2 NEAR/VIOLATION examples as auxiliary boundary pretraining without contaminating final V3 validation claims."""),
            _code(r'''from __future__ import annotations
import json, sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
RUN_ROOT = DATA_LAKE_ROOT / "surrogate_outputs" / "pf_opf_v2" / "curriculum_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_ROOT.mkdir(parents=True, exist_ok=True)
print("Run root:", RUN_ROOT)'''),
            _md("""## Load Root Registry and Labels

The curriculum operates at graph/scenario level first. Node/edge tensors remain streamed by Notebook 30."""),
            _code(r'''from implementation_root.surrogate.pf_opf_v2.config import DEFAULT_ACCEPTED_DETAIL_MODES, DEFAULT_ACCEPTED_SUITES
from implementation_root.surrogate.pf_opf_v2.discovery import discover_completed_roots
from implementation_root.surrogate.pf_opf_v2.live_intake import load_labels_ladder_and_node_edge_samples, clean_labels_only
from implementation_root.surrogate.pf_opf_v2.reporting import write_json

registry = discover_completed_roots(PROJECT_ROOT, [DATA_LAKE_ROOT], DEFAULT_ACCEPTED_SUITES, DEFAULT_ACCEPTED_DETAIL_MODES)
eligible = registry[registry["status"].eq("eligible")].copy() if not registry.empty else pd.DataFrame()
root_paths = eligible["root_path"].astype(str).tolist() if "root_path" in eligible else []
tables = load_labels_ladder_and_node_edge_samples(root_paths, node_edge_sample_roots=0)
labels_raw = tables["labels"]
labels, cleaning_report = clean_labels_only(labels_raw)
labels["version_tag"] = np.where(labels["source_root"].astype(str).str.contains("pf_surrogate_v3|v3_physical", case=False, na=False), "v3", "v2_or_legacy")
print("Clean labels:", labels.shape)
display(labels.groupby(["version_tag", "primary_class"]).size().unstack(fill_value=0))'''),
            _md("""## Curriculum Algorithms

The notebook writes five candidate policies: V3 natural, V3 plus V2 boundary, class weights, stratified caps, and two-stage pretrain/fine-tune. The final validation set must remain V3-held-out."""),
            _code(r'''policies = []
base = labels.copy()
for name, mask in {
    "v3_only_natural": base["version_tag"].eq("v3"),
    "v3_plus_v2_boundary": base["version_tag"].eq("v3") | (base["version_tag"].ne("v3") & base["primary_class"].isin(["NEAR", "VIOLATION"])),
    "boundary_only_pretrain_pool": base["primary_class"].isin(["NEAR", "VIOLATION", "INFEASIBLE"]),
}.items():
    subset = base[mask].copy()
    cls = subset["primary_class"].astype(str).value_counts()
    policies.append({
        "policy": name,
        "rows": int(len(subset)),
        "areas": int(subset["secondary_area_id"].nunique()) if "secondary_area_id" in subset else 0,
        "safe": int(cls.get("SAFE", 0)),
        "near": int(cls.get("NEAR", 0)),
        "violation": int(cls.get("VIOLATION", 0)),
        "infeasible": int(cls.get("INFEASIBLE", 0)),
        "use_case": "final validation" if name == "v3_only_natural" else "training curriculum only",
    })

policy_df = pd.DataFrame(policies)
policy_df["near_plus_violation_ratio"] = (policy_df["near"] + policy_df["violation"]) / policy_df["rows"].replace(0, np.nan)
policy_df.to_csv(RUN_ROOT / "curriculum_policy_comparison.csv", index=False)
write_json(RUN_ROOT / "curriculum_policy_comparison.json", policy_df.to_dict("records"))
display(policy_df)'''),
            _md("""## Class Weights for Notebook 30

This cell creates a simple class-weight table. Notebook 30 can use it later for weighted sampling or loss weights. The current training code already has focal classification loss; this table makes the class imbalance explicit for future experiments."""),
            _code(r'''counts = labels["primary_class"].astype(str).value_counts()
weights = (counts.sum() / counts.clip(lower=1)).rename("normalised_weight")
weights = weights / weights.mean()
weights_df = pd.DataFrame({"primary_class": counts.index, "row_count": counts.values}).merge(weights.reset_index().rename(columns={"index": "primary_class"}), on="primary_class", how="left")
weights_df.to_csv(RUN_ROOT / "class_weights.csv", index=False)
display(weights_df)'''),
            _md("""## Recommended First Training Plan

For the next GNN iteration: train `8gb_safe` on `v3_plus_v2_boundary`, monitor false-safe rate and violation recall, then fine-tune/report on V3 held-out areas only. Do not use V2 to claim final V3 physical distribution accuracy."""),
            _code(r'''recommendation = {
    "recommended_policy": "v3_plus_v2_boundary for training; v3_only_natural for final validation",
    "notebook30_preset": "8gb_safe",
    "reason": "V3 is physically stronger but SAFE-heavy; V2 boundary rows improve violation/near learning as auxiliary curriculum.",
    "claim_boundary": "V2 rows are curriculum support, not final V3 physical evidence.",
}
write_json(RUN_ROOT / "curriculum_recommendation.json", recommendation)
print(json.dumps(recommendation, indent=2))'''),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    _write_notebook(NB_DIR / "34_V2_V3_Curriculum_Class_Balance_Experiments.ipynb", nb)


def write_notebook_35() -> None:
    nb = {
        "cells": [
            _md("""# 35 GNN Configuration Selector for 8GB VRAM

This notebook does not train by default. It creates a ranked configuration grid for Notebook 30 so you can choose a run that fits your hardware. The first objective is “finish without crashing”; quality comes after the graph cache and safe architectures run end-to-end."""),
            _code(r'''from __future__ import annotations
import json, sys
from pathlib import Path
from datetime import datetime
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
RUN_ROOT = DATA_LAKE_ROOT / "surrogate_outputs" / "pf_opf_v2" / "config_selection" / datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_ROOT.mkdir(parents=True, exist_ok=True)
print("Run root:", RUN_ROOT)'''),
            _md("""## Architecture Registry

The registry defines which models are safe to try first. `recommended_8gb=True` does not mean perfect quality; it means it is reasonable to start there before heavy research models."""),
            _code("""from implementation_root.surrogate.pf_opf_v2.models import architecture_registry\narch = pd.DataFrame(architecture_registry())\ndisplay(arch)"""),
            _md("""## Configuration Grid

The risk score is a heuristic combining architecture memory tier, hidden dimension, layers, batch size, and graph count. Use it to choose Notebook 30 settings. It is not a replacement for a real memory profiler."""),
            _code(r'''tier_weight = {"low": 1.0, "medium": 1.8, "high": 3.5, "very_high": 6.0}
rows = []
for _, a in arch.iterrows():
    if a["model_name"] == "EVFlexOPFProxyNet":
        continue
    for hidden in [32, 48, 64, 96]:
        for layers in [2, 3]:
            for batch in [1, 2, 4, 8]:
                for graphs in [192, 1000, 5000, 12000, None]:
                    risk = tier_weight.get(a["memory_tier"], 3.0) * (hidden / 48) ** 2 * (layers / 2) * max(batch, 1)
                    if graphs is None:
                        risk *= 1.7
                    elif graphs > 5000:
                        risk *= 1.25
                    rows.append({
                        "model_name": a["model_name"],
                        "family": a["family"],
                        "memory_tier": a["memory_tier"],
                        "recommended_8gb": bool(a["recommended_8gb"]),
                        "hidden_dim": hidden,
                        "layers": layers,
                        "batch_size": batch,
                        "max_graphs": graphs,
                        "memory_risk_score": round(risk, 2),
                        "8gb_verdict": "safe_start" if risk <= 3.0 else ("possible" if risk <= 7.0 else "risky"),
                    })
grid = pd.DataFrame(rows)
verdict_order = {"safe_start": 0, "possible": 1, "risky": 2}
grid["verdict_rank"] = grid["8gb_verdict"].map(verdict_order).fillna(9).astype(int)
grid = grid.sort_values(["verdict_rank", "memory_risk_score", "model_name"]).drop(columns=["verdict_rank"])
grid.to_csv(RUN_ROOT / "gnn_config_grid_8gb.csv", index=False)
display(grid.head(60))'''),
            _md("""## Recommended Notebook 30 Presets

Start with `debug_smoke_cpu` only if imports or data paths are uncertain. The normal thesis-facing first run is `8gb_safe`, which now rebuilds the graph cache using class-balanced graph selection. Use `balanced_quality` after the safe run produces a scoreboard. `full_research` is an overnight/research run, not a first run on 8GB VRAM."""),
            _code(r'''presets = pd.DataFrame([
    {"preset": "debug_smoke_cpu", "architectures": "GraphMLPBaseline, EdgeMPNN_MultiTask", "max_graphs": 192, "batch_size": 2, "hidden_dim": 32, "layers": 2, "purpose": "path/import/test only"},
    {"preset": "8gb_safe", "architectures": "GraphMLPBaseline, EdgeMPNN, GraphSAGE, GINE", "max_graphs": 5000, "batch_size": 2, "hidden_dim": 48, "layers": 2, "purpose": "first thesis-facing GNN training; rebuilds class-balanced graph cache"},
    {"preset": "balanced_quality", "architectures": "safe models + GATv2", "max_graphs": 12000, "batch_size": 4, "hidden_dim": 64, "layers": 3, "purpose": "better comparison after safe pass"},
    {"preset": "full_research", "architectures": "all registered PF architectures", "max_graphs": None, "batch_size": 8, "hidden_dim": 96, "layers": 3, "purpose": "overnight research only"},
])
presets.to_csv(RUN_ROOT / "notebook30_recommended_presets.csv", index=False)
display(presets)'''),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "pygments_lexer": "ipython3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    _write_notebook(NB_DIR / "35_GNN_Config_Selector_8GB.ipynb", nb)


def main() -> None:
    update_notebook_30()
    update_notebook_31()
    write_notebook_32()
    write_notebook_33()
    write_notebook_34()
    write_notebook_35()
    print("Updated Notebook 30/31 and wrote 32/33/34/35.")


if __name__ == "__main__":
    main()
