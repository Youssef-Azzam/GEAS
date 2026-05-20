"""Train a tiny GNN PF-surrogate smoke model on the Fix1 20-area dataset.

This is intentionally smoke-only:
- max 5 CPU epochs
- no hyperparameter search
- no 100-area scaling
- no full-London execution
- no serious GNN training claim
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import importlib.util
import json
import math
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.gnn_pf_surrogate import GNNPFSurrogate


IMPLEMENTATION_ROOT = SCRIPT_DIR.parent
DATASET_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "datasets" / "pylovo_v3_020_pf_fix1"
RUN_ROOT = IMPLEMENTATION_ROOT / "surrogate" / "runs" / "pylovo_v3_020_pf_fix1_gnn_smoke"

CLASS_TO_INDEX = {"SAFE": 0, "NEAR": 1, "VIOLATION": 2}
INDEX_TO_CLASS = {value: key for key, value in CLASS_TO_INDEX.items()}

NODE_NUMERIC_FEATURES = [
    "vn_kv",
    "degree",
    "hop_distance_to_transformer",
    "distance_to_transformer_m",
    "base_p_kw",
    "base_q_kvar",
    "ev_p_kw",
    "ev_q_kvar",
    "customer_count_proxy",
    "uprn_count_proxy",
    "building_count_proxy",
]
NODE_BOOL_FEATURES = ["is_transformer_lv_bus", "is_load_bus", "is_ev_bus", "is_service_terminal"]
EDGE_NUMERIC_FEATURES = ["length_m", "length_km", "r_ohm_per_km", "x_ohm_per_km", "max_i_ka"]
EDGE_BOOL_FEATURES = ["synthetic_flag", "repaired_connector_flag", "synthetic_service_cable_default"]
TARGET_COLUMNS = ["sigma_max", "v_min_pu", "v_max_pu", "max_line_loading_percent", "max_trafo_loading_percent"]


@dataclass
class GraphSample:
    graph_id: str
    secondary_area_id: str
    split: str
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    class_idx: int
    primary_class: str
    sigma_max: float
    v_min_pu: float
    v_max_pu: float
    max_line_loading_percent: float
    max_trafo_loading_percent: float


@dataclass
class GraphBatch:
    graph_ids: list[str]
    secondary_area_ids: list[str]
    splits: list[str]
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor
    class_idx: torch.Tensor
    sigma_max: torch.Tensor
    v_min_pu: torch.Tensor
    v_max_pu: torch.Tensor
    max_line_loading_percent: torch.Tensor
    max_trafo_loading_percent: torch.Tensor


def main() -> None:
    set_deterministic(seed=42)
    reset_run_dir()

    dataset = load_dataset(DATASET_ROOT)
    validation = validate_dataset(dataset)
    samples = build_graph_samples(dataset)
    splits = split_samples(samples)
    config = build_config(dataset, samples, validation)
    write_json(RUN_ROOT / "config.json", config)

    model = GNNPFSurrogate(
        node_feature_dim=len(NODE_NUMERIC_FEATURES) + len(NODE_BOOL_FEATURES),
        edge_feature_dim=len(EDGE_NUMERIC_FEATURES) + len(EDGE_BOOL_FEATURES),
        hidden_dim=config["model"]["hidden_dim"],
        message_passing_layers=config["model"]["message_passing_layers"],
        num_classes=len(CLASS_TO_INDEX),
        dropout=config["model"]["dropout"],
    )

    metrics = train_smoke_model(model, splits, config)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "class_to_index": CLASS_TO_INDEX,
        "node_numeric_features": NODE_NUMERIC_FEATURES,
        "node_bool_features": NODE_BOOL_FEATURES,
        "edge_numeric_features": EDGE_NUMERIC_FEATURES,
        "edge_bool_features": EDGE_BOOL_FEATURES,
    }
    torch.save(checkpoint, RUN_ROOT / "model.pt")
    write_json(RUN_ROOT / "train_metrics.json", metrics)
    print(json.dumps({"run_root": str(RUN_ROOT), "train_metrics": metrics}, indent=2))


def reset_run_dir() -> None:
    if RUN_ROOT.exists():
        shutil.rmtree(RUN_ROOT)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)


def load_dataset(dataset_root: Path) -> dict[str, Any]:
    required = [
        "graphs.parquet",
        "nodes.parquet",
        "edges.parquet",
        "labels.parquet",
        "splits.parquet",
        "feature_schema.json",
        "label_schema.json",
        "feature_stats.json",
        "leakage_audit.json",
        "dataset_readiness_report.json",
    ]
    missing = [name for name in required if not (dataset_root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required dataset files: {missing}")
    return {
        "root": dataset_root,
        "graphs": pd.read_parquet(dataset_root / "graphs.parquet"),
        "nodes": pd.read_parquet(dataset_root / "nodes.parquet"),
        "edges": pd.read_parquet(dataset_root / "edges.parquet"),
        "labels": pd.read_parquet(dataset_root / "labels.parquet"),
        "splits": pd.read_parquet(dataset_root / "splits.parquet"),
        "feature_schema": read_json(dataset_root / "feature_schema.json"),
        "label_schema": read_json(dataset_root / "label_schema.json"),
        "feature_stats": read_json(dataset_root / "feature_stats.json"),
        "leakage_audit": read_json(dataset_root / "leakage_audit.json"),
        "readiness_report": read_json(dataset_root / "dataset_readiness_report.json"),
    }


def validate_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    graphs = dataset["graphs"]
    nodes = dataset["nodes"]
    edges = dataset["edges"]
    labels = dataset["labels"]
    splits = dataset["splits"]

    graph_ids = set(graphs["graph_id"].astype(str))
    node_graph_ids = set(nodes["graph_id"].astype(str))
    edge_graph_ids = set(edges["graph_id"].astype(str))
    label_graph_ids = set(labels["graph_id"].astype(str))
    split_graph_ids = set(splits["graph_id"].astype(str))
    split_counts_by_area = splits.groupby("secondary_area_id")["split"].nunique()

    graph_node_counts = nodes.groupby("graph_id").size()
    graph_edge_counts = edges.groupby("graph_id").size()
    graph_label_counts = labels.groupby("graph_id").size()

    class_by_split = (
        labels.merge(splits[["graph_id", "split"]], on="graph_id")
        .groupby(["split", "primary_class"])
        .size()
        .unstack(fill_value=0)
        .to_dict()
    )
    checks = {
        "every_graph_has_nodes": all(graph_node_counts.reindex(list(graph_ids)).fillna(0).gt(0)),
        "every_graph_has_edges": all(graph_edge_counts.reindex(list(graph_ids)).fillna(0).gt(0)),
        "every_graph_has_one_label": all(graph_label_counts.reindex(list(graph_ids)).fillna(0).eq(1)),
        "no_graph_missing_from_splits": graph_ids <= split_graph_ids,
        "no_extra_label_graphs": label_graph_ids <= graph_ids,
        "no_extra_node_graphs": node_graph_ids <= graph_ids,
        "no_extra_edge_graphs": edge_graph_ids <= graph_ids,
        "no_secondary_area_split_leakage": bool(split_counts_by_area.max() == 1),
        "all_labels_valid_for_gnn": bool(labels["label_valid_for_gnn"].fillna(False).astype(bool).all()),
        "leakage_audit_passed": bool(dataset["leakage_audit"].get("passed")),
        "readiness_smoke_export_pass": dataset["readiness_report"].get("final_verdict") == "GNN_020_FIX1_DATASET_EXPORT_PASS_SMOKE_ONLY",
    }
    if not all(checks.values()):
        failed = {key: value for key, value in checks.items() if not value}
        raise RuntimeError(f"Dataset validation failed: {failed}")
    return {
        "checks": checks,
        "class_distribution_by_split": class_by_split,
        "graph_count": int(len(graphs)),
        "node_row_count": int(len(nodes)),
        "edge_row_count": int(len(edges)),
        "label_row_count": int(len(labels)),
    }


def build_graph_samples(dataset: dict[str, Any]) -> list[GraphSample]:
    graphs = dataset["graphs"]
    nodes = dataset["nodes"]
    edges = dataset["edges"]
    labels = dataset["labels"]
    splits = dataset["splits"]
    feature_stats = dataset["feature_stats"]
    label_lookup = labels.set_index("graph_id").to_dict(orient="index")
    split_lookup = splits.set_index("graph_id").to_dict(orient="index")
    graph_lookup = graphs.set_index("graph_id").to_dict(orient="index")
    samples: list[GraphSample] = []

    for graph_id in graphs["graph_id"].astype(str).tolist():
        graph_nodes = nodes[nodes["graph_id"].astype(str).eq(graph_id)].reset_index(drop=True)
        graph_edges = edges[edges["graph_id"].astype(str).eq(graph_id)].reset_index(drop=True)
        label = label_lookup[graph_id]
        split_row = split_lookup[graph_id]
        graph_row = graph_lookup[graph_id]
        node_id_to_idx = {str(node_id): idx for idx, node_id in enumerate(graph_nodes["node_id"].astype(str).tolist())}

        x = torch.tensor(node_features(graph_nodes, feature_stats), dtype=torch.float32)
        edge_index, edge_attr = edge_tensors(graph_edges, node_id_to_idx, feature_stats)
        samples.append(
            GraphSample(
                graph_id=graph_id,
                secondary_area_id=str(graph_row["secondary_area_id"]),
                split=str(split_row["split"]),
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                class_idx=CLASS_TO_INDEX[str(label["primary_class"])],
                primary_class=str(label["primary_class"]),
                sigma_max=float(label["sigma_max"]),
                v_min_pu=float(label["v_min_pu"]),
                v_max_pu=float(label["v_max_pu"]),
                max_line_loading_percent=float(label["max_line_loading_percent"]),
                max_trafo_loading_percent=float(label["max_trafo_loading_percent"]),
            )
        )
    return samples


def node_features(nodes: pd.DataFrame, feature_stats: dict[str, Any]) -> np.ndarray:
    numeric = []
    for column in NODE_NUMERIC_FEATURES:
        stats = feature_stats["nodes"][column]
        numeric.append(normalized_column(nodes[column], stats))
    bools = [nodes[column].fillna(False).astype(bool).astype(float).to_numpy() for column in NODE_BOOL_FEATURES]
    return np.stack(numeric + bools, axis=1)


def edge_tensors(edges: pd.DataFrame, node_id_to_idx: dict[str, int], feature_stats: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    edge_pairs: list[tuple[int, int]] = []
    edge_features: list[list[float]] = []
    for _, edge in edges.iterrows():
        src = node_id_to_idx.get(str(edge["from_node_id"]))
        dst = node_id_to_idx.get(str(edge["to_node_id"]))
        if src is None or dst is None:
            continue
        feature = edge_feature_row(edge, feature_stats)
        edge_pairs.append((src, dst))
        edge_features.append(feature)
        edge_pairs.append((dst, src))
        edge_features.append(feature)
    if not edge_pairs:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, len(EDGE_NUMERIC_FEATURES) + len(EDGE_BOOL_FEATURES)), dtype=torch.float32),
        )
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_features, dtype=torch.float32)
    return edge_index, edge_attr


def edge_feature_row(edge: pd.Series, feature_stats: dict[str, Any]) -> list[float]:
    values: list[float] = []
    for column in EDGE_NUMERIC_FEATURES:
        stats = feature_stats["edges"][column]
        values.append(normalize_value(edge.get(column), stats))
    for column in EDGE_BOOL_FEATURES:
        values.append(float(to_bool(edge.get(column))))
    return values


def normalized_column(series: pd.Series, stats: dict[str, Any]) -> np.ndarray:
    mean = float(stats["mean"]) if stats.get("mean") is not None else 0.0
    std = float(stats["std"]) if stats.get("std") not in {None, 0} else 1.0
    values = pd.to_numeric(series, errors="coerce").fillna(mean).astype(float)
    return ((values - mean) / max(std, 1e-8)).to_numpy()


def normalize_value(value: Any, stats: dict[str, Any]) -> float:
    mean = float(stats["mean"]) if stats.get("mean") is not None else 0.0
    std = float(stats["std"]) if stats.get("std") not in {None, 0} else 1.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = mean
    if math.isnan(numeric) or math.isinf(numeric):
        numeric = mean
    return float((numeric - mean) / max(std, 1e-8))


def to_bool(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def split_samples(samples: list[GraphSample]) -> dict[str, list[GraphSample]]:
    by_split: dict[str, list[GraphSample]] = {"train": [], "calibration": [], "validation": [], "test": []}
    for sample in samples:
        by_split.setdefault(sample.split, []).append(sample)
    return by_split


def build_config(dataset: dict[str, Any], samples: list[GraphSample], validation: dict[str, Any]) -> dict[str, Any]:
    labels = dataset["labels"]
    class_counts = labels["primary_class"].value_counts().to_dict()
    return {
        "artifact": "pylovo_v3_020_pf_fix1_gnn_smoke_config",
        "generated_at_utc": now_utc(),
        "dataset_root": str(DATASET_ROOT),
        "run_root": str(RUN_ROOT),
        "scope": "20_area_gnn_smoke_only",
        "serious_gnn_training": False,
        "hundred_area_scaling": False,
        "full_london": False,
        "seed": 42,
        "device": "cpu",
        "pyg_available": importlib.util.find_spec("torch_geometric") is not None,
        "graph_backend": "minimal_pytorch_fallback",
        "model": {
            "node_feature_dim": len(NODE_NUMERIC_FEATURES) + len(NODE_BOOL_FEATURES),
            "edge_feature_dim": len(EDGE_NUMERIC_FEATURES) + len(EDGE_BOOL_FEATURES),
            "hidden_dim": 48,
            "message_passing_layers": 2,
            "dropout": 0.05,
        },
        "training": {
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 0.003,
            "lambda_cls": 1.0,
            "lambda_sigma": 0.35,
            "lambda_v_min": 0.05,
            "boundary_beta": 2.0,
            "class_weights": class_weights(class_counts),
        },
        "features": {
            "node_numeric_features": NODE_NUMERIC_FEATURES,
            "node_bool_features": NODE_BOOL_FEATURES,
            "edge_numeric_features": EDGE_NUMERIC_FEATURES,
            "edge_bool_features": EDGE_BOOL_FEATURES,
            "normalization_source": "feature_stats.json train split only",
        },
        "class_to_index": CLASS_TO_INDEX,
        "validation": validation,
        "sample_count": len(samples),
    }


def class_weights(class_counts: dict[str, int]) -> list[float]:
    total = sum(class_counts.values())
    weights = []
    for cls in ["SAFE", "NEAR", "VIOLATION"]:
        count = max(1, int(class_counts.get(cls, 0)))
        weights.append(min(5.0, total / (len(CLASS_TO_INDEX) * count)))
    mean_weight = sum(weights) / len(weights)
    return [float(weight / mean_weight) for weight in weights]


def train_smoke_model(model: GNNPFSurrogate, splits: dict[str, list[GraphSample]], config: dict[str, Any]) -> dict[str, Any]:
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))
    class_weight = torch.tensor(config["training"]["class_weights"], dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weight, reduction="none")
    history: list[dict[str, float]] = []
    train_samples = splits["train"]
    validation_samples = splits["validation"]
    start = time.perf_counter()

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch_samples in batches(train_samples, int(config["training"]["batch_size"]), shuffle=True):
            batch = collate(batch_samples).to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = smoke_loss(output, batch, ce_loss, config)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        val_loss = evaluate_loss(model, validation_samples, ce_loss, config)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(epoch_losses)) if epoch_losses else None,
                "validation_loss": val_loss,
            }
        )

    elapsed = time.perf_counter() - start
    return {
        "artifact": "pylovo_v3_020_pf_fix1_train_metrics",
        "generated_at_utc": now_utc(),
        "scope": "20_area_gnn_smoke_only",
        "epochs_completed": len(history),
        "history": history,
        "elapsed_seconds": elapsed,
        "train_graph_count": len(train_samples),
        "validation_graph_count": len(validation_samples),
        "model_forward_pass_completed": True,
        "serious_gnn_training_claim": False,
        "hundred_area_scaling_executed": False,
        "full_london_executed": False,
    }


def smoke_loss(
    output: dict[str, torch.Tensor],
    batch: GraphBatch,
    ce_loss: nn.CrossEntropyLoss,
    config: dict[str, Any],
) -> torch.Tensor:
    boundary_beta = float(config["training"]["boundary_beta"])
    sample_weight = 1.0 + boundary_beta * (batch.class_idx != CLASS_TO_INDEX["SAFE"]).float()
    class_loss = (ce_loss(output["class_logits"], batch.class_idx) * sample_weight).mean()
    sigma_loss = (torch.abs(output["sigma"] - batch.sigma_max) * sample_weight).mean()
    v_min_loss = torch.abs(output["v_min_pu"] - batch.v_min_pu).mean()
    return (
        float(config["training"]["lambda_cls"]) * class_loss
        + float(config["training"]["lambda_sigma"]) * sigma_loss
        + float(config["training"]["lambda_v_min"]) * v_min_loss
    )


@torch.no_grad()
def evaluate_loss(model: GNNPFSurrogate, samples: list[GraphSample], ce_loss: nn.CrossEntropyLoss, config: dict[str, Any]) -> float | None:
    if not samples:
        return None
    model.eval()
    losses = []
    for batch_samples in batches(samples, int(config["training"]["batch_size"]), shuffle=False):
        batch = collate(batch_samples)
        output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        losses.append(float(smoke_loss(output, batch, ce_loss, config).item()))
    return float(np.mean(losses)) if losses else None


def batches(samples: list[GraphSample], batch_size: int, shuffle: bool) -> list[list[GraphSample]]:
    ordered = list(samples)
    if shuffle:
        random.shuffle(ordered)
    return [ordered[index : index + batch_size] for index in range(0, len(ordered), batch_size)]


def collate(samples: list[GraphSample]) -> GraphBatch:
    graph_ids: list[str] = []
    secondary_area_ids: list[str] = []
    split_values: list[str] = []
    x_parts = []
    edge_index_parts = []
    edge_attr_parts = []
    batch_parts = []
    class_idx = []
    sigma_max = []
    v_min_pu = []
    v_max_pu = []
    max_line_loading_percent = []
    max_trafo_loading_percent = []
    node_offset = 0

    for graph_number, sample in enumerate(samples):
        node_count = sample.x.shape[0]
        graph_ids.append(sample.graph_id)
        secondary_area_ids.append(sample.secondary_area_id)
        split_values.append(sample.split)
        x_parts.append(sample.x)
        edge_index_parts.append(sample.edge_index + node_offset)
        edge_attr_parts.append(sample.edge_attr)
        batch_parts.append(torch.full((node_count,), graph_number, dtype=torch.long))
        class_idx.append(sample.class_idx)
        sigma_max.append(sample.sigma_max)
        v_min_pu.append(sample.v_min_pu)
        v_max_pu.append(sample.v_max_pu)
        max_line_loading_percent.append(sample.max_line_loading_percent)
        max_trafo_loading_percent.append(sample.max_trafo_loading_percent)
        node_offset += node_count

    return GraphBatch(
        graph_ids=graph_ids,
        secondary_area_ids=secondary_area_ids,
        splits=split_values,
        x=torch.cat(x_parts, dim=0),
        edge_index=torch.cat(edge_index_parts, dim=1) if edge_index_parts else torch.empty((2, 0), dtype=torch.long),
        edge_attr=torch.cat(edge_attr_parts, dim=0) if edge_attr_parts else torch.empty((0, 0), dtype=torch.float32),
        batch=torch.cat(batch_parts, dim=0),
        class_idx=torch.tensor(class_idx, dtype=torch.long),
        sigma_max=torch.tensor(sigma_max, dtype=torch.float32),
        v_min_pu=torch.tensor(v_min_pu, dtype=torch.float32),
        v_max_pu=torch.tensor(v_max_pu, dtype=torch.float32),
        max_line_loading_percent=torch.tensor(max_line_loading_percent, dtype=torch.float32),
        max_trafo_loading_percent=torch.tensor(max_trafo_loading_percent, dtype=torch.float32),
    )


def graph_batch_to_device(batch: GraphBatch, device: torch.device) -> GraphBatch:
    return GraphBatch(
        graph_ids=batch.graph_ids,
        secondary_area_ids=batch.secondary_area_ids,
        splits=batch.splits,
        x=batch.x.to(device),
        edge_index=batch.edge_index.to(device),
        edge_attr=batch.edge_attr.to(device),
        batch=batch.batch.to(device),
        class_idx=batch.class_idx.to(device),
        sigma_max=batch.sigma_max.to(device),
        v_min_pu=batch.v_min_pu.to(device),
        v_max_pu=batch.v_max_pu.to(device),
        max_line_loading_percent=batch.max_line_loading_percent.to(device),
        max_trafo_loading_percent=batch.max_trafo_loading_percent.to(device),
    )


GraphBatch.to = graph_batch_to_device  # type: ignore[attr-defined]


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2), encoding="utf-8")


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, tuple):
        return [clean(item) for item in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


if __name__ == "__main__":
    main()
