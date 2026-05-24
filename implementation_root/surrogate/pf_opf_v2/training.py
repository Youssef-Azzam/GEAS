from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .losses import multitask_pf_loss, opf_proxy_loss
from .metrics import (
    CLASS_ORDER,
    OPF_PROXY_STATUS_ORDER,
    classification_metrics,
    opf_proxy_metrics,
    regression_metrics,
    safety_weighted_score,
)
from .models import (
    EdgeMPNN_MultiTask,
    EVFlexOPFProxyNet,
    GATv2_MultiTask,
    GINE_MultiTask,
    GraphGPS_PFNet_Fallback,
    GraphMLPBaseline,
    GraphSAGE_MultiTask,
    PNA_MultiTask_PFNet,
    RadialTypedPNA_PFNet,
    architecture_names,
    pyg_available,
)
from .graph_disk import assert_graph_feature_schema_consistent


def _count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _split_graphs(graphs: list[Any]) -> tuple[list[Any], list[Any], list[Any]]:
    train_graphs = [g for g in graphs if getattr(g, "split", "") == "train"]
    val_graphs = [g for g in graphs if getattr(g, "split", "") == "validation"]
    test_graphs = [g for g in graphs if getattr(g, "split", "") == "test"]
    if len(train_graphs) < 4 or len(val_graphs) < 2:
        split_at = max(4, int(0.7 * len(graphs)))
        val_at = max(split_at + 2, int(0.85 * len(graphs)))
        train_graphs = graphs[:split_at]
        val_graphs = graphs[split_at:val_at]
        test_graphs = graphs[val_at:] or val_graphs
    if not test_graphs:
        calibration_graphs = [g for g in graphs if getattr(g, "split", "") == "calibration"]
        test_graphs = calibration_graphs or val_graphs
    return train_graphs, val_graphs, test_graphs


def _batch_attr_list(batch: Any, name: str, count: int, default: Any = None) -> list[Any]:
    values = getattr(batch, name, None)
    if values is None:
        return [default] * count
    if isinstance(values, list):
        return values + [default] * max(0, count - len(values))
    if isinstance(values, tuple):
        return list(values) + [default] * max(0, count - len(values))
    if hasattr(values, "detach"):
        flat = values.detach().cpu().view(-1).tolist()
        return flat + [default] * max(0, count - len(flat))
    return [values] * count


def _normalise_architecture_names(names: list[str] | tuple[str, ...] | set[str] | None) -> list[str] | None:
    if names is None:
        return None
    return [str(name).strip() for name in names if str(name).strip()]


def _filtered_factories(
    factories: dict[str, Any],
    selected_names: list[str] | None,
    skipped: list[dict[str, str]],
) -> dict[str, Any]:
    if selected_names is None:
        return factories
    known = set(architecture_names())
    requested = list(dict.fromkeys(selected_names))
    for name in requested:
        if name not in known:
            skipped.append({"section": f"pyg_{name}", "reason": "unknown architecture name"})
    selected = {name: factories[name] for name in requested if name in factories}
    for name in requested:
        if name in known and name not in factories:
            skipped.append({"section": f"pyg_{name}", "reason": "architecture not enabled by current dependency/configuration"})
    return selected


def _cleanup_torch(model: Any | None = None) -> None:
    try:
        import gc
        import torch

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _degree_histogram(graphs: list[Any]):
    import torch
    from torch_geometric.utils import degree

    max_degree = 1
    degree_tensors = []
    for graph in graphs:
        if graph.edge_index.numel() == 0:
            continue
        deg = degree(graph.edge_index[1], num_nodes=graph.num_nodes, dtype=torch.float)
        degree_tensors.append(deg)
        if deg.numel():
            max_degree = max(max_degree, int(deg.max().item()))
    histogram = torch.zeros(max_degree + 1, dtype=torch.long)
    for deg in degree_tensors:
        histogram += torch.bincount(deg.long(), minlength=max_degree + 1)
    if int(histogram[0].item()) < 1:
        histogram[0] = 1
    return histogram


def _degree_histogram_from_dataset(dataset, *, limit: int = 2048):
    import torch
    from torch_geometric.utils import degree

    max_degree = 1
    degree_tensors = []
    count = min(int(len(dataset)), int(limit))
    for idx in range(count):
        graph = dataset[idx]
        if graph.edge_index.numel() == 0:
            continue
        deg = degree(graph.edge_index[1], num_nodes=graph.num_nodes, dtype=torch.float)
        degree_tensors.append(deg)
        if deg.numel():
            max_degree = max(max_degree, int(deg.max().item()))
    histogram = torch.zeros(max_degree + 1, dtype=torch.long)
    for deg in degree_tensors:
        histogram += torch.bincount(deg.long(), minlength=max_degree + 1)
    if int(histogram[0].item()) < 1:
        histogram[0] = 1
    return histogram


def _architecture_factories(
    node_dim: int,
    edge_dim: int,
    train_graphs: list[Any],
    *,
    include_pna: bool,
    include_radial_typed_pna: bool,
    include_graphgps: bool,
    hidden_dim: int,
    layers: int,
) -> dict[str, Any]:
    factories: dict[str, Any] = {
        "GraphMLPBaseline": lambda: GraphMLPBaseline(node_dim, edge_dim, hidden_dim=hidden_dim, layers=max(2, layers)),
        "EdgeMPNN_MultiTask": lambda: EdgeMPNN_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
        "GINE_MultiTask": lambda: GINE_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
        "GraphSAGE_MultiTask": lambda: GraphSAGE_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
        "GATv2_MultiTask": lambda: GATv2_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
    }
    deg = None
    if include_pna or include_radial_typed_pna:
        deg = _degree_histogram(train_graphs)
    if include_pna:
        factories["PNA_MultiTask_PFNet"] = lambda: PNA_MultiTask_PFNet(
            node_dim,
            edge_dim,
            deg=deg,
            hidden_dim=hidden_dim,
            layers=layers,
        )
    if include_radial_typed_pna:
        factories["RadialTypedPNA_PFNet"] = lambda: RadialTypedPNA_PFNet(
            node_dim,
            edge_dim,
            deg=deg,
            hidden_dim=hidden_dim,
            layers=layers,
        )
    if include_graphgps:
        factories["GraphGPS_PFNet_Fallback"] = lambda: GraphGPS_PFNet_Fallback(
            node_dim,
            edge_dim,
            hidden_dim=hidden_dim,
            layers=max(1, min(layers, 2)),
        )
    return factories


def _architecture_factories_with_degree(
    node_dim: int,
    edge_dim: int,
    deg,
    *,
    include_pna: bool,
    include_radial_typed_pna: bool,
    include_graphgps: bool,
    hidden_dim: int,
    layers: int,
) -> dict[str, Any]:
    factories: dict[str, Any] = {
        "GraphMLPBaseline": lambda: GraphMLPBaseline(node_dim, edge_dim, hidden_dim=hidden_dim, layers=max(2, layers)),
        "EdgeMPNN_MultiTask": lambda: EdgeMPNN_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
        "GINE_MultiTask": lambda: GINE_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
        "GraphSAGE_MultiTask": lambda: GraphSAGE_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
        "GATv2_MultiTask": lambda: GATv2_MultiTask(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers),
    }
    if include_pna:
        factories["PNA_MultiTask_PFNet"] = lambda: PNA_MultiTask_PFNet(
            node_dim,
            edge_dim,
            deg=deg,
            hidden_dim=hidden_dim,
            layers=layers,
        )
    if include_radial_typed_pna:
        factories["RadialTypedPNA_PFNet"] = lambda: RadialTypedPNA_PFNet(
            node_dim,
            edge_dim,
            deg=deg,
            hidden_dim=hidden_dim,
            layers=layers,
        )
    if include_graphgps:
        factories["GraphGPS_PFNet_Fallback"] = lambda: GraphGPS_PFNet_Fallback(
            node_dim,
            edge_dim,
            hidden_dim=hidden_dim,
            layers=max(1, min(layers, 2)),
        )
    return factories


def train_pyg_architectures(
    graphs: list[Any],
    device: str = "cpu",
    epochs: int = 20,
    *,
    architecture_names: list[str] | tuple[str, ...] | set[str] | None = None,
    include_pna: bool = True,
    include_radial_typed_pna: bool = True,
    include_graphgps: bool = True,
    hidden_dim: int = 96,
    layers: int = 3,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    checkpoint_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    available, reason = pyg_available()
    if not available:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "pyg_training", "reason": reason or "torch_geometric unavailable"}]
    if len(graphs) < 8:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "pyg_training", "reason": f"not enough graphs: {len(graphs)}"}]

    import torch
    from torch_geometric.loader import DataLoader

    assert_graph_feature_schema_consistent(graphs)

    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    selected_names = _normalise_architecture_names(architecture_names)
    if selected_names:
        include_pna = include_pna or "PNA_MultiTask_PFNet" in selected_names
        include_radial_typed_pna = include_radial_typed_pna or "RadialTypedPNA_PFNet" in selected_names
        include_graphgps = include_graphgps or "GraphGPS_PFNet_Fallback" in selected_names

    train_graphs, val_graphs, test_graphs = _split_graphs(graphs)
    eval_bs = int(eval_batch_size or batch_size)
    pin = bool(str(device).startswith("cuda")) if pin_memory is None else bool(pin_memory)
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True, num_workers=int(num_workers), pin_memory=pin)
    val_loader = DataLoader(val_graphs, batch_size=eval_bs, shuffle=False, num_workers=int(num_workers), pin_memory=pin)
    test_loader = DataLoader(test_graphs, batch_size=eval_bs, shuffle=False, num_workers=int(num_workers), pin_memory=pin)

    node_dim = int(graphs[0].x.size(-1))
    edge_dim = int(graphs[0].edge_attr.size(-1))
    factories = _architecture_factories(
        node_dim,
        edge_dim,
        train_graphs,
        include_pna=include_pna,
        include_radial_typed_pna=include_radial_typed_pna,
        include_graphgps=include_graphgps,
        hidden_dim=hidden_dim,
        layers=layers,
    )

    skipped: list[dict[str, str]] = []
    factories = _filtered_factories(factories, selected_names, skipped)
    rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    for name, factory in factories.items():
        start = time.perf_counter()
        model = None
        try:
            model = factory().to(device)
        except Exception as exc:
            skipped.append({"section": f"pyg_{name}", "reason": f"model_init:{type(exc).__name__}: {str(exc)[:220]}"})
            _cleanup_torch(model)
            continue

        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        best_val_loss = float("inf")
        best_epoch = -1
        best_state = None
        epochs_without_improvement = 0
        try:
            for epoch in range(max(int(epochs), 1)):
                train_loss = _train_one_epoch(model, train_loader, opt, device)
                val_loss = _mean_loss(model, val_loader, device)
                if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                    raise RuntimeError(f"nonfinite train/val loss at epoch {epoch + 1}: {train_loss}, {val_loss}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch + 1
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)
            metrics, predictions = evaluate_pyg_model(model, test_loader, device, name)
            metrics.update(
                {
                    "model_name": name,
                    "task": "node_edge_graph_multitask_pf",
                    "parameters": _count_params(model),
                    "training_time_seconds": time.perf_counter() - start,
                    "best_validation_loss": float(best_val_loss),
                    "best_epoch": int(best_epoch),
                    "train_graphs": int(len(train_graphs)),
                    "validation_graphs": int(len(val_graphs)),
                    "test_graphs": int(len(test_graphs)),
                }
            )
            metrics["safety_weighted_score"] = safety_weighted_score(metrics)
            rows.append(metrics)
            pred_rows.extend(predictions)
            if checkpoint_dir is not None:
                torch.save(
                    {
                        "model_name": name,
                        "model_state_dict": model.state_dict(),
                        "metrics": metrics,
                        "node_dim": node_dim,
                        "edge_dim": edge_dim,
                        "hidden_dim": hidden_dim,
                        "layers": layers,
                    },
                    checkpoint_dir / f"{name}_best.pt",
                )
        except Exception as exc:
            skipped.append({"section": f"pyg_{name}", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
        finally:
            _cleanup_torch(model)
    return pd.DataFrame(rows), pd.DataFrame(pred_rows), skipped


def train_pyg_architectures_from_disk(
    graph_dataset,
    device: str = "cpu",
    epochs: int = 20,
    *,
    architecture_names: list[str] | tuple[str, ...] | set[str] | None = None,
    include_pna: bool = True,
    include_radial_typed_pna: bool = True,
    include_graphgps: bool = True,
    hidden_dim: int = 96,
    layers: int = 3,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    checkpoint_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    available, reason = pyg_available()
    if not available:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "pyg_training", "reason": reason or "torch_geometric unavailable"}]
    if graph_dataset is None or len(graph_dataset) < 8:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "pyg_training", "reason": f"not enough graphs: {0 if graph_dataset is None else len(graph_dataset)}"}]

    from torch_geometric.loader import DataLoader

    assert_graph_feature_schema_consistent(graph_dataset)

    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    selected_names = _normalise_architecture_names(architecture_names)
    if selected_names:
        include_pna = include_pna or "PNA_MultiTask_PFNet" in selected_names
        include_radial_typed_pna = include_radial_typed_pna or "RadialTypedPNA_PFNet" in selected_names
        include_graphgps = include_graphgps or "GraphGPS_PFNet_Fallback" in selected_names

    train_dataset = graph_dataset.subset("train")
    val_dataset = graph_dataset.subset("validation")
    test_dataset = graph_dataset.subset("test")
    if len(train_dataset) < 4 or len(val_dataset) < 2:
        manifest = graph_dataset.manifest.sample(frac=1.0, random_state=20260513).reset_index(drop=True)
        train_end = max(4, int(0.70 * len(manifest)))
        val_end = max(train_end + 2, int(0.85 * len(manifest)))
        val_end = min(val_end, len(manifest))
        train_dataset = graph_dataset.__class__(manifest.iloc[:train_end].copy())
        val_dataset = graph_dataset.__class__(manifest.iloc[train_end:val_end].copy())
        test_dataset = graph_dataset.__class__(manifest.iloc[val_end:].copy())
        if len(test_dataset) < 2:
            test_dataset = val_dataset
    if len(test_dataset) < 2:
        calibration_dataset = graph_dataset.subset("calibration")
        test_dataset = calibration_dataset if len(calibration_dataset) >= 2 else val_dataset

    sample = train_dataset[0]
    node_dim = int(sample.x.size(-1))
    edge_dim = int(sample.edge_attr.size(-1))
    deg = _degree_histogram_from_dataset(train_dataset) if include_pna or include_radial_typed_pna else None
    factories = _architecture_factories_with_degree(
        node_dim,
        edge_dim,
        deg,
        include_pna=include_pna,
        include_radial_typed_pna=include_radial_typed_pna,
        include_graphgps=include_graphgps,
        hidden_dim=hidden_dim,
        layers=layers,
    )

    skipped: list[dict[str, str]] = []
    factories = _filtered_factories(factories, selected_names, skipped)
    eval_bs = int(eval_batch_size or batch_size)
    pin = bool(str(device).startswith("cuda")) if pin_memory is None else bool(pin_memory)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=int(num_workers), pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=eval_bs, shuffle=False, num_workers=int(num_workers), pin_memory=pin)
    test_loader = DataLoader(test_dataset, batch_size=eval_bs, shuffle=False, num_workers=int(num_workers), pin_memory=pin)

    rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    for name, factory in factories.items():
        start = time.perf_counter()
        model = None
        try:
            model = factory().to(device)
        except Exception as exc:
            skipped.append({"section": f"pyg_{name}", "reason": f"model_init:{type(exc).__name__}: {str(exc)[:220]}"})
            _cleanup_torch(model)
            continue
        import torch

        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        best_val_loss = float("inf")
        best_epoch = -1
        best_state = None
        epochs_without_improvement = 0
        try:
            for epoch in range(max(int(epochs), 1)):
                train_loss = _train_one_epoch(model, train_loader, opt, device)
                val_loss = _mean_loss(model, val_loader, device)
                if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                    raise RuntimeError(f"nonfinite train/val loss at epoch {epoch + 1}: {train_loss}, {val_loss}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch + 1
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)
            metrics, predictions = evaluate_pyg_model(model, test_loader, device, name)
            metrics.update(
                {
                    "model_name": name,
                    "task": "node_edge_graph_multitask_pf",
                    "parameters": _count_params(model),
                    "training_time_seconds": time.perf_counter() - start,
                    "best_validation_loss": float(best_val_loss),
                    "best_epoch": int(best_epoch),
                    "train_graphs": int(len(train_dataset)),
                    "validation_graphs": int(len(val_dataset)),
                    "test_graphs": int(len(test_dataset)),
                    "dataset_mode": "disk_graph_cache",
                }
            )
            metrics["safety_weighted_score"] = safety_weighted_score(metrics)
            rows.append(metrics)
            pred_rows.extend(predictions)
            if checkpoint_dir is not None:
                torch.save(
                    {
                        "model_name": name,
                        "model_state_dict": model.state_dict(),
                        "metrics": metrics,
                        "node_dim": node_dim,
                        "edge_dim": edge_dim,
                        "hidden_dim": hidden_dim,
                        "layers": layers,
                    },
                    checkpoint_dir / f"{name}_best.pt",
                )
        except Exception as exc:
            skipped.append({"section": f"pyg_{name}", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
        finally:
            _cleanup_torch(model)
    return pd.DataFrame(rows), pd.DataFrame(pred_rows), skipped


def train_pyg_canary(graphs: list[Any], device: str = "cpu", epochs: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    return train_pyg_architectures(
        graphs,
        device=device,
        epochs=epochs,
        include_pna=False,
        include_radial_typed_pna=False,
        include_graphgps=False,
        hidden_dim=48,
        layers=2,
        batch_size=8,
        early_stopping_patience=0,
    )


def _train_one_epoch(model, loader, opt, device: str) -> float:
    import torch

    model.train()
    losses: list[float] = []
    for batch in loader:
        batch = batch.to(device)
        opt.zero_grad(set_to_none=True)
        outputs = model(batch)
        loss, _ = multitask_pf_loss(outputs, batch)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _mean_loss(model, loader, device: str) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch)
            loss, _ = multitask_pf_loss(outputs, batch)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def evaluate_pyg_model(model, loader, device: str, model_name: str) -> tuple[dict[str, float], list[dict[str, Any]]]:
    import torch
    import torch.nn.functional as F

    model.eval()
    true_cls: list[str] = []
    pred_cls: list[str] = []
    graph_true = []
    graph_pred = []
    node_true = []
    node_pred = []
    edge_true = []
    edge_pred = []
    pred_rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    graph_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            probs_tensor = F.softmax(out["graph_class_logits"], dim=-1)
            cls_idx = probs_tensor.argmax(dim=-1).detach().cpu().numpy()
            y_cls = batch.y_class.view(-1).detach().cpu().numpy()
            batch_true_cls = [CLASS_ORDER[int(i)] for i in y_cls]
            batch_pred_cls = [CLASS_ORDER[int(i)] for i in cls_idx]
            true_cls.extend(batch_true_cls)
            pred_cls.extend(batch_pred_cls)
            graph_true_np = batch.y_graph.detach().cpu().numpy()
            graph_pred_np = out["graph_regression"].detach().cpu().numpy()
            prob_np = probs_tensor.detach().cpu().numpy()
            graph_true.append(graph_true_np)
            graph_pred.append(graph_pred_np)
            node_true_np = None
            node_pred_np = None
            edge_true_np = None
            edge_pred_np = None
            if hasattr(batch, "y_node"):
                node_true_np = batch.y_node.detach().cpu().numpy()
                node_pred_np = out["node_vm_pu"].detach().cpu().numpy()
                node_true.append(node_true_np)
                node_pred.append(node_pred_np)
            if hasattr(batch, "y_edge"):
                edge_true_np = batch.y_edge.detach().cpu().numpy()
                edge_pred_np = out["edge_loading_percent"].detach().cpu().numpy()
                edge_true.append(edge_true_np)
                edge_pred.append(edge_pred_np)
            graph_count += len(y_cls)
            graph_ids = _batch_attr_list(batch, "graph_id", len(batch_true_cls))
            area_ids = _batch_attr_list(batch, "secondary_area_id", len(batch_true_cls))
            splits = _batch_attr_list(batch, "split", len(batch_true_cls), "unknown")
            source_roots = _batch_attr_list(batch, "source_root", len(batch_true_cls))
            source_versions = _batch_attr_list(batch, "source_version", len(batch_true_cls))
            scenario_families = _batch_attr_list(batch, "scenario_family", len(batch_true_cls))
            public_ev_flags = _batch_attr_list(batch, "has_public_ev_topology", len(batch_true_cls))
            node_batch = getattr(batch, "batch", None)
            edge_batch = batch.batch[batch.edge_index[0]] if node_batch is not None and batch.edge_index.numel() else None
            for idx, (true, pred) in enumerate(zip(batch_true_cls, batch_pred_cls)):
                row: dict[str, Any] = {
                    "model_name": model_name,
                    "graph_id": graph_ids[idx],
                    "secondary_area_id": area_ids[idx],
                    "split": splits[idx],
                    "source_root": source_roots[idx],
                    "source_version": source_versions[idx],
                    "scenario_family": scenario_families[idx],
                    "has_public_ev_topology": public_ev_flags[idx],
                    "primary_class": true,
                    "predicted_primary_class": pred,
                    "prediction_correct": bool(true == pred),
                    "node_count": int((node_batch == idx).sum().item()) if node_batch is not None else None,
                    "directed_edge_count": int((edge_batch == idx).sum().item()) if edge_batch is not None else None,
                }
                for class_idx, class_name in enumerate(CLASS_ORDER):
                    row[f"prob_{class_name.lower()}"] = float(prob_np[idx, class_idx])
                if graph_true_np.shape[1] >= 3 and graph_pred_np.shape[1] >= 3:
                    graph_names = ["v_min_pu", "max_line_loading_percent", "max_trafo_loading_percent"]
                    for target_idx, target_name in enumerate(graph_names):
                        row[f"graph_{target_name}_true"] = float(graph_true_np[idx, target_idx])
                        row[f"graph_{target_name}_pred"] = float(graph_pred_np[idx, target_idx])
                        row[f"graph_{target_name}_abs_error"] = float(
                            abs(graph_pred_np[idx, target_idx] - graph_true_np[idx, target_idx])
                        )
                if node_true_np is not None and node_pred_np is not None and node_batch is not None:
                    mask = (node_batch == idx).detach().cpu().numpy().astype(bool)
                    if mask.any():
                        nt = node_true_np[mask].reshape(-1)
                        npred = node_pred_np[mask].reshape(-1)
                        row["node_voltage_mae"] = float(np.mean(np.abs(npred - nt)))
                        row["node_voltage_min_true"] = float(np.min(nt))
                        row["node_voltage_min_pred"] = float(np.min(npred))
                if edge_true_np is not None and edge_pred_np is not None and edge_batch is not None:
                    mask = (edge_batch == idx).detach().cpu().numpy().astype(bool)
                    if mask.any():
                        et = edge_true_np[mask].reshape(-1)
                        epred = edge_pred_np[mask].reshape(-1)
                        row["edge_loading_mae"] = float(np.mean(np.abs(epred - et)))
                        row["edge_loading_max_true"] = float(np.max(et))
                        row["edge_loading_max_pred"] = float(np.max(epred))
                pred_rows.append(row)
    elapsed = max(time.perf_counter() - start, 1e-9)
    metrics = classification_metrics(true_cls, pred_cls)
    if graph_true:
        gt = np.concatenate(graph_true, axis=0)
        gp = np.concatenate(graph_pred, axis=0)
        metrics.update(regression_metrics(gt[:, 0], gp[:, 0], "graph_v_min_pu"))
        metrics.update(regression_metrics(gt[:, 1], gp[:, 1], "graph_max_line_loading_percent"))
        metrics.update(regression_metrics(gt[:, 2], gp[:, 2], "graph_max_trafo_loading_percent"))
    if node_true:
        metrics.update(regression_metrics(np.concatenate(node_true).ravel(), np.concatenate(node_pred).ravel(), "node_voltage"))
    if edge_true:
        metrics.update(regression_metrics(np.concatenate(edge_true).ravel(), np.concatenate(edge_pred).ravel(), "edge_loading"))
    metrics["inference_latency_ms_per_graph"] = float(1000.0 * elapsed / max(graph_count, 1))
    return metrics, pred_rows


def _train_opf_one_epoch(model, loader, opt, device: str) -> float:
    import torch

    model.train()
    losses: list[float] = []
    for batch in loader:
        batch = batch.to(device)
        opt.zero_grad(set_to_none=True)
        outputs = model(batch)
        loss, _ = opf_proxy_loss(outputs, batch)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite OPF proxy loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _mean_opf_loss(model, loader, device: str) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch)
            loss, _ = opf_proxy_loss(outputs, batch)
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def evaluate_opf_proxy_model(model, loader, device: str, model_name: str = "EVFlexOPFProxyNet") -> tuple[dict[str, float], list[dict[str, Any]]]:
    import torch
    import torch.nn.functional as F

    model.eval()
    graph_true: list[np.ndarray] = []
    graph_pred: list[np.ndarray] = []
    status_true: list[np.ndarray] = []
    status_pred: list[np.ndarray] = []
    constraints_true: list[np.ndarray] = []
    constraints_pred: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    graph_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            y_graph = batch.y_opf_graph.detach().cpu().numpy()
            pred_graph = out["graph_regression"].detach().cpu().numpy()
            graph_true.append(y_graph)
            graph_pred.append(pred_graph)
            status_logits = out["status_logits"]
            status_idx = status_logits.argmax(dim=-1).detach().cpu().numpy()
            y_status = batch.y_opf_status.view(-1).detach().cpu().numpy() if hasattr(batch, "y_opf_status") else None
            if y_status is not None:
                status_true.append(y_status)
                status_pred.append(status_idx)
            constraint_probs = torch.sigmoid(out["constraint_logits"]).detach().cpu().numpy()
            y_constraints = batch.y_opf_constraints.detach().cpu().numpy() if hasattr(batch, "y_opf_constraints") else None
            if y_constraints is not None:
                constraints_true.append(y_constraints)
                constraints_pred.append(constraint_probs)
            count = int(y_graph.shape[0])
            graph_count += count
            graph_ids = _batch_attr_list(batch, "graph_id", count)
            area_ids = _batch_attr_list(batch, "secondary_area_id", count)
            splits = _batch_attr_list(batch, "split", count, "unknown")
            statuses = _batch_attr_list(batch, "opf_proxy_status", count)
            source_roots = _batch_attr_list(batch, "source_root", count)
            for idx in range(count):
                pred_status_idx = int(status_idx[idx])
                true_status_idx = int(y_status[idx]) if y_status is not None else None
                rows.append(
                    {
                        "model_name": model_name,
                        "graph_id": graph_ids[idx],
                        "secondary_area_id": area_ids[idx],
                        "split": splits[idx],
                        "source_root": source_roots[idx],
                        "opf_proxy_status": statuses[idx],
                        "true_status": OPF_PROXY_STATUS_ORDER[true_status_idx]
                        if true_status_idx is not None and 0 <= true_status_idx < len(OPF_PROXY_STATUS_ORDER)
                        else None,
                        "predicted_status": OPF_PROXY_STATUS_ORDER[pred_status_idx]
                        if 0 <= pred_status_idx < len(OPF_PROXY_STATUS_ORDER)
                        else str(pred_status_idx),
                        "served_fraction_true": float(y_graph[idx, 0]),
                        "served_fraction_pred": float(pred_graph[idx, 0]),
                        "ev_curtailment_fraction_true": float(y_graph[idx, 1]),
                        "ev_curtailment_fraction_pred": float(pred_graph[idx, 1]),
                        "curtailed_ev_kw_true": float(y_graph[idx, 2]),
                        "curtailed_ev_kw_pred": float(pred_graph[idx, 2]),
                        "post_control_pf_converged_true": float(y_constraints[idx, 0]) if y_constraints is not None else None,
                        "post_control_pf_converged_prob": float(constraint_probs[idx, 0]),
                        "voltage_constraints_satisfied_true": float(y_constraints[idx, 1]) if y_constraints is not None else None,
                        "voltage_constraints_satisfied_prob": float(constraint_probs[idx, 1]),
                        "thermal_constraints_satisfied_true": float(y_constraints[idx, 2]) if y_constraints is not None else None,
                        "thermal_constraints_satisfied_prob": float(constraint_probs[idx, 2]),
                        "status_confidence": float(F.softmax(status_logits, dim=-1).detach().cpu().numpy()[idx].max()),
                    }
                )
    metrics = opf_proxy_metrics(
        np.concatenate(graph_true, axis=0) if graph_true else np.empty((0, 3)),
        np.concatenate(graph_pred, axis=0) if graph_pred else np.empty((0, 3)),
        y_status_true=np.concatenate(status_true, axis=0) if status_true else None,
        y_status_pred=np.concatenate(status_pred, axis=0) if status_pred else None,
        y_constraints_true=np.concatenate(constraints_true, axis=0) if constraints_true else None,
        y_constraints_pred=np.concatenate(constraints_pred, axis=0) if constraints_pred else None,
    )
    metrics["inference_latency_ms_per_graph"] = float(1000.0 * max(time.perf_counter() - start, 1e-9) / max(graph_count, 1))
    return metrics, rows


def train_opf_proxy_graphs(
    graphs: list[Any],
    device: str = "cpu",
    epochs: int = 20,
    *,
    hidden_dim: int = 64,
    layers: int = 3,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    checkpoint_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    available, reason = pyg_available()
    if not available:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "opf_proxy_training", "reason": reason or "torch_geometric unavailable"}]
    if len(graphs) < 8:
        return pd.DataFrame(), pd.DataFrame(), [{"section": "opf_proxy_training", "reason": f"not enough OPF graphs: {len(graphs)}"}]

    import torch
    from torch_geometric.loader import DataLoader

    assert_graph_feature_schema_consistent(graphs)
    train_graphs, val_graphs, test_graphs = _split_graphs(graphs)
    eval_bs = int(eval_batch_size or batch_size)
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=eval_bs, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=eval_bs, shuffle=False)

    node_dim = int(graphs[0].x.size(-1))
    edge_dim = int(graphs[0].edge_attr.size(-1))
    model = EVFlexOPFProxyNet(node_dim, edge_dim, hidden_dim=hidden_dim, layers=layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    epochs_without_improvement = 0
    skipped: list[dict[str, str]] = []
    start = time.perf_counter()
    try:
        for epoch in range(max(int(epochs), 1)):
            train_loss = _train_opf_one_epoch(model, train_loader, opt, device)
            val_loss = _mean_opf_loss(model, val_loader, device)
            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                raise RuntimeError(f"nonfinite OPF train/val loss at epoch {epoch + 1}: {train_loss}, {val_loss}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        metrics, predictions = evaluate_opf_proxy_model(model, test_loader, device)
        metrics.update(
            {
                "model_name": "EVFlexOPFProxyNet",
                "task": "opf_proxy_ev_curtailment",
                "parameters": _count_params(model),
                "training_time_seconds": time.perf_counter() - start,
                "best_validation_loss": float(best_val_loss),
                "best_epoch": int(best_epoch),
                "train_graphs": int(len(train_graphs)),
                "validation_graphs": int(len(val_graphs)),
                "test_graphs": int(len(test_graphs)),
            }
        )
        if checkpoint_dir is not None:
            torch.save(
                {
                    "model_name": "EVFlexOPFProxyNet",
                    "model_state_dict": model.state_dict(),
                    "metrics": metrics,
                    "node_dim": node_dim,
                    "edge_dim": edge_dim,
                    "hidden_dim": hidden_dim,
                    "layers": layers,
                },
                checkpoint_dir / "EVFlexOPFProxyNet_best.pt",
            )
        return pd.DataFrame([metrics]), pd.DataFrame(predictions), skipped
    except Exception as exc:
        skipped.append({"section": "opf_proxy_training", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
        return pd.DataFrame(), pd.DataFrame(), skipped
    finally:
        _cleanup_torch(model)
