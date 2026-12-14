from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import build_edge_feature_matrix, build_node_feature_matrix
from .metrics import CLASS_ORDER


def pyg_available() -> tuple[bool, str | None]:
    try:
        import torch  # noqa: F401
        import torch_geometric  # noqa: F401

        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:250]}"


def _target_value(row: pd.Series, col: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(col, default))
    except Exception:
        return default
    return value if np.isfinite(value) else default


def build_pyg_graphs(
    labels: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    max_graphs: int | None,
    cache_dir: Path,
) -> tuple[list[Any], dict[str, Any]]:
    available, reason = pyg_available()
    if not available:
        return [], {"built": False, "skip_reason": reason}

    import torch
    from torch_geometric.data import Data

    cache_dir.mkdir(parents=True, exist_ok=True)
    valid_labels = labels[labels.get("label_valid_for_gnn", pd.Series(True, index=labels.index)).fillna(False).astype(bool)].copy()
    graph_ids = valid_labels["graph_id"].dropna().astype(str).drop_duplicates().tolist()
    if max_graphs:
        graph_ids = graph_ids[:max_graphs]
    selected_graph_ids = set(graph_ids)
    label_by_graph = valid_labels.set_index("graph_id")
    nodes_selected = nodes[nodes["graph_id"].astype(str).isin(selected_graph_ids)].copy()
    edges_selected = edges[edges["graph_id"].astype(str).isin(selected_graph_ids)].copy()
    node_features_all, node_cols = build_node_feature_matrix(nodes_selected)
    edge_features_all, edge_cols = build_edge_feature_matrix(edges_selected)
    public_ev_node = pd.Series(False, index=nodes_selected.index)
    if "is_public_ev_terminal" in nodes_selected:
        public_ev_node = public_ev_node | nodes_selected["is_public_ev_terminal"].fillna(False).astype(bool)
    if "node_type" in nodes_selected:
        public_ev_node = public_ev_node | nodes_selected["node_type"].astype(str).str.lower().eq("public_ev")
    public_ev_edge = pd.Series(False, index=edges_selected.index)
    if "is_public_ev_lateral" in edges_selected:
        public_ev_edge = public_ev_edge | edges_selected["is_public_ev_lateral"].fillna(False).astype(bool)
    if "edge_type" in edges_selected:
        public_ev_edge = public_ev_edge | edges_selected["edge_type"].astype(str).str.lower().eq("public_ev_lateral")
    public_ev_by_graph = {
        str(graph_id): True
        for graph_id in set(nodes_selected.loc[public_ev_node, "graph_id"].astype(str)).union(
            set(edges_selected.loc[public_ev_edge, "graph_id"].astype(str))
        )
    }
    nodes_work = pd.concat(
        [nodes_selected[["graph_id", "node_id"]].reset_index(drop=True), node_features_all.reset_index(drop=True)],
        axis=1,
    )
    edges_work = pd.concat(
        [
            edges_selected[["graph_id", "edge_id", "from_node_id", "to_node_id"]].reset_index(drop=True),
            edge_features_all.reset_index(drop=True),
        ],
        axis=1,
    )
    graphs: list[Any] = []
    skipped = 0
    for graph_id in graph_ids:
        node_part = nodes_work[nodes_work["graph_id"].astype(str).eq(graph_id)].copy()
        edge_part = edges_work[edges_work["graph_id"].astype(str).eq(graph_id)].copy()
        node_targets = nodes_selected[nodes_selected["graph_id"].astype(str).eq(graph_id)].copy()
        edge_targets = edges_selected[edges_selected["graph_id"].astype(str).eq(graph_id)].copy()
        if node_part.empty or edge_part.empty or graph_id not in label_by_graph.index:
            skipped += 1
            continue
        node_index = {node_id: idx for idx, node_id in enumerate(node_part["node_id"].astype(str).tolist())}
        src = edge_part["from_node_id"].astype(str).map(node_index)
        dst = edge_part["to_node_id"].astype(str).map(node_index)
        edge_mask = src.notna() & dst.notna()
        edge_mask_np = edge_mask.to_numpy(dtype=bool)
        if int(edge_mask_np.sum()) == 0:
            skipped += 1
            continue
        edge_index_np = np.vstack(
            [
                src.iloc[edge_mask_np].astype(int).to_numpy(),
                dst.iloc[edge_mask_np].astype(int).to_numpy(),
            ]
        )
        edge_index = torch.tensor(edge_index_np, dtype=torch.long)
        reverse_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        edge_index = torch.cat([edge_index, reverse_edge_index], dim=1)
        edge_attr_np = edge_part.iloc[edge_mask_np][edge_cols].to_numpy(dtype=np.float32)
        edge_attr = torch.tensor(np.concatenate([edge_attr_np, edge_attr_np], axis=0), dtype=torch.float32)
        x = torch.tensor(node_part[node_cols].to_numpy(dtype=np.float32), dtype=torch.float32)
        node_y = torch.tensor(
            pd.to_numeric(node_targets["vm_pu"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
            dtype=torch.float32,
        ).view(-1, 1)
        edge_y_np = (
            pd.to_numeric(edge_targets.iloc[edge_mask_np]["loading_percent"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )
        edge_y = torch.tensor(np.concatenate([edge_y_np, edge_y_np], axis=0), dtype=torch.float32).view(-1, 1)
        row = label_by_graph.loc[graph_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        cls = str(row.get("primary_class"))
        y_class = torch.tensor([CLASS_ORDER.index(cls) if cls in CLASS_ORDER else CLASS_ORDER.index("VIOLATION")], dtype=torch.long)
        y_graph = torch.tensor(
            [
                _target_value(row, "v_min_pu"),
                _target_value(row, "max_line_loading_percent"),
                _target_value(row, "max_trafo_loading_percent"),
            ],
            dtype=torch.float32,
        ).view(1, -1)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y_node=node_y, y_edge=edge_y, y_graph=y_graph, y_class=y_class)
        data.graph_id = graph_id
        data.secondary_area_id = str(row.get("secondary_area_id"))
        data.scenario_family = str(row.get("scenario_family"))
        data.split = str(row.get("split", "unknown"))
        data.has_public_ev_topology = bool(public_ev_by_graph.get(graph_id, False))
        data.node_feature_columns = node_cols
        data.edge_feature_columns = edge_cols
        graphs.append(data)
    report = {
        "built": True,
        "graph_count": len(graphs),
        "skipped_graph_count": skipped,
        "selected_node_rows": int(len(nodes_selected)),
        "selected_edge_rows": int(len(edges_selected)),
        "node_feature_count": len(node_cols),
        "edge_feature_count": len(edge_cols),
        "node_feature_columns": node_cols,
        "edge_feature_columns": edge_cols,
    }
    (cache_dir / "pyg_dataset_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return graphs, report
