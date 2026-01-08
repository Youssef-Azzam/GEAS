
import os
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from typing import List, Dict

from .graph_schema import GraphSchema
from .scenarios import Scenario
from .labeling import LabelResult
from .logging import get_logger

logger = get_logger("DatasetIO")

def save_topology(gs: GraphSchema, out_dir: str):
    """
    Saves GraphSchema nodes and edges to Parquet.
    Saves maps to JSON.
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Nodes Parquet
    # Columns: node_idx, pp_bus_id, features...
    node_data = {
        "node_idx": np.arange(len(gs.node_ids)),
        "pp_bus_id": gs.node_ids
    }
    # Add attrs
    for k, v in gs.node_attr.items():
        node_data[k] = v
        
    df_nodes = pd.DataFrame(node_data)
    df_nodes.to_parquet(os.path.join(out_dir, "nodes.parquet"))
    
    # 2. Edges Parquet
    # Columns: edge_idx, src, dst, features...
    edge_idx_arr = gs.edge_index
    edge_data = {
        "src": edge_idx_arr[0],
        "dst": edge_idx_arr[1]
    }
    for k, v in gs.edge_attr.items():
        edge_data[k] = v
        
    df_edges = pd.DataFrame(edge_data)
    df_edges.to_parquet(os.path.join(out_dir, "edges.parquet"))
    
    # 3. Maps
    with open(os.path.join(out_dir, "node_map.json"), "w") as f:
        # Convert int64 keys to str for JSON
        serializable_map = {str(k): int(v) for k, v in gs.node_map.items()}
        json.dump(serializable_map, f)
        
    logger.info(f"Saved topology to {out_dir}")

def save_dataset_batch(
    scenarios: List[Scenario], 
    labels: List[LabelResult], 
    alphas: List[float],
    out_path: str
):
    """
    Saves a batch of labeled scenarios to a single Parquet file.
    """
    data = []
    for sc, lab, alpha in zip(scenarios, labels, alphas):
        row = sc.to_dict()
        row["alpha_max"] = alpha
        
        # Label metrics
        row["feasible"] = lab.feasible
        row["fail_reason"] = lab.fail_reason if lab.fail_reason else ""
        row["min_vm_pu"] = lab.min_vm_pu
        row["max_line_loading"] = lab.max_line_loading
        row["max_trafo_loading"] = lab.max_trafo_loading
        row["worst_bus_idx"] = lab.worst_bus_idx
        
        # Complex types (list of bus ids) might need serialization for Parquet or use list type
        # PyArrow handles lists fine usually.
        data.append(row)
        
    df = pd.DataFrame(data)
    # Ensure list columns are handled
    # df.to_parquet handles it (PyArrow backend)
    df.to_parquet(out_path)
    logger.info(f"Saved {len(scenarios)} samples to {out_path}")
