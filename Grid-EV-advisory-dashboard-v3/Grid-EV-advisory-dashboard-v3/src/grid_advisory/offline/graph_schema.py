
from dataclasses import dataclass
import numpy as np
import pandapower as pp
import torch
from typing import Dict, List, Optional
from .logging import get_logger

logger = get_logger("GraphSchema")

@dataclass
class GraphSchema:
    """
    Standard graph representation of a distribution grid for ML.
    Nodes = Buses.
    Edges = Lines + Transformers + Closed Switches (represented as low impedance).
    """
    # Deterministic lists
    node_ids: List[int]                # Pandora bus indices (sorted)
    
    # Graph Topology (PyG format: [2, E])
    edge_index: np.ndarray             # LongTensor in practice
    
    # Features
    # Node features: Shape (N, D_node) or Dict[name, array]
    node_attr: Dict[str, np.ndarray]   # e.g., 'base_kv': (N,)
    
    # Edge features: Shape (E, D_edge) or Dict[name, array]
    edge_attr: Dict[str, np.ndarray]   # e.g., 'r_ohm': (E,), 'type': (E,)
    
    # Mappings
    node_map: Dict[int, int]           # pp_bus_idx -> node_idx (0..N-1)
    
    def validate(self):
        """Sanity check shapes."""
        N = len(self.node_ids)
        E = self.edge_index.shape[1]
        
        assert self.edge_index.shape[0] == 2
        
        # Check node attrs
        for k, v in self.node_attr.items():
            assert len(v) == N, f"Node attr {k} len {len(v)} != N {N}"
            
        # Check edge attrs
        for k, v in self.edge_attr.items():
            assert len(v) == E, f"Edge attr {k} len {len(v)} != E {E}"
            
        assert len(self.node_map) == N


def net_to_graphschema(net: pp.pandapowerNet) -> GraphSchema:
    """
    Converts a validated/pruned pandapower net to GraphSchema.
    
    Nodes: 
        Sorted by bus index.
    Edges:
        Encoded as bidirectional edges (u->v and v->u).
        Lines: standard impedance.
        Transformers: impedance from short-circuit voltage.
        Switch (closed): low impedance.
    """
    # 1. Deterministic Node Ordering
    # We use the index of net.bus directly as the ID, but we map it to 0..N-1
    sorted_bus_indices = sorted(net.bus.index.tolist())
    node_map = {bus_idx: i for i, bus_idx in enumerate(sorted_bus_indices)}
    N = len(sorted_bus_indices)
    
    # 2. Extract Node Attrs
    # Base voltage is crucial
    base_kv = net.bus.loc[sorted_bus_indices, "vn_kv"].values.astype(np.float32)
    
    node_attr = {
        "vn_kv": base_kv
    }
    
    # 3. Build Edges
    src_list = []
    dst_list = []
    r_list = []
    x_list = []
    type_list = [] # 0=Line, 1=Trafo, 2=Switch
    cap_list = [] # MW limit (approx)
    
    # --- Lines ---
    for idx, row in net.line.iterrows():
        if not row.in_service: continue
        
        u, v = row.from_bus, row.to_bus
        if u not in node_map or v not in node_map:
            continue 
            
        u_idx, v_idx = node_map[u], node_map[v]
        
        # Impedance
        r = row.r_ohm_per_km * row.length_km
        x = row.x_ohm_per_km * row.length_km
        
        # Capacity (MW approx) -> S_max = sqrt(3) * V * I_max
        vn = net.bus.at[u, 'vn_kv']
        cap_mw = np.sqrt(3) * vn * row.max_i_ka
        
        # Add bi-directional
        src_list.extend([u_idx, v_idx])
        dst_list.extend([v_idx, u_idx])
        r_list.extend([r, r])
        x_list.extend([x, x])
        type_list.extend([0, 0])
        cap_list.extend([cap_mw, cap_mw])

    # --- Transformers ---
    for idx, row in net.trafo.iterrows():
        if not row.in_service: continue
        
        u, v = row.hv_bus, row.lv_bus
        if u not in node_map or v not in node_map:
            continue
            
        u_idx, v_idx = node_map[u], node_map[v]
        
        # Z_base_hv = Vn_hv^2 / Sn_mva
        vn_hv = row.vn_hv_kv
        sn_mva = row.sn_mva
        z_base = (vn_hv ** 2) / sn_mva
        
        # z_k_ohm = (vk_percent / 100) * z_base
        z_mag = (row.vk_percent / 100.0) * z_base
        r_trafo = (row.vkr_percent / 100.0) * z_base
        
        # Guard against sqrt domain error
        x_sq = z_mag**2 - r_trafo**2
        if x_sq < 0:
            x_trafo = 0.0
        else:
            x_trafo = np.sqrt(x_sq)
        
        cap_mw = row.sn_mva 
        
        src_list.extend([u_idx, v_idx])
        dst_list.extend([v_idx, u_idx])
        r_list.extend([r_trafo, r_trafo])
        x_list.extend([x_trafo, x_trafo])
        type_list.extend([1, 1])
        cap_list.extend([cap_mw, cap_mw])
        
    # --- Switches (Closed) ---
    for idx, row in net.switch.iterrows():
        if not row.closed: continue
        
        if row.et != 'b': continue # Ignore element switches for now
        
        u, v = row.bus, row.element
        if u not in node_map or v not in node_map:
            continue
            
        u_idx, v_idx = node_map[u], node_map[v]
        
        # Low impedance edge
        r_sw = 1e-4
        x_sw = 1e-4 
        cap_sw = 1000.0 
        
        src_list.extend([u_idx, v_idx])
        dst_list.extend([v_idx, u_idx])
        r_list.extend([r_sw, r_sw])
        x_list.extend([x_sw, x_sw])
        type_list.extend([2, 2])
        cap_list.extend([cap_sw, cap_sw])
        
    # 4. Assemble
    edge_index = np.array([src_list, dst_list], dtype=np.longlong)
    
    edge_attr = {
        "r": np.array(r_list, dtype=np.float32),
        "x": np.array(x_list, dtype=np.float32),
        "type": np.array(type_list, dtype=np.int32),
        "capacity_mw": np.array(cap_list, dtype=np.float32)
    }
    
    schema = GraphSchema(
        node_ids=sorted_bus_indices,
        edge_index=edge_index,
        node_attr=node_attr,
        edge_attr=edge_attr,
        node_map=node_map
    )
    schema.validate()
    return schema
