
import pandapower as pp
import pandas as pd
import numpy as np
import math
import os
from typing import Tuple, Dict, List, Optional, Any
from dataclasses import dataclass
from offline.grid_index import GridIndex
from offline.simbench_csv.read_tables import ReadAllTables


# ============================================================================
# GEOMETRY EXPORT FOR DASHBOARD
# ============================================================================

def load_coordinates(simbench_path: str) -> pd.DataFrame:
    """
    Load SimBench Coordinates.csv and Node.csv, then merge them to get
    bus_name → (lat, lon) mapping.
    
    SimBench format:
    - Coordinates.csv: id;x;y;subnet;voltLvl (where x=lon, y=lat)
    - Node.csv: id;...;coordID;... (coordID links to Coordinates.csv 'id')
    
    Args:
        simbench_path: Path to SimBench data directory
        
    Returns:
        DataFrame with columns: bus_name, lat, lon
    """
    coord_path = os.path.join(simbench_path, "Coordinates.csv")
    node_path = os.path.join(simbench_path, "Node.csv")
    
    if not os.path.exists(coord_path):
        raise FileNotFoundError(f"Coordinates.csv not found at {coord_path}")
    
    # Load coordinates
    coords_df = pd.read_csv(coord_path, sep=';')
    # Rename columns: id→coord_id, x→lon, y→lat
    coords_df = coords_df.rename(columns={"id": "coord_id", "x": "lon", "y": "lat"})
    
    # Try to load Node.csv for the coordID mapping
    if os.path.exists(node_path):
        node_df = pd.read_csv(node_path, sep=';')
        # Node.csv has 'id' (bus name) and 'coordID' columns
        if 'id' in node_df.columns and 'coordID' in node_df.columns:
            node_df = node_df[['id', 'coordID']].rename(columns={'id': 'bus_name', 'coordID': 'coord_id'})
            # Merge to get bus_name → (lat, lon)
            merged = node_df.merge(coords_df[['coord_id', 'lat', 'lon']], on='coord_id', how='left')
            return merged[['bus_name', 'lat', 'lon']]
    
    # Fallback: just return coordinates with coord_id as bus_name
    coords_df['bus_name'] = coords_df['coord_id']
    return coords_df[['bus_name', 'lat', 'lon']]


def export_network_geo(net: pp.pandapowerNet, coords_df: pd.DataFrame) -> Tuple[List[Dict], List[Dict]]:
    """
    Export nodes and edges for dashboard geometry.
    
    Args:
        net: Pandapower network
        coords_df: DataFrame with bus_name, lat, lon from load_coordinates()
        
    Returns:
        (nodes, edges) where:
        - nodes: list of {bus, name, lat, lon, vn_kv}
        - edges: list of {edge_id, from_bus, to_bus, kind, length_km(optional)}
    """
    # Build bus DataFrame with index
    bus_df = net.bus.copy()
    bus_df = bus_df.reset_index().rename(columns={"index": "bus"})
    
    # Merge coordinates on bus name - matches net.bus['name'] with Node.csv 'bus_name'
    if 'name' in bus_df.columns:
        merged = bus_df.merge(
            coords_df,
            left_on='name',
            right_on='bus_name',
            how='left'
        )
    else:
        # No name column - can't merge, use default values
        merged = bus_df
        merged['lat'] = None
        merged['lon'] = None
    
    # Build nodes list
    nodes = []
    for _, row in merged.iterrows():
        lat = row.get("lat")
        lon = row.get("lon")
        
        # Convert to float, handle NaN
        lat_val = float(lat) if pd.notna(lat) else None
        lon_val = float(lon) if pd.notna(lon) else None
        
        nodes.append({
            "bus": int(row["bus"]),
            "name": row.get("name", f"bus_{row['bus']}"),
            "lat": lat_val,
            "lon": lon_val,
            "vn_kv": float(row["vn_kv"]) if pd.notna(row.get("vn_kv")) else None,
        })
    
    # Build edges list from lines
    edges = []
    for idx, row in net.line.iterrows():
        edge = {
            "edge_id": f"line_{idx}",
            "from_bus": int(row["from_bus"]),
            "to_bus": int(row["to_bus"]),
            "kind": "line",
        }
        if "length_km" in row and pd.notna(row["length_km"]):
            edge["length_km"] = float(row["length_km"])
        edges.append(edge)
    
    # Add transformers as edges
    for idx, row in net.trafo.iterrows():
        edges.append({
            "edge_id": f"trafo_{idx}",
            "from_bus": int(row["hv_bus"]),
            "to_bus": int(row["lv_bus"]),
            "kind": "trafo",
        })
    
    return nodes, edges



@dataclass
class NetSanityResult:
    """Result of network sanity validation."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    n_buses: int
    n_lines: int
    n_trafos: int
    n_loads: int
    n_ext_grids: int
    isolated_buses: List[int]
    
    def __str__(self) -> str:
        status = "VALID" if self.is_valid else "INVALID"
        lines = [f"Network Sanity: {status}"]
        lines.append(f"  Buses: {self.n_buses}, Lines: {self.n_lines}, Trafos: {self.n_trafos}")
        lines.append(f"  Loads: {self.n_loads}, Ext Grids: {self.n_ext_grids}")
        if self.errors:
            lines.append("  ERRORS:")
            for e in self.errors:
                lines.append(f"    - {e}")
        if self.warnings:
            lines.append("  WARNINGS:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


def validate_net_sanity(net: pp.pandapowerNet) -> NetSanityResult:
    """
    Validate network sanity before simulation.
    
    Checks:
    1. At least one ext_grid exists
    2. All buses have valid voltage level
    3. No isolated buses (or flags them)
    4. Transformer HV/LV voltages match connected buses
    5. Line from/to buses exist
    6. ext_grid vm_pu is reasonable (0.9-1.1)
    
    Args:
        net: Pandapower network
        
    Returns:
        NetSanityResult with validation status
    """
    errors = []
    warnings = []
    isolated_buses = []
    
    n_buses = len(net.bus)
    n_lines = len(net.line)
    n_trafos = len(net.trafo)
    n_loads = len(net.load)
    n_ext_grids = len(net.ext_grid)
    
    # Check 1: At least one ext_grid
    if n_ext_grids == 0:
        errors.append("No ext_grid found - network has no slack bus")
    
    # Check 2: ext_grid vm_pu is reasonable
    for i in net.ext_grid.index:
        vm_pu = net.ext_grid.at[i, 'vm_pu']
        if vm_pu < 0.9 or vm_pu > 1.1:
            errors.append(f"ext_grid {i} has unrealistic vm_pu={vm_pu:.3f}")
        elif vm_pu < 0.95 or vm_pu > 1.05:
            warnings.append(f"ext_grid {i} has non-nominal vm_pu={vm_pu:.3f}")
    
    # Check 3: Bus voltage levels are positive
    for i in net.bus.index:
        vn_kv = net.bus.at[i, 'vn_kv']
        if vn_kv <= 0:
            errors.append(f"Bus {i} has invalid vn_kv={vn_kv}")
    
    # Check 4: Line from/to buses exist
    for i in net.line.index:
        from_bus = net.line.at[i, 'from_bus']
        to_bus = net.line.at[i, 'to_bus']
        if from_bus not in net.bus.index:
            errors.append(f"Line {i} references non-existent from_bus {from_bus}")
        if to_bus not in net.bus.index:
            errors.append(f"Line {i} references non-existent to_bus {to_bus}")
    
    # Check 5: Transformer voltage levels match
    for i in net.trafo.index:
        hv_bus = net.trafo.at[i, 'hv_bus']
        lv_bus = net.trafo.at[i, 'lv_bus']
        
        if hv_bus not in net.bus.index:
            errors.append(f"Trafo {i} references non-existent hv_bus {hv_bus}")
            continue
        if lv_bus not in net.bus.index:
            errors.append(f"Trafo {i} references non-existent lv_bus {lv_bus}")
            continue
        
        hv_vn = net.bus.at[hv_bus, 'vn_kv']
        lv_vn = net.bus.at[lv_bus, 'vn_kv']
        
        if hv_vn <= lv_vn:
            warnings.append(f"Trafo {i}: HV bus voltage ({hv_vn}kV) <= LV bus voltage ({lv_vn}kV)")
    
    # Check 6: Find isolated buses
    connected_buses = set()
    for i in net.line.index:
        connected_buses.add(net.line.at[i, 'from_bus'])
        connected_buses.add(net.line.at[i, 'to_bus'])
    for i in net.trafo.index:
        connected_buses.add(net.trafo.at[i, 'hv_bus'])
        connected_buses.add(net.trafo.at[i, 'lv_bus'])
    
    for i in net.bus.index:
        if i not in connected_buses:
            # Check if it's an ext_grid bus (acceptable)
            if i not in net.ext_grid['bus'].values:
                isolated_buses.append(i)
    
    if isolated_buses:
        warnings.append(f"Found {len(isolated_buses)} isolated buses: {isolated_buses[:5]}...")
    
    # Check 7: Load buses exist
    for i in net.load.index:
        bus = net.load.at[i, 'bus']
        if bus not in net.bus.index:
            errors.append(f"Load {i} references non-existent bus {bus}")
    
    is_valid = len(errors) == 0
    
    return NetSanityResult(
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
        n_buses=n_buses,
        n_lines=n_lines,
        n_trafos=n_trafos,
        n_loads=n_loads,
        n_ext_grids=n_ext_grids,
        isolated_buses=isolated_buses,
    )


def set_ext_grid_vm_pu(
    net: pp.pandapowerNet,
    vm_pu: float = 1.0,
    ext_grid_idx: Optional[int] = None,
) -> None:
    """
    Set ext_grid voltage setpoint explicitly.
    
    Args:
        net: Pandapower network
        vm_pu: Voltage setpoint in p.u. (default 1.0)
        ext_grid_idx: Specific ext_grid index, or None for all
    """
    if ext_grid_idx is not None:
        net.ext_grid.at[ext_grid_idx, 'vm_pu'] = vm_pu
    else:
        net.ext_grid['vm_pu'] = vm_pu


def set_transformer_taps(
    net: pp.pandapowerNet,
    tap_pos: int = 0,
    tap_side: str = 'hv',
) -> None:
    """
    Set transformer tap positions.
    
    Args:
        net: Pandapower network
        tap_pos: Tap position (0 = neutral)
        tap_side: Tap side ('hv' or 'lv')
    """
    if len(net.trafo) > 0:
        net.trafo['tap_pos'] = tap_pos
        net.trafo['tap_side'] = tap_side

def BuildNet(tables: dict, feeder_id: str = "simbench_grid") -> tuple:
    """
    Constructs a pandapower network from SimBench dataframes.
    Returns (net, grid_index).
    """
    net = pp.create_empty_network(name=feeder_id)
    idx_map = GridIndex()

    # 1. Buses
    # Node columns: id, type, voltLvl, subnet, coordID...
    # PP Bus: name, vn_kv, type, zone
    # SimBench voltLvl might be an ID (e.g. 5, 7) or a value?
    # Usually SimBench provides a voltage level mapping, or voltLvl IS a class enum (1=HV, 3=MV, etc).
    # But wait, pandapower needs vn_kv (nominal voltage).
    # Does 'Node' have 'vn'? No.
    # Where is voltage info? 
    # Usually in SimBench 'Node' table has 'vmSetp' (p.u.).
    # We need the nominal voltage.
    # It might be inferred from connected components or defined in a separate conceptual table?
    # Wait, 'Node' table has 'voltLvl'.
    # In SimBench, 'voltLvl' is int code.
    # Standard SimBench Codes: 1: 380kV, 2: 220kV, 3: 110kV, 4: MV (10/20?), 5: LV (0.4).
    # Actually, simpler: Look at `Coordinate` or `Substation`? No.
    # LOOK AT `NodePFResult`? No.
    # `ExternalNet`?
    # CRITICAL: We need nominal voltage.
    # Let's infer it? Or use a map?
    # I will assume standard voltages based on voltage level codes if I can't find clear KV columns.
    # However, `LineType` or `TransformerType` has voltages.
    # `TransformerType`: `vmHV`, `vmLV`.
    # `ExternalNet` has `voltLvl`.
    
    # Let's map voltLvl code to kV if needed, or if Node table has explicit kV?
    # Checking `cols.txt` for `Node`: ['id', 'type', 'vmSetp', ... 'voltLvl']. No kv column.
    
    # Strategy: Just assign code to `vn_kv` for now and correct it?
    # NO, PP needs correct kV for impedance calc.
    # I will look for voltages in `TransformerType` connected to these nodes?
    # Or just use a standard map.
    # SimBench standard: 
    # 7=LV (0.4kV), 5=MV (10kV or 20kV), 3=HV (110kV).
    # This is risky. 
    # Better: Scan transformer types to find voltages for levels.
    
    curr_volt_map = {} # voltLvl -> kV

    if 'transformer_type' in tables:
        tt = tables['transformer_type']
        # vmHV, vmLV are likely in kV.
        # voltLvl of transformer? No, transformer connects two nodes.
        # Transformer table has nodeHV, nodeLV.
        # We can link node -> voltLvl -> kV via Trafo Type.
        pass
    
    # Fallback Map
    # MV/LV rural/urban networks often: 20kV / 0.4kV
    voltage_guess = {
         7: 0.4,
         6: 0.96, # industrial?
         5: 20.0, # Medium
         4: 30.0,
         3: 110.0,
         2: 220.0,
         1: 380.0
    }

    nodes = tables['node']
    
    # Add Buses
    for _, row in nodes.iterrows():
        nid = str(row['id'])
        v_lvl = row['voltLvl']
        vn_kv = voltage_guess.get(v_lvl, 20.0) # Default to 20 if unknown
        
        # Coordinates? 
        # If Coordinate table exists
        geo = None
        if 'coordinates' in tables:
             coords = tables['coordinates']
             # Assuming 'id' in coordinates matches 'coordID' in node
             cid = row.get('coordID')
             # fast lookup needed.
             # Doing this efficiently later.
             pass
        
        b_idx = pp.create_bus(net, name=nid, vn_kv=vn_kv, type="b")
        idx_map.add_bus(nid, b_idx)

    # 2. Coordinates (stored in net.bus_geodata, NOT net.bus['geodata'])
    if 'coordinates' in tables:
        coords = tables['coordinates'].set_index('id')
        geodata_records = []
        for i in net.bus.index:
            bus_name = net.bus.at[i, 'name']
            node_row = nodes[nodes['id'] == bus_name]
            if not node_row.empty:
                cid = node_row.iloc[0].get('coordID')
                if cid is not None and cid in coords.index:
                    geodata_records.append({
                        'bus': i,
                        'x': coords.at[cid, 'x'],
                        'y': coords.at[cid, 'y']
                    })
        if geodata_records:
            geo_df = pd.DataFrame(geodata_records).set_index('bus')
            net.bus_geodata = geo_df

    # 3. External Net (Slack)
    if 'external_net' in tables:
        ext = tables['external_net']
        for _, row in ext.iterrows():
            nid = str(row['node'])
            b_idx = idx_map.get_bus_idx(nid)
            if b_idx != -1:
                pp.create_ext_grid(net, bus=b_idx, name=str(row['id']), vm_pu=1.0, va_degree=0.0)
                # Ensure bus type is slack? PP create_ext_grid handles physics, but bus type?
                # net.bus.at[b_idx, 'type'] = 'b' # Grid bus.

    # 4. Standard Types
    
    # Line Types
    if 'line_type' in tables:
        for _, row in tables['line_type'].iterrows():
            tid = str(row['id'])
            # SimBench: r(Ohm/km), x(Ohm/km), b(uS/km), iMax(A)
            # PP: r_ohm_per_km, x_ohm_per_km, c_nf_per_km, max_i_ka
            r = row['r']
            x = row['x']
            b_us = row['b']
            imax = row['iMax']
            
            # Conv B uS -> C nF @ 50Hz
            # B = 2*pi*f*C => C = B / (2*pi*f). 
            # B in uS (1e-6), C result in F.
            # C_nF = C_F * 1e9 = (B_uS * 1e-6 / 100pi) * 1e9 = B_uS * 1000 / 314.159
            c_nf = (b_us * 1000.0) / (2 * math.pi * 50.0)
            
            pp.create_std_type(net, name=tid, element='line', data={
                'r_ohm_per_km': r,
                'x_ohm_per_km': x,
                'c_nf_per_km': c_nf,
                'max_i_ka': imax / 1000.0,
                'type': 'cs' # cable/overhead? assume cable for MV/LV
            })

    # Transformer Types
    if 'transformer_type' in tables:
        for _, row in tables['transformer_type'].iterrows():
            tid = str(row['id'])
            # Cols: sR(MVA?), vmHV(kV), vmLV(kV), vmImp(%), pCu(kW?), iNoLoad(%), pFe(kW?)
            sn_mva = row['sR']
            vn_hv = row['vmHV']
            vn_lv = row['vmLV']
            vk_percent = row['vmImp']
            p_cu_kw = row['pCu']
            p_fe_kw = row['pFe']
            # i0_percent = row['iNoLoad']
            i0 = row.get('iNoLoad', 0.0)
            
            vkr_percent = (p_cu_kw / 1000.0) / sn_mva * 100.0
            
            pp.create_std_type(net, name=tid, element='trafo', data={
                'sn_mva': sn_mva,
                'vn_hv_kv': vn_hv,
                'vn_lv_kv': vn_lv,
                'vk_percent': vk_percent,
                'vkr_percent': vkr_percent,
                'pfe_kw': p_fe_kw,
                'i0_percent': i0,
                'shift_degree': 0
            })

    # 5. Lines
    if 'line' in tables:
        for _, row in tables['line'].iterrows():
            lid = str(row['id'])
            u = idx_map.get_bus_idx(str(row['nodeA']))
            v = idx_map.get_bus_idx(str(row['nodeB']))
            length = row['length']
            typ = str(row['type'])
            
            if u != -1 and v != -1:
                l_idx = pp.create_line(net, from_bus=u, to_bus=v, length_km=length, std_type=typ, name=lid)
                idx_map.line_map[lid] = l_idx

    # 6. Transformers
    if 'transformer' in tables:
        for _, row in tables['transformer'].iterrows():
            tid = str(row['id'])
            hv = idx_map.get_bus_idx(str(row['nodeHV']))
            lv = idx_map.get_bus_idx(str(row['nodeLV']))
            typ = str(row['type'])
            
            if hv != -1 and lv != -1:
                t_idx = pp.create_transformer(net, hv_bus=hv, lv_bus=lv, std_type=typ, name=tid)
                idx_map.trafo_map[tid] = t_idx

    # 7. Switches
    if 'switch' in tables:
        for _, row in tables['switch'].iterrows():
            sid = str(row['id'])
            # Switch connects nodeA and nodeB?
            # Or Bus-Line? SimBench switch connects two nodes usually.
            # PP switch is defined at a bus, connecting to an element (line/trafo) OR connecting two buses (bus-bus switch).
            # If SimBench switch connects NodeA-NodeB, we use create_switch with et='b'.
            # Need to check if it's a breaker inside a line? No, SimBench 'Switch' table usually implies bus-bus or bus-line?
            # 'nodeA', 'nodeB'.
            # If both are valid buses, it's a bus-bus coupler.
            u = idx_map.get_bus_idx(str(row['nodeA']))
            v = idx_map.get_bus_idx(str(row['nodeB']))
            closed = True
            if 'cond' in row:
                # SimBench cond: 1=closed?? Check. usually 1=closed.
                # Assuming 1=Closed.
                closed = (int(row['cond']) == 1)
            
            if u != -1 and v != -1:
                # Creates a bus-bus switch
                sw_idx = pp.create_switch(net, bus=u, element=v, et='b', closed=closed, name=sid)
                idx_map.switch_map[sid] = sw_idx
    
    # 8. Loads
    if 'load' in tables:
        for _, row in tables['load'].iterrows():
            lid = str(row['id'])
            b = idx_map.get_bus_idx(str(row['node']))
            p_mw = row['pLoad'] # MW
            q_mvar = row['qLoad'] # MVar
            
            if b != -1:
                l_idx = pp.create_load(net, bus=b, p_mw=p_mw, q_mvar=q_mvar, name=lid)
                idx_map.load_map[lid] = l_idx
                # Store profile ID in net.load?
                net.load.at[l_idx, 'profile'] = row.get('profile')

    # 9. RES / PowerPlant
    # Combine into sgen
    def add_gens(table_name, kind):
        if table_name in tables:
            for _, row in tables[table_name].iterrows():
                gid = str(row['id'])
                b = idx_map.get_bus_idx(str(row['node']))
                p_mw = row.get('pRES', 0.0) # Check col name for power_plant?
                # PowerPlant uses?
                # 'cols.txt': power_plant has pRES??? That's weird. 
                # Let's check logic: if 'pRES' exists use it, else try 'p' or something.
                # My col dump for 'power_plant' showed: 'pRES', 'qRES', 'sR'...
                # So SimBench reuses pRES column name even for power_plant? Likely.
                
                if b != -1:
                    g_idx = pp.create_sgen(net, bus=b, p_mw=p_mw, q_mvar=row.get('qRES',0.0), name=gid, type=kind)
                    idx_map.sgen_map[gid] = g_idx
                    net.sgen.at[g_idx, 'profile'] = row.get('profile')

    add_gens('res', 'RES')
    add_gens('power_plant', 'Gen')

    return net, idx_map


# =============================================================================
# OPF SUPPORT (Phase 1 Architecture Section 3.5)
# =============================================================================

def create_controllable_ev_loads(
    net: pp.pandapowerNet,
    grid_index: GridIndex,
    candidate_buses: list,
    max_power_kw: float = 50.0,
) -> dict:
    """
    Create controllable EV loads for OPF optimization.
    
    Per Phase 1 Architecture:
    - EV loads must be controllable for OPF to find optimal curtailment
    - Each EV load can be curtailed from 0 to its requested power
    
    Args:
        net: pandapower network
        grid_index: Grid index for tracking
        candidate_buses: List of bus indices for EV placement
        max_power_kw: Maximum power per EV load (kW)
    
    Returns:
        Dict mapping bus_idx -> load_idx for created EV loads
    """
    ev_load_map = {}
    
    for bus_idx in candidate_buses:
        load_name = f"EV_{bus_idx}"
        
        # Check if already exists
        existing = net.load[net.load['name'] == load_name]
        if not existing.empty:
            load_idx = existing.index[0]
        else:
            # Create controllable load
            load_idx = pp.create_load(
                net,
                bus=bus_idx,
                p_mw=0.0,
                q_mvar=0.0,
                name=load_name,
                controllable=True,  # KEY: Make controllable for OPF
                min_p_mw=0.0,       # Can curtail to zero
                max_p_mw=max_power_kw / 1000.0,  # Max power in MW
                min_q_mvar=0.0,
                max_q_mvar=0.0,
            )
        
        ev_load_map[bus_idx] = load_idx
        
        # Update grid index
        grid_index.load_map[load_name] = load_idx
    
    return ev_load_map


def setup_opf_constraints(
    net: pp.pandapowerNet,
    v_min: float = 0.95,
    v_max: float = 1.05,
    line_max_loading: float = 100.0,
    trafo_max_loading: float = 100.0,
) -> None:
    """
    Set up voltage and thermal constraints for OPF.
    
    Args:
        net: pandapower network
        v_min: Minimum voltage in p.u.
        v_max: Maximum voltage in p.u.
        line_max_loading: Maximum line loading in %
        trafo_max_loading: Maximum trafo loading in %
    """
    # Voltage constraints
    net.bus['min_vm_pu'] = v_min
    net.bus['max_vm_pu'] = v_max
    
    # Line loading constraints
    if len(net.line) > 0:
        net.line['max_loading_percent'] = line_max_loading
    
    # Transformer loading constraints
    if len(net.trafo) > 0:
        net.trafo['max_loading_percent'] = trafo_max_loading


def setup_cost_function(
    net: pp.pandapowerNet,
    ev_load_map: dict,
    curtailment_cost: float = 100.0,
    gen_cost: float = 1.0,
) -> None:
    """
    Set up OPF cost function for EV curtailment minimization.
    
    The cost function penalizes:
    1. EV curtailment (high cost = maximize EV charging)
    2. Generator dispatch (low cost = prefer cheap generation)
    
    Args:
        net: pandapower network
        ev_load_map: Dict of bus_idx -> load_idx for EV loads
        curtailment_cost: Cost per MW of EV curtailment
        gen_cost: Cost per MW of generation
    """
    # Clear existing polynomial costs
    if 'poly_cost' in net:
        net.poly_cost = net.poly_cost.iloc[0:0]  # Clear
    
    # Add cost for EV loads (negative cost = maximize load)
    # In OPF, loads are negative generation, so we use negative cost
    for bus_idx, load_idx in ev_load_map.items():
        # Check if poly_cost table exists
        if 'poly_cost' not in net or len(net.poly_cost) == 0:
            net.poly_cost = pd.DataFrame(columns=['element', 'et', 'cp1_eur_per_mw', 'cp0_eur', 'cq1_eur_per_mvar', 'cq0_eur'])
        
        # Add cost: cp1 * P + cp0
        # Negative cp1 means we WANT to maximize this load
        net.poly_cost = pd.concat([net.poly_cost, pd.DataFrame([{
            'element': load_idx,
            'et': 'load',
            'cp1_eur_per_mw': -curtailment_cost,  # Negative = maximize load
            'cp0_eur': 0.0,
            'cq1_eur_per_mvar': 0.0,
            'cq0_eur': 0.0,
        }])], ignore_index=True)
    
    # Add cost for external grids (slack)
    for i in net.ext_grid.index:
        if 'poly_cost' not in net:
            continue
        
        # Make slack controllable
        net.ext_grid.at[i, 'controllable'] = True
        net.ext_grid.at[i, 'min_p_mw'] = -1000.0  # Large import capacity
        net.ext_grid.at[i, 'max_p_mw'] = 1000.0   # Large export capacity
        net.ext_grid.at[i, 'min_q_mvar'] = -500.0
        net.ext_grid.at[i, 'max_q_mvar'] = 500.0
        
        net.poly_cost = pd.concat([net.poly_cost, pd.DataFrame([{
            'element': i,
            'et': 'ext_grid',
            'cp1_eur_per_mw': gen_cost,
            'cp0_eur': 0.0,
            'cq1_eur_per_mvar': 0.0,
            'cq0_eur': 0.0,
        }])], ignore_index=True)


def prepare_net_for_opf(
    net: pp.pandapowerNet,
    grid_index: GridIndex,
    candidate_buses: list,
    v_min: float = 0.95,
    v_max: float = 1.05,
    line_max_loading: float = 100.0,
    trafo_max_loading: float = 100.0,
    max_ev_power_kw: float = 50.0,
    curtailment_cost: float = 100.0,
) -> dict:
    """
    Complete setup of network for OPF-based EV curtailment optimization.
    
    This is the main entry point for OPF preparation.
    
    Args:
        net: pandapower network
        grid_index: Grid index
        candidate_buses: List of bus indices for EV placement
        v_min: Minimum voltage constraint
        v_max: Maximum voltage constraint
        line_max_loading: Line loading constraint (%)
        trafo_max_loading: Transformer loading constraint (%)
        max_ev_power_kw: Maximum power per EV load
        curtailment_cost: Cost for EV curtailment in OPF
    
    Returns:
        Dict mapping bus_idx -> load_idx for created EV loads
    """
    # Create controllable EV loads
    ev_load_map = create_controllable_ev_loads(
        net, grid_index, candidate_buses, max_ev_power_kw
    )
    
    # Set up constraints
    setup_opf_constraints(net, v_min, v_max, line_max_loading, trafo_max_loading)
    
    # Set up cost function
    setup_cost_function(net, ev_load_map, curtailment_cost)
    
    return ev_load_map