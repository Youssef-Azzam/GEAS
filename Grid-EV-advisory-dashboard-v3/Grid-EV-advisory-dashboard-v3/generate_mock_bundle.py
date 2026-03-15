import pandas as pd
import json
import os
import numpy as np

CSV_DIR = os.environ.get("GEAS_SIMBENCH_DIR", os.path.join("data", "1-MVLV-comm-all-0-sw"))
OUT_DIR = os.environ.get("GEAS_BUNDLE_OUT_DIR", os.path.join("dashboard_v2", "public", "data", "phase1", "dashboard_bundle"))

def run():
    print("Loading CSVs...")
    try:
        nodes_df = pd.read_csv(os.path.join(CSV_DIR, "Node.csv"), sep=";")
        coords_df = pd.read_csv(os.path.join(CSV_DIR, "Coordinates.csv"), sep=";")
        lines_df = pd.read_csv(os.path.join(CSV_DIR, "Line.csv"), sep=";")
        trafos_df = pd.read_csv(os.path.join(CSV_DIR, "Transformer.csv"), sep=";")
    except Exception as e:
        print(f"Error reading CSVs: {e}")
        return

    print("Generating Topology...")
    # Build Coordinates
    coord_map = coords_df.set_index('id')[['x', 'y']].to_dict('index')

    nodes_out = []
    bus_order = []
    
    # We will just map the first 1500 nodes to keep it fast, but representative
    for _, row in nodes_df.head(1500).iterrows():
        nid = str(row['id'])
        cid = str(row['coordID'])
        lat, lon = (coord_map[cid]['y'], coord_map[cid]['x']) if cid in coord_map else (None, None)
        
        if lat and lon:
            nodes_out.append({
                "bus": nid,
                "name": nid,
                "lat": float(lat),
                "lon": float(lon),
                "vn_kv": float(row.get('voltLvl', 0.4))
            })
            bus_order.append(nid)

    edges_out = []
    line_order = []
    
    # Lines
    valid_buses = set(bus_order)
    line_idx = 0
    for _, row in lines_df.iterrows():
        id_a, id_b = str(row['nodeA']), str(row['nodeB'])
        # Strip "_1" suffixes that sometimes exist in the node identifiers for Lines vs Nodes
        id_a_base = id_a.replace("_1", "")
        id_b_base = id_b.replace("_1", "")
        
        if id_a_base in valid_buses and id_b_base in valid_buses:
            eid = f"line_{line_idx}"
            edges_out.append({
                "edge_id": eid,
                "from_bus": id_a_base,
                "to_bus": id_b_base,
                "kind": "line"
            })
            line_order.append(eid)
            line_idx += 1

    print(f"Mapped {len(nodes_out)} nodes and {len(edges_out)} lines.")

    # Manifest
    manifest = {
        "bus_order": bus_order,
        "line_order": line_order,
        "thresholds": {
            "v_min_limit": 0.95,
            "v_max_limit": 1.05,
            "v_near_low": 0.97,
            "v_near_high": 1.03,
            "line_loading_limit": 100.0,
            "thermal_near_limit": 90.0
        }
    }

    # Generate 5 scenarios
    scenarios = [
        {"id": "demo_baseline", "tier": "safe", "label": 0, "vmin": 0.98},
        {"id": "demo_ev_unmanaged", "tier": "violation", "label": 2, "vmin": 0.93},
        {"id": "demo_ev_smart_charging", "tier": "near", "label": 1, "vmin": 0.96},
        {"id": "demo_v2g", "tier": "safe", "label": 0, "vmin": 0.99},
        {"id": "alpha_9_evaluation", "tier": "safe", "label": 0, "vmin": 0.975}
    ]

    scenarios_out = []
    payloads_dir = os.path.join(OUT_DIR, "scenario_payloads")
    os.makedirs(payloads_dir, exist_ok=True)

    for sc in scenarios:
        scenarios_out.append({
            "scenario_id": sc["id"],
            "overall_tier": sc["tier"],
            "overall_label": sc["label"]
        })

        is_violation = sc["tier"] == "violation"
        is_near = sc["tier"] == "near"

        # Generate realistic random arrays for nodes
        base_v = sc["vmin"]
        sz_bus = len(bus_order)
        bus_vmin_over_horizon = list(np.random.normal(base_v + 0.01, 0.01, sz_bus))
        if is_violation:
            bus_vmin_over_horizon[10] = base_v  # force actual worst bottleneck
            
        sz_line = len(line_order)
        base_L = 105.0 if is_violation else (85.0 if is_near else 50.0)
        line_loading = list(np.random.normal(base_L - 10, 5, sz_line))
        if sz_line > 0:
            line_loading[5] = base_L
            
        payload = {
            "scenario_id": sc["id"],
            "overall_tier": sc["tier"],
            "buses_safe_pct": 82.0 if is_violation else 100.0,
            "n_buses_violation": 14 if is_violation else 0,
            "n_trafos_violation": 2 if is_violation else 0,
            "v_min": base_v,
            "max_line_loading": base_L,
            "max_trafo_loading": base_L - 5,
            "stress_max": 85.0 if is_violation else (45.0 if is_near else 15.0),
            "bus_vmin_over_horizon": bus_vmin_over_horizon,
            "line_loading_max_over_horizon": line_loading,
            "trafo_loading_max_over_horizon": []
        }

        with open(os.path.join(payloads_dir, f"{sc['id']}.json"), "w") as f:
            json.dump(payload, f)

    # Save root files
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    with open(os.path.join(OUT_DIR, "nodes.json"), "w") as f:
        json.dump(nodes_out, f)
    with open(os.path.join(OUT_DIR, "edges.json"), "w") as f:
        json.dump(edges_out, f)
    with open(os.path.join(OUT_DIR, "scenarios.json"), "w") as f:
        json.dump(scenarios_out, f)
        
    kpis = { "total_scenarios": 5, "violation_rate": 0.2 }
    with open(os.path.join(OUT_DIR, "kpis_dataset.json"), "w") as f:
        json.dump(kpis, f)

    demo_scenarios = {
        "safe": "demo_baseline",
        "near": "demo_ev_smart_charging",
        "violation": "demo_ev_unmanaged"
    }
    with open(os.path.join(OUT_DIR, "demo_scenarios.json"), "w") as f:
        json.dump(demo_scenarios, f)
        
    print("Bundle successfully generated!")

if __name__ == "__main__":
    run()
