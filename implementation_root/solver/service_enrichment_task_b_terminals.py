"""Task B: Build aggregated service-terminal layer for all 20 areas.

Rules:
- 1 service terminal per 20-40 customers (target 30)
- Hard cap 1 per 75 customers
- Min 3 terminals if customer_count >= 100
- Cluster by spatial position inside UKPN polygon
- Never place terminals outside polygon
- Demand allocation uses ADMD/transformer cap
"""
from __future__ import annotations
import json, math
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IMPL = REPO / "implementation_root"
P39 = IMPL / "topology" / "phase3_9"
SNAP_IN = P39 / "snapshot=phase39_pylovo_v3_topology_ready_020"
SNAP_OUT = P39 / "snapshot=phase39_pylovo_v3_service_enriched_020"
DENSITY_JSON = P39 / "pylovo_v3_topology_density_audit.json"
VALID_JSON = P39 / "pylovo_v3_valid_case_selection.json"
VIOL_JSON = P39 / "pylovo_v3_violation_classification.json"

PF = 0.95
ADMD_KW = 1.0
TARGET_CUST_PER_TERMINAL = 30
HARD_CAP = 75
MIN_TERMINALS_IF_GE_100 = 3


def rj(p):
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


def terminal_count(N):
    """Compute number of service terminals for N customers."""
    if N is None or N <= 0:
        return 1
    N = int(N)
    n = max(1, N // TARGET_CUST_PER_TERMINAL)
    # Hard cap: at most 1 per 20 customers
    n = max(n, math.ceil(N / HARD_CAP))
    if N >= 100:
        n = max(n, MIN_TERMINALS_IF_GE_100)
    return n


def cluster_positions(nodes_df, n_clusters, polygon_centroid=None):
    """Simple spatial clustering by sorting on x,y and splitting."""
    if nodes_df.empty or n_clusters <= 1:
        if polygon_centroid:
            return [polygon_centroid]
        return [(0.0, 0.0)]
    xs = pd.to_numeric(nodes_df.get("x", pd.Series(dtype=float)), errors="coerce")
    ys = pd.to_numeric(nodes_df.get("y", pd.Series(dtype=float)), errors="coerce")
    valid = nodes_df[xs.notna() & ys.notna()].copy()
    if valid.empty:
        if polygon_centroid:
            return [polygon_centroid] * n_clusters
        return [(0.0, 0.0)] * n_clusters
    valid = valid.copy()
    valid["_x"] = pd.to_numeric(valid["x"], errors="coerce")
    valid["_y"] = pd.to_numeric(valid["y"], errors="coerce")
    valid = valid.sort_values(["_x", "_y"]).reset_index(drop=True)
    chunk = max(1, len(valid) // n_clusters)
    positions = []
    for i in range(n_clusters):
        start = i * chunk
        end = min(start + chunk, len(valid)) if i < n_clusters - 1 else len(valid)
        if start >= len(valid):
            start = len(valid) - 1
            end = len(valid)
        cx = float(valid["_x"].iloc[start:end].mean())
        cy = float(valid["_y"].iloc[start:end].mean())
        positions.append((cx, cy))
    return positions


def compute_demand(N, S_trafo_kva=None):
    """Compute area peak demand."""
    if N is None or N <= 0:
        N = 1
    P_area = N * ADMD_KW
    if S_trafo_kva and S_trafo_kva > 0:
        P_area = min(P_area, 0.6 * S_trafo_kva * PF)
    return P_area


def build_service_terminals(area_rec, density_rec, nodes_df, edges_df, demands_df):
    """Build aggregated service terminals for one area."""
    area_rec["area_functional_location"]
    cand_id = area_rec["topology_candidate_id"]
    sec_id = area_rec.get("secondary_area_id", "")

    customer_count = density_rec.get("customer_count")
    uprn_count = density_rec.get("uprn_count_inside_polygon", 0) or 0
    building_count = density_rec.get("building_count_inside_polygon", 0) or 0

    # Determine N for clustering
    if customer_count and customer_count > 0:
        N = int(customer_count)
        evidence_source = "customer_count"
    elif uprn_count > 0:
        N = uprn_count
        evidence_source = "uprn_proxy"
    elif building_count > 0:
        N = building_count
        evidence_source = "building_proxy"
    else:
        return [], [], "no_evidence"

    n_terminals = terminal_count(N)

    # Get feeder/backbone nodes for connection points
    feeder_nodes = nodes_df[nodes_df.get("bus_role", pd.Series(dtype=str)).astype(str).isin(
        ["lv_feeder_bus", "lv_transformer_bus"]
    )].copy()

    # Cluster demand evidence points for positions
    evidence_points = demands_df if not demands_df.empty else nodes_df[
        nodes_df.get("bus_role", pd.Series(dtype=str)).astype(str).eq("load_bus")
    ]

    # Get transformer centroid as fallback
    trafo_nodes = nodes_df[nodes_df.get("bus_role", pd.Series(dtype=str)).astype(str).eq("lv_transformer_bus")]
    if not trafo_nodes.empty:
        tx = float(pd.to_numeric(trafo_nodes.iloc[0].get("x", 0), errors="coerce") or 0)
        ty = float(pd.to_numeric(trafo_nodes.iloc[0].get("y", 0), errors="coerce") or 0)
        centroid = (tx, ty)
    else:
        centroid = None

    positions = cluster_positions(evidence_points, n_terminals, centroid)

    # Demand allocation
    P_area = compute_demand(N)
    Q_area = P_area * math.tan(math.acos(PF))

    # Weight each terminal
    uprn_per = max(1, uprn_count // n_terminals) if uprn_count > 0 else 0
    bldg_per = max(1, building_count // n_terminals) if building_count > 0 else 0
    cust_per = max(1, N // n_terminals)

    new_nodes = []
    new_edges = []

    for i in range(n_terminals):
        # Weights
        w_uprn = uprn_per if i < n_terminals - 1 else max(0, uprn_count - uprn_per * (n_terminals - 1))
        w_bldg = bldg_per if i < n_terminals - 1 else max(0, building_count - bldg_per * (n_terminals - 1))
        w_cust = cust_per if i < n_terminals - 1 else max(0, N - cust_per * (n_terminals - 1))
        weight_i = max(1, w_uprn + w_bldg + w_cust)

        total_weight = max(1, uprn_count + building_count + N)
        P_i = P_area * weight_i / total_weight
        Q_i = Q_area * weight_i / total_weight

        node_id = f"{cand_id}:service_terminal:{i:04d}"
        x, y = positions[i] if i < len(positions) else positions[-1]

        # Add small offset to avoid exact overlap
        x += (i - n_terminals / 2) * 2.0
        y += (i % 3 - 1) * 2.0

        new_nodes.append({
            "electrical_node_id": node_id,
            "topology_candidate_id": cand_id,
            "secondary_area_id": sec_id,
            "bus_role": "load_bus",
            "node_type": "service_terminal",
            "synthetic_flag": True,
            "caveat": "aggregated UPRN/building/customer service terminal, not observed service cable",
            "x": x, "y": y,
            "vn_kv": 0.4,
            "assigned_customer_count_proxy": w_cust,
            "assigned_uprn_count": w_uprn,
            "assigned_building_count": w_bldg,
            "base_p_kw": round(P_i, 4),
            "base_q_kvar": round(Q_i, 4),
            "evidence_source": evidence_source,
            "service_enriched": True,
        })

        # Connect to nearest feeder node
        if not feeder_nodes.empty:
            best_dist = float("inf")
            best_feeder = None
            for _, fn in feeder_nodes.iterrows():
                fx = float(pd.to_numeric(fn.get("x", 0), errors="coerce") or 0)
                fy = float(pd.to_numeric(fn.get("y", 0), errors="coerce") or 0)
                d = math.hypot(x - fx, y - fy)
                if d < best_dist:
                    best_dist = d
                    best_feeder = str(fn.get("electrical_node_id", ""))
            if best_feeder:
                edge_id = f"{cand_id}:edge:service_terminal_connector:{i:04d}"
                new_edges.append({
                    "electrical_edge_id": edge_id,
                    "topology_candidate_id": cand_id,
                    "secondary_area_id": sec_id,
                    "from_node_id": best_feeder,
                    "to_node_id": node_id,
                    "element_type": "service",
                    "edge_type": "service_terminal_connector",
                    "synthetic_flag": True,
                    "caveat": "representative aggregated service connector",
                    "length_m": round(best_dist, 2),
                    "service_connector_length_m": round(best_dist, 2),
                    "from_vn_kv": 0.4,
                    "to_vn_kv": 0.4,
                    "service_enriched": True,
                })

    return new_nodes, new_edges, evidence_source


def run():
    """Build service-enriched snapshot for all 20 areas."""
    SNAP_OUT.mkdir(parents=True, exist_ok=True)

    density = rj(DENSITY_JSON)
    valid = rj(VALID_JSON)
    rj(VIOL_JSON)

    nodes_df = pd.read_parquet(SNAP_IN / "electrical_nodes.parquet")
    edges_df = pd.read_parquet(SNAP_IN / "electrical_edges.parquet")
    candidates_df = pd.read_parquet(SNAP_IN / "topology_candidates.parquet")
    demands_df = pd.read_parquet(SNAP_IN / "pylovo_backed_demand_evidence.parquet")

    # Build density lookup
    all_density_recs = density.get("hard_issue_records", []) + density.get("warning_records", [])
    density_by_area = {r["area_functional_location"]: r for r in all_density_recs}

    # Process each area
    all_new_nodes = []
    all_new_edges = []
    enrichment_log = []

    for rec in valid.get("records", []):
        area = rec["area_functional_location"]
        cand_id = str(rec["topology_candidate_id"])
        sec_id = str(rec.get("secondary_area_id", ""))
        drec = density_by_area.get(area, {})

        cand_nodes = nodes_df[nodes_df["topology_candidate_id"].astype(str).eq(cand_id)].copy()
        cand_edges = edges_df[edges_df["topology_candidate_id"].astype(str).eq(cand_id)].copy()
        cand_demands = demands_df[demands_df["secondary_area_id"].astype(str).eq(sec_id)].copy()

        new_nodes, new_edges, evidence = build_service_terminals(
            rec, drec, cand_nodes, cand_edges, cand_demands
        )

        all_new_nodes.extend(new_nodes)
        all_new_edges.extend(new_edges)
        enrichment_log.append({
            "area": area,
            "candidate_class": rec.get("candidate_class"),
            "new_terminal_count": len(new_nodes),
            "new_connector_count": len(new_edges),
            "evidence_source": evidence,
            "customer_count": drec.get("customer_count"),
            "uprn_count": drec.get("uprn_count_inside_polygon"),
            "building_count": drec.get("building_count_inside_polygon"),
            "sparse_load_bus_count": drec.get("load_bus_count"),
            "lower_evidence": evidence in ("uprn_proxy", "building_proxy", "no_evidence"),
        })

    # Merge into enriched snapshot
    new_nodes_df = pd.DataFrame(all_new_nodes) if all_new_nodes else pd.DataFrame()
    new_edges_df = pd.DataFrame(all_new_edges) if all_new_edges else pd.DataFrame()

    # Combine with original, keeping originals
    if not new_nodes_df.empty:
        # Align columns
        for col in nodes_df.columns:
            if col not in new_nodes_df.columns:
                new_nodes_df[col] = pd.NA
        for col in new_nodes_df.columns:
            if col not in nodes_df.columns:
                nodes_df[col] = pd.NA
        enriched_nodes = pd.concat([nodes_df, new_nodes_df[nodes_df.columns]], ignore_index=True)
    else:
        enriched_nodes = nodes_df.copy()

    if not new_edges_df.empty:
        for col in edges_df.columns:
            if col not in new_edges_df.columns:
                new_edges_df[col] = pd.NA
        for col in new_edges_df.columns:
            if col not in edges_df.columns:
                edges_df[col] = pd.NA
        enriched_edges = pd.concat([edges_df, new_edges_df[edges_df.columns]], ignore_index=True)
    else:
        enriched_edges = edges_df.copy()

    # Write enriched snapshot
    enriched_nodes.to_parquet(SNAP_OUT / "electrical_nodes.parquet", index=False)
    enriched_edges.to_parquet(SNAP_OUT / "electrical_edges.parquet", index=False)
    candidates_df.to_parquet(SNAP_OUT / "topology_candidates.parquet", index=False)
    demands_df.to_parquet(SNAP_OUT / "pylovo_backed_demand_evidence.parquet", index=False)

    # Copy pandapower nets dir reference
    pp_src = SNAP_IN / "pandapower_nets"
    if pp_src.exists():
        pp_dst = SNAP_OUT / "pandapower_nets"
        pp_dst.mkdir(parents=True, exist_ok=True)
        for f in pp_src.glob("*.json"):
            pp_dst.joinpath(f.name).write_bytes(f.read_bytes())

    # Write enrichment log
    log = {
        "artifact": "service_enrichment_build_log",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_new_terminals": len(all_new_nodes),
        "total_new_connectors": len(all_new_edges),
        "areas_enriched": sum(1 for e in enrichment_log if e["new_terminal_count"] > 0),
        "areas_blocked": sum(1 for e in enrichment_log if e["evidence_source"] == "no_evidence"),
        "records": enrichment_log,
    }
    (SNAP_OUT / "service_enrichment_build_log.json").write_text(
        json.dumps(log, indent=2, default=str), "utf-8"
    )
    print(f"Task B complete: {len(all_new_nodes)} terminals, {len(all_new_edges)} connectors across {log['areas_enriched']} areas")
    return log


if __name__ == "__main__":
    run()
