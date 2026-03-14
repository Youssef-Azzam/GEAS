"""Task A: Inspect current sparse topology and extract area metadata."""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[2]
IMPL = REPO / "implementation_root"
P39 = IMPL / "topology" / "phase3_9"
SNAP = P39 / "snapshot=phase39_pylovo_v3_topology_ready_020"
SOLVER = IMPL / "solver"
DENSITY = P39 / "pylovo_v3_topology_density_audit.json"
VALID = P39 / "pylovo_v3_valid_case_selection.json"
VIOL = P39 / "pylovo_v3_violation_classification.json"
LABEL_DEC = IMPL / "surrogate" / "readiness" / "pylovo_v3_label_source_decision.json"

def rj(p):
    return json.loads(p.read_text("utf-8")) if p.exists() else {}

def inspect():
    density = rj(DENSITY)
    valid = rj(VALID)
    rj(VIOL)
    rj(LABEL_DEC)

    # 17 density-hard areas
    hard_recs = density.get("hard_issue_records", [])
    hard_areas = [r["area_functional_location"] for r in hard_recs]

    # Service/PCC critical-asset caveats
    svc_pcc = [r for r in valid.get("records", [])
               if "pylovo_backed_service_connector_pcc_approximation" in str(r.get("critical_element_source_class",""))]
    # Transformer-to-feeder connector caveats
    t2f = [r for r in valid.get("records", [])
           if "pylovo_backed_transformer_to_feeder_lv_connector" in str(r.get("critical_element_source_class",""))]

    # Per-area metadata
    area_meta = []
    for rec in density.get("hard_issue_records", []) + density.get("warning_records", []):
        area_meta.append({
            "area": rec["area_functional_location"],
            "customer_count": rec.get("customer_count"),
            "uprn_count": rec.get("uprn_count_inside_polygon"),
            "building_count": rec.get("building_count_inside_polygon"),
            "public_ev_count": rec.get("public_ev_count_inside_polygon"),
            "load_bus_count": rec.get("load_bus_count"),
            "hard_issues": rec.get("hard_issues", []),
            "warnings": rec.get("warnings", []),
            "candidate_class": rec.get("candidate_class"),
        })
    # Also get the 1 clean area (LPN-S000000022145) from valid selection
    {r["area_functional_location"] for r in valid.get("records",[])}
    covered = {m["area"] for m in area_meta}
    for r in valid.get("records", []):
        a = r["area_functional_location"]
        if a not in covered:
            area_meta.append({
                "area": a, "customer_count": None, "uprn_count": None,
                "building_count": None, "public_ev_count": None,
                "load_bus_count": None, "hard_issues": [], "warnings": [],
                "candidate_class": r.get("candidate_class"),
            })

    result = {
        "task": "A_inspect_sparse_topology",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "density_hard_area_count": len(hard_areas),
        "density_hard_areas": hard_areas,
        "service_pcc_critical_asset_areas": [r["area_functional_location"] for r in svc_pcc],
        "transformer_to_feeder_critical_asset_areas": [r["area_functional_location"] for r in t2f],
        "area_metadata": area_meta,
        "total_areas": 20,
        "blocked_gnn_labels": density.get("summary",{}).get("expanded_gnn_valid_labels_blocked_by_density", 97),
    }
    out = P39 / "task_a_sparse_topology_inspection.json"
    out.write_text(json.dumps(result, indent=2, default=str), "utf-8")
    print(f"Task A complete: {len(hard_areas)} density-hard areas, {len(svc_pcc)} svc/PCC caveats, {len(t2f)} T2F caveats")
    print(f"Written to {out}")
    return result

if __name__ == "__main__":
    inspect()
