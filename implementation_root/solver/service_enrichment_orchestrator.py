"""Service-Enriched PyLoVo v3 Topology Orchestrator.
Runs Tasks A→B→C/D→E/F/G in sequence, produces final verdict and valid case selection.
"""
from __future__ import annotations
import json, traceback
from pathlib import Path
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[2]
IMPL = REPO / "implementation_root"
P39 = IMPL / "topology" / "phase3_9"
SOLVER = IMPL / "solver"
OUT_SOLVER = SOLVER / "snapshot=pylovo_v3_service_enriched_pf_labels_020"

def rj(p):
    return json.loads(p.read_text("utf-8")) if p.exists() else {}

def main():
    print("=" * 70)
    print("SERVICE-ENRICHED PyLoVo v3 TOPOLOGY PIPELINE")
    print("=" * 70)
    now = datetime.now(timezone.utc).isoformat()
    errors = []

    # Task A
    print("\n[TASK A] Inspecting sparse topology...")
    try:
        from service_enrichment_task_a_inspect import inspect
        inspect()
    except Exception as e:
        errors.append(f"Task A: {e}")
        traceback.print_exc()

    # Task B
    print("\n[TASK B] Building service terminals...")
    try:
        from service_enrichment_task_b_terminals import run as run_b
        run_b()
    except Exception as e:
        errors.append(f"Task B: {e}")
        traceback.print_exc()

    # Task C+D
    print("\n[TASK C+D] EV attachment + QA gates...")
    try:
        from service_enrichment_task_cd_qa import run as run_cd
        run_cd()
    except Exception as e:
        errors.append(f"Task C+D: {e}")
        traceback.print_exc()

    # Task E+F+G
    print("\n[TASK E+F+G] PF labels + screenshots + comparison...")
    try:
        from service_enrichment_task_efg_labels import run_pf_labels, run_comparison
        run_pf_labels()
        run_comparison()
    except Exception as e:
        errors.append(f"Task E+F+G: {e}")
        traceback.print_exc()

    # Build valid case selection
    print("\n[FINAL] Building valid case selection and verdict...")
    qa = rj(P39 / "pylovo_v3_service_enriched_topology_qa.json")
    labels_path = OUT_SOLVER / "labels.parquet"

    import pandas as pd
    labels = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()
    gnn_valid = int(labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not labels.empty else 0

    qa_recs = qa.get("qa_records", [])
    qa_pass_count = sum(1 for q in qa_recs if q.get("qa_pass"))
    density_removed = sum(1 for q in qa_recs if q.get("density_hard_removed"))

    # Valid case selection
    valid_cases = []
    for q in qa_recs:
        area_labels = labels[labels["area_functional_location"].astype(str).eq(q["area"])] if not labels.empty else pd.DataFrame()
        area_gnn = int(area_labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not area_labels.empty else 0
        valid_cases.append({
            "area_functional_location": q["area"],
            "topology_candidate_id": q.get("topology_candidate_id"),
            "qa_pass": q.get("qa_pass"),
            "density_hard_removed": q.get("density_hard_removed"),
            "enriched_load_bus_count": q.get("enriched_load_bus_count"),
            "label_valid_for_gnn": q.get("qa_pass", False) and area_gnn > 0,
            "gnn_valid_label_count": area_gnn,
        })

    selection = {
        "artifact": "pylovo_v3_service_enriched_valid_case_selection",
        "generated_at_utc": now,
        "summary": {
            "total_areas": 20,
            "qa_pass_count": qa_pass_count,
            "density_hard_removed_count": density_removed,
            "gnn_valid_label_count": gnn_valid,
        },
        "records": valid_cases,
    }
    sel_json = P39 / "pylovo_v3_service_enriched_valid_case_selection.json"
    sel_json.write_text(json.dumps(selection, indent=2, default=str), "utf-8")
    pd.DataFrame(valid_cases).to_parquet(
        P39 / "pylovo_v3_service_enriched_valid_case_selection.parquet", index=False
    )

    # Final verdict
    if errors:
        verdict = "V3_SERVICE_ENRICHED_TOPOLOGY_BLOCKED"
        reason = f"Pipeline errors: {errors}"
    elif gnn_valid > 0 and density_removed >= 10:
        verdict = "V3_SERVICE_ENRICHED_TOPOLOGY_PASS"
        reason = f"{gnn_valid} GNN-valid labels, {density_removed} density issues resolved"
    elif gnn_valid > 0:
        verdict = "V3_SERVICE_ENRICHED_TOPOLOGY_PARTIAL"
        reason = f"{gnn_valid} GNN-valid labels but only {density_removed} density issues resolved"
    else:
        verdict = "V3_SERVICE_ENRICHED_TOPOLOGY_BLOCKED"
        reason = "No GNN-valid labels produced"

    final = {
        "artifact": "pylovo_v3_service_enriched_final_verdict",
        "generated_at_utc": now,
        "verdict": verdict,
        "reason": reason,
        "summary": {
            "total_areas": 20,
            "qa_pass_count": qa_pass_count,
            "density_hard_removed": density_removed,
            "gnn_valid_labels": gnn_valid,
            "total_labels": len(labels),
            "service_enriched_allowed_for_gnn": verdict in ("V3_SERVICE_ENRICHED_TOPOLOGY_PASS", "V3_SERVICE_ENRICHED_TOPOLOGY_PARTIAL"),
            "pipeline_errors": errors,
        },
    }

    final_json = P39 / "pylovo_v3_service_enriched_final_verdict.json"
    final_json.write_text(json.dumps(final, indent=2, default=str), "utf-8")

    md = "# Service-Enriched PyLoVo v3 Final Verdict\n\n"
    md += f"**Verdict: `{verdict}`**\n\n"
    md += f"- Reason: {reason}\n"
    md += f"- QA Pass: {qa_pass_count}/20\n"
    md += f"- Density Hard Removed: {density_removed}\n"
    md += f"- GNN-Valid Labels: {gnn_valid}\n"
    md += f"- Total Labels: {len(labels)}\n"
    if errors:
        md += "\n## Errors\n"
        for e in errors:
            md += f"- {e}\n"
    md += "\n## Areas\n\n"
    md += "| Area | QA | Density Fixed | GNN Labels |\n| --- | --- | --- | --- |\n"
    for vc in valid_cases:
        md += f"| {vc['area_functional_location']} | {vc['qa_pass']} | {vc['density_hard_removed']} | {vc['gnn_valid_label_count']} |\n"
    (P39 / "pylovo_v3_service_enriched_final_verdict.md").write_text(md, "utf-8")

    print(f"\n{'='*70}")
    print(f"FINAL VERDICT: {verdict}")
    print(f"Reason: {reason}")
    print(f"{'='*70}")
    return final

if __name__ == "__main__":
    main()
