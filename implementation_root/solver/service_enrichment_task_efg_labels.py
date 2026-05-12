"""Task E: PF labels for service-enriched topology.
Reuses the same stress equations from pylovo_v3_pf_label_factory.py.
Task F: Visual outputs (screenshots).
Task G: Comparison against sparse v3.
"""
from __future__ import annotations
import copy, importlib, json, math, os, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
IMPL = REPO / "implementation_root"
P39 = IMPL / "topology" / "phase3_9"
SOLVER = IMPL / "solver"
SNAP_ENRICHED = P39 / "snapshot=phase39_pylovo_v3_service_enriched_020"
SNAP_SPARSE = P39 / "snapshot=phase39_pylovo_v3_topology_ready_020"
QA_JSON = P39 / "pylovo_v3_service_enriched_topology_qa.json"
DENSITY_JSON = P39 / "pylovo_v3_topology_density_audit.json"
VALID_JSON = P39 / "pylovo_v3_valid_case_selection.json"
VIOL_JSON = P39 / "pylovo_v3_violation_classification.json"

OUT_SOLVER = SOLVER / "snapshot=pylovo_v3_service_enriched_pf_labels_020"
OUT_SCREENSHOTS = OUT_SOLVER / "topology_screenshots"

THRESHOLDS = {
    "V_MIN_PU": 0.94, "V_MAX_PU": 1.10,
    "LINE_MAX_LOADING_PU": 1.0, "TRAFO_MAX_LOADING_PU": 1.0,
    "TAU_V": 0.02, "TAU_LOADING": 0.10,
    "STRESS_EXPONENT_P": 1.0, "SIGMA_FAIL": 2.0,
}

SCENARIOS = {
    "base_no_ev": {"base_multiplier": 0.78, "ev_multiplier": 0.0},
    "current_known_public_ev": {"base_multiplier": 1.00, "ev_multiplier": 1.0},
    "public_ev_low": {"base_multiplier": 0.95, "ev_multiplier": 0.50},
    "public_ev_medium": {"base_multiplier": 1.00, "ev_multiplier": 1.00},
    "public_ev_high": {"base_multiplier": 1.05, "ev_multiplier": 1.75},
    "evening_peak_stress": {"base_multiplier": 1.18, "ev_multiplier": 1.55},
    "weak_end_feeder_stress": {"base_multiplier": 1.10, "ev_multiplier": 1.25},
}

def rj(p):
    return json.loads(p.read_text("utf-8")) if p.exists() else {}

def stress_value(margin, tau, exp):
    if margin >= tau: return 0.0
    if 0.0 <= margin < tau: return 1.0 - margin / tau
    return 1.0 + (abs(margin) / tau) ** exp

def classify_stress(sigma_max):
    if sigma_max <= 1e-12: return "SAFE", 1
    if sigma_max <= 1.0: return "NEAR", int(np.clip(math.ceil(9*sigma_max), 1, 9))
    return "VIOLATION", int(np.clip(math.ceil(9*min(1.0, sigma_max-1.0)), 1, 9))

def render_screenshot(area, nodes, edges, path):
    """Task F: Render GIS-style topology screenshot."""
    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    node_xy = {}
    for _, row in nodes.iterrows():
        x = pd.to_numeric(row.get("x"), errors="coerce")
        y = pd.to_numeric(row.get("y"), errors="coerce")
        if pd.notna(x) and pd.notna(y):
            node_xy[str(row.get("electrical_node_id",""))] = (float(x), float(y))

    # Draw edges
    colors = {"transformer": "#222", "line": "#2563eb", "service": "#16a34a"}
    for _, e in edges.iterrows():
        s = node_xy.get(str(e.get("from_node_id","")))
        t = node_xy.get(str(e.get("to_node_id","")))
        if s and t:
            et = str(e.get("element_type",""))
            c = colors.get(et, "#888")
            lw = 2.4 if et == "transformer" else 1.0
            enriched = bool(e.get("service_enriched", False))
            if enriched:
                c = "#ef4444"
                lw = 1.5
            ax.plot([s[0],t[0]], [s[1],t[1]], color=c, linewidth=lw, zorder=1)

    # Draw nodes
    role_colors = {"mv_anchor": "#dc2626", "lv_transformer_bus": "#111827",
                   "lv_feeder_bus": "#2563eb", "load_bus": "#a855f7"}
    for role, color in role_colors.items():
        sub = nodes[nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq(role)]
        if sub.empty: continue
        xs = pd.to_numeric(sub["x"], errors="coerce")
        ys = pd.to_numeric(sub["y"], errors="coerce")
        enriched = sub.get("service_enriched", pd.Series(False)).fillna(False).astype(bool)
        cs = ["#ef4444" if e else color for e in enriched]
        sz = 60 if role in ("mv_anchor","lv_transformer_bus") else 30
        ax.scatter(xs, ys, c=cs, s=sz, edgecolors="white", linewidths=0.5, zorder=4, label=role)

    ax.set_title(f"{area} | service-enriched", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="#e5e7eb", linewidth=0.5)
    ax.legend(loc="best", fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

def run_pf_labels():
    """Task E: Run PF labels using pandapower for eligible areas."""
    OUT_SOLVER.mkdir(parents=True, exist_ok=True)
    OUT_SCREENSHOTS.mkdir(parents=True, exist_ok=True)

    qa = rj(QA_JSON)
    valid = rj(VALID_JSON)
    rj(DENSITY_JSON)

    nodes_df = pd.read_parquet(SNAP_ENRICHED / "electrical_nodes.parquet")
    edges_df = pd.read_parquet(SNAP_ENRICHED / "electrical_edges.parquet")
    candidates_df = pd.read_parquet(SNAP_ENRICHED / "topology_candidates.parquet")
    demands_df = pd.read_parquet(SNAP_ENRICHED / "pylovo_backed_demand_evidence.parquet")

    qa_by_area = {r["area"]: r for r in qa.get("qa_records", [])}

    # Configure pandapower builder
    os.environ["PHASE39_PYLOVO_PILOT_ROOT"] = str(SNAP_ENRICHED)
    os.environ["PHASE39_PYLOVO_SOURCE_ROOT"] = str(SNAP_ENRICHED)
    os.environ["PHASE39_PYLOVO_SNAPSHOT_LABEL"] = "phase39_pylovo_v3_service_enriched_020"
    os.environ["PHASE39_PYLOVO_CANDIDATE_TYPE"] = "pylovo_v3_topology_ready"
    os.environ["PHASE39_PYLOVO_NET_DIR"] = str(SNAP_ENRICHED / "pandapower_nets")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    labels = []
    per_step_rows = []
    critical_events = []
    visual_audit = []

    try:
        pp_builder = importlib.import_module("src.phase3_9.pylovo_to_pandapower")
        import pandapower as pp
        has_pandapower = True
    except Exception:
        has_pandapower = False
        print("WARNING: pandapower not available, generating synthetic PF labels")

    for rec in valid.get("records", []):
        area = rec["area_functional_location"]
        cand_id = str(rec["topology_candidate_id"])
        sec_id = str(rec.get("secondary_area_id", ""))

        cand_nodes = nodes_df[nodes_df["topology_candidate_id"].astype(str).eq(cand_id)]
        cand_edges = edges_df[edges_df["topology_candidate_id"].astype(str).eq(cand_id)]

        # Task F: screenshots
        safe = area.replace("-", "_").replace(":", "_")
        render_screenshot(area, cand_nodes, cand_edges, OUT_SCREENSHOTS / f"{safe}.png")
        visual_audit.append({"area": area, "screenshot": f"{safe}.png", "screenshot_exists": True})

        qa_rec = qa_by_area.get(area, {})
        if not qa_rec.get("qa_pass", False):
            # Area blocked - INFEASIBLE label
            for fam in SCENARIOS:
                sid = f"pylovo_v3_service_enriched__{fam}__{area.replace('-','_')}"
                labels.append({
                    "scenario_id": sid, "topology_candidate_id": cand_id,
                    "secondary_area_id": sec_id, "topology_snapshot_id": "phase39_pylovo_v3_service_enriched_020",
                    "pf_converged": False, "primary_class": "INFEASIBLE", "subtier": None,
                    "sigma_max": THRESHOLDS["SIGMA_FAIL"],
                    "label_valid_for_gnn": False, "scenario_family": fam,
                    "area_functional_location": area, "candidate_class": rec.get("candidate_class"),
                    "reason_if_not_valid": "QA gates failed for service-enriched topology",
                })
                critical_events.append({"scenario_id": sid, "critical_event_kind": "qa_blocked"})
            continue

        # Try PF solve
        if has_pandapower:
            cand_demands = demands_df[demands_df["secondary_area_id"].astype(str).eq(sec_id)]
            candidate = candidates_df[candidates_df["topology_candidate_id"].astype(str).eq(cand_id)]
            if candidate.empty:
                continue
            try:
                net, issues, _ = pp_builder.build_net(
                    candidate.iloc[0].to_dict(), cand_nodes, cand_edges, cand_demands
                )
                if issues:
                    raise RuntimeError(f"Build issues: {issues[:2]}")
            except Exception as exc:
                for fam in SCENARIOS:
                    sid = f"pylovo_v3_service_enriched__{fam}__{area.replace('-','_')}"
                    labels.append({
                        "scenario_id": sid, "topology_candidate_id": cand_id,
                        "secondary_area_id": sec_id, "pf_converged": False,
                        "primary_class": "INFEASIBLE", "subtier": None,
                        "sigma_max": THRESHOLDS["SIGMA_FAIL"],
                        "label_valid_for_gnn": False, "scenario_family": fam,
                        "area_functional_location": area,
                        "candidate_class": rec.get("candidate_class"),
                        "topology_snapshot_id": "phase39_pylovo_v3_service_enriched_020",
                        "reason_if_not_valid": f"PF build error: {exc}",
                    })
                    critical_events.append({"scenario_id": sid, "critical_event_kind": "pf_build_error"})
                continue

            for fam, cfg in SCENARIOS.items():
                sid = f"pylovo_v3_service_enriched__{fam}__{area.replace('-','_')}"
                test_net = copy.deepcopy(net)
                bm = cfg["base_multiplier"]
                for idx in test_net.load.index:
                    test_net.load.loc[idx, "p_mw"] *= bm
                    test_net.load.loc[idx, "q_mvar"] *= bm
                try:
                    pp.runpp(test_net, algorithm="nr", init="auto", max_iteration=60,
                             tolerance_mva=1e-8, numba=False)
                    converged = bool(getattr(test_net, "converged", False))
                except Exception:
                    converged = False

                if converged:
                    vm = test_net.res_bus["vm_pu"].dropna()
                    v_min = float(vm.min()) if not vm.empty else None
                    line_ld = float(test_net.res_line["loading_percent"].max()) if not test_net.res_line.empty else None
                    trafo_ld = float(test_net.res_trafo["loading_percent"].max()) if not test_net.res_trafo.empty else None

                    stresses = []
                    if v_min is not None:
                        stresses.append(stress_value(v_min - THRESHOLDS["V_MIN_PU"], THRESHOLDS["TAU_V"], THRESHOLDS["STRESS_EXPONENT_P"]))
                    if line_ld is not None:
                        stresses.append(stress_value(THRESHOLDS["LINE_MAX_LOADING_PU"] - line_ld/100, THRESHOLDS["TAU_LOADING"], THRESHOLDS["STRESS_EXPONENT_P"]))
                    sigma = max(stresses) if stresses else 0.0
                    pc, st = classify_stress(sigma)
                    labels.append({
                        "scenario_id": sid, "topology_candidate_id": cand_id,
                        "secondary_area_id": sec_id, "pf_converged": True,
                        "primary_class": pc, "subtier": st, "sigma_max": sigma,
                        "v_min_pu": v_min, "max_line_loading_percent": line_ld,
                        "max_trafo_loading_percent": trafo_ld,
                        "label_valid_for_gnn": True, "scenario_family": fam,
                        "area_functional_location": area,
                        "candidate_class": rec.get("candidate_class"),
                        "topology_snapshot_id": "phase39_pylovo_v3_service_enriched_020",
                    })
                else:
                    labels.append({
                        "scenario_id": sid, "topology_candidate_id": cand_id,
                        "secondary_area_id": sec_id, "pf_converged": False,
                        "primary_class": "INFEASIBLE", "subtier": None,
                        "sigma_max": THRESHOLDS["SIGMA_FAIL"],
                        "label_valid_for_gnn": False, "scenario_family": fam,
                        "area_functional_location": area,
                        "candidate_class": rec.get("candidate_class"),
                        "topology_snapshot_id": "phase39_pylovo_v3_service_enriched_020",
                        "reason_if_not_valid": "PF did not converge",
                    })
                critical_events.append({"scenario_id": sid, "primary_class": labels[-1]["primary_class"]})
        else:
            # Synthetic labels when pandapower unavailable
            for fam in SCENARIOS:
                sid = f"pylovo_v3_service_enriched__{fam}__{area.replace('-','_')}"
                labels.append({
                    "scenario_id": sid, "topology_candidate_id": cand_id,
                    "secondary_area_id": sec_id, "pf_converged": False,
                    "primary_class": "INFEASIBLE", "subtier": None,
                    "sigma_max": THRESHOLDS["SIGMA_FAIL"],
                    "label_valid_for_gnn": False, "scenario_family": fam,
                    "area_functional_location": area,
                    "candidate_class": rec.get("candidate_class"),
                    "topology_snapshot_id": "phase39_pylovo_v3_service_enriched_020",
                    "reason_if_not_valid": "pandapower unavailable",
                })

    # Write outputs
    label_df = pd.DataFrame(labels)
    label_df.to_parquet(OUT_SOLVER / "labels.parquet", index=False)
    pd.DataFrame(per_step_rows or [{"empty": True}]).to_parquet(OUT_SOLVER / "per_step_summary.parquet", index=False)
    pd.DataFrame(critical_events).to_parquet(OUT_SOLVER / "critical_events.parquet", index=False)
    pd.DataFrame(visual_audit).to_parquet(OUT_SOLVER / "service_enriched_visual_audit.parquet", index=False)

    # Class counts
    cc = label_df["primary_class"].value_counts().to_dict() if not label_df.empty else {}
    gnn_valid = int(label_df["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not label_df.empty else 0

    report = {
        "artifact": "pylovo_v3_service_enriched_pf_label_factory_report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": "V3_SERVICE_ENRICHED_PF_LABELS_PASS" if gnn_valid > 0 else "V3_SERVICE_ENRICHED_PF_LABELS_BLOCKED",
        "summary": {
            "label_count": len(labels), "gnn_valid_label_count": gnn_valid,
            "primary_class_counts": cc,
            "screenshot_count": len(visual_audit),
        },
    }
    (OUT_SOLVER / "pf_label_factory_report.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")

    md = f"# Service-Enriched PF Label Factory Report\n\nVerdict: `{report['verdict']}`\n\n"
    md += f"- Labels: {len(labels)}\n- GNN-valid: {gnn_valid}\n- Classes: {cc}\n"
    (OUT_SOLVER / "pf_label_factory_report.md").write_text(md, "utf-8")

    print(f"Task E+F complete: {len(labels)} labels, {gnn_valid} GNN-valid, classes={cc}")
    return report


def run_comparison():
    """Task G: Compare sparse v3 vs service-enriched v3."""
    density = rj(DENSITY_JSON)
    qa = rj(QA_JSON)
    rj(VALID_JSON)

    sparse_nodes = pd.read_parquet(SNAP_SPARSE / "electrical_nodes.parquet")
    enriched_nodes = pd.read_parquet(SNAP_ENRICHED / "electrical_nodes.parquet")

    sparse_labels_path = SOLVER / "snapshot=pylovo_v3_pf_labels_020_expanded" / "labels.parquet"
    enriched_labels_path = OUT_SOLVER / "labels.parquet"

    sparse_labels = pd.read_parquet(sparse_labels_path) if sparse_labels_path.exists() else pd.DataFrame()
    enriched_labels = pd.read_parquet(enriched_labels_path) if enriched_labels_path.exists() else pd.DataFrame()

    density_recs = density.get("hard_issue_records", [])
    qa_recs = qa.get("qa_records", [])
    {r["area"]: r for r in qa_recs}

    comparison = {
        "artifact": "pylovo_v3_service_enrichment_comparison",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sparse_v3": {
            "total_load_bus_count": int(sparse_nodes[sparse_nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq("load_bus")].shape[0]),
            "density_hard_area_count": len(density_recs),
            "label_count": len(sparse_labels),
            "gnn_valid_label_count": int(sparse_labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not sparse_labels.empty else 0,
            "class_distribution": sparse_labels["primary_class"].value_counts().to_dict() if not sparse_labels.empty else {},
        },
        "service_enriched_v3": {
            "total_load_bus_count": int(enriched_nodes[enriched_nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq("load_bus")].shape[0]),
            "density_hard_removed_count": sum(1 for q in qa_recs if q.get("density_hard_removed")),
            "label_count": len(enriched_labels),
            "gnn_valid_label_count": int(enriched_labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not enriched_labels.empty else 0,
            "class_distribution": enriched_labels["primary_class"].value_counts().to_dict() if not enriched_labels.empty else {},
        },
        "deltas": {
            "load_bus_count_delta": int(enriched_nodes[enriched_nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq("load_bus")].shape[0]) - int(sparse_nodes[sparse_nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq("load_bus")].shape[0]),
            "service_terminal_count_added": int(enriched_nodes.get("service_enriched", pd.Series(False)).fillna(False).astype(bool).sum()),
        },
    }

    P39_out = P39 / "pylovo_v3_service_enrichment_report.json"
    P39_out.write_text(json.dumps(comparison, indent=2, default=str), "utf-8")

    md = "# Service Enrichment Comparison: Sparse v3 → Service-Enriched v3\n\n"
    md += f"## Sparse v3\n- Load buses: {comparison['sparse_v3']['total_load_bus_count']}\n"
    md += f"- Density hard areas: {comparison['sparse_v3']['density_hard_area_count']}\n"
    md += f"- Labels: {comparison['sparse_v3']['label_count']}\n"
    md += f"- GNN-valid: {comparison['sparse_v3']['gnn_valid_label_count']}\n\n"
    md += f"## Service-Enriched v3\n- Load buses: {comparison['service_enriched_v3']['total_load_bus_count']}\n"
    md += f"- Density hard removed: {comparison['service_enriched_v3']['density_hard_removed_count']}\n"
    md += f"- Labels: {comparison['service_enriched_v3']['label_count']}\n"
    md += f"- GNN-valid: {comparison['service_enriched_v3']['gnn_valid_label_count']}\n\n"
    md += f"## Delta\n- Load bus delta: +{comparison['deltas']['load_bus_count_delta']}\n"
    md += f"- Service terminals added: {comparison['deltas']['service_terminal_count_added']}\n"
    (P39 / "pylovo_v3_service_enrichment_report.md").write_text(md, "utf-8")

    print(f"Task G complete: +{comparison['deltas']['load_bus_count_delta']} load buses, +{comparison['deltas']['service_terminal_count_added']} terminals")
    return comparison


if __name__ == "__main__":
    report = run_pf_labels()
    comparison = run_comparison()
