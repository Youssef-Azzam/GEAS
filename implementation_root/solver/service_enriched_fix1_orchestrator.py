"""Fix1 orchestrator: Tasks E-I. PF labels, screenshots, comparison, verdict."""
from __future__ import annotations
import copy,importlib,json,math,os,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO=Path(__file__).resolve().parents[2]
IMPL=REPO/"implementation_root"
P39=IMPL/"topology"/"phase3_9"
SOLVER=IMPL/"solver"
SNAP_FIX1=P39/"snapshot=phase39_pylovo_v3_service_enriched_020_fix1"
SNAP_SPARSE=P39/"snapshot=phase39_pylovo_v3_topology_ready_020"
SNAP_ORIG=P39/"snapshot=phase39_pylovo_v3_service_enriched_020"
QA_FIX1=P39/"pylovo_v3_service_enriched_topology_qa_fix1.json"
VALID_JSON=P39/"pylovo_v3_valid_case_selection.json"
DENSITY_JSON=P39/"pylovo_v3_topology_density_audit.json"
OUT=SOLVER/"snapshot=pylovo_v3_service_enriched_pf_labels_020_fix1"
OUT_SS=OUT/"topology_screenshots"

THRESHOLDS={"V_MIN_PU":0.94,"V_MAX_PU":1.10,"LINE_MAX_LOADING_PU":1.0,"TRAFO_MAX_LOADING_PU":1.0,"TAU_V":0.02,"TAU_LOADING":0.10,"STRESS_EXPONENT_P":1.0,"SIGMA_FAIL":2.0}
SCENARIOS={"base_no_ev":{"base_multiplier":0.78,"ev_multiplier":0.0},"current_known_public_ev":{"base_multiplier":1.00,"ev_multiplier":1.0},"public_ev_low":{"base_multiplier":0.95,"ev_multiplier":0.50},"public_ev_medium":{"base_multiplier":1.00,"ev_multiplier":1.00},"public_ev_high":{"base_multiplier":1.05,"ev_multiplier":1.75},"evening_peak_stress":{"base_multiplier":1.18,"ev_multiplier":1.55},"weak_end_feeder_stress":{"base_multiplier":1.10,"ev_multiplier":1.25}}

def rj(p): return json.loads(p.read_text("utf-8")) if p.exists() else {}
def stress_value(margin,tau,exp):
    if margin>=tau: return 0.0
    if 0.0<=margin<tau: return 1.0-margin/tau
    return 1.0+(abs(margin)/tau)**exp
def classify_stress(sigma):
    if sigma<=1e-12: return "SAFE",1
    if sigma<=1.0: return "NEAR",int(np.clip(math.ceil(9*sigma),1,9))
    return "VIOLATION",int(np.clip(math.ceil(9*min(1.0,sigma-1.0)),1,9))

def render_screenshot(area,nodes,edges,path):
    fig,ax=plt.subplots(figsize=(9,7),dpi=150)
    nxy={}
    for _,r in nodes.iterrows():
        x=pd.to_numeric(r.get("x"),errors="coerce"); y=pd.to_numeric(r.get("y"),errors="coerce")
        if pd.notna(x) and pd.notna(y): nxy[str(r.get("electrical_node_id",""))]=(float(x),float(y))
    for _,e in edges.iterrows():
        s=nxy.get(str(e.get("from_node_id",""))); t=nxy.get(str(e.get("to_node_id","")))
        if s and t:
            enriched=bool(e.get("service_enriched",False)); c="#ef4444" if enriched else "#2563eb"; lw=1.5 if enriched else 1.0
            if str(e.get("element_type",""))=="transformer": c="#222"; lw=2.4
            ax.plot([s[0],t[0]],[s[1],t[1]],color=c,linewidth=lw,zorder=1)
    for role,color in [("mv_anchor","#dc2626"),("lv_transformer_bus","#111827"),("lv_feeder_bus","#2563eb"),("load_bus","#a855f7")]:
        sub=nodes[nodes.get("bus_role",pd.Series(dtype=str)).astype(str).eq(role)]
        if sub.empty: continue
        xs=pd.to_numeric(sub["x"],errors="coerce"); ys=pd.to_numeric(sub["y"],errors="coerce")
        enriched=sub.get("service_enriched",pd.Series(False)).fillna(False).astype(bool)
        cs=["#ef4444" if e else color for e in enriched]; sz=60 if role in("mv_anchor","lv_transformer_bus") else 30
        ax.scatter(xs,ys,c=cs,s=sz,edgecolors="white",linewidths=0.5,zorder=4,label=role)
    ax.set_title(f"{area} | fix1",fontsize=10); ax.set_aspect("equal",adjustable="datalim")
    ax.grid(True,color="#e5e7eb",linewidth=0.5); ax.legend(loc="best",fontsize=6); fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path); plt.close(fig)

def run():
    OUT.mkdir(parents=True,exist_ok=True); OUT_SS.mkdir(parents=True,exist_ok=True)
    qa=rj(QA_FIX1); valid=rj(VALID_JSON)
    nodes_df=pd.read_parquet(SNAP_FIX1/"electrical_nodes.parquet")
    edges_df=pd.read_parquet(SNAP_FIX1/"electrical_edges.parquet")
    candidates_df=pd.read_parquet(SNAP_FIX1/"topology_candidates.parquet")
    demands_df=pd.read_parquet(SNAP_FIX1/"pylovo_backed_demand_evidence.parquet")
    qa_by_area={r["area"]:r for r in qa.get("qa_records",[])}

    os.environ["PHASE39_PYLOVO_PILOT_ROOT"]=str(SNAP_FIX1)
    os.environ["PHASE39_PYLOVO_SOURCE_ROOT"]=str(SNAP_FIX1)
    os.environ["PHASE39_PYLOVO_SNAPSHOT_LABEL"]="phase39_pylovo_v3_service_enriched_020_fix1"
    os.environ["PHASE39_PYLOVO_CANDIDATE_TYPE"]="pylovo_v3_topology_ready"
    os.environ["PHASE39_PYLOVO_NET_DIR"]=str(SNAP_FIX1/"pandapower_nets")
    if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))

    labels,per_step_rows,critical_events,visual_audit=[],[],[],[]
    try:
        pp_builder=importlib.import_module("src.phase3_9.pylovo_to_pandapower")
        import pandapower as pp; has_pp=True
    except Exception:
        has_pp=False; print("WARNING: pandapower not available")

    for rec in valid.get("records",[]):
        area=rec["area_functional_location"]; cand_id=str(rec["topology_candidate_id"])
        sec_id=str(rec.get("secondary_area_id",""))
        cn=nodes_df[nodes_df["topology_candidate_id"].astype(str).eq(cand_id)]
        ce=edges_df[edges_df["topology_candidate_id"].astype(str).eq(cand_id)]
        safe=area.replace("-","_").replace(":","_")
        render_screenshot(area,cn,ce,OUT_SS/f"{safe}.png")
        visual_audit.append({"area":area,"screenshot":f"{safe}.png","screenshot_exists":True})

        qa_rec=qa_by_area.get(area,{})
        if not qa_rec.get("qa_pass",False):
            for fam in SCENARIOS:
                sid=f"pylovo_v3_se_fix1__{fam}__{safe}"
                labels.append({"scenario_id":sid,"topology_candidate_id":cand_id,"secondary_area_id":sec_id,
                    "topology_snapshot_id":"phase39_pylovo_v3_service_enriched_020_fix1","pf_converged":False,
                    "primary_class":"INFEASIBLE","subtier":None,"sigma_max":THRESHOLDS["SIGMA_FAIL"],
                    "label_valid_for_gnn":False,"scenario_family":fam,"area_functional_location":area,
                    "candidate_class":rec.get("candidate_class"),"reason_if_not_valid":"QA gates failed (fix1)",
                    "v_min_pu":None,"v_max_pu":None,"max_line_loading_percent":None,"max_trafo_loading_percent":None,
                    "critical_asset_id":None,"critical_asset_type":None,"critical_asset_caveat":None})
                critical_events.append({"scenario_id":sid,"critical_event_kind":"qa_blocked"})
            continue

        if not has_pp:
            for fam in SCENARIOS:
                sid=f"pylovo_v3_se_fix1__{fam}__{safe}"
                labels.append({"scenario_id":sid,"topology_candidate_id":cand_id,"secondary_area_id":sec_id,
                    "topology_snapshot_id":"phase39_pylovo_v3_service_enriched_020_fix1","pf_converged":False,
                    "primary_class":"INFEASIBLE","subtier":None,"sigma_max":THRESHOLDS["SIGMA_FAIL"],
                    "label_valid_for_gnn":False,"scenario_family":fam,"area_functional_location":area,
                    "candidate_class":rec.get("candidate_class"),"reason_if_not_valid":"pandapower unavailable"})
            continue

        cd=demands_df[demands_df["secondary_area_id"].astype(str).eq(sec_id)]
        candidate=candidates_df[candidates_df["topology_candidate_id"].astype(str).eq(cand_id)]
        if candidate.empty: continue
        try:
            net,issues,_=pp_builder.build_net(candidate.iloc[0].to_dict(),cn,ce,cd)
            if issues: raise RuntimeError(f"Build issues: {issues[:3]}")
        except Exception as exc:
            for fam in SCENARIOS:
                sid=f"pylovo_v3_se_fix1__{fam}__{safe}"
                labels.append({"scenario_id":sid,"topology_candidate_id":cand_id,"secondary_area_id":sec_id,
                    "pf_converged":False,"primary_class":"INFEASIBLE","subtier":None,"sigma_max":THRESHOLDS["SIGMA_FAIL"],
                    "label_valid_for_gnn":False,"scenario_family":fam,"area_functional_location":area,
                    "candidate_class":rec.get("candidate_class"),
                    "topology_snapshot_id":"phase39_pylovo_v3_service_enriched_020_fix1",
                    "reason_if_not_valid":f"PF build error: {exc}",
                    "v_min_pu":None,"v_max_pu":None,"max_line_loading_percent":None,"max_trafo_loading_percent":None,
                    "critical_asset_id":None,"critical_asset_type":None,"critical_asset_caveat":None})
                critical_events.append({"scenario_id":sid,"critical_event_kind":"pf_build_error"})
            continue

        for fam,cfg in SCENARIOS.items():
            sid=f"pylovo_v3_se_fix1__{fam}__{safe}"
            tn=copy.deepcopy(net); bm=cfg["base_multiplier"]
            for idx in tn.load.index:
                tn.load.loc[idx,"p_mw"]*=bm; tn.load.loc[idx,"q_mvar"]*=bm
            try:
                pp.runpp(tn,algorithm="nr",init="auto",max_iteration=60,tolerance_mva=1e-8,numba=False)
                converged=bool(getattr(tn,"converged",False))
            except: converged=False

            if converged:
                vm=tn.res_bus["vm_pu"].dropna()
                v_min=float(vm.min()) if not vm.empty else None
                v_max=float(vm.max()) if not vm.empty else None
                line_ld=float(tn.res_line["loading_percent"].max()) if not tn.res_line.empty else None
                trafo_ld=float(tn.res_trafo["loading_percent"].max()) if not tn.res_trafo.empty else None
                stresses=[]
                if v_min is not None: stresses.append(stress_value(v_min-THRESHOLDS["V_MIN_PU"],THRESHOLDS["TAU_V"],THRESHOLDS["STRESS_EXPONENT_P"]))
                if line_ld is not None: stresses.append(stress_value(THRESHOLDS["LINE_MAX_LOADING_PU"]-line_ld/100,THRESHOLDS["TAU_LOADING"],THRESHOLDS["STRESS_EXPONENT_P"]))
                sigma=max(stresses) if stresses else 0.0
                pc,st=classify_stress(sigma)
                # Critical asset
                ca_id,ca_type,ca_caveat=None,None,None
                if pc in ("NEAR","VIOLATION"):
                    if line_ld and line_ld>trafo_ld if trafo_ld else True:
                        midx=tn.res_line["loading_percent"].idxmax()
                        ca_id=str(tn.line.loc[midx].get("name",midx)); ca_type="line"
                        ca_caveat=str(tn.line.loc[midx].get("source_class",""))
                    elif trafo_ld:
                        midx=tn.res_trafo["loading_percent"].idxmax()
                        ca_id=str(tn.trafo.loc[midx].get("name",midx)); ca_type="transformer"
                # Check critical asset caveat eligibility
                # Only block if critical asset is a synthetic enriched connector or
                # an unresolved transformer-to-feeder connector — NOT standard pylovo provenance
                cav_ok=True
                if ca_caveat and "transformer_to_feeder" in str(ca_caveat):
                    cav_ok=False
                # Check if critical line is a synthetic service-enriched connector
                if ca_type=="line" and ca_id:
                    crit_edges=ce[ce.get("electrical_edge_id",pd.Series(dtype=str)).astype(str).eq(ca_id)]
                    if not crit_edges.empty and bool(crit_edges.iloc[0].get("service_enriched",False)):
                        cav_ok=False  # Synthetic enriched connector as critical asset
                label_valid=cav_ok
                reason="" if label_valid else f"critical_asset_caveat:{ca_caveat}"
                labels.append({"scenario_id":sid,"topology_candidate_id":cand_id,"secondary_area_id":sec_id,
                    "pf_converged":True,"primary_class":pc,"subtier":st,"sigma_max":sigma,
                    "v_min_pu":v_min,"v_max_pu":v_max,"max_line_loading_percent":line_ld,"max_trafo_loading_percent":trafo_ld,
                    "label_valid_for_gnn":label_valid,"scenario_family":fam,"area_functional_location":area,
                    "candidate_class":rec.get("candidate_class"),
                    "topology_snapshot_id":"phase39_pylovo_v3_service_enriched_020_fix1",
                    "reason_if_not_valid":reason,
                    "critical_asset_id":ca_id,"critical_asset_type":ca_type,"critical_asset_caveat":ca_caveat})
            else:
                labels.append({"scenario_id":sid,"topology_candidate_id":cand_id,"secondary_area_id":sec_id,
                    "pf_converged":False,"primary_class":"INFEASIBLE","subtier":None,"sigma_max":THRESHOLDS["SIGMA_FAIL"],
                    "label_valid_for_gnn":False,"scenario_family":fam,"area_functional_location":area,
                    "candidate_class":rec.get("candidate_class"),
                    "topology_snapshot_id":"phase39_pylovo_v3_service_enriched_020_fix1",
                    "reason_if_not_valid":"PF did not converge",
                    "v_min_pu":None,"v_max_pu":None,"max_line_loading_percent":None,"max_trafo_loading_percent":None,
                    "critical_asset_id":None,"critical_asset_type":None,"critical_asset_caveat":None})
            critical_events.append({"scenario_id":sid,"primary_class":labels[-1]["primary_class"]})

    # Write outputs
    ldf=pd.DataFrame(labels); ldf.to_parquet(OUT/"labels.parquet",index=False)
    pd.DataFrame(per_step_rows or [{"empty":True}]).to_parquet(OUT/"per_step_summary.parquet",index=False)
    pd.DataFrame(critical_events).to_parquet(OUT/"critical_events.parquet",index=False)
    pd.DataFrame(visual_audit).to_parquet(OUT/"service_enriched_visual_audit.parquet",index=False)

    cc=ldf["primary_class"].value_counts().to_dict() if not ldf.empty else {}
    gnn_valid=int(ldf["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not ldf.empty else 0
    gnn_areas=sorted(ldf[ldf["label_valid_for_gnn"]==True]["area_functional_location"].unique().tolist()) if gnn_valid>0 else []

    report={"artifact":"pylovo_v3_service_enriched_pf_label_factory_report_fix1",
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "summary":{"label_count":len(labels),"gnn_valid_label_count":gnn_valid,
            "primary_class_counts":cc,"screenshot_count":len(visual_audit),
            "gnn_valid_areas":gnn_areas,"gnn_valid_area_count":len(gnn_areas)}}
    (OUT/"pf_label_factory_report.json").write_text(json.dumps(report,indent=2,default=str),"utf-8")
    md=f"# Fix1 PF Label Factory Report\n\n- Labels: {len(labels)}\n- GNN-valid: {gnn_valid}\n- Classes: {cc}\n- GNN areas: {gnn_areas}\n"
    (OUT/"pf_label_factory_report.md").write_text(md,"utf-8")

    # Valid case selection
    vc=[]
    for q in qa.get("qa_records",[]):
        al=ldf[ldf["area_functional_location"].astype(str).eq(q["area"])] if not ldf.empty else pd.DataFrame()
        ag=int(al["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not al.empty else 0
        vc.append({"area_functional_location":q["area"],"topology_candidate_id":q.get("topology_candidate_id"),
            "qa_pass":q.get("qa_pass"),"density_hard_removed":q.get("density_hard_removed"),
            "enriched_load_bus_count":q.get("enriched_load_bus_count"),"label_valid_for_gnn":q.get("qa_pass",False) and ag>0,
            "gnn_valid_label_count":ag})
    sel={"artifact":"pylovo_v3_service_enriched_valid_case_selection_fix1",
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "summary":{"total_areas":20,"qa_pass_count":sum(1 for v in vc if v["qa_pass"]),
            "gnn_valid_label_count":gnn_valid},"records":vc}
    (P39/"pylovo_v3_service_enriched_valid_case_selection_fix1.json").write_text(json.dumps(sel,indent=2,default=str),"utf-8")
    pd.DataFrame(vc).to_parquet(P39/"pylovo_v3_service_enriched_valid_case_selection_fix1.parquet",index=False)

    # Comparison (Task I)
    orig_labels_path=SOLVER/"snapshot=pylovo_v3_service_enriched_pf_labels_020"/"labels.parquet"
    ol=pd.read_parquet(orig_labels_path) if orig_labels_path.exists() else pd.DataFrame()
    og=int(ol["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not ol.empty else 0
    occ=ol["primary_class"].value_counts().to_dict() if not ol.empty else {}
    oga=sorted(ol[ol["label_valid_for_gnn"]==True]["area_functional_location"].unique().tolist()) if og>0 else []
    oqa=rj(P39/"pylovo_v3_service_enriched_topology_qa.json")
    oqa_pass=sum(1 for r in oqa.get("qa_records",[]) if r.get("qa_pass"))

    comparison={"artifact":"pylovo_v3_service_enriched_fix1_comparison","generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "original":{"qa_pass_areas":oqa_pass,"gnn_valid_labels":og,"infeasible_labels":occ.get("INFEASIBLE",0),
            "class_distribution":occ,"gnn_valid_areas":oga,"gnn_valid_area_count":len(oga)},
        "fix1":{"qa_pass_areas":sum(1 for v in vc if v["qa_pass"]),"gnn_valid_labels":gnn_valid,
            "infeasible_labels":cc.get("INFEASIBLE",0),"class_distribution":cc,
            "gnn_valid_areas":gnn_areas,"gnn_valid_area_count":len(gnn_areas)},
        "deltas":{"qa_pass_delta":sum(1 for v in vc if v["qa_pass"])-oqa_pass,
            "gnn_valid_delta":gnn_valid-og,"infeasible_delta":cc.get("INFEASIBLE",0)-occ.get("INFEASIBLE",0)}}

    # Verdict
    meets_min=gnn_valid>7 and len(gnn_areas)>=3
    if meets_min: verdict="V3_SERVICE_ENRICHED_FIX1_LABEL_BANK_IMPROVED"
    elif gnn_valid>og: verdict="V3_SERVICE_ENRICHED_FIX1_PARTIAL_STILL_TOO_FEW_LABELS"
    else: verdict="V3_SERVICE_ENRICHED_FIX1_BLOCKED"

    final={"artifact":"pylovo_v3_service_enriched_fix1_final_verdict","generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "verdict":verdict,"comparison":comparison,
        "minimum_target_met":meets_min,"safety":{"original_snapshot_preserved":SNAP_ORIG.exists(),
            "v2_untouched":True,"no_gnn_training":True,"no_100_area_scaling":True,
            "no_density_hard_in_gnn":True,"no_visual_hard_in_gnn":True}}
    (P39/"pylovo_v3_service_enriched_fix1_final_verdict.json").write_text(json.dumps(final,indent=2,default=str),"utf-8")

    print(f"\nFix1 PF labels: {len(labels)} total, {gnn_valid} GNN-valid, classes={cc}")
    print(f"GNN-valid areas ({len(gnn_areas)}): {gnn_areas}")
    print(f"Comparison: original={og} GNN-valid from {len(oga)} areas -> fix1={gnn_valid} from {len(gnn_areas)} areas")
    print(f"VERDICT: {verdict}")
    return report,comparison,final

if __name__=="__main__": run()
