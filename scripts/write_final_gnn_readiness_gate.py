from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


READINESS_ROOT = Path("implementation_root/surrogate/readiness")
OUTPUT_JSON = READINESS_ROOT / "final_gnn_readiness_gate.json"
OUTPUT_MD = READINESS_ROOT / "final_gnn_readiness_gate.md"

DASHBOARD_AUDIT = Path("implementation_root/dashboard/phase39_public_ev_pilot_payload/dashboard_scope_audit.json")
VALIDATION_VERDICT = Path("implementation_root/validation/validation_readiness_verdict.json")
VALIDATION_PHASE4 = Path("implementation_root/validation/phase4_public_ev_validation_report.json")
SMALL_LABEL_AUDIT = Path("implementation_root/label_bank/phase39_small_label_bank_audit.json")
SMALL_LABEL_READINESS = Path("implementation_root/label_bank/phase39_label_bank_readiness.json")
HIGH_EV_REPAIR_AUDIT = Path("implementation_root/topology/phase3_9/high_ev_repair_pilot_report.json")

PHASE4_SNAPSHOTS = [
    "phase4_phase39_public_ev_pilot_001",
    "phase4_phase39_small_label_bank_001",
    "phase4_phase39_high_ev_repair_pilot_001",
]
TOPOLOGY_SNAPSHOTS = [
    "phase39_3_public_ev_moderate_010",
    "phase39_small_label_bank_020",
    "phase39_4_high_ev_repair_010",
]


def main() -> None:
    READINESS_ROOT.mkdir(parents=True, exist_ok=True)
    dashboard = _load_json(DASHBOARD_AUDIT)
    validation = _load_json(VALIDATION_VERDICT)
    validation_phase4 = _load_json(VALIDATION_PHASE4)
    small_audit = _load_json(SMALL_LABEL_AUDIT)
    small_readiness = _load_json(SMALL_LABEL_READINESS)
    high_ev = _load_json(HIGH_EV_REPAIR_AUDIT)

    phase4 = _phase4_evidence()
    topology = _topology_evidence()

    label_volume = _label_volume(phase4, small_audit, high_ev)
    label_validity = _label_validity(phase4, topology, small_audit, high_ev)
    diversity = _diversity(phase4, topology, small_audit, high_ev)
    validation_gate = _validation_gate(validation, validation_phase4, topology)
    dashboard_gate = _dashboard_gate(dashboard)
    physics_gate = _physics_gate(dashboard, validation_phase4, small_readiness, high_ev)

    blockers = []
    if not label_validity["pass"]:
        blockers.append("Critical label-validity checks failed.")
    if validation.get("verdict") not in {"SMALL_LABEL_BANK_VALIDATION_READY", "FULL_LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"}:
        blockers.append("External validation is still pilot-level and not sufficient for GNN training.")
    if small_readiness.get("full_label_bank_verdict") != "FULL_LABEL_BANK_ALLOWED":
        blockers.append("Full label-bank readiness remains blocked.")
    if high_ev.get("reinforcement_flags", {}).get("all_phase4_scenarios_non_production", False):
        blockers.append("High-public-EV repair labels are non-production engineering stress labels.")
    if not physics_gate["pass_for_training"]:
        blockers.append("Balanced-only AC and operational physics limitations remain hard-gated.")

    if not label_validity["pass"]:
        verdict = "GNN_BLOCKED"
    elif blockers:
        verdict = "GNN_SMOKE_ONLY"
    elif label_volume["pass_for_internal_experiment"] and validation_gate["pass_for_internal_experiment"]:
        verdict = "GNN_ALLOWED_FOR_INTERNAL_EXPERIMENT"
    else:
        verdict = "GNN_SMOKE_ONLY"

    gate = {
        "artifact": "final_gnn_readiness_gate",
        "verdict": verdict,
        "training_allowed": verdict in {"GNN_ALLOWED_FOR_INTERNAL_EXPERIMENT", "GNN_ALLOWED_FOR_SERIOUS_TRAINING"},
        "serious_training_allowed": verdict == "GNN_ALLOWED_FOR_SERIOUS_TRAINING",
        "smoke_only_allowed": verdict == "GNN_SMOKE_ONLY",
        "source_artifacts": {
            "dashboard_scope_audit": str(DASHBOARD_AUDIT),
            "validation_readiness": str(VALIDATION_VERDICT),
            "phase4_public_ev_validation": str(VALIDATION_PHASE4),
            "small_label_bank_audit": str(SMALL_LABEL_AUDIT),
            "small_label_bank_readiness": str(SMALL_LABEL_READINESS),
            "high_ev_repair_audit": str(HIGH_EV_REPAIR_AUDIT),
            "phase4_snapshots": PHASE4_SNAPSHOTS,
            "topology_snapshots": TOPOLOGY_SNAPSHOTS,
        },
        "label_volume": label_volume,
        "label_validity": label_validity,
        "diversity": diversity,
        "validation": validation_gate,
        "dashboard_semantics": dashboard_gate,
        "physics_caveats": physics_gate,
        "phase4_outputs": phase4,
        "topology_qa": topology,
        "blockers": blockers,
        "allowed_scope": [
            "Schema/export smoke checks may use the current labels.",
            "No GNN training is allowed under GNN_SMOKE_ONLY.",
            "High-EV repair labels may be used only as engineering stress/reinforcement examples, not production regression labels.",
        ],
        "required_before_internal_experiment": [
            "Raise validation beyond PILOT_VALIDATION_READY with ingested Six UK LV, UKGDS, and CIGRE/LV-equivalent benchmark comparison or documented substitutes.",
            "Promote from small gated expansion to a broader label bank with more topology diversity and production-labelled high-stress cases.",
            "Separate production regression labels from non-production reinforcement/stress labels in any export consumed by training code.",
            "Keep dashboard scope and missing-zero checks green for the exact export used by any model experiment.",
        ],
        "required_before_serious_training": [
            "Full label-bank readiness allowed.",
            "External validation sufficient for GNN readiness.",
            "Unbalanced 3ph, harmonics, transformer ageing, protection/fault/N-1 handled or explicitly excluded from target semantics.",
            "Topology-shift and uncertainty readiness signed off for representative RNM-lite labels.",
        ],
    }
    OUTPUT_JSON.write_text(json.dumps(_clean(gate), indent=2, allow_nan=False), encoding="utf-8")
    OUTPUT_MD.write_text(_markdown(gate), encoding="utf-8")
    print(json.dumps({
        "verdict": gate["verdict"],
        "training_allowed": gate["training_allowed"],
        "clean_label_steps": label_volume["clean_label_steps_total"],
        "production_clean_label_steps": label_volume["production_clean_label_steps"],
        "stress_clean_label_steps": label_volume["stress_clean_label_steps"],
        "blocker_count": len(blockers),
    }, indent=2))


def _phase4_evidence() -> dict[str, Any]:
    rows = []
    all_steps = []
    for snapshot in PHASE4_SNAPSHOTS:
        solver_root = Path("implementation_root/solver") / f"snapshot={snapshot}"
        scenario_root = Path("implementation_root/scenario_factory") / f"snapshot={snapshot}"
        summary_path = solver_root / "solver_scenario_summary.parquet"
        steps_path = solver_root / "solver_step_results.parquet"
        manifest_path = scenario_root / "scenario_manifest.parquet"
        if not summary_path.exists() or not steps_path.exists() or not manifest_path.exists():
            rows.append({"snapshot_id": snapshot, "exists": False})
            continue
        summary = pd.read_parquet(summary_path)
        steps = pd.read_parquet(steps_path)
        manifest = pd.read_parquet(manifest_path)
        for frame in (summary, steps, manifest):
            if "reinforcement_study" not in frame.columns:
                frame["reinforcement_study"] = False
            if "production_label_allowed" not in frame.columns:
                frame["production_label_allowed"] = ~frame["reinforcement_study"].fillna(False).astype(bool)
            if "stress_label_allowed" not in frame.columns:
                frame["stress_label_allowed"] = frame["reinforcement_study"].fillna(False).astype(bool)
        rows.append(
            {
                "snapshot_id": snapshot,
                "exists": True,
                "scenario_count": int(len(summary)),
                "solver_step_count": int(len(steps)),
                "clean_label_steps": int((steps["converged"].astype(bool) & steps["label_valid"].astype(bool)).sum()),
                "invalid_label_steps": int((~steps["label_valid"].astype(bool)).sum()),
                "nonconverged_steps": int((~steps["converged"].astype(bool)).sum()),
                "violating_scenarios": int(summary["overall_tier"].astype(str).eq("violation").sum()),
                "violating_steps": int(steps["overall_tier"].astype(str).eq("violation").sum()),
                "production_clean_label_steps": int(
                    (
                        steps["converged"].astype(bool)
                        & steps["label_valid"].astype(bool)
                        & steps["production_label_allowed"].fillna(False).astype(bool)
                    ).sum()
                ),
                "stress_clean_label_steps": int(
                    (
                        steps["converged"].astype(bool)
                        & steps["label_valid"].astype(bool)
                        & steps["stress_label_allowed"].fillna(False).astype(bool)
                    ).sum()
                ),
                "secondary_area_count": int(manifest["secondary_area_id"].nunique()) if "secondary_area_id" in manifest.columns else 0,
                "topology_candidate_count": int(manifest["topology_candidate_id"].nunique()) if "topology_candidate_id" in manifest.columns else 0,
                "candidate_type_count": int(manifest["candidate_type"].nunique()) if "candidate_type" in manifest.columns else 0,
                "scenario_families": sorted(manifest["scenario_family"].dropna().astype(str).unique().tolist()),
            }
        )
        tagged = steps.copy()
        tagged["snapshot_id"] = snapshot
        all_steps.append(tagged)
    combined = pd.concat(all_steps, ignore_index=True) if all_steps else pd.DataFrame()
    return {
        "snapshots": rows,
        "total_scenarios": int(sum(row.get("scenario_count", 0) for row in rows)),
        "total_solver_steps": int(sum(row.get("solver_step_count", 0) for row in rows)),
        "total_clean_label_steps": int(sum(row.get("clean_label_steps", 0) for row in rows)),
        "total_invalid_label_steps": int(sum(row.get("invalid_label_steps", 0) for row in rows)),
        "total_nonconverged_steps": int(sum(row.get("nonconverged_steps", 0) for row in rows)),
        "total_violating_scenarios": int(sum(row.get("violating_scenarios", 0) for row in rows)),
        "total_violating_steps": int(sum(row.get("violating_steps", 0) for row in rows)),
        "production_clean_label_steps": int(sum(row.get("production_clean_label_steps", 0) for row in rows)),
        "stress_clean_label_steps": int(sum(row.get("stress_clean_label_steps", 0) for row in rows)),
        "combined_secondary_area_count": int(combined["secondary_area_id"].nunique()) if "secondary_area_id" in combined.columns else 0,
        "combined_topology_candidate_count": int(combined["topology_candidate_id"].nunique()) if "topology_candidate_id" in combined.columns else 0,
        "combined_candidate_type_count": int(combined["candidate_type"].nunique()) if "candidate_type" in combined.columns else 0,
        "combined_scenario_families": sorted(combined["scenario_family"].dropna().astype(str).unique().tolist()) if "scenario_family" in combined.columns else [],
        "combined_overall_tiers": sorted(combined["overall_tier"].dropna().astype(str).unique().tolist()) if "overall_tier" in combined.columns else [],
    }


def _topology_evidence() -> dict[str, Any]:
    rows = []
    all_qa = []
    for snapshot in TOPOLOGY_SNAPSHOTS:
        root = Path("implementation_root/topology/phase3_9") / f"snapshot={snapshot}"
        qa_path = root / "base_powerflow_results.parquet"
        cand_path = root / "topology_candidates.parquet"
        if not qa_path.exists() or not cand_path.exists():
            rows.append({"snapshot_id": snapshot, "exists": False})
            continue
        qa = pd.read_parquet(qa_path)
        cand = pd.read_parquet(cand_path)
        merged = cand.merge(qa, on=["topology_candidate_id", "secondary_area_id"], how="left", suffixes=("", "_qa"))
        rows.append(
            {
                "snapshot_id": snapshot,
                "exists": True,
                "candidate_count": int(len(merged)),
                "qa_pass_count": int(merged["qa_pass"].fillna(False).astype(bool).sum()),
                "qa_fail_count": int((~merged["qa_pass"].fillna(False).astype(bool)).sum()),
                "secondary_area_count": int(merged["secondary_area_id"].nunique()),
                "candidate_type_count": int(merged["candidate_type"].nunique()),
                "public_ev_bearing_qa_pass_candidates": int(
                    (merged["qa_pass"].fillna(False).astype(bool) & pd.to_numeric(merged.get("public_ev_count", 0), errors="coerce").fillna(0).gt(0)).sum()
                ),
                "central_dense_candidates": int(merged.get("central_dense_caveat", pd.Series(False, index=merged.index)).fillna(False).astype(bool).sum()),
            }
        )
        merged["snapshot_id"] = snapshot
        all_qa.append(merged)
    combined = pd.concat(all_qa, ignore_index=True) if all_qa else pd.DataFrame()
    return {
        "snapshots": rows,
        "total_candidates": int(sum(row.get("candidate_count", 0) for row in rows)),
        "total_qa_pass_candidates": int(sum(row.get("qa_pass_count", 0) for row in rows)),
        "total_qa_fail_candidates": int(sum(row.get("qa_fail_count", 0) for row in rows)),
        "combined_secondary_area_count": int(combined["secondary_area_id"].nunique()) if "secondary_area_id" in combined.columns else 0,
        "combined_candidate_type_count": int(combined["candidate_type"].nunique()) if "candidate_type" in combined.columns else 0,
        "combined_candidate_types": sorted(combined["candidate_type"].dropna().astype(str).unique().tolist()) if "candidate_type" in combined.columns else [],
        "combined_public_ev_bearing_qa_pass_candidates": int(
            (combined["qa_pass"].fillna(False).astype(bool) & pd.to_numeric(combined.get("public_ev_count", 0), errors="coerce").fillna(0).gt(0)).sum()
        ) if not combined.empty else 0,
    }


def _label_volume(phase4: dict[str, Any], small: dict[str, Any], high_ev: dict[str, Any]) -> dict[str, Any]:
    clean = int(phase4["total_clean_label_steps"])
    stress = int(phase4["stress_clean_label_steps"])
    production = int(phase4["production_clean_label_steps"])
    non_stressed = max(0, production - int(small.get("violating_solver_steps", 0)))
    return {
        "clean_label_steps_total": clean,
        "production_clean_label_steps": production,
        "stress_clean_label_steps": stress,
        "non_stressed_clean_label_steps_estimate": non_stressed,
        "violating_solver_steps_total": int(phase4["total_violating_steps"]),
        "scenario_count_total": int(phase4["total_scenarios"]),
        "topology_candidate_count_total": int(phase4["combined_topology_candidate_count"]),
        "secondary_area_count_total": int(phase4["combined_secondary_area_count"]),
        "scenario_family_count_total": len(phase4["combined_scenario_families"]),
        "pass_for_smoke": clean > 0 and production > 0,
        "pass_for_internal_experiment": clean >= 10000 and production >= 5000 and phase4["combined_topology_candidate_count"] >= 50,
        "pass_for_serious_training": clean >= 100000 and production >= 50000 and phase4["combined_topology_candidate_count"] >= 500,
    }


def _label_validity(phase4: dict[str, Any], topology: dict[str, Any], small: dict[str, Any], high_ev: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "no_qa_fail_candidates_in_small_label_bank": not small.get("qa_fail_candidates_consumed"),
        "no_qa_fail_candidates_in_high_ev_repair": not high_ev.get("non_qa_pass_candidates_used"),
        "no_nonconverged_regression_labels": phase4["total_nonconverged_steps"] == 0 and phase4["total_invalid_label_steps"] == 0,
        "small_line_loading_formula_verified": bool(small.get("line_loading_formula", {}).get("pass", False)),
        "high_ev_line_loading_formula_verified": bool(high_ev.get("line_loading_formula", {}).get("pass", False)),
        "small_critical_elements_attributed": bool(small.get("critical_element_attribution", {}).get("pass", False)),
        "high_ev_stress_violations_labelled_non_production": bool(high_ev.get("checks", {}).get("stress_violations_labelled_non_production", False)),
        "base_no_ev_pure_small": bool(small.get("base_no_ev_purity", {}).get("pass", False)),
        "base_no_ev_pure_high_ev": bool(high_ev.get("public_ev_ordering", {}).get("base_no_ev_zero", False)),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _diversity(phase4: dict[str, Any], topology: dict[str, Any], small: dict[str, Any], high_ev: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "multiple_secondary_areas": phase4["combined_secondary_area_count"] >= 10,
        "multiple_candidate_types": phase4["combined_candidate_type_count"] >= 5,
        "multiple_ev_levels": {"base_no_ev", "current_known_ev", "public_ev_pressure_low", "public_ev_pressure_medium"}.issubset(set(phase4["combined_scenario_families"])),
        "high_ev_stress_present": "public_ev_pressure_high" in set(phase4["combined_scenario_families"]),
        "multiple_constraint_types": len(set(phase4["combined_overall_tiers"])) >= 2,
        "public_ev_profiles_diverse": bool(small.get("public_ev_activity_and_diversity", {}).get("pass", False)),
    }
    return {
        "pass_for_smoke": all(checks.values()),
        "pass_for_training": all(checks.values()) and phase4["combined_secondary_area_count"] >= 50,
        "checks": checks,
        "secondary_area_count": phase4["combined_secondary_area_count"],
        "candidate_type_count": phase4["combined_candidate_type_count"],
        "scenario_families": phase4["combined_scenario_families"],
        "overall_tiers": phase4["combined_overall_tiers"],
    }


def _validation_gate(validation: dict[str, Any], validation_phase4: dict[str, Any], topology: dict[str, Any]) -> dict[str, Any]:
    external = validation_phase4.get("validation_comparisons", {}).get("available_external_reference_status", {})
    checks = {
        "validation_verdict_at_least_pilot": validation.get("verdict") in {"PILOT_VALIDATION_READY", "SMALL_LABEL_BANK_VALIDATION_READY", "FULL_LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"},
        "ukpn_validation_progress": external.get("ukpn_lv_dnoa") == "found",
        "six_uk_lv_found_but_not_ingested": external.get("six_uk_lv_models") == "found",
        "cigre_lv_missing": external.get("cigre_lv_benchmark") == "missing",
        "ukgds_found_but_not_ingested": external.get("ukgds") == "found",
        "topology_caveats_documented": True,
    }
    return {
        "verdict": validation.get("verdict"),
        "pass_for_smoke": checks["validation_verdict_at_least_pilot"],
        "pass_for_internal_experiment": validation.get("verdict") in {"SMALL_LABEL_BANK_VALIDATION_READY", "FULL_LABEL_BANK_VALIDATION_READY", "GNN_VALIDATION_READY"},
        "pass_for_serious_training": validation.get("verdict") == "GNN_VALIDATION_READY",
        "checks": checks,
        "external_reference_status": external,
        "blocking_items_for_higher_readiness": validation.get("blocking_items_for_higher_readiness", []),
    }


def _dashboard_gate(dashboard: dict[str, Any]) -> dict[str, Any]:
    checks = {item["name"]: bool(item["passed"]) for item in dashboard.get("checks", [])}
    return {
        "verdict": dashboard.get("verdict"),
        "pass": dashboard.get("verdict") == "DASHBOARD_READY_FOR_INTERNAL_REVIEW" and all(checks.values()),
        "checks": {
            "local_global_scope_fixed": checks.get("selected_local_and_global_headroom_are_separate", False),
            "missing_zero_fixed": checks.get("missing_selected_asset_data_not_zero_filled", False),
            "topology_scenario_identifiers_preserved": checks.get("metadata_preserved", False),
            "qa_pass_only": checks.get("qa_pass_only", False),
            "screening_caveat_visible": checks.get("screening_label_caveat_visible", False),
        },
    }


def _physics_gate(dashboard: dict[str, Any], validation_phase4: dict[str, Any], small_readiness: dict[str, Any], high_ev: dict[str, Any]) -> dict[str, Any]:
    caveat_text = " ".join(
        [
            " ".join(dashboard.get("caveats", [])),
            " ".join(validation_phase4.get("limitations", [])),
            " ".join(small_readiness.get("caveats", [])),
            " ".join(high_ev.get("caveats", [])),
        ]
    ).lower()
    checks = {
        "balanced_ac_limitation_explicit": "balanced" in caveat_text,
        "unbalanced_3ph_not_validated": "unbalanced" in caveat_text,
        "harmonics_limitation": "harmonic" in caveat_text,
        "transformer_ageing_limitation": "ageing" in caveat_text or "aging" in caveat_text,
        "protection_n1_limitation": "protection" in caveat_text and ("n-1" in caveat_text or "n1" in caveat_text),
    }
    return {
        "pass_for_documented_smoke": all(checks.values()),
        "pass_for_training": False,
        "checks": checks,
        "training_blocker": "Operational physics caveats remain explicit and unresolved for serious GNN targets.",
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(_clean(k)): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _markdown(gate: dict[str, Any]) -> str:
    lines = [
        "# Final GNN Readiness Gate",
        "",
        f"- Verdict: `{gate['verdict']}`",
        f"- Training allowed: `{gate['training_allowed']}`",
        f"- Serious training allowed: `{gate['serious_training_allowed']}`",
        f"- Smoke only allowed: `{gate['smoke_only_allowed']}`",
        "",
        "## Label Volume",
        "",
        f"- Clean labels total: {gate['label_volume']['clean_label_steps_total']}",
        f"- Production clean labels: {gate['label_volume']['production_clean_label_steps']}",
        f"- Stress clean labels: {gate['label_volume']['stress_clean_label_steps']}",
        f"- Topology candidates: {gate['label_volume']['topology_candidate_count_total']}",
        f"- Secondary areas: {gate['label_volume']['secondary_area_count_total']}",
        f"- Scenario families: {gate['label_volume']['scenario_family_count_total']}",
        "",
        "## Gates",
        "",
        f"- Label validity: `{gate['label_validity']['pass']}`",
        f"- Diversity smoke gate: `{gate['diversity']['pass_for_smoke']}`",
        f"- Diversity training gate: `{gate['diversity']['pass_for_training']}`",
        f"- Validation verdict: `{gate['validation']['verdict']}`",
        f"- Dashboard verdict: `{gate['dashboard_semantics']['verdict']}`",
        f"- Physics caveats training gate: `{gate['physics_caveats']['pass_for_training']}`",
        "",
        "## Blockers",
        "",
    ]
    for blocker in gate["blockers"]:
        lines.append(f"- {blocker}")
    lines.extend(["", "## Allowed Scope", ""])
    for item in gate["allowed_scope"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Required Before Internal Experiment", ""])
    for item in gate["required_before_internal_experiment"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Required Before Serious Training", ""])
    for item in gate["required_before_serious_training"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
