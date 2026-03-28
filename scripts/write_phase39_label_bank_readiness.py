from __future__ import annotations

import json
from pathlib import Path
from typing import Any


LABEL_BANK_ROOT = Path("implementation_root/label_bank")
AUDIT_JSON = LABEL_BANK_ROOT / "phase39_small_label_bank_audit.json"
GATE_JSON = LABEL_BANK_ROOT / "phase39_small_expansion_topology_gate.json"
READINESS_JSON = LABEL_BANK_ROOT / "phase39_label_bank_readiness.json"
READINESS_MD = LABEL_BANK_ROOT / "phase39_label_bank_readiness.md"


def main() -> None:
    LABEL_BANK_ROOT.mkdir(parents=True, exist_ok=True)
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    gate = json.loads(GATE_JSON.read_text(encoding="utf-8"))

    audit_ok = audit.get("verdict") in {"SMALL_LABEL_BANK_PASS", "SMALL_LABEL_BANK_PASS_WITH_CAVEATS"}
    topology_ok = gate.get("verdict") == "TOPOLOGY_GATE_PASS"
    small_allowed = bool(audit_ok and topology_ok and not audit.get("hard_failures"))

    readiness = {
        "artifact": "phase39_label_bank_readiness",
        "phase3_9_snapshot_id": gate.get("phase3_9_snapshot_id"),
        "phase4_snapshot_id": audit.get("phase4_snapshot_id"),
        "verdict": "SMALL_LABEL_BANK_ALLOWED" if small_allowed else "LABEL_BANK_BLOCKED",
        "small_label_bank_verdict": "SMALL_LABEL_BANK_ALLOWED" if small_allowed else "LABEL_BANK_BLOCKED",
        "full_label_bank_verdict": "FULL_LABEL_BANK_BLOCKED",
        "gnn_verdict": "GNN_BLOCKED",
        "dashboard_verdict": "DASHBOARD_INTERNAL_REVIEW_ONLY",
        "topology_gate_verdict": gate.get("verdict"),
        "phase4_audit_verdict": audit.get("verdict"),
        "selected_secondary_area_count": gate.get("selected_area_count"),
        "qa_pass_candidate_count": gate.get("qa_pass_candidate_count"),
        "public_ev_bearing_qa_pass_candidate_count": gate.get("public_ev_bearing_qa_pass_candidate_count"),
        "used_topology_candidate_count": audit.get("used_topology_candidate_count"),
        "used_secondary_area_count": audit.get("used_secondary_area_count"),
        "scenario_count": audit.get("scenario_count"),
        "clean_label_steps": audit.get("clean_label_steps"),
        "invalid_label_steps": audit.get("invalid_label_steps"),
        "nonconverged_label_steps": audit.get("nonconverged_label_steps"),
        "violating_scenarios": audit.get("violating_scenarios"),
        "violating_solver_steps": audit.get("violating_solver_steps"),
        "active_public_ev_rows": audit.get("public_ev_activity_and_diversity", {}).get("active_public_ev_rows"),
        "active_public_ev_station_count": audit.get("public_ev_activity_and_diversity", {}).get("active_station_count"),
        "public_ev_profile_diversity_pass": audit.get("public_ev_activity_and_diversity", {}).get("pass"),
        "base_no_ev_purity_pass": audit.get("base_no_ev_purity", {}).get("pass"),
        "public_ev_ordering_pass": audit.get("scenario_ordering", {}).get("pass"),
        "allowed_phase4_families": gate.get("allowed_phase4_families"),
        "public_ev_pressure_high_allowed": gate.get("allow_public_ev_pressure_high"),
        "small_label_bank_allowed_conditions": [
            "Only qa_pass=True Phase 3.9 candidates were consumed.",
            "base_no_ev remains EV-clean.",
            "public_ev_pressure_low is positive and public_ev_pressure_medium exceeds low.",
            "Nonconverged labels are absent or would be marked invalid/excluded.",
            "Line loading formula and critical element attribution passed audit.",
            "topology_candidate_id, candidate_type, secondary_area_id, and scenario_family are preserved in label outputs.",
        ],
        "full_label_bank_blockers": [
            "This run covers a capped 20-candidate / 13-secondary-area Phase 4 slice, not London-wide topology diversity.",
            "High public-EV pressure remains excluded because selected high-EV topology has no QA-passing candidate.",
            "External validation remains pilot-level; full UKPN/Six UK LV/CIGRE/UKGDS validation is not complete.",
            "Central dense / meshed LV areas are represented only as limited caveated RNM-lite radial approximations.",
            "Unbalanced 3ph, harmonics, transformer ageing, protection, fault level, and N-1 limitations remain gated.",
        ],
        "gnn_blockers": [
            "The label set is still a small gated expansion, not a serious label bank.",
            "Topology diversity and high-public-EV stress coverage are insufficient for robust training.",
            "External validation is incomplete.",
            "Operational approval dimensions remain caveated and out of scope for regression labels.",
        ],
        "caveats": audit.get("caveats", []),
    }

    READINESS_JSON.write_text(json.dumps(readiness, indent=2, allow_nan=False), encoding="utf-8")
    READINESS_MD.write_text(_markdown(readiness), encoding="utf-8")
    print(json.dumps({
        "verdict": readiness["verdict"],
        "full_label_bank_verdict": readiness["full_label_bank_verdict"],
        "gnn_verdict": readiness["gnn_verdict"],
        "clean_label_steps": readiness["clean_label_steps"],
        "invalid_label_steps": readiness["invalid_label_steps"],
    }, indent=2))


def _markdown(readiness: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Label-Bank Readiness",
        "",
        f"- Verdict: `{readiness['verdict']}`",
        f"- Full label bank: `{readiness['full_label_bank_verdict']}`",
        f"- GNN: `{readiness['gnn_verdict']}`",
        f"- Phase 3.9 snapshot: `{readiness['phase3_9_snapshot_id']}`",
        f"- Phase 4 snapshot: `{readiness['phase4_snapshot_id']}`",
        f"- QA-pass topology candidates: {readiness['qa_pass_candidate_count']}",
        f"- Public-EV-bearing QA-pass candidates: {readiness['public_ev_bearing_qa_pass_candidate_count']}",
        f"- Used topology candidates: {readiness['used_topology_candidate_count']}",
        f"- Used secondary areas: {readiness['used_secondary_area_count']}",
        f"- Scenarios: {readiness['scenario_count']}",
        f"- Clean label steps: {readiness['clean_label_steps']}",
        f"- Invalid/nonconverged label steps: {readiness['invalid_label_steps']}",
        f"- Violating scenarios: {readiness['violating_scenarios']}",
        f"- Violating solver steps: {readiness['violating_solver_steps']}",
        f"- Active public-EV rows: {readiness['active_public_ev_rows']}",
        f"- Active public-EV stations: {readiness['active_public_ev_station_count']}",
        f"- Public-EV high pressure allowed: {readiness['public_ev_pressure_high_allowed']}",
        "",
        "## Allowed Scope",
        "",
    ]
    for item in readiness["small_label_bank_allowed_conditions"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Full Label-Bank Blockers", ""])
    for item in readiness["full_label_bank_blockers"]:
        lines.append(f"- {item}")
    lines.extend(["", "## GNN Blockers", ""])
    for item in readiness["gnn_blockers"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Caveats", ""])
    for item in readiness["caveats"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
