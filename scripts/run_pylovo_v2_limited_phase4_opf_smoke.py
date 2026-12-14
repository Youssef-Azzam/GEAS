"""Run the constrained PyLoVo v2 dashboard, Phase 4, and OPF smoke workflow.

This runner consumes only the already-classified PyLoVo corrected v2 pilot.
It intentionally does not run full London, broad Phase 4, 100-area scaling, or
GNN training.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import pandapower as pp
except Exception as exc:  # pragma: no cover - surfaced at runtime.
    pp = None
    PANDAPOWER_IMPORT_ERROR = repr(exc)
else:
    PANDAPOWER_IMPORT_ERROR = ""


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
V2_SNAPSHOT_ID = "phase39_pylovo_backed_pilot_020_corrected_assignment_v2"
V2_ROOT = PHASE39_ROOT / f"snapshot={V2_SNAPSHOT_ID}"
NET_ROOT = V2_ROOT / "pandapower_nets"

CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v2_violation_classification.json"
READINESS_DECISION_JSON = PHASE39_ROOT / "pylovo_v2_phase4_opf_readiness_decision.json"
FINAL_REPORT_MD = PHASE39_ROOT / "pylovo_v2_violation_vs_artifact_final_report.md"
CONNECTOR_AUDIT_JSON = PHASE39_ROOT / "pylovo_v2_connector_artifact_audit.json"
SERVICE_AUDIT_JSON = PHASE39_ROOT / "pylovo_v2_service_artifact_audit.json"
TOPOLOGY_QA_JSON = PHASE39_ROOT / "corrected_v2_topology_qa_report.json"
BASE_PF_REPORT_JSON = PHASE39_ROOT / "corrected_v2_base_powerflow_report.json"
BASE_PF_RESULTS = PHASE39_ROOT / "corrected_v2_base_powerflow_results.parquet"

SELECTION_JSON = PHASE39_ROOT / "pylovo_v2_valid_case_selection.json"
SELECTION_MD = PHASE39_ROOT / "pylovo_v2_valid_case_selection.md"
SELECTION_PARQUET = PHASE39_ROOT / "pylovo_v2_valid_case_selection.parquet"

DASHBOARD_ROOT = IMPLEMENTATION_ROOT / "dashboard" / "phase39_pylovo_v2_comparison"
DASHBOARD_TOPOLOGY_LAYERS = DASHBOARD_ROOT / "topology_layers"
DASHBOARD_SCENARIO_LAYERS = DASHBOARD_ROOT / "scenario_layers"

PHASE4_SNAPSHOT_ID = "phase4_pylovo_v2_limited_valid_cases_001"
PHASE4_SCENARIO_ROOT = IMPLEMENTATION_ROOT / "scenario_factory" / f"snapshot={PHASE4_SNAPSHOT_ID}"
PHASE4_SOLVER_ROOT = IMPLEMENTATION_ROOT / "solver" / f"snapshot={PHASE4_SNAPSHOT_ID}"
PHASE4_REPORT_ROOT = IMPLEMENTATION_ROOT / "reports" / f"snapshot={PHASE4_SNAPSHOT_ID}"
PHASE4_DOC_ROOT = IMPLEMENTATION_ROOT / "docs" / f"snapshot={PHASE4_SNAPSHOT_ID}"
PHASE4_AUDIT_JSON = PHASE4_SOLVER_ROOT / "phase4_limited_valid_case_audit.json"
PHASE4_AUDIT_MD = PHASE4_SOLVER_ROOT / "phase4_limited_valid_case_audit.md"

OPF_CONTROL_VARIABLES = IMPLEMENTATION_ROOT / "opf" / "phase39_pylovo_v2_opf_control_variables.parquet"
OPF_SNAPSHOT_ID = "opf_pylovo_v2_smoke_001"
OPF_ROOT = IMPLEMENTATION_ROOT / "opf" / f"snapshot={OPF_SNAPSHOT_ID}"

FINAL_STATUS_JSON = PHASE39_ROOT / "pylovo_v2_limited_phase4_opf_final_status.json"
FINAL_STATUS_MD = PHASE39_ROOT / "pylovo_v2_limited_phase4_opf_final_status.md"

AREA_RE = re.compile(r"(LPN-S\d+)")
V_MIN_THRESHOLD = 0.94
V_MAX_THRESHOLD = 1.10
LINE_LOADING_THRESHOLD = 100.0
TRAFO_LOADING_THRESHOLD = 100.0
TIME_GRID_START = datetime(2026, 1, 15, tzinfo=timezone.utc)
HORIZON_STEPS = 48
STEP_HOURS = 0.5

SCENARIO_FAMILIES: dict[str, dict[str, Any]] = {
    "base_no_ev": {
        "baseline_multiplier": 0.78,
        "public_ev_multiplier": 0.0,
        "scenario_class": "base_no_ev",
    },
    "current_known_ev": {
        "baseline_multiplier": 1.0,
        "public_ev_multiplier": 1.0,
        "scenario_class": "current_known_ev",
    },
    "public_ev_pressure_low": {
        "baseline_multiplier": 0.90,
        "public_ev_multiplier": 1.25,
        "scenario_class": "public_ev_pressure_low",
    },
    "public_ev_pressure_medium": {
        "baseline_multiplier": 1.0,
        "public_ev_multiplier": 1.75,
        "scenario_class": "public_ev_pressure_medium",
    },
}


def main() -> None:
    if pp is None:
        raise RuntimeError(f"pandapower is required for the constrained smoke workflow: {PANDAPOWER_IMPORT_ERROR}")

    create_dirs()
    inputs = load_inputs()
    selection_df, selection_report = build_valid_case_selection(inputs)
    write_selection(selection_df, selection_report)

    dashboard_report = build_dashboard_comparison(inputs, selection_df)
    phase4_tables, phase4_audit = run_limited_phase4(selection_df)
    opf_report = run_opf_smoke(selection_df)
    update_dashboard_scenario_layers(phase4_tables, opf_report)
    final_status = build_final_status(selection_report, dashboard_report, phase4_audit, opf_report)

    write_json(FINAL_STATUS_JSON, final_status)
    write_text(FINAL_STATUS_MD, render_final_status_md(final_status))

    print(
        json.dumps(
            {
                "artifact": "pylovo_v2_limited_phase4_opf_smoke",
                "phase4_usable_cases": selection_report["summary"]["phase4_usable_count"],
                "opf_smoke_ready_cases": selection_report["summary"]["opf_smoke_ready_count"],
                "phase4_verdict": phase4_audit["verdict"],
                "opf_verdict": opf_report["audit"]["verdict"],
                "final_status_verdict": final_status["overall_status"],
            },
            indent=2,
        )
    )


def create_dirs() -> None:
    for path in [
        DASHBOARD_ROOT,
        DASHBOARD_TOPOLOGY_LAYERS,
        DASHBOARD_SCENARIO_LAYERS,
        PHASE4_SCENARIO_ROOT,
        PHASE4_SOLVER_ROOT,
        PHASE4_REPORT_ROOT,
        PHASE4_DOC_ROOT,
        OPF_ROOT,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def load_inputs() -> dict[str, Any]:
    return {
        "classification": read_json(CLASSIFICATION_JSON),
        "readiness_decision": read_json(READINESS_DECISION_JSON),
        "final_report_md": FINAL_REPORT_MD.read_text(encoding="utf-8"),
        "connector_audit": read_json(CONNECTOR_AUDIT_JSON),
        "service_audit": read_json(SERVICE_AUDIT_JSON),
        "topology_qa": read_json(TOPOLOGY_QA_JSON),
        "base_pf_report": read_json(BASE_PF_REPORT_JSON),
        "base_pf_results": pd.read_parquet(BASE_PF_RESULTS),
        "candidates": pd.read_parquet(V2_ROOT / "topology_candidates.parquet"),
        "nodes": pd.read_parquet(V2_ROOT / "electrical_nodes.parquet"),
        "edges": pd.read_parquet(V2_ROOT / "electrical_edges.parquet"),
        "demand": pd.read_parquet(V2_ROOT / "pylovo_backed_demand_evidence.parquet"),
        "unrepresented": pd.read_parquet(V2_ROOT / "corrected_unrepresented_demand_points.parquet"),
        "area_polygons": read_area_polygons(),
    }


def build_valid_case_selection(inputs: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    classification = pd.DataFrame(inputs["classification"]["records"])
    base_pf = inputs["base_pf_results"].copy()
    base_pf["area_functional_location"] = base_pf["secondary_area_id"].map(extract_area_id)

    rows: list[dict[str, Any]] = []
    for row in classification.to_dict("records"):
        primary = str(row["primary_class"])
        is_normal = primary == "valid_normal_base_case"
        is_violation = primary == "valid_violation_case" and not bool(row.get("modelling_artifact_needs_repair")) and not bool(row.get("no_represented_load_review_only"))
        is_opf = bool(row.get("valid_for_OPF_mitigation"))
        is_dashboard_review = bool(row.get("modelling_artifact_needs_repair")) or bool(row.get("no_represented_load_review_only"))
        phase4_usable = is_normal or is_violation
        groups: list[str] = []
        if is_normal:
            groups.append("phase4_valid_normal")
        if is_violation:
            groups.append("phase4_valid_violation")
        if is_opf:
            groups.append("opf_smoke_ready")
        if is_dashboard_review:
            groups.append("dashboard_only_review")
        selection_group = (
            "phase4_valid_normal"
            if is_normal
            else "phase4_valid_violation"
            if is_violation
            else "dashboard_only_review"
        )
        dashboard_class = (
            "opf_smoke_ready"
            if is_opf
            else "valid_violation"
            if is_violation
            else "valid_normal"
            if is_normal
            else "modelling_artifact"
            if bool(row.get("modelling_artifact_needs_repair"))
            else "no_load_review_only"
        )
        rows.append(
            {
                **row,
                "selection_group": selection_group,
                "selection_groups": groups,
                "selection_groups_json": json.dumps(groups),
                "phase4_valid_normal": is_normal,
                "phase4_valid_violation": is_violation,
                "phase4_usable": phase4_usable,
                "opf_smoke_ready": is_opf,
                "dashboard_only_review": is_dashboard_review,
                "dashboard_class": dashboard_class,
                "selection_caveat": (
                    "Representative PyLoVo-backed topology, not hidden UKPN LV cable truth."
                ),
            }
        )
    selection = pd.DataFrame(rows).sort_values("area_functional_location").reset_index(drop=True)
    summary = {
        "candidate_count": int(len(selection)),
        "phase4_usable_count": int(selection["phase4_usable"].sum()),
        "phase4_valid_normal_count": int(selection["phase4_valid_normal"].sum()),
        "phase4_valid_violation_count": int(selection["phase4_valid_violation"].sum()),
        "opf_smoke_ready_count": int(selection["opf_smoke_ready"].sum()),
        "dashboard_only_review_count": int(selection["dashboard_only_review"].sum()),
        "modelling_artifact_in_phase4_selection_count": int(
            (selection["phase4_usable"] & selection["modelling_artifact_needs_repair"]).sum()
        ),
        "no_load_in_phase4_selection_count": int(
            (selection["phase4_usable"] & selection["no_represented_load_review_only"]).sum()
        ),
        "all_20_visible_for_dashboard": bool(len(selection) == 20),
    }
    acceptance = {
        "exactly_8_phase4_usable_cases": summary["phase4_usable_count"] == 8,
        "exactly_3_opf_smoke_ready_cases": summary["opf_smoke_ready_count"] == 3,
        "no_modelling_artifact_in_phase4_selection": summary["modelling_artifact_in_phase4_selection_count"] == 0,
        "no_no_load_in_phase4_selection": summary["no_load_in_phase4_selection_count"] == 0,
        "all_20_cases_visible": summary["all_20_visible_for_dashboard"],
    }
    if not all(acceptance.values()):
        raise AssertionError(f"Valid-case selection acceptance failed: {acceptance}")

    report = {
        "artifact": "pylovo_v2_valid_case_selection",
        "snapshot_id": V2_SNAPSHOT_ID,
        "generated_at_utc": now_utc(),
        "summary": summary,
        "acceptance": acceptance,
        "selection_groups": {
            "phase4_valid_normal": sorted(selection.loc[selection["phase4_valid_normal"], "area_functional_location"].tolist()),
            "phase4_valid_violation": sorted(selection.loc[selection["phase4_valid_violation"], "area_functional_location"].tolist()),
            "opf_smoke_ready": sorted(selection.loc[selection["opf_smoke_ready"], "area_functional_location"].tolist()),
            "dashboard_only_review": sorted(selection.loc[selection["dashboard_only_review"], "area_functional_location"].tolist()),
        },
        "source_files": [
            rel(CLASSIFICATION_JSON),
            rel(READINESS_DECISION_JSON),
            rel(FINAL_REPORT_MD),
            rel(CONNECTOR_AUDIT_JSON),
            rel(SERVICE_AUDIT_JSON),
            rel(TOPOLOGY_QA_JSON),
            rel(BASE_PF_REPORT_JSON),
        ],
        "records": records(selection),
    }
    return selection, report


def write_selection(selection: pd.DataFrame, report: dict[str, Any]) -> None:
    write_dataframe(selection, SELECTION_PARQUET)
    write_json(SELECTION_JSON, report)
    write_text(SELECTION_MD, render_selection_md(report))


def build_dashboard_comparison(inputs: dict[str, Any], selection: pd.DataFrame) -> dict[str, Any]:
    nodes = attach_selection(inputs["nodes"], selection)
    edges = attach_selection(inputs["edges"], selection)
    demand = attach_selection(inputs["demand"], selection)
    unrepresented = attach_selection(inputs["unrepresented"], selection)
    polygons = attach_selection(inputs["area_polygons"], selection)

    area_index = build_area_index(selection)
    candidate_index = build_candidate_index(selection)
    write_dataframe(area_index, DASHBOARD_ROOT / "area_index.parquet")
    write_dataframe(candidate_index, DASHBOARD_ROOT / "candidate_index.parquet")

    write_dataframe(polygons, DASHBOARD_TOPOLOGY_LAYERS / "ukpn_secondary_feeding_area_polygons.parquet")
    write_dataframe(
        nodes[nodes["bus_role"].astype(str).isin(["mv_anchor", "lv_transformer_bus"])],
        DASHBOARD_TOPOLOGY_LAYERS / "transformer_substation_points.parquet",
    )
    write_dataframe(
        edges[edges["source_class"].astype(str).eq("pylovo_backed_road_graph_lv_feeder_or_backbone")],
        DASHBOARD_TOPOLOGY_LAYERS / "pylovo_feeder_backbone_geometry.parquet",
    )
    write_dataframe(
        edges[edges["source_class"].astype(str).eq("pylovo_backed_service_connector_pcc_approximation")],
        DASHBOARD_TOPOLOGY_LAYERS / "service_pcc_approximations.parquet",
    )
    write_dataframe(
        demand[demand["demand_type"].astype(str).eq("public_ev")],
        DASHBOARD_TOPOLOGY_LAYERS / "public_ev_points.parquet",
    )
    write_dataframe(
        demand[~demand["review_required"].fillna(False).astype(bool)],
        DASHBOARD_TOPOLOGY_LAYERS / "represented_production_loads.parquet",
    )
    write_dataframe(
        unrepresented,
        DASHBOARD_TOPOLOGY_LAYERS / "excluded_review_loads.parquet",
    )
    critical = build_critical_element_layer(selection, nodes, edges)
    write_dataframe(critical, DASHBOARD_TOPOLOGY_LAYERS / "critical_elements.parquet")

    readiness_summary = {
        "artifact": "phase39_pylovo_v2_comparison_readiness_summary",
        "snapshot_id": V2_SNAPSHOT_ID,
        "candidate_count": 20,
        "phase4_usable_count": int(selection["phase4_usable"].sum()),
        "opf_smoke_ready_count": int(selection["opf_smoke_ready"].sum()),
        "dashboard_only_review_count": int(selection["dashboard_only_review"].sum()),
        "caveat": "Representative PyLoVo-backed topology, not hidden UKPN LV cable truth.",
        "layer_toggles": dashboard_toggles(),
        "class_palette": dashboard_palette(),
    }
    manifest = {
        "artifact": "phase39_pylovo_v2_comparison_manifest",
        "generated_at_utc": now_utc(),
        "snapshot_id": V2_SNAPSHOT_ID,
        "dashboard_root": rel(DASHBOARD_ROOT),
        "candidate_count": 20,
        "layers": {
            "area_index": "area_index.parquet",
            "candidate_index": "candidate_index.parquet",
            "topology_layers": sorted(path.name for path in DASHBOARD_TOPOLOGY_LAYERS.glob("*.parquet")),
            "scenario_layers": sorted(path.name for path in DASHBOARD_SCENARIO_LAYERS.glob("*.parquet")),
        },
        "layer_toggles": dashboard_toggles(),
        "caveat": readiness_summary["caveat"],
    }
    report = {
        "artifact": "phase39_pylovo_v2_comparison_dashboard_readiness",
        "generated_at_utc": now_utc(),
        "summary": readiness_summary,
        "acceptance": {
            "all_20_candidates_present": int(len(candidate_index)) == 20,
            "phase4_usable_count_is_8": int(candidate_index["phase4_usable"].sum()) == 8,
            "opf_smoke_ready_count_is_3": int(candidate_index["opf_smoke_ready"].sum()) == 3,
            "no_load_visible_but_unusable": bool(
                (candidate_index["no_represented_load_review_only"].sum() == 9)
                and not candidate_index.loc[candidate_index["no_represented_load_review_only"], "phase4_usable"].any()
            ),
            "caveat_present": True,
        },
        "dashboard_files": {
            "manifest": rel(DASHBOARD_ROOT / "manifest.json"),
            "area_index": rel(DASHBOARD_ROOT / "area_index.parquet"),
            "candidate_index": rel(DASHBOARD_ROOT / "candidate_index.parquet"),
            "topology_layers": rel(DASHBOARD_TOPOLOGY_LAYERS),
            "scenario_layers": rel(DASHBOARD_SCENARIO_LAYERS),
        },
    }
    write_json(DASHBOARD_ROOT / "manifest.json", manifest)
    write_json(DASHBOARD_ROOT / "readiness_summary.json", readiness_summary)
    write_json(DASHBOARD_ROOT / "dashboard_readiness_report.json", report)
    write_text(DASHBOARD_ROOT / "dashboard_readiness_report.md", render_dashboard_readiness_md(report))
    return report


def run_limited_phase4(selection: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    selected = selection[selection["phase4_usable"].astype(bool)].copy().reset_index(drop=True)
    time_grid = build_time_grid(PHASE4_SNAPSHOT_ID)
    public_profile = build_public_ev_profile(PHASE4_SNAPSHOT_ID, time_grid)

    scenario_rows: list[dict[str, Any]] = []
    injection_rows: list[dict[str, Any]] = []
    nodal_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    bus_rows: list[dict[str, Any]] = []
    line_rows: list[dict[str, Any]] = []
    trafo_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []

    scenario_index = 0
    for candidate in selected.to_dict("records"):
        net_path = find_net_json(candidate["area_functional_location"])
        base_net = pp.from_json(str(net_path))
        base_p = pd.to_numeric(base_net.load["p_mw"], errors="coerce").fillna(0.0).to_numpy()
        base_q = pd.to_numeric(base_net.load["q_mvar"], errors="coerce").fillna(0.0).to_numpy()
        is_public_ev = base_net.load["demand_type"].astype(str).eq("public_ev").to_numpy()
        for family, family_config in SCENARIO_FAMILIES.items():
            scenario_index += 1
            scenario_id = make_scenario_id(family, scenario_index, candidate["area_functional_location"])
            scenario = build_scenario_row(scenario_id, scenario_index, family, family_config, candidate)
            scenario_rows.append(scenario)
            net = copy.deepcopy(base_net)
            for _, time_row in time_grid.iterrows():
                step = int(time_row["step"])
                public_shape = float(public_profile.loc[public_profile["step"].eq(step), "public_ev_shape_normalized"].iloc[0])
                base_shape = float(time_row["baseline_shape_normalized"])
                applied_p, applied_q = apply_load_profile(
                    net,
                    base_p,
                    base_q,
                    is_public_ev,
                    baseline_multiplier=float(family_config["baseline_multiplier"]),
                    public_ev_multiplier=float(family_config["public_ev_multiplier"]),
                    baseline_shape=base_shape,
                    public_ev_shape=public_shape,
                )
                injection_rows.append(
                    build_injection_row(
                        scenario,
                        time_row,
                        public_ev_kw=float(applied_p[is_public_ev].sum() * 1000.0),
                        baseline_kw=float(applied_p[~is_public_ev].sum() * 1000.0),
                    )
                )
                nodal_rows.extend(build_nodal_rows(scenario, time_row, net, applied_p, applied_q, is_public_ev))
                result = solve_step(net)
                metrics = step_metrics(net, result, scenario, time_row)
                step_rows.append(metrics)
                convergence_rows.append(build_convergence_row(metrics))
                if result["converged"]:
                    bus_rows.extend(build_bus_rows(scenario, time_row, net, metrics))
                    line_rows.extend(build_line_rows(scenario, time_row, net, metrics))
                    trafo_rows.extend(build_trafo_rows(scenario, time_row, net, metrics))

    scenario_manifest = pd.DataFrame(scenario_rows)
    injection_timeseries = pd.DataFrame(injection_rows)
    nodal_injections = pd.DataFrame(nodal_rows)
    solver_step_results = pd.DataFrame(step_rows)
    solver_bus_step_results = pd.DataFrame(bus_rows)
    solver_line_step_results = pd.DataFrame(line_rows)
    solver_trafo_step_results = pd.DataFrame(trafo_rows)
    convergence_log = pd.DataFrame(convergence_rows)
    scenario_summary = build_scenario_summary(scenario_manifest, solver_step_results)
    repair_actions = build_repair_actions(scenario_summary)
    stress_metrics = build_stress_metrics(scenario_summary)
    source_time_policy = build_source_time_policy(PHASE4_SNAPSHOT_ID)

    scenario_tables = {
        "source_time_policy": source_time_policy,
        "time_grid": time_grid.drop(columns=["baseline_shape_normalized"]),
        "public_ev_behaviour_profile": public_profile.drop(columns=["public_ev_shape_normalized"]),
        "scenario_manifest": scenario_manifest,
        "injection_timeseries": injection_timeseries,
        "nodal_injections": nodal_injections,
    }
    solver_tables = {
        "solver_step_results": solver_step_results,
        "solver_bus_step_results": solver_bus_step_results,
        "solver_line_step_results": solver_line_step_results,
        "solver_trafo_step_results": solver_trafo_step_results,
        "solver_scenario_summary": scenario_summary,
        "repair_actions": repair_actions,
        "stress_metrics": stress_metrics,
        "convergence_log": convergence_log,
    }

    for name, df in scenario_tables.items():
        write_dataframe(df, PHASE4_SCENARIO_ROOT / f"{name}.parquet")
        write_csv(df, PHASE4_SCENARIO_ROOT / f"{name}.csv")
    for name, df in solver_tables.items():
        write_dataframe(df, PHASE4_SOLVER_ROOT / f"{name}.parquet")
        write_csv(df, PHASE4_SOLVER_ROOT / f"{name}.csv")

    phase4_summary = {
        "artifact": "phase4_pylovo_v2_limited_valid_cases_summary",
        "scenario_batch_id": PHASE4_SNAPSHOT_ID,
        "topology_snapshot_id": V2_SNAPSHOT_ID,
        "scenario_count": int(len(scenario_manifest)),
        "timestep_count": int(len(solver_step_results)),
        "candidate_count": int(scenario_manifest["topology_candidate_id"].nunique()),
        "scenario_families": sorted(scenario_manifest["scenario_family"].unique().tolist()),
        "convergence_rate": float(solver_step_results["converged"].mean()) if len(solver_step_results) else 0.0,
        "label_valid_count": int(solver_step_results["label_valid"].sum()),
        "caveat": "Limited Phase 4 smoke on PyLoVo corrected v2 valid cases only.",
    }
    qa_report = build_phase4_qa_report(phase4_summary)
    write_json(PHASE4_REPORT_ROOT / "phase4_summary.json", phase4_summary)
    write_dataframe(qa_report, PHASE4_REPORT_ROOT / "phase4_qa_report.parquet")
    write_csv(qa_report, PHASE4_REPORT_ROOT / "phase4_qa_report.csv")
    write_text(PHASE4_REPORT_ROOT / "phase4_qa_report.md", render_qa_report_md(qa_report, "Limited Phase 4 QA"))
    write_text(PHASE4_DOC_ROOT / "phase4_status_statement.md", render_phase4_status_statement(phase4_summary))
    write_text(PHASE4_DOC_ROOT / "phase4_data_dictionary.md", render_phase4_data_dictionary())

    tables = {**scenario_tables, **solver_tables}
    audit = audit_limited_phase4(tables, selection)
    write_json(PHASE4_AUDIT_JSON, audit)
    write_text(PHASE4_AUDIT_MD, render_phase4_audit_md(audit))
    return tables, audit


def run_opf_smoke(selection: pd.DataFrame) -> dict[str, Any]:
    controls = pd.read_parquet(OPF_CONTROL_VARIABLES)
    opf_cases = selection[selection["opf_smoke_ready"].astype(bool)].copy()
    control_area_ids = set(controls["area_functional_location"].astype(str))
    opf_cases = opf_cases[opf_cases["area_functional_location"].astype(str).isin(control_area_ids)]

    manifest_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []

    for case in opf_cases.to_dict("records"):
        area_id = str(case["area_functional_location"])
        net_path = find_net_json(area_id)
        before_net = pp.from_json(str(net_path))
        after_net = pp.from_json(str(net_path))
        case_controls = controls[controls["area_functional_location"].astype(str).eq(area_id)].copy()
        manifest_rows.append(
            {
                "opf_snapshot_id": OPF_SNAPSHOT_ID,
                "topology_candidate_id": case["topology_candidate_id"],
                "secondary_area_id": case["secondary_area_id"],
                "area_functional_location": area_id,
                "primary_class": case["primary_class"],
                "control_variable_count": int(len(case_controls)),
                "controllable_base_kw": float(pd.to_numeric(case_controls["p_base_kw"], errors="coerce").sum()),
                "method": "public_ev_curtailment_smoke_grid_search",
                "topology_altered": False,
                "smoke_only": True,
                "caveat": "Time-window/energy fields are placeholders; this is not operational OPF.",
            }
        )

        before = solve_step(before_net)
        before_metrics = simple_metrics(before_net, before)
        curtailed_kw = apply_opf_curtailment(after_net, case_controls)
        after = solve_step(after_net)
        after_metrics = simple_metrics(after_net, after)
        if not before["converged"]:
            status = "infeasible_before_control"
        elif not after["converged"]:
            status = "infeasible_after_control"
        elif is_threshold_pass(after_metrics):
            status = "mitigated_to_threshold_pass"
        elif improvement_score(before_metrics, after_metrics) > 0:
            status = "partially_mitigated_smoke_only"
        else:
            status = "feasible_no_material_mitigation"

        result_rows.append(
            {
                "opf_snapshot_id": OPF_SNAPSHOT_ID,
                "topology_candidate_id": case["topology_candidate_id"],
                "secondary_area_id": case["secondary_area_id"],
                "area_functional_location": area_id,
                "primary_class": case["primary_class"],
                "control_variable_count": int(len(case_controls)),
                "controllable_base_kw": float(pd.to_numeric(case_controls["p_base_kw"], errors="coerce").sum()),
                "curtailed_kw": curtailed_kw,
                "before_converged": bool(before["converged"]),
                "after_converged": bool(after["converged"]),
                "before_v_min_pu": before_metrics["v_min_pu"],
                "after_v_min_pu": after_metrics["v_min_pu"],
                "before_line_loading_max_percent": before_metrics["line_loading_max_percent"],
                "after_line_loading_max_percent": after_metrics["line_loading_max_percent"],
                "before_trafo_loading_max_percent": before_metrics["trafo_loading_max_percent"],
                "after_trafo_loading_max_percent": after_metrics["trafo_loading_max_percent"],
                "before_threshold_pass": is_threshold_pass(before_metrics),
                "after_threshold_pass": is_threshold_pass(after_metrics),
                "v_min_improvement_pu": safe_sub(after_metrics["v_min_pu"], before_metrics["v_min_pu"]),
                "line_loading_reduction_percent": safe_sub(
                    before_metrics["line_loading_max_percent"], after_metrics["line_loading_max_percent"]
                ),
                "trafo_loading_reduction_percent": safe_sub(
                    before_metrics["trafo_loading_max_percent"], after_metrics["trafo_loading_max_percent"]
                ),
                "opf_status": status,
                "opf_infeasible": status.startswith("infeasible"),
                "smoke_only": True,
                "topology_altered": False,
                "caveat": "Public-EV load reduction only; placeholder time-window and energy constraints.",
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    results = pd.DataFrame(result_rows)
    write_dataframe(manifest, OPF_ROOT / "opf_manifest.parquet")
    write_dataframe(results, OPF_ROOT / "opf_results.parquet")

    audit = audit_opf_smoke(manifest, results, controls, selection)
    report = {
        "manifest": records(manifest),
        "results": records(results),
        "audit": audit,
    }
    write_json(OPF_ROOT / "opf_audit.json", audit)
    write_text(OPF_ROOT / "opf_audit.md", render_opf_audit_md(audit))
    return report


def update_dashboard_scenario_layers(phase4_tables: dict[str, pd.DataFrame], opf_report: dict[str, Any]) -> None:
    write_dataframe(
        phase4_tables["scenario_manifest"],
        DASHBOARD_SCENARIO_LAYERS / "limited_phase4_scenario_manifest.parquet",
    )
    write_dataframe(
        phase4_tables["solver_scenario_summary"],
        DASHBOARD_SCENARIO_LAYERS / "limited_phase4_scenario_summary.parquet",
    )
    write_dataframe(
        pd.DataFrame(opf_report["results"]),
        DASHBOARD_SCENARIO_LAYERS / "opf_smoke_results.parquet",
    )
    manifest_path = DASHBOARD_ROOT / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        manifest["layers"]["scenario_layers"] = sorted(path.name for path in DASHBOARD_SCENARIO_LAYERS.glob("*.parquet"))
        manifest["phase4_snapshot_id"] = PHASE4_SNAPSHOT_ID
        manifest["opf_snapshot_id"] = OPF_SNAPSHOT_ID
        write_json(manifest_path, manifest)


def build_final_status(
    selection_report: dict[str, Any],
    dashboard_report: dict[str, Any],
    phase4_audit: dict[str, Any],
    opf_report: dict[str, Any],
) -> dict[str, Any]:
    phase4_ok = phase4_audit["verdict"] in {"LIMITED_PHASE4_PASS", "LIMITED_PHASE4_PASS_WITH_CAVEATS"}
    opf_ok = opf_report["audit"]["verdict"] in {"OPF_SMOKE_PASS", "OPF_SMOKE_PASS_WITH_CAVEATS"}
    counts = {
        "normal_valid_cases": selection_report["summary"]["phase4_valid_normal_count"],
        "valid_violation_cases": selection_report["summary"]["phase4_valid_violation_count"],
        "opf_ready_cases": selection_report["summary"]["opf_smoke_ready_count"],
        "artifact_or_no_load_cases": selection_report["summary"]["dashboard_only_review_count"],
    }
    governance = {
        "allow_100_area_scaling": False,
        "allow_broad_phase4": False,
        "gnn_status": "BLOCKED",
        "gnn_remains_blocked": True,
    }
    return {
        "artifact": "pylovo_v2_limited_phase4_opf_final_status",
        "generated_at_utc": now_utc(),
        "snapshot_id": V2_SNAPSHOT_ID,
        "phase4_snapshot_id": PHASE4_SNAPSHOT_ID,
        "opf_snapshot_id": OPF_SNAPSHOT_ID,
        "overall_status": "PYLOVO_V2_LIMITED_PHASE4_OPF_SMOKE_READY_WITH_CAVEATS"
        if phase4_ok and opf_ok
        else "PYLOVO_V2_LIMITED_PHASE4_OPF_SMOKE_BLOCKED",
        "dashboard_comparison_status": "ALLOWED" if all(dashboard_report["acceptance"].values()) else "BLOCKED",
        "limited_phase4_status": phase4_audit["verdict"],
        "opf_smoke_status": opf_report["audit"]["verdict"],
        "normal_valid_cases_count": counts["normal_valid_cases"],
        "valid_violation_cases_count": counts["valid_violation_cases"],
        "opf_ready_cases_count": counts["opf_ready_cases"],
        "artifact_or_no_load_cases_count": counts["artifact_or_no_load_cases"],
        "counts": counts,
        "hundred_area_scaling_allowed": governance["allow_100_area_scaling"],
        "broad_phase4_allowed": governance["allow_broad_phase4"],
        "gnn_remains_blocked": governance["gnn_remains_blocked"],
        "governance": governance,
        "caveats": [
            "Representative PyLoVo-backed topology, not hidden UKPN LV cable truth.",
            "100-area scaling remains blocked until connector artifacts/no-load cases are addressed or isolated.",
            "Broad Phase 4 remains blocked; this run consumed only the 8 frozen valid cases.",
            "OPF smoke uses public-EV curtailment with placeholder time-window/energy constraints.",
            "GNN remains blocked.",
        ],
        "files": {
            "valid_case_selection": rel(SELECTION_JSON),
            "dashboard_manifest": rel(DASHBOARD_ROOT / "manifest.json"),
            "phase4_audit": rel(PHASE4_AUDIT_JSON),
            "opf_audit": rel(OPF_ROOT / "opf_audit.json"),
        },
    }


def build_area_index(selection: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "secondary_area_id",
        "area_functional_location",
        "primary_class",
        "dashboard_class",
        "phase4_usable",
        "opf_smoke_ready",
        "dashboard_only_review",
        "topology_qa_pass",
        "pf_converged",
        "pf_threshold_pass",
        "violation_exists",
        "represented_production_load_count",
        "represented_public_ev_load_count",
        "excluded_review_load_count",
        "critical_element_type",
        "critical_element_id",
        "critical_element_source_class",
        "classification_caveat",
        "selection_caveat",
    ]
    return selection[[col for col in cols if col in selection.columns]].copy()


def build_candidate_index(selection: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "topology_candidate_id",
        "secondary_area_id",
        "area_functional_location",
        "primary_class",
        "dashboard_class",
        "phase4_usable",
        "opf_smoke_ready",
        "dashboard_only_review",
        "phase4_valid_normal",
        "phase4_valid_violation",
        "modelling_artifact_needs_repair",
        "no_represented_load_review_only",
        "valid_for_OPF_mitigation",
        "topology_qa_pass",
        "pf_converged",
        "pf_threshold_pass",
        "violation_exists",
        "represented_production_load_count",
        "represented_public_ev_load_count",
        "excluded_review_load_count",
        "v_min_pu",
        "line_loading_max_percent",
        "trafo_loading_max_percent",
        "critical_element_type",
        "critical_element_id",
        "critical_element_source_class",
        "classification_rationale",
        "classification_caveat",
        "selection_caveat",
    ]
    return selection[[col for col in cols if col in selection.columns]].copy()


def build_critical_element_layer(selection: pd.DataFrame, nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    node_by_id = nodes.set_index("electrical_node_id", drop=False)
    edge_by_id = edges.set_index("electrical_edge_id", drop=False)
    rows: list[dict[str, Any]] = []
    for row in selection.to_dict("records"):
        critical_id = row.get("critical_element_id")
        if not isinstance(critical_id, str) or not critical_id:
            continue
        source: dict[str, Any] | None = None
        geometry = None
        if critical_id in edge_by_id.index:
            source = edge_by_id.loc[critical_id].to_dict()
            geometry = source.get("geometry")
        elif critical_id in node_by_id.index:
            source = node_by_id.loc[critical_id].to_dict()
            geometry = source.get("geometry")
        rows.append(
            {
                "secondary_area_id": row.get("secondary_area_id"),
                "area_functional_location": row.get("area_functional_location"),
                "topology_candidate_id": row.get("topology_candidate_id"),
                "primary_class": row.get("primary_class"),
                "dashboard_class": row.get("dashboard_class"),
                "phase4_usable": row.get("phase4_usable"),
                "opf_smoke_ready": row.get("opf_smoke_ready"),
                "critical_element_type": row.get("critical_element_type"),
                "critical_element_id": critical_id,
                "critical_element_source_class": row.get("critical_element_source_class"),
                "geometry": geometry,
                "caveat": "Critical element is from representative model output, not observed UKPN cable truth.",
            }
        )
    return pd.DataFrame(rows)


def attach_selection(df: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["area_functional_location"] = out["secondary_area_id"].map(extract_area_id)
    enrich_cols = [
        "area_functional_location",
        "primary_class",
        "dashboard_class",
        "phase4_usable",
        "opf_smoke_ready",
        "dashboard_only_review",
        "modelling_artifact_needs_repair",
        "no_represented_load_review_only",
        "selection_caveat",
    ]
    return out.merge(selection[enrich_cols], on="area_functional_location", how="left")


def read_area_polygons() -> pd.DataFrame:
    comparison_path = PHASE39_ROOT / "secondary_area_polygon_comparison_020.parquet"
    if not comparison_path.exists():
        return pd.DataFrame(columns=["secondary_area_id", "area_functional_location", "geometry"])
    comparison = pd.read_parquet(comparison_path)
    source_paths = comparison["current_container_source_path"].dropna().astype(str).unique().tolist()
    frames: list[pd.DataFrame] = []
    for source in source_paths:
        path = REPO_ROOT / source if not Path(source).is_absolute() else Path(source)
        if path.exists():
            frame = pd.read_parquet(path)
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["secondary_area_id", "area_functional_location", "geometry"])
    containers = pd.concat(frames, ignore_index=True)
    area_ids = set(comparison["secondary_area_id"].astype(str))
    containers = containers[containers["secondary_area_id"].astype(str).isin(area_ids)].copy()
    containers["area_functional_location"] = containers["secondary_area_id"].map(extract_area_id)
    if "area_geometry" in containers.columns:
        containers["geometry"] = containers["area_geometry"]
    return containers


def build_time_grid(snapshot_id: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    raw_shape = []
    for step in range(HORIZON_STEPS):
        timestamp = TIME_GRID_START + timedelta(minutes=30 * step)
        hour = timestamp.hour + timestamp.minute / 60.0
        raw_shape.append(0.88 + 0.18 * math.sin((hour - 7.0) / 24.0 * 2.0 * math.pi) ** 2)
    mean_shape = sum(raw_shape) / len(raw_shape)
    for step in range(HORIZON_STEPS):
        timestamp = TIME_GRID_START + timedelta(minutes=30 * step)
        rows.append(
            {
                "scenario_batch_id": snapshot_id,
                "step": step,
                "time_utc": timestamp.isoformat(),
                "hour_utc": timestamp.hour,
                "minute_utc": timestamp.minute,
                "slot_30min": step,
                "time_resolution_minutes": 30,
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": STEP_HOURS,
                "day_type": "weekday_smoke",
                "source": "phase39_pylovo_v2_limited_valid_case_smoke",
                "baseline_shape_normalized": raw_shape[step] / mean_shape,
            }
        )
    return pd.DataFrame(rows)


def build_public_ev_profile(snapshot_id: str, time_grid: pd.DataFrame) -> pd.DataFrame:
    raw = []
    for _, row in time_grid.iterrows():
        hour = float(row["hour_utc"]) + float(row["minute_utc"]) / 60.0
        evening = math.exp(-((hour - 18.0) ** 2) / 18.0)
        daytime = 0.6 * math.exp(-((hour - 12.5) ** 2) / 28.0)
        raw.append(0.18 + evening + daytime)
    mean_raw = sum(raw) / len(raw)
    rows: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(time_grid.iterrows()):
        shape = raw[idx] / mean_raw
        rows.append(
            {
                "scenario_batch_id": snapshot_id,
                "step": int(row["step"]),
                "time_utc": row["time_utc"],
                "public_ev_shape": shape,
                "public_ev_shape_normalized": shape,
                "public_ev_energy_shape": shape,
                "public_ev_occupancy_shape": shape,
                "profile_source": "synthetic_public_ev_profile_smoke_v2",
                "dundee_sessions_used": 0,
                "dundee_parts_used": 0,
                "dominant_connector_class": "fallback_smoke",
                "caveat": "Synthetic shape for limited smoke only.",
            }
        )
    return pd.DataFrame(rows)


def build_source_time_policy(snapshot_id: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scenario_batch_id": snapshot_id,
                "source_family": "phase39_pylovo_v2_limited",
                "raw_time_representation": "synthetic_smoke_grid",
                "timezone_status": "utc",
                "native_grain": "30min",
                "target_grain": "30min",
                "aggregation_policy": "none",
                "interpolation_policy": "none",
                "missing_value_policy": "not_applicable",
                "quality_flags": "smoke_only",
            }
        ]
    )


def build_scenario_row(
    scenario_id: str,
    scenario_index: int,
    family: str,
    config: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    return {
        "scenario_batch_id": PHASE4_SNAPSHOT_ID,
        "scenario_id": scenario_id,
        "scenario_index": scenario_index,
        "scenario_family": family,
        "scenario_class": config["scenario_class"],
        "topology_snapshot_id": V2_SNAPSHOT_ID,
        "topology_candidate_id": candidate["topology_candidate_id"],
        "candidate_type": "pylovo_backed_street_routed_corrected_assignment_v2",
        "secondary_area_id": candidate["secondary_area_id"],
        "area_functional_location": candidate["area_functional_location"],
        "primary_class": candidate["primary_class"],
        "phase4_label_class": "violation" if candidate["primary_class"] == "valid_violation_case" else "normal",
        "valid_for_OPF_mitigation": bool(candidate["valid_for_OPF_mitigation"]),
        "phase4_usable": bool(candidate["phase4_usable"]),
        "time_resolution_minutes": 30,
        "native_time_resolution_minutes": 30,
        "solver_time_resolution_minutes": 30,
        "resampling_method": "none_native_configured_grid",
        "step_hours": STEP_HOURS,
        "horizon_steps": HORIZON_STEPS,
        "baseline_multiplier": float(config["baseline_multiplier"]),
        "public_ev_multiplier": float(config["public_ev_multiplier"]),
        "depot_ev_multiplier": 0.0,
        "depot_policy": "none",
        "flexibility_policy": "public_ev_profile_smoke",
        "repair_enabled": False,
        "topology_source": "pylovo_corrected_v2_valid_case_selection",
        "topology_truth_status": "representative_synthetic_lv_topology_not_hidden_ukpn_truth",
        "route_truth_status": "pylovo_backed_road_prior_not_observed_cable",
        "phase4_limitation_caveats": "Representative PyLoVo-backed topology, not hidden UKPN LV cable truth.",
    }


def apply_load_profile(
    net: Any,
    base_p: np.ndarray,
    base_q: np.ndarray,
    is_public_ev: np.ndarray,
    *,
    baseline_multiplier: float,
    public_ev_multiplier: float,
    baseline_shape: float,
    public_ev_shape: float,
) -> tuple[np.ndarray, np.ndarray]:
    multipliers = np.where(
        is_public_ev,
        public_ev_multiplier * public_ev_shape,
        baseline_multiplier * baseline_shape,
    )
    p = base_p * multipliers
    q = base_q * multipliers
    net.load["p_mw"] = p
    net.load["q_mvar"] = q
    return p, q


def solve_step(net: Any) -> dict[str, Any]:
    try:
        pp.runpp(net, init="auto", calculate_voltage_angles=False, numba=False, max_iteration=50)
        return {"converged": bool(net.converged), "warning": ""}
    except Exception as exc:
        return {"converged": False, "warning": f"{type(exc).__name__}:{exc}"}


def step_metrics(net: Any, result: dict[str, Any], scenario: dict[str, Any], time_row: pd.Series) -> dict[str, Any]:
    metrics = simple_metrics(net, result)
    critical = critical_element(net, metrics, result["converged"])
    label_valid = bool(result["converged"])
    label_status = (
        "valid_violation_label"
        if label_valid and scenario["primary_class"] == "valid_violation_case"
        else "valid_normal_label"
        if label_valid
        else "nonconverged_invalid_label"
    )
    return {
        "scenario_batch_id": scenario["scenario_batch_id"],
        "scenario_id": scenario["scenario_id"],
        "topology_candidate_id": scenario["topology_candidate_id"],
        "candidate_type": scenario["candidate_type"],
        "secondary_area_id": scenario["secondary_area_id"],
        "area_functional_location": scenario["area_functional_location"],
        "primary_class": scenario["primary_class"],
        "phase4_label_class": scenario["phase4_label_class"],
        "scenario_family": scenario["scenario_family"],
        "step": int(time_row["step"]),
        "time_utc": time_row["time_utc"],
        "native_time_resolution_minutes": 30,
        "solver_time_resolution_minutes": 30,
        "resampling_method": "none_native_configured_grid",
        "step_hours": STEP_HOURS,
        "repair_attempt_id": "base",
        "converged": bool(result["converged"]),
        "solver_method": "pandapower_runpp",
        "solver_status": "converged" if result["converged"] else "nonconverged",
        "overall_tier": overall_tier(metrics, result["converged"]),
        "voltage_tier": voltage_tier(metrics),
        "thermal_tier": thermal_tier(metrics),
        "label_status": label_status,
        "label_valid": label_valid,
        "feasibility_class": "screening_feasible" if label_valid else "nonconverged",
        "exclude_from_regression_targets": not label_valid,
        "warning": result["warning"],
        **metrics,
        **critical,
    }


def simple_metrics(net: Any, result: dict[str, Any]) -> dict[str, Any]:
    if not result["converged"]:
        return {
            "v_min_pu": None,
            "v_max_pu": None,
            "line_loading_max_percent": None,
            "trafo_loading_max_percent": None,
            "max_loading_percent": None,
            "stress_score": None,
        }
    v_min = float(pd.to_numeric(net.res_bus["vm_pu"], errors="coerce").min()) if len(net.res_bus) else None
    v_max = float(pd.to_numeric(net.res_bus["vm_pu"], errors="coerce").max()) if len(net.res_bus) else None
    line_max = float(pd.to_numeric(net.res_line.get("loading_percent", pd.Series(dtype=float)), errors="coerce").max()) if len(net.res_line) else 0.0
    trafo_max = float(pd.to_numeric(net.res_trafo.get("loading_percent", pd.Series(dtype=float)), errors="coerce").max()) if len(net.res_trafo) else 0.0
    max_loading = max(line_max, trafo_max)
    stress = max(
        0.0,
        ((V_MIN_THRESHOLD - v_min) / V_MIN_THRESHOLD) if v_min is not None else 0.0,
        ((v_max - V_MAX_THRESHOLD) / V_MAX_THRESHOLD) if v_max is not None else 0.0,
        (line_max / LINE_LOADING_THRESHOLD) - 1.0,
        (trafo_max / TRAFO_LOADING_THRESHOLD) - 1.0,
    )
    return {
        "v_min_pu": v_min,
        "v_max_pu": v_max,
        "line_loading_max_percent": line_max,
        "trafo_loading_max_percent": trafo_max,
        "max_loading_percent": max_loading,
        "stress_score": stress,
    }


def critical_element(net: Any, metrics: dict[str, Any], converged: bool) -> dict[str, Any]:
    if not converged:
        return {
            "critical_element_type": "network",
            "critical_element_id": "",
            "critical_element_source_class": "",
            "critical_element_voltage_layer": "",
            "critical_step": False,
        }
    stresses = {
        "bus": ((V_MIN_THRESHOLD - (metrics["v_min_pu"] or 1.0)) / V_MIN_THRESHOLD),
        "line": ((metrics["line_loading_max_percent"] or 0.0) / LINE_LOADING_THRESHOLD) - 1.0,
        "trafo": ((metrics["trafo_loading_max_percent"] or 0.0) / TRAFO_LOADING_THRESHOLD) - 1.0,
    }
    stresses = {key: max(0.0, value) for key, value in stresses.items()}
    if max(stresses.values()) <= 0:
        return {
            "critical_element_type": "",
            "critical_element_id": "",
            "critical_element_source_class": "",
            "critical_element_voltage_layer": "",
            "critical_step": False,
        }
    kind = max(stresses, key=stresses.get)
    if kind == "bus":
        idx = pd.to_numeric(net.res_bus["vm_pu"], errors="coerce").idxmin()
        bus = net.bus.loc[idx]
        return {
            "critical_element_type": "bus",
            "critical_element_id": bus.get("electrical_node_id", bus.get("name", str(idx))),
            "critical_element_source_class": bus.get("source_class", ""),
            "critical_element_voltage_layer": "lv" if float(bus.get("vn_kv", 0.4)) <= 1.0 else "mv",
            "critical_step": True,
        }
    if kind == "line":
        idx = pd.to_numeric(net.res_line["loading_percent"], errors="coerce").idxmax()
        line = net.line.loc[idx]
        return {
            "critical_element_type": "line",
            "critical_element_id": line.get("electrical_edge_id", line.get("name", str(idx))),
            "critical_element_source_class": line.get("source_class", ""),
            "critical_element_voltage_layer": "lv",
            "critical_step": True,
        }
    idx = pd.to_numeric(net.res_trafo["loading_percent"], errors="coerce").idxmax()
    trafo = net.trafo.loc[idx]
    return {
        "critical_element_type": "trafo",
        "critical_element_id": trafo.get("electrical_edge_id", trafo.get("name", str(idx))),
        "critical_element_source_class": trafo.get("source_class", ""),
        "critical_element_voltage_layer": "mv_lv",
        "critical_step": True,
    }


def build_bus_rows(scenario: dict[str, Any], time_row: pd.Series, net: Any, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for idx, res in net.res_bus.iterrows():
        bus = net.bus.loc[idx]
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario["topology_candidate_id"],
                "candidate_type": scenario["candidate_type"],
                "secondary_area_id": scenario["secondary_area_id"],
                "primary_class": scenario["primary_class"],
                "scenario_family": scenario["scenario_family"],
                "step": int(time_row["step"]),
                "time_utc": time_row["time_utc"],
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": STEP_HOURS,
                "repair_attempt_id": "base",
                "bus_index": int(idx),
                "bus_ref": bus.get("electrical_node_id", bus.get("name", str(idx))),
                "bus_kind": bus.get("bus_role", ""),
                "node_type": bus.get("source_class", ""),
                "nominal_voltage_kv": to_float(bus.get("vn_kv")),
                "vm_pu": to_float(res.get("vm_pu")),
                "va_degree": to_float(res.get("va_degree")),
                "converged": True,
                "label_status": metrics["label_status"],
                "label_valid": metrics["label_valid"],
            }
        )
    return rows


def build_line_rows(scenario: dict[str, Any], time_row: pd.Series, net: Any, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for idx, res in net.res_line.iterrows():
        line = net.line.loc[idx]
        max_i = to_float(line.get("max_i_ka")) or 0.0
        i_from = abs(to_float(res.get("i_from_ka")) or to_float(res.get("i_ka")) or 0.0)
        i_to = abs(to_float(res.get("i_to_ka")) or to_float(res.get("i_ka")) or 0.0)
        i_ka = max(i_from, i_to)
        formula_loading = i_ka / max_i * 100.0 if max_i > 0 else None
        exported_loading = to_float(res.get("loading_percent"))
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario["topology_candidate_id"],
                "candidate_type": scenario["candidate_type"],
                "secondary_area_id": scenario["secondary_area_id"],
                "primary_class": scenario["primary_class"],
                "scenario_family": scenario["scenario_family"],
                "step": int(time_row["step"]),
                "time_utc": time_row["time_utc"],
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": STEP_HOURS,
                "repair_attempt_id": "base",
                "line_index": int(idx),
                "line_ref": line.get("electrical_edge_id", line.get("name", str(idx))),
                "from_synthetic_bus_id": line.get("from_bus"),
                "to_synthetic_bus_id": line.get("to_bus"),
                "cable_role": line.get("element_type", ""),
                "route_length_km": to_float(line.get("length_km")),
                "i_from_ka": i_from,
                "i_to_ka": i_to,
                "i_ka": i_ka,
                "max_i_ka": max_i,
                "p_from_mw": to_float(res.get("p_from_mw")),
                "q_from_mvar": to_float(res.get("q_from_mvar")),
                "p_to_mw": to_float(res.get("p_to_mw")),
                "q_to_mvar": to_float(res.get("q_to_mvar")),
                "loading_percent": exported_loading,
                "pandapower_loading_percent": exported_loading,
                "loading_formula_percent": formula_loading,
                "loading_formula_match": bool(
                    formula_loading is not None
                    and exported_loading is not None
                    and abs(formula_loading - exported_loading) <= 1e-6
                ),
                "critical_element_source_class": line.get("source_class", ""),
                "critical_element_voltage_layer": "lv",
                "label_status": metrics["label_status"],
                "label_valid": metrics["label_valid"],
                "converged": True,
            }
        )
    return rows


def build_trafo_rows(scenario: dict[str, Any], time_row: pd.Series, net: Any, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for idx, res in net.res_trafo.iterrows():
        trafo = net.trafo.loc[idx]
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario["topology_candidate_id"],
                "candidate_type": scenario["candidate_type"],
                "secondary_area_id": scenario["secondary_area_id"],
                "primary_class": scenario["primary_class"],
                "scenario_family": scenario["scenario_family"],
                "step": int(time_row["step"]),
                "time_utc": time_row["time_utc"],
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": STEP_HOURS,
                "repair_attempt_id": "base",
                "trafo_index": int(idx),
                "trafo_ref": trafo.get("electrical_edge_id", trafo.get("name", str(idx))),
                "rated_power_mva": to_float(trafo.get("sn_mva")),
                "loading_percent": to_float(res.get("loading_percent")),
                "p_hv_mw": to_float(res.get("p_hv_mw")),
                "q_hv_mvar": to_float(res.get("q_hv_mvar")),
                "p_lv_mw": to_float(res.get("p_lv_mw")),
                "q_lv_mvar": to_float(res.get("q_lv_mvar")),
                "critical_element_source_class": trafo.get("source_class", ""),
                "critical_element_voltage_layer": "mv_lv",
                "label_status": metrics["label_status"],
                "label_valid": metrics["label_valid"],
                "converged": True,
            }
        )
    return rows


def build_nodal_rows(
    scenario: dict[str, Any],
    time_row: pd.Series,
    net: Any,
    applied_p: np.ndarray,
    applied_q: np.ndarray,
    is_public_ev: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for pos, load in net.load.reset_index().iterrows():
        p_kw = float(applied_p[pos] * 1000.0)
        q_kvar = float(applied_q[pos] * 1000.0)
        component = "public_ev_ambient" if bool(is_public_ev[pos]) else "baseline_load"
        if abs(p_kw) <= 1e-12 and component == "public_ev_ambient":
            continue
        rows.append(
            {
                "scenario_batch_id": scenario["scenario_batch_id"],
                "scenario_id": scenario["scenario_id"],
                "topology_candidate_id": scenario["topology_candidate_id"],
                "candidate_type": scenario["candidate_type"],
                "secondary_area_id": scenario["secondary_area_id"],
                "primary_class": scenario["primary_class"],
                "scenario_family": scenario["scenario_family"],
                "step": int(time_row["step"]),
                "time_utc": time_row["time_utc"],
                "native_time_resolution_minutes": 30,
                "solver_time_resolution_minutes": 30,
                "resampling_method": "none_native_configured_grid",
                "step_hours": STEP_HOURS,
                "demand_point_id": load.get("demand_point_id"),
                "simbench_node_id": load.get("bus"),
                "asset_type": load.get("demand_type"),
                "component": component,
                "p_kw": p_kw,
                "q_kvar": q_kvar,
                "energy_kwh": p_kw * STEP_HOURS,
            }
        )
    return rows


def build_injection_row(scenario: dict[str, Any], time_row: pd.Series, public_ev_kw: float, baseline_kw: float) -> dict[str, Any]:
    total_kw = public_ev_kw + baseline_kw
    return {
        "scenario_batch_id": scenario["scenario_batch_id"],
        "scenario_id": scenario["scenario_id"],
        "topology_candidate_id": scenario["topology_candidate_id"],
        "candidate_type": scenario["candidate_type"],
        "secondary_area_id": scenario["secondary_area_id"],
        "primary_class": scenario["primary_class"],
        "scenario_family": scenario["scenario_family"],
        "step": int(time_row["step"]),
        "time_utc": time_row["time_utc"],
        "native_time_resolution_minutes": 30,
        "solver_time_resolution_minutes": 30,
        "resampling_method": "none_native_configured_grid",
        "baseline_multiplier": scenario["baseline_multiplier"],
        "public_ev_multiplier": scenario["public_ev_multiplier"],
        "depot_background_kw": 0.0,
        "depot_ev_kw": 0.0,
        "public_ev_kw": public_ev_kw,
        "baseline_kw": baseline_kw,
        "total_incremental_kw": total_kw,
        "step_hours": STEP_HOURS,
        "public_ev_energy_kwh": public_ev_kw * STEP_HOURS,
        "baseline_energy_kwh": baseline_kw * STEP_HOURS,
        "total_incremental_energy_kwh": total_kw * STEP_HOURS,
    }
