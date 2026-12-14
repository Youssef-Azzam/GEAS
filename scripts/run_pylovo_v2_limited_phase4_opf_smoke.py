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
