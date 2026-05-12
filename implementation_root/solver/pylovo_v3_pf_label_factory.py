"""PyLoVo v3 AC power-flow label factory.

This module builds physically grounded PF labels for the v3 topology-ready
snapshot using pandapower as the solver. It also renders topology screenshots
and runs visual/electrical plausibility checks before labels are generated.

AC-PF equations solved by pandapower runpp
-----------------------------------------
For bus i:
S_i = P_i + jQ_i

P_i = sum_j |V_i||V_j| (G_ij cos(theta_i - theta_j) + B_ij sin(theta_i - theta_j))

Q_i = sum_j |V_i||V_j| (G_ij sin(theta_i - theta_j) - B_ij cos(theta_i - theta_j))

Do not reimplement Newton-Raphson here. The factory uses pandapower.runpp and
only computes post-solve margins, stress tiers, and label metadata.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandapower as pp


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from implementation_root.surrogate.pf_opf_v2.class_policy import CLASS_POLICY_VERSION, stamp_class_policy

IMPLEMENTATION_ROOT = REPO_ROOT / "implementation_root"
PHASE39_ROOT = IMPLEMENTATION_ROOT / "topology" / "phase3_9"
SOLVER_ROOT = IMPLEMENTATION_ROOT / "solver"
SCENARIO_FACTORY_ROOT = IMPLEMENTATION_ROOT / "scenario_factory"
V3_SNAPSHOT_ID = "phase39_pylovo_v3_topology_ready_020"
V3_CANDIDATE_TYPE = "pylovo_v3_topology_ready"
V3_ROOT = PHASE39_ROOT / f"snapshot={V3_SNAPSHOT_ID}"
OUTPUT_SNAPSHOT_ID = "pylovo_v3_pf_labels_020"
OUTPUT_ROOT = SOLVER_ROOT / f"snapshot={OUTPUT_SNAPSHOT_ID}"
SCREENSHOT_ROOT = OUTPUT_ROOT / "topology_screenshots"

VALID_SELECTION_JSON = PHASE39_ROOT / "pylovo_v3_valid_case_selection.json"
VALID_SELECTION_PARQUET = PHASE39_ROOT / "pylovo_v3_valid_case_selection.parquet"
CLASSIFICATION_JSON = PHASE39_ROOT / "pylovo_v3_violation_classification.json"
BASE_PF_REPORT_JSON = PHASE39_ROOT / "pylovo_v3_base_powerflow_report.json"

LABELS_PARQUET = OUTPUT_ROOT / "labels.parquet"
PER_STEP_PARQUET = OUTPUT_ROOT / "per_step_summary.parquet"
CRITICAL_EVENTS_PARQUET = OUTPUT_ROOT / "critical_events.parquet"
REPORT_JSON = OUTPUT_ROOT / "pf_label_factory_report.json"
REPORT_MD = OUTPUT_ROOT / "pf_label_factory_report.md"
VISUAL_AUDIT_PARQUET = OUTPUT_ROOT / "topology_visual_audit.parquet"

DEFAULT_THRESHOLDS = {
    "V_MIN_PU": 0.94,
    "V_MAX_PU": 1.10,
    "LINE_MAX_LOADING_PU": 1.0,
    "TRAFO_MAX_LOADING_PU": 1.0,
    "TAU_V": 0.02,
    "TAU_LOADING": 0.10,
    "STRESS_EXPONENT_P": 1.0,
    "SIGMA_FAIL": 2.0,
}

SCENARIO_FAMILIES = [
    "base_no_ev",
    "current_known_public_ev",
    "public_ev_low",
    "public_ev_medium",
    "public_ev_high",
    "evening_peak_stress",
    "weak_end_feeder_stress",
]

SCENARIO_CONFIG = {
    "base_no_ev": {"base_multiplier": 0.78, "ev_multiplier": 0.0, "stress_multiplier": 1.0, "far_load_multiplier": 1.0},
    "current_known_public_ev": {"base_multiplier": 1.00, "ev_multiplier": 1.0, "stress_multiplier": 1.0, "far_load_multiplier": 1.0},
    "public_ev_low": {"base_multiplier": 0.95, "ev_multiplier": 0.50, "stress_multiplier": 1.0, "far_load_multiplier": 1.0},
    "public_ev_medium": {"base_multiplier": 1.00, "ev_multiplier": 1.00, "stress_multiplier": 1.0, "far_load_multiplier": 1.0},
    "public_ev_high": {"base_multiplier": 1.05, "ev_multiplier": 1.75, "stress_multiplier": 1.0, "far_load_multiplier": 1.0},
    "evening_peak_stress": {"base_multiplier": 1.18, "ev_multiplier": 1.55, "stress_multiplier": 1.18, "far_load_multiplier": 1.0},
    "weak_end_feeder_stress": {"base_multiplier": 1.10, "ev_multiplier": 1.25, "stress_multiplier": 1.08, "far_load_multiplier": 1.75},
}

BLOCKED_CLASSES = {
    "quarantined_connector_artifact",
    "topology_only_no_load",
    "no_load_review_only",
    "invalid_unusable",
    "infeasible_or_nonconverged",
    "valid_repaired_connector",
}


@dataclass
class StepSolve:
    pf_converged: bool
    error: str
    v_min_pu: float | None
    v_max_pu: float | None
    max_line_loading_percent: float | None
    max_trafo_loading_percent: float | None
    critical: dict[str, Any]
    sigma_t: float


def main() -> None:
    require_inputs()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SCREENSHOT_ROOT.mkdir(parents=True, exist_ok=True)

    thresholds = load_thresholds()
    selection_payload = read_json(VALID_SELECTION_JSON)
    classification_payload = read_json(CLASSIFICATION_JSON)
    selection_payload, flag_patch_records = enforce_selection_safety_flags(selection_payload)
    write_selection_if_changed(selection_payload, flag_patch_records)

    selection = pd.DataFrame(selection_payload["records"])
    classification = pd.DataFrame(classification_payload["records"])
    nodes = pd.read_parquet(V3_ROOT / "electrical_nodes.parquet")
    edges = pd.read_parquet(V3_ROOT / "electrical_edges.parquet")
    candidates = pd.read_parquet(V3_ROOT / "topology_candidates.parquet")
    demands = pd.read_parquet(V3_ROOT / "pylovo_backed_demand_evidence.parquet")

    visual_audit = render_and_audit_topologies(selection, nodes, edges, demands)
    visual_audit.to_parquet(VISUAL_AUDIT_PARQUET, index=False)

    eligible = eligible_cases(selection, visual_audit)
    excluded = excluded_cases(selection, visual_audit)
    profiles = build_time_profiles()

    configure_v3_environment()
    pandapower_builder = importlib.import_module("src.phase3_9.pylovo_to_pandapower")

    labels: list[dict[str, Any]] = []
    per_step_rows: list[dict[str, Any]] = []
    critical_events: list[dict[str, Any]] = []

    for row in eligible.to_dict(orient="records"):
        candidate_id = str(row["topology_candidate_id"])
        secondary_area_id = str(row["secondary_area_id"])
        candidate = first_candidate(candidates, candidate_id)
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(secondary_area_id)].copy()
        base_net, build_issues, load_audit = pandapower_builder.build_net(
            candidate,
            candidate_nodes,
            candidate_edges,
            candidate_demands,
        )
        if build_issues:
            labels.extend(build_issue_labels(row, build_issues, profiles, thresholds))
            continue
        load_meta = build_load_metadata(base_net, candidate_demands)
        for family in scenario_families_for_candidate(candidate_demands):
            label, steps, event = run_scenario(
                base_net=base_net,
                selection_row=row,
                load_meta=load_meta,
                scenario_family=family,
                profiles=profiles,
                thresholds=thresholds,
            )
            labels.append(label)
            per_step_rows.extend(steps)
            critical_events.append(event)

    label_df = stamp_class_policy(pd.DataFrame(labels))
    step_df = stamp_class_policy(pd.DataFrame(per_step_rows))
    critical_df = pd.DataFrame(critical_events)
    label_df.to_parquet(LABELS_PARQUET, index=False)
    step_df.to_parquet(PER_STEP_PARQUET, index=False)
    critical_df.to_parquet(CRITICAL_EVENTS_PARQUET, index=False)

    report = build_report(
        thresholds=thresholds,
        selection=selection,
        eligible=eligible,
        excluded=excluded,
        labels=label_df,
        per_step=step_df,
        critical_events=critical_df,
        visual_audit=visual_audit,
        flag_patch_records=flag_patch_records,
        classification=classification,
    )
    write_json(REPORT_JSON, report)
    REPORT_MD.write_text(render_report_md(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "eligible_case_count": report["summary"]["eligible_case_count"],
                "label_count": report["summary"]["label_count"],
                "class_counts": report["summary"]["primary_class_counts"],
                "output_root": str(OUTPUT_ROOT.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
    )


def require_inputs() -> None:
    required = [
        VALID_SELECTION_JSON,
        VALID_SELECTION_PARQUET,
        CLASSIFICATION_JSON,
        V3_ROOT / "electrical_nodes.parquet",
        V3_ROOT / "electrical_edges.parquet",
        V3_ROOT / "topology_candidates.parquet",
        V3_ROOT / "pylovo_backed_demand_evidence.parquet",
    ]
    missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required PF label factory inputs: " + ", ".join(missing))


def configure_v3_environment() -> None:
    os.environ["PHASE39_PYLOVO_PILOT_ROOT"] = str(V3_ROOT)
    os.environ["PHASE39_PYLOVO_SOURCE_ROOT"] = str(V3_ROOT)
    os.environ["PHASE39_PYLOVO_SNAPSHOT_LABEL"] = V3_SNAPSHOT_ID
    os.environ["PHASE39_PYLOVO_CANDIDATE_TYPE"] = V3_CANDIDATE_TYPE
    os.environ["PHASE39_PYLOVO_REPORT_PREFIX"] = "pylovo_v3"
    os.environ["PHASE39_PYLOVO_NET_DIR"] = str(V3_ROOT / "pandapower_nets")


def load_thresholds() -> dict[str, float]:
    thresholds = dict(DEFAULT_THRESHOLDS)
    config_path = OUTPUT_ROOT / "pf_label_factory_config.json"
    if config_path.exists():
        payload = read_json(config_path)
        for key in thresholds:
            if key in payload:
                thresholds[key] = float(payload[key])
        thresholds["source"] = str(config_path.relative_to(REPO_ROOT))
        return thresholds

    if BASE_PF_REPORT_JSON.exists():
        payload = read_json(BASE_PF_REPORT_JSON)
        base = payload.get("thresholds", {})
        thresholds["V_MIN_PU"] = float(base.get("v_min_pu", thresholds["V_MIN_PU"]))
        thresholds["V_MAX_PU"] = float(base.get("v_max_pu", thresholds["V_MAX_PU"]))
        line = base.get("line_loading_percent", base.get("line_loading_max_percent"))
        trafo = base.get("trafo_loading_percent", base.get("trafo_loading_max_percent"))
        if line is not None:
            thresholds["LINE_MAX_LOADING_PU"] = float(line) / 100.0
        if trafo is not None:
            thresholds["TRAFO_MAX_LOADING_PU"] = float(trafo) / 100.0
        thresholds["source"] = str(BASE_PF_REPORT_JSON.relative_to(REPO_ROOT))
        return thresholds

    thresholds["source"] = "defaults"
    return thresholds


def enforce_selection_safety_flags(selection_payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    forced = {
        "LPN-S000000031961": "PF did not converge after no-load repair; not valid for trainable GNN labels.",
        "LPN-S000000044114": "PF did not converge after no-load repair; not valid for trainable GNN labels.",
        "LPN-S000000044194": "Critical element remains pylovo_backed_transformer_to_feeder_lv_connector; not valid for trainable GNN labels.",
    }
    patch_records: list[dict[str, Any]] = []
    for row in selection_payload.get("records", []):
        area = str(row.get("area_functional_location") or str(row.get("secondary_area_id", "")).split(":")[-1])
        if area not in forced:
            continue
        before = {
            "label_valid_for_gnn": bool(row.get("label_valid_for_gnn")),
            "label_valid_for_training": bool(row.get("label_valid_for_training")),
            "selection_group": row.get("selection_group"),
        }
        if row.get("label_valid_for_gnn") or row.get("label_valid_for_training"):
            row["label_valid_for_gnn"] = False
            row["label_valid_for_training"] = False
            row["reason_if_not_gnn_valid"] = forced[area]
            row["selection_groups"] = [
                group
                for group in list(row.get("selection_groups") or [])
                if group != "gnn_label_candidate"
            ]
            if not row["selection_groups"]:
                row["selection_groups"] = ["dashboard_visible"]
            row["selection_group"] = row["selection_groups"][0]
            patch_records.append(
                {
                    "area_functional_location": area,
                    "topology_candidate_id": row.get("topology_candidate_id"),
                    "before": before,
                    "after": {
                        "label_valid_for_gnn": bool(row.get("label_valid_for_gnn")),
                        "label_valid_for_training": bool(row.get("label_valid_for_training")),
                        "selection_group": row.get("selection_group"),
                    },
                    "reason": forced[area],
                }
            )
        else:
            row.setdefault("reason_if_not_gnn_valid", forced[area])

    records = selection_payload.get("records", [])
    selection_payload["summary"]["label_valid_for_gnn_count"] = sum(1 for row in records if bool(row.get("label_valid_for_gnn")))
    selection_payload["summary"]["label_valid_for_pf_count"] = sum(1 for row in records if bool(row.get("label_valid_for_pf")))
    if "acceptance" in selection_payload:
        selection_payload["acceptance"]["explicit_v3_no_load_safety_flags_enforced"] = True
    return selection_payload, patch_records


def write_selection_if_changed(selection_payload: dict[str, Any], patch_records: list[dict[str, Any]]) -> None:
    if not patch_records:
        return
    write_json(VALID_SELECTION_JSON, selection_payload)
    pd.DataFrame(selection_payload["records"]).to_parquet(VALID_SELECTION_PARQUET, index=False)


def eligible_cases(selection: pd.DataFrame, visual_audit: pd.DataFrame) -> pd.DataFrame:
    visual_ok = visual_audit[visual_audit["visual_hard_issue_count"].eq(0)][["topology_candidate_id"]].copy()
    eligible = selection[
        selection["label_valid_for_gnn"].fillna(False).astype(bool)
        & ~selection["candidate_class"].astype(str).isin(BLOCKED_CLASSES)
    ].copy()
    eligible = eligible.merge(visual_ok, on="topology_candidate_id", how="inner")
    return eligible.sort_values("area_functional_location").reset_index(drop=True)


def excluded_cases(selection: pd.DataFrame, visual_audit: pd.DataFrame) -> pd.DataFrame:
    visual_hard = set(visual_audit.loc[visual_audit["visual_hard_issue_count"].gt(0), "topology_candidate_id"].astype(str))
    rows = []
    for row in selection.to_dict(orient="records"):
        reasons = []
        if not bool(row.get("label_valid_for_gnn")):
            reasons.append("selection_label_valid_for_gnn_false")
        if str(row.get("candidate_class")) in BLOCKED_CLASSES:
            reasons.append(f"blocked_candidate_class:{row.get('candidate_class')}")
        if str(row.get("topology_candidate_id")) in visual_hard:
            reasons.append("visual_topology_hard_issue")
        if reasons:
            item = dict(row)
            item["pf_label_factory_exclusion_reasons"] = reasons
            rows.append(item)
    return pd.DataFrame(rows)


def render_and_audit_topologies(
    selection: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for row in selection.to_dict(orient="records"):
        candidate_id = str(row["topology_candidate_id"])
        area = str(row.get("area_functional_location") or str(row["secondary_area_id"]).split(":")[-1])
        candidate_nodes = nodes[nodes["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_edges = edges[edges["topology_candidate_id"].astype(str).eq(candidate_id)].copy()
        candidate_demands = demands[demands["secondary_area_id"].astype(str).eq(str(row["secondary_area_id"]))].copy()
        audit = visual_audit_for_candidate(candidate_id, area, candidate_nodes, candidate_edges, candidate_demands)
        screenshot = SCREENSHOT_ROOT / f"{safe_name(area)}.png"
        render_topology_png(area, row, candidate_nodes, candidate_edges, candidate_demands, audit, screenshot)
        audit["screenshot_path"] = str(screenshot.relative_to(REPO_ROOT))
        audit["screenshot_exists"] = screenshot.exists()
        audit["screenshot_bytes"] = screenshot.stat().st_size if screenshot.exists() else 0
        if audit["screenshot_bytes"] <= 0:
            audit["hard_issues"].append("screenshot_missing_or_empty")
        audit["visual_hard_issue_count"] = len(audit["hard_issues"])
        audit["visual_warning_count"] = len(audit["warnings"])
        rows.append(clean(audit))
    return pd.DataFrame(rows)


def visual_audit_for_candidate(
    candidate_id: str,
    area: str,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
) -> dict[str, Any]:
    hard: list[str] = []
    warnings: list[str] = []
    if nodes.empty:
        hard.append("no_nodes")
    if edges.empty:
        hard.append("no_edges")
    finite_nodes = nodes[
        pd.to_numeric(nodes.get("x", pd.Series(dtype=float)), errors="coerce").notna()
        & pd.to_numeric(nodes.get("y", pd.Series(dtype=float)), errors="coerce").notna()
    ]
    if len(finite_nodes) != len(nodes):
        hard.append("node_coordinates_missing_or_nonfinite")
    node_ids = set(nodes.get("electrical_node_id", pd.Series(dtype=str)).astype(str))
    missing_from = edges[~edges.get("from_node_id", pd.Series(dtype=str)).astype(str).isin(node_ids)]
    missing_to = edges[~edges.get("to_node_id", pd.Series(dtype=str)).astype(str).isin(node_ids)]
    if len(missing_from) or len(missing_to):
        hard.append("edge_endpoint_node_missing")

    transformers = edges[edges["element_type"].astype(str).eq("transformer")] if "element_type" in edges else pd.DataFrame()
    valid_transformers = transformers[
        (pd.to_numeric(transformers.get("from_vn_kv", pd.Series(dtype=float)), errors="coerce") >= 1.0)
        & (pd.to_numeric(transformers.get("to_vn_kv", pd.Series(dtype=float)), errors="coerce") < 1.0)
        & transformers.get("transformer_type_id", pd.Series(dtype=object)).notna()
    ] if not transformers.empty else pd.DataFrame()
    if len(valid_transformers) != 1:
        hard.append(f"expected_one_valid_mv_lv_transformer_found_{len(valid_transformers)}")

    roles = nodes.get("bus_role", pd.Series(dtype=str)).astype(str)
    if (roles == "mv_anchor").sum() != 1:
        hard.append("expected_one_mv_anchor")
    if (roles == "lv_transformer_bus").sum() != 1:
        hard.append("expected_one_lv_transformer_bus")
    if (roles == "load_bus").sum() <= 0 and not demands.empty:
        hard.append("no_load_bus_for_area_demand")

    if not finite_nodes.empty:
        x = pd.to_numeric(finite_nodes["x"], errors="coerce")
        y = pd.to_numeric(finite_nodes["y"], errors="coerce")
        bbox_width = float(x.max() - x.min())
        bbox_height = float(y.max() - y.min())
        bbox_diag = math.hypot(bbox_width, bbox_height)
        if bbox_diag <= 1.0 and len(finite_nodes) > 2:
            hard.append("visual_bbox_collapsed")
        if bbox_diag > 4000.0:
            warnings.append(f"large_visual_bbox_diag_m:{bbox_diag:.1f}")
    else:
        bbox_diag = None

    services = edges[edges["element_type"].astype(str).eq("service")] if "element_type" in edges else pd.DataFrame()
    service_lengths = pd.to_numeric(services.get("service_connector_length_m", services.get("geometry_length_m", pd.Series(dtype=float))), errors="coerce")
    long_services = int(service_lengths.gt(150.0).sum()) if not service_lengths.empty else 0
    extreme_services = int(service_lengths.gt(1000.0).sum()) if not service_lengths.empty else 0
    if long_services:
        warnings.append(f"long_service_connector_count_gt_150m:{long_services}")
    if extreme_services:
        hard.append(f"extreme_service_connector_count_gt_1000m:{extreme_services}")

    return {
        "topology_candidate_id": candidate_id,
        "area_functional_location": area,
        "secondary_area_id": str(nodes.iloc[0]["secondary_area_id"]) if not nodes.empty and "secondary_area_id" in nodes else "",
        "node_count": int(len(nodes)),
        "edge_count": int(len(edges)),
        "load_bus_count": int((roles == "load_bus").sum()) if not nodes.empty else 0,
        "service_edge_count": int(len(services)),
        "public_ev_demand_count": int((demands.get("demand_type", pd.Series(dtype=str)).astype(str) == "public_ev").sum()) if not demands.empty else 0,
        "bbox_diagonal_m": bbox_diag,
        "hard_issues": hard,
        "warnings": warnings,
        "visual_hard_issue_count": len(hard),
        "visual_warning_count": len(warnings),
    }


def render_topology_png(
    area: str,
    selection_row: dict[str, Any],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    demands: pd.DataFrame,
    audit: dict[str, Any],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    node_xy = {
        str(row["electrical_node_id"]): (float(row["x"]), float(row["y"]))
        for row in nodes.to_dict(orient="records")
        if finite(row.get("x")) and finite(row.get("y"))
    }
    edge_styles = {
        "transformer": {"color": "#222222", "linewidth": 2.4, "linestyle": "--", "zorder": 3},
        "line": {"color": "#2563eb", "linewidth": 1.5, "linestyle": "-", "zorder": 2},
        "service": {"color": "#16a34a", "linewidth": 1.0, "linestyle": "-", "zorder": 1},
    }
    for edge in edges.to_dict(orient="records"):
        start = node_xy.get(str(edge.get("from_node_id")))
        end = node_xy.get(str(edge.get("to_node_id")))
        if start is None or end is None:
            continue
        style = edge_styles.get(str(edge.get("element_type") or ""), edge_styles["line"]).copy()
        if str(edge.get("source_class") or "") == "pylovo_backed_transformer_to_feeder_lv_connector":
            style.update({"color": "#f97316", "linewidth": 2.1})
        ax.plot([start[0], end[0]], [start[1], end[1]], **style)

    load_demands = set(demands.loc[~demands.get("review_required", pd.Series(False, index=demands.index)).fillna(False).astype(bool), "demand_point_id"].astype(str)) if not demands.empty else set()
    role_styles = {
        "mv_anchor": {"marker": "^", "s": 80, "color": "#dc2626", "edgecolor": "black", "label": "MV anchor"},
        "lv_transformer_bus": {"marker": "s", "s": 75, "color": "#111827", "edgecolor": "white", "label": "LV busbar"},
        "lv_feeder_bus": {"marker": "o", "s": 24, "color": "#2563eb", "edgecolor": "white", "label": "Feeder bus"},
        "load_bus": {"marker": "o", "s": 42, "color": "#a855f7", "edgecolor": "white", "label": "Load bus"},
    }
    used_labels = set()
    for role, style in role_styles.items():
        subset = nodes[nodes.get("bus_role", pd.Series(dtype=str)).astype(str).eq(role)]
        if subset.empty:
            continue
        xs = pd.to_numeric(subset["x"], errors="coerce")
        ys = pd.to_numeric(subset["y"], errors="coerce")
        label = style["label"] if style["label"] not in used_labels else None
        used_labels.add(style["label"])
        colors = style["color"]
        if role == "load_bus":
            colors = [
                "#7c3aed" if str(row.get("linked_demand_point_id") or "") in load_demands else "#d1d5db"
                for row in subset.to_dict(orient="records")
            ]
        ax.scatter(xs, ys, marker=style["marker"], s=style["s"], c=colors, edgecolors=style["edgecolor"], linewidths=0.7, label=label, zorder=4)

    ax.set_title(
        f"{area} | {selection_row.get('candidate_class')} | visual hard={audit['visual_hard_issue_count']}",
        fontsize=10,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="#e5e7eb", linewidth=0.6)
    ax.legend(loc="best", fontsize=7, frameon=True)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def build_time_profiles() -> dict[str, np.ndarray]:
    n_steps = 48
    hours = np.linspace(0.0, 24.0, n_steps, endpoint=False)
    morning = np.exp(-0.5 * ((hours - 8.0) / 2.3) ** 2)
    evening = np.exp(-0.5 * ((hours - 18.5) / 3.0) ** 2)
    overnight = np.exp(-0.5 * ((hours - 1.5) / 4.0) ** 2)
    base = 0.52 + 0.24 * morning + 0.48 * evening + 0.12 * overnight
    base = base / base.max()

    public_ev = load_existing_public_ev_profile(n_steps)
    if public_ev is None:
        daytime = np.exp(-0.5 * ((hours - 13.0) / 4.0) ** 2)
        public_ev = 0.20 + 0.70 * daytime + 0.55 * evening
    public_ev = np.asarray(public_ev, dtype=float)
    if np.nanmax(public_ev) > 0:
        public_ev = public_ev / np.nanmax(public_ev)
    public_ev = np.nan_to_num(public_ev, nan=0.0, posinf=0.0, neginf=0.0)

    evening_boost = np.ones(n_steps)
    evening_boost[(hours >= 16.0) & (hours <= 22.0)] = 1.0 + 0.35 * np.sin((hours[(hours >= 16.0) & (hours <= 22.0)] - 16.0) / 6.0 * math.pi)
    return {
        "base": base,
        "public_ev": public_ev,
        "evening_boost": evening_boost,
        "hours": hours,
    }


def load_existing_public_ev_profile(n_steps: int) -> np.ndarray | None:
    preferred = SCENARIO_FACTORY_ROOT / "snapshot=phase4_pylovo_v2_limited_valid_cases_001" / "public_ev_behaviour_profile.parquet"
    candidates = [preferred] if preferred.exists() else []
    candidates.extend(sorted(SCENARIO_FACTORY_ROOT.glob("snapshot=*/public_ev_behaviour_profile.parquet"), key=lambda p: p.stat().st_mtime, reverse=True))
    for path in candidates:
        try:
            frame = pd.read_parquet(path)
        except Exception:
            continue
        for column in ["public_ev_shape", "public_ev_energy_shape", "public_ev_occupancy_shape"]:
            if column in frame.columns and len(frame[column].dropna()) >= 2:
                values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
                if len(values) == n_steps:
                    return values
                old_x = np.linspace(0.0, 1.0, len(values), endpoint=False)
                new_x = np.linspace(0.0, 1.0, n_steps, endpoint=False)
                return np.interp(new_x, old_x, values)
    return None


def scenario_families_for_candidate(demands: pd.DataFrame) -> list[str]:
    families = list(SCENARIO_FAMILIES)
    if "distance_to_transformer_m" not in demands.columns or pd.to_numeric(demands["distance_to_transformer_m"], errors="coerce").dropna().empty:
        families.remove("weak_end_feeder_stress")
    return families


def first_candidate(candidates: pd.DataFrame, candidate_id: str) -> dict[str, Any]:
    row = candidates[candidates["topology_candidate_id"].astype(str).eq(candidate_id)]
    if row.empty:
        raise KeyError(candidate_id)
    return row.iloc[0].to_dict()


def build_load_metadata(net: Any, demands: pd.DataFrame) -> pd.DataFrame:
    demand_by_id = {str(row["demand_point_id"]): row for row in demands.to_dict(orient="records")}
    rows = []
    for idx, load in net.load.iterrows():
        demand_id = str(load.get("demand_point_id") or "")
        demand = demand_by_id.get(demand_id, {})
        rows.append(
            {
                "load_index": int(idx),
                "demand_point_id": demand_id,
                "demand_type": str(load.get("demand_type") or demand.get("demand_type") or ""),
                "base_p_mw": float(load.get("p_mw") or 0.0),
                "base_q_mvar": float(load.get("q_mvar") or 0.0),
                "distance_to_transformer_m": numeric_or_none(demand.get("distance_to_transformer_m")),
            }
        )
    meta = pd.DataFrame(rows)
    if meta.empty:
        return meta
    distance = pd.to_numeric(meta["distance_to_transformer_m"], errors="coerce")
    if distance.notna().any():
        threshold = float(distance.quantile(0.70))
        meta["weak_end_feeder_target"] = distance.ge(threshold).fillna(False)
    else:
        meta["weak_end_feeder_target"] = False
    meta["is_public_ev"] = meta["demand_type"].astype(str).eq("public_ev")
    return meta


def run_scenario(
    *,
    base_net: Any,
    selection_row: dict[str, Any],
    load_meta: pd.DataFrame,
    scenario_family: str,
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    net = copy.deepcopy(base_net)
    scenario_id = scenario_id_for(selection_row, scenario_family)
    config = SCENARIO_CONFIG[scenario_family]
    steps: list[dict[str, Any]] = []
    stress_candidates: list[dict[str, Any]] = []
    nonconverged = False
    first_failure_step: int | None = None

    for time_index in range(len(profiles["base"])):
        apply_scenario_loads(net, load_meta, scenario_family, config, profiles, time_index)
        solve = solve_step(net, thresholds)
        if not solve.pf_converged:
            nonconverged = True
            if first_failure_step is None:
                first_failure_step = time_index
        stress_candidates.append({"time_index": time_index, **solve.critical})
        steps.append(
            clean(
                {
                    "scenario_id": scenario_id,
                    "time_index": time_index,
                    "sigma_t": solve.sigma_t,
                    "v_min_pu": solve.v_min_pu,
                    "v_max_pu": solve.v_max_pu,
                    "max_line_loading_percent": solve.max_line_loading_percent,
                    "max_trafo_loading_percent": solve.max_trafo_loading_percent,
                    "critical_asset_id": solve.critical.get("critical_asset_id"),
                    "critical_asset_type": solve.critical.get("critical_asset_type"),
                    "critical_constraint_family": solve.critical.get("critical_constraint_family"),
                    "pf_converged": solve.pf_converged,
                    "solver_error": solve.error,
                    "topology_candidate_id": selection_row["topology_candidate_id"],
                    "secondary_area_id": selection_row["secondary_area_id"],
                    "scenario_family": scenario_family,
                }
            )
        )

    if nonconverged:
        critical = {
            "time_index": first_failure_step,
            "critical_constraint_family": "nonconvergence",
            "critical_asset_id": selection_row["topology_candidate_id"],
            "critical_asset_type": "network",
            "raw_margin": None,
            "normalized_stress": thresholds["SIGMA_FAIL"],
        }
        sigma_max = thresholds["SIGMA_FAIL"]
        primary_class = "INFEASIBLE"
        subtier = None
        label_valid = False
        reason = "PF did not converge for at least one timestep; stored as INFEASIBLE, not physical VIOLATION."
    else:
        critical = max(stress_candidates, key=lambda item: float(item.get("normalized_stress") or 0.0))
        sigma_max = float(critical.get("normalized_stress") or 0.0)
        primary_class, subtier = classify_stress(sigma_max, stress_candidates, thresholds)
        label_valid = True
        reason = ""

    step_df = pd.DataFrame(steps)
    label = {
        "scenario_id": scenario_id,
        "topology_candidate_id": selection_row["topology_candidate_id"],
        "secondary_area_id": selection_row["secondary_area_id"],
        "topology_snapshot_id": V3_SNAPSHOT_ID,
        "pf_converged": not nonconverged,
        "primary_class": primary_class,
        "subtier": subtier,
        "sigma_max": sigma_max,
        "critical_time_index": critical.get("time_index"),
        "critical_constraint_family": critical.get("critical_constraint_family"),
        "critical_asset_id": critical.get("critical_asset_id"),
        "critical_asset_type": critical.get("critical_asset_type"),
        "raw_margin": critical.get("raw_margin"),
        "normalized_stress": critical.get("normalized_stress"),
        "v_min_pu": min_nullable(step_df["v_min_pu"]),
        "v_max_pu": max_nullable(step_df["v_max_pu"]),
        "max_line_loading_percent": max_nullable(step_df["max_line_loading_percent"]),
        "max_trafo_loading_percent": max_nullable(step_df["max_trafo_loading_percent"]),
        "label_valid_for_gnn": label_valid,
        "reason_if_not_valid": reason,
        "scenario_family": scenario_family,
        "area_functional_location": selection_row.get("area_functional_location"),
        "candidate_class": selection_row.get("candidate_class"),
    }
    event = {
        **label,
        "critical_event_kind": "scenario_argmax_stress",
    }
    return clean(label), steps, clean(event)


def build_issue_labels(
    selection_row: dict[str, Any],
    build_issues: list[dict[str, Any]],
    profiles: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    labels = []
    for family in scenario_families_for_candidate(pd.DataFrame({"distance_to_transformer_m": [1.0]})):
        labels.append(
            {
                "scenario_id": scenario_id_for(selection_row, family),
                "topology_candidate_id": selection_row["topology_candidate_id"],
                "secondary_area_id": selection_row["secondary_area_id"],
                "topology_snapshot_id": V3_SNAPSHOT_ID,
                "pf_converged": False,
                "primary_class": "INFEASIBLE",
                "subtier": None,
                "sigma_max": thresholds["SIGMA_FAIL"],
                "critical_time_index": 0,
                "critical_constraint_family": "network_build_issue",
                "critical_asset_id": selection_row["topology_candidate_id"],
                "critical_asset_type": "network",
                "raw_margin": None,
                "normalized_stress": thresholds["SIGMA_FAIL"],
                "v_min_pu": None,
                "v_max_pu": None,
                "max_line_loading_percent": None,
                "max_trafo_loading_percent": None,
                "label_valid_for_gnn": False,
                "reason_if_not_valid": "Pandapower network build issue: " + json.dumps(clean(build_issues[:3])),
                "scenario_family": family,
                "area_functional_location": selection_row.get("area_functional_location"),
                "candidate_class": selection_row.get("candidate_class"),
            }
        )
    return labels


def apply_scenario_loads(
    net: Any,
    load_meta: pd.DataFrame,
    scenario_family: str,
    config: dict[str, float],
    profiles: dict[str, np.ndarray],
    time_index: int,
) -> None:
    if load_meta.empty:
        return
    base_shape = float(profiles["base"][time_index])
    ev_shape = float(profiles["public_ev"][time_index])
    boost = float(profiles["evening_boost"][time_index])
    base_scale = float(config["base_multiplier"]) * base_shape
    ev_scale = float(config["ev_multiplier"]) * ev_shape
    if scenario_family in {"evening_peak_stress", "weak_end_feeder_stress"}:
        base_scale *= boost * float(config["stress_multiplier"])
        ev_scale *= boost
    for item in load_meta.to_dict(orient="records"):
        idx = int(item["load_index"])
        p_mw = float(item["base_p_mw"])
        q_mvar = float(item["base_q_mvar"])
        if bool(item.get("is_public_ev")):
            scale = ev_scale
        else:
            scale = base_scale
            if scenario_family == "weak_end_feeder_stress" and bool(item.get("weak_end_feeder_target")):
                scale *= float(config["far_load_multiplier"])
        net.load.loc[idx, "p_mw"] = p_mw * scale
        net.load.loc[idx, "q_mvar"] = q_mvar * scale


def solve_step(net: Any, thresholds: dict[str, float]) -> StepSolve:
    error = ""
    converged = False
    for algorithm, init in [("nr", "auto"), ("nr", "flat"), ("bfsw", "flat")]:
        try:
            pp.runpp(
                net,
                algorithm=algorithm,
                init=init,
                max_iteration=60,
                tolerance_mva=1e-8,
                calculate_voltage_angles=False,
                enforce_q_lims=False,
                numba=False,
            )
            converged = bool(getattr(net, "converged", False))
            if converged:
                error = ""
                break
        except Exception as exc:
            error = f"{type(exc).__name__}:{exc}"
            converged = False
    if not converged:
        return StepSolve(
            pf_converged=False,
            error=error or "powerflow_not_converged",
            v_min_pu=None,
            v_max_pu=None,
            max_line_loading_percent=None,
            max_trafo_loading_percent=None,
            critical={
                "critical_constraint_family": "nonconvergence",
                "critical_asset_id": str(getattr(net, "name", "")),
                "critical_asset_type": "network",
                "raw_margin": None,
                "normalized_stress": thresholds["SIGMA_FAIL"],
            },
            sigma_t=thresholds["SIGMA_FAIL"],
        )
    stresses = constraint_stresses(net, thresholds)
    critical = max(stresses, key=lambda item: float(item["normalized_stress"]))
    metrics = solved_metrics(net)
    return StepSolve(
        pf_converged=True,
        error="",
        v_min_pu=metrics["v_min_pu"],
        v_max_pu=metrics["v_max_pu"],
        max_line_loading_percent=metrics["max_line_loading_percent"],
        max_trafo_loading_percent=metrics["max_trafo_loading_percent"],
        critical=critical,
        sigma_t=float(critical["normalized_stress"]),
    )


def constraint_stresses(net: Any, thresholds: dict[str, float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if hasattr(net, "res_bus") and not net.res_bus.empty:
        for idx, res in net.res_bus.iterrows():
            vm = numeric_or_none(res.get("vm_pu"))
            if vm is None:
                continue
            bus = net.bus.loc[idx]
            asset_id = str(bus.get("electrical_node_id", bus.get("name", idx)))
            rows.append(stress_row("voltage_low", asset_id, "bus", vm - thresholds["V_MIN_PU"], thresholds["TAU_V"], thresholds))
            rows.append(stress_row("voltage_high", asset_id, "bus", thresholds["V_MAX_PU"] - vm, thresholds["TAU_V"], thresholds))
    if hasattr(net, "res_line") and not net.res_line.empty:
        for idx, res in net.res_line.iterrows():
            loading = numeric_or_none(res.get("loading_percent"))
            if loading is None:
                continue
            line = net.line.loc[idx]
            asset_id = str(line.get("electrical_edge_id", line.get("name", idx)))
            rows.append(stress_row("line_loading", asset_id, "line", thresholds["LINE_MAX_LOADING_PU"] - loading / 100.0, thresholds["TAU_LOADING"], thresholds))
    if hasattr(net, "res_trafo") and not net.res_trafo.empty:
        for idx, res in net.res_trafo.iterrows():
            loading = numeric_or_none(res.get("loading_percent"))
            if loading is None:
                continue
            trafo = net.trafo.loc[idx]
            asset_id = str(trafo.get("electrical_edge_id", trafo.get("name", idx)))
            rows.append(stress_row("trafo_loading", asset_id, "transformer", thresholds["TRAFO_MAX_LOADING_PU"] - loading / 100.0, thresholds["TAU_LOADING"], thresholds))
    if not rows:
        rows.append(stress_row("network", str(getattr(net, "name", "")), "network", 0.0, thresholds["TAU_V"], thresholds))
    return rows


def stress_row(family: str, asset_id: str, asset_type: str, margin: float, tau: float, thresholds: dict[str, float]) -> dict[str, Any]:
    return {
        "critical_constraint_family": family,
        "critical_asset_id": asset_id,
        "critical_asset_type": asset_type,
        "raw_margin": float(margin),
        "normalized_stress": stress_value(float(margin), tau, thresholds["STRESS_EXPONENT_P"]),
    }


def stress_value(margin: float, tau: float, exponent: float) -> float:
    if margin >= tau:
        return 0.0
    if 0.0 <= margin < tau:
        return 1.0 - margin / tau
    return 1.0 + (abs(margin) / tau) ** exponent


def solved_metrics(net: Any) -> dict[str, float | None]:
    vm = pd.to_numeric(net.res_bus.get("vm_pu", pd.Series(dtype=float)), errors="coerce").dropna() if hasattr(net, "res_bus") else pd.Series(dtype=float)
    line = pd.to_numeric(net.res_line.get("loading_percent", pd.Series(dtype=float)), errors="coerce").dropna() if hasattr(net, "res_line") else pd.Series(dtype=float)
    trafo = pd.to_numeric(net.res_trafo.get("loading_percent", pd.Series(dtype=float)), errors="coerce").dropna() if hasattr(net, "res_trafo") else pd.Series(dtype=float)
    return {
        "v_min_pu": float(vm.min()) if not vm.empty else None,
        "v_max_pu": float(vm.max()) if not vm.empty else None,
        "max_line_loading_percent": float(line.max()) if not line.empty else None,
        "max_trafo_loading_percent": float(trafo.max()) if not trafo.empty else None,
    }


def classify_stress(
    sigma_max: float,
    stress_candidates: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> tuple[str, int | None]:
    if sigma_max <= 1e-12:
        ratios = []
        for item in stress_candidates:
            family = str(item.get("critical_constraint_family") or "")
            margin = numeric_or_none(item.get("raw_margin"))
            if margin is None:
                continue
            tau = thresholds["TAU_LOADING"] if "loading" in family else thresholds["TAU_V"]
            ratios.append(margin / tau)
        min_ratio = min(ratios) if ratios else 1.0
        headroom_beyond_buffer = max(0.0, min_ratio - 1.0)
        subtier = int(np.clip(1 + math.floor(8 * min(1.0, headroom_beyond_buffer)), 1, 9))
        return "SAFE", subtier
    if sigma_max <= 1.0:
        return "NEAR", int(np.clip(math.ceil(9 * sigma_max), 1, 9))
    return "VIOLATION", int(np.clip(math.ceil(9 * min(1.0, sigma_max - 1.0)), 1, 9))


def build_report(
    *,
    thresholds: dict[str, float],
    selection: pd.DataFrame,
    eligible: pd.DataFrame,
    excluded: pd.DataFrame,
    labels: pd.DataFrame,
    per_step: pd.DataFrame,
    critical_events: pd.DataFrame,
    visual_audit: pd.DataFrame,
    flag_patch_records: list[dict[str, Any]],
    classification: pd.DataFrame,
) -> dict[str, Any]:
    expected = expected_label_count(eligible)
    acceptance = {
        "selection_safety_flags_enforced": selection_safety_flags_ok(selection),
        "labels_exist_for_every_eligible_case_and_scenario": int(len(labels)) == expected and expected > 0,
        "stress_index_values_match_class_mapping": stress_class_mapping_ok(labels, thresholds),
        "no_artefact_no_load_leakage": no_leakage_ok(labels, selection),
        "critical_element_attribution_present_for_near_violation": critical_attribution_ok(labels),
        "nonconvergence_is_infeasible_not_violation": nonconvergence_ok(labels),
        "topology_screenshots_created": int(visual_audit["screenshot_exists"].fillna(False).astype(bool).sum()) == int(len(selection)),
        "eligible_visual_topology_hard_pass": int(visual_audit.merge(eligible[["topology_candidate_id"]], on="topology_candidate_id", how="inner")["visual_hard_issue_count"].sum()) == 0,
    }
    if all(acceptance.values()):
        verdict = "V3_PF_LABEL_FACTORY_PASS"
    elif acceptance["selection_safety_flags_enforced"] and not labels.empty:
        verdict = "V3_PF_LABEL_FACTORY_PARTIAL"
    else:
        verdict = "V3_PF_LABEL_FACTORY_BLOCKED"
    return clean(
        {
            "artifact": "pylovo_v3_pf_label_factory_report",
            "snapshot_id": OUTPUT_SNAPSHOT_ID,
            "topology_snapshot_id": V3_SNAPSHOT_ID,
            "generated_at_utc": now_utc(),
            "verdict": verdict,
            "thresholds": thresholds,
            "class_policy_version": CLASS_POLICY_VERSION,
            "scenario_families": SCENARIO_FAMILIES,
            "summary": {
                "candidate_count_in_selection": int(len(selection)),
                "eligible_case_count": int(len(eligible)),
                "excluded_case_count": int(len(excluded)),
                "expected_label_count": expected,
                "label_count": int(len(labels)),
                "per_step_row_count": int(len(per_step)),
                "critical_event_count": int(len(critical_events)),
                "primary_class_counts": labels["primary_class"].value_counts().to_dict() if not labels.empty else {},
                "primary_class_canonical_counts": labels.get("primary_class_canonical", pd.Series(dtype=str)).value_counts().to_dict() if not labels.empty else {},
                "primary_subclass_counts": labels.get("primary_subclass", pd.Series(dtype=str)).value_counts().to_dict() if not labels.empty else {},
                "canonical_policy_disagreement_count": int(labels.get("canonical_policy_disagrees", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if not labels.empty else 0,
                "label_valid_for_gnn_count": int(labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if not labels.empty else 0,
                "topology_screenshot_count": int(visual_audit["screenshot_exists"].fillna(False).astype(bool).sum()) if not visual_audit.empty else 0,
                "visual_hard_issue_count": int(visual_audit["visual_hard_issue_count"].sum()) if not visual_audit.empty else 0,
                "visual_warning_count": int(visual_audit["visual_warning_count"].sum()) if not visual_audit.empty else 0,
                "selection_flag_patch_count": len(flag_patch_records),
            },
            "acceptance_gates": acceptance,
            "selection_flag_patches": flag_patch_records,
            "eligible_cases": eligible[["area_functional_location", "topology_candidate_id", "candidate_class"]].to_dict(orient="records"),
            "excluded_cases": excluded[["area_functional_location", "topology_candidate_id", "candidate_class", "pf_label_factory_exclusion_reasons"]].to_dict(orient="records") if not excluded.empty else [],
            "visual_audit_records": visual_audit.to_dict(orient="records"),
            "source_files": {
                "valid_case_selection_json": str(VALID_SELECTION_JSON.relative_to(REPO_ROOT)),
                "valid_case_selection_parquet": str(VALID_SELECTION_PARQUET.relative_to(REPO_ROOT)),
                "violation_classification": str(CLASSIFICATION_JSON.relative_to(REPO_ROOT)),
                "v3_snapshot": str(V3_ROOT.relative_to(REPO_ROOT)),
            },
            "outputs": {
                "labels": str(LABELS_PARQUET.relative_to(REPO_ROOT)),
                "per_step_summary": str(PER_STEP_PARQUET.relative_to(REPO_ROOT)),
                "critical_events": str(CRITICAL_EVENTS_PARQUET.relative_to(REPO_ROOT)),
                "visual_audit": str(VISUAL_AUDIT_PARQUET.relative_to(REPO_ROOT)),
                "screenshots": str(SCREENSHOT_ROOT.relative_to(REPO_ROOT)),
            },
        }
    )


def expected_label_count(eligible: pd.DataFrame) -> int:
    return int(sum(len(SCENARIO_FAMILIES) for _ in eligible.to_dict(orient="records")))


def selection_safety_flags_ok(selection: pd.DataFrame) -> bool:
    forced = {"LPN-S000000031961", "LPN-S000000044114", "LPN-S000000044194"}
    rows = selection[selection["area_functional_location"].astype(str).isin(forced)]
    return bool(len(rows) == 3 and not rows["label_valid_for_gnn"].fillna(False).astype(bool).any())


def stress_class_mapping_ok(labels: pd.DataFrame, thresholds: dict[str, float]) -> bool:
    if labels.empty:
        return False
    for row in labels.to_dict(orient="records"):
        sigma = float(row["sigma_max"])
        klass = str(row["primary_class"])
        converged = bool(row["pf_converged"])
        if not converged and klass != "INFEASIBLE":
            return False
        if klass == "INFEASIBLE" and (converged or abs(sigma - thresholds["SIGMA_FAIL"]) > 1e-9):
            return False
        if converged and sigma <= 1e-12 and klass != "SAFE":
            return False
        if converged and 1e-12 < sigma <= 1.0 and klass != "NEAR":
            return False
        if converged and sigma > 1.0 and klass != "VIOLATION":
            return False
    return True


def no_leakage_ok(labels: pd.DataFrame, selection: pd.DataFrame) -> bool:
    if labels.empty:
        return False
    selection_by_id = selection.set_index("topology_candidate_id").to_dict(orient="index")
    forbidden_areas = {"LPN-S000000031961", "LPN-S000000044114", "LPN-S000000044194"}
    for row in labels.to_dict(orient="records"):
        meta = selection_by_id.get(row["topology_candidate_id"], {})
        area = str(meta.get("area_functional_location") or "")
        if area in forbidden_areas:
            return False
        if str(meta.get("candidate_class")) in BLOCKED_CLASSES:
            return False
        if not bool(meta.get("label_valid_for_gnn")):
            return False
    return True


def critical_attribution_ok(labels: pd.DataFrame) -> bool:
    subset = labels[labels["primary_class"].astype(str).isin(["NEAR", "VIOLATION"])]
    if subset.empty:
        return True
    return bool(
        subset["critical_asset_id"].notna().all()
        and subset["critical_asset_type"].notna().all()
        and subset["critical_constraint_family"].notna().all()
        and (subset["critical_asset_id"].astype(str) != "").all()
    )


def nonconvergence_ok(labels: pd.DataFrame) -> bool:
    if labels.empty:
        return False
    bad = labels[(~labels["pf_converged"].fillna(False).astype(bool)) & (labels["primary_class"].astype(str) != "INFEASIBLE")]
    infeasible = labels[labels["primary_class"].astype(str).eq("INFEASIBLE")]
    if not infeasible.empty and infeasible["label_valid_for_gnn"].fillna(False).astype(bool).any():
        return False
    return bad.empty


def render_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo v3 PF Label Factory Report",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Acceptance Gates", ""])
    for key, value in report["acceptance_gates"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Class Counts",
            "",
        ]
    )
    for key, value in report["summary"]["primary_class_counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Visual Topology QA",
            "",
            f"- Screenshot directory: `{report['outputs']['screenshots']}`",
            f"- Visual hard issues: `{report['summary']['visual_hard_issue_count']}`",
            f"- Visual warnings: `{report['summary']['visual_warning_count']}`",
            "",
            "## Outputs",
            "",
        ]
    )
    for key, value in report["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines)


def scenario_id_for(selection_row: dict[str, Any], scenario_family: str) -> str:
    area = str(selection_row.get("area_functional_location") or str(selection_row["secondary_area_id"]).split(":")[-1])
    return f"pylovo_v3__{scenario_family}__{safe_name(area)}"


def safe_name(value: Any) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value)).strip("_")


def min_nullable(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.min()) if not values.empty else None


def max_nullable(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.max()) if not values.empty else None


def finite(value: Any) -> bool:
    number = numeric_or_none(value)
    return number is not None and math.isfinite(number)


def numeric_or_none(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        number = float(value)
    except Exception:
        return None
    return number if math.isfinite(number) else None


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(val) for key, val in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, tuple):
        return [clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [clean(item) for item in value.tolist()]
    if not isinstance(value, (list, dict, tuple, np.ndarray)):
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
    return value


if __name__ == "__main__":
    main()
