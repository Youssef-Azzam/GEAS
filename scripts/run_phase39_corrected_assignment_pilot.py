"""Prepare and report the corrected Phase 3.9 PyLoVo 20-area pilot.

This script does not run full London, Phase 4, GNN training, OS APIs, or any
destructive edits to the old snapshots. It prepares a new corrected snapshot
whose production demand assignment is driven by normalized UKPN secondary
feeding-area polygons.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkb
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase3_9.ev_area_assignment import (
    AREA_ID_PREFIX,
    ASSIGNMENT_SOURCE,
    assign_points_to_authoritative_polygons,
    load_authoritative_secondary_feeding_areas,
    normalize_secondary_area_id,
    secondary_area_tail,
)


PHASE39_ROOT = REPO_ROOT / "implementation_root" / "topology" / "phase3_9"
OLD_PILOT_ROOT = PHASE39_ROOT / "snapshot=phase39_pylovo_backed_pilot_020"
SOURCE_ROOT = PHASE39_ROOT / "snapshot=phase39_rehearsal_1000_topology_001"
PYLOVO_OUTPUT_SEED_ROOT = Path(
    os.environ.get(
        "PHASE39_CORRECTED_PYLOVO_OUTPUT_SEED_ROOT",
        str(PHASE39_ROOT / "snapshot=phase39_pylovo_backed_pilot_020_corrected_assignment"),
    )
)
CORRECTED_SNAPSHOT_NAME = os.environ.get(
    "PHASE39_CORRECTED_SNAPSHOT_NAME",
    "phase39_pylovo_backed_pilot_020_corrected_assignment",
)
CORRECTED_REPORT_PREFIX = os.environ.get("PHASE39_CORRECTED_REPORT_PREFIX", "pylovo_corrected")
CORRECTED_ASSIGNMENT_SUMMARY_BASENAME = os.environ.get(
    "PHASE39_CORRECTED_ASSIGNMENT_SUMMARY_BASENAME",
    "corrected_assignment_summary",
)
CORRECTED_READINESS_BASENAME = os.environ.get(
    "PHASE39_CORRECTED_READINESS_BASENAME",
    f"{CORRECTED_REPORT_PREFIX}_assignment_readiness_decision",
)
CORRECTED_ROOT = PHASE39_ROOT / f"snapshot={CORRECTED_SNAPSHOT_NAME}"
CORRECTED_AREA_WORK = CORRECTED_ROOT / "area_work"

CORRECTED_ASSIGNMENT_SUMMARY_JSON = CORRECTED_ROOT / f"{CORRECTED_ASSIGNMENT_SUMMARY_BASENAME}.json"
CORRECTED_ASSIGNMENT_SUMMARY_MD = CORRECTED_ROOT / f"{CORRECTED_ASSIGNMENT_SUMMARY_BASENAME}.md"
CORRECTED_LV_DEMAND = CORRECTED_ROOT / "corrected_lv_demand_points.parquet"
CORRECTED_PUBLIC_EV = CORRECTED_ROOT / "corrected_public_ev_assignment.parquet"
REJECTED_OR_REVIEW_EV = CORRECTED_ROOT / "rejected_or_review_ev_points.parquet"

POWERFLOW_RESULTS = PHASE39_ROOT / f"{CORRECTED_REPORT_PREFIX}_base_powerflow_results.parquet"
POWERFLOW_REPORT_JSON = PHASE39_ROOT / f"{CORRECTED_REPORT_PREFIX}_base_powerflow_report.json"
POWERFLOW_REPORT_MD = PHASE39_ROOT / f"{CORRECTED_REPORT_PREFIX}_base_powerflow_report.md"
TOPOLOGY_QA_JSON = PHASE39_ROOT / f"{CORRECTED_REPORT_PREFIX}_topology_qa_report.json"
FAILURE_DIAGNOSIS_JSON = PHASE39_ROOT / f"{CORRECTED_REPORT_PREFIX}_remaining_failure_diagnosis.json"
FAILURE_DIAGNOSIS_MD = PHASE39_ROOT / f"{CORRECTED_REPORT_PREFIX}_remaining_failure_diagnosis.md"
READINESS_JSON = PHASE39_ROOT / f"{CORRECTED_READINESS_BASENAME}.json"
READINESS_MD = PHASE39_ROOT / f"{CORRECTED_READINESS_BASENAME}.md"

OLD_CONVERGED_COUNT = 12
OLD_QA_PASS_COUNT = 0
OLD_PHASE4_VALID_COUNT = 0
OLD_PUBLIC_EV_ROWS = 919
OLD_FLAGGED_PUBLIC_EV_ROWS = 919
FAILED_AREAS = ["LPN-S000000008099", "LPN-S000000021073", "LPN-S000000022145"]
MAX_PRODUCTION_SERVICE_CONNECTOR_M = 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "finalize"], help="Stage to run.")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare_corrected_assignment()
    elif args.command == "finalize":
        finalize_reports()


def prepare_corrected_assignment() -> None:
    CORRECTED_ROOT.mkdir(parents=True, exist_ok=True)
    CORRECTED_AREA_WORK.mkdir(parents=True, exist_ok=True)
    pilot_area_ids = get_pilot_area_ids()
    copy_pilot_area_inputs(pilot_area_ids)

    evidence = pd.read_parquet(OLD_PILOT_ROOT / "pylovo_backed_demand_evidence.parquet")
    evidence["old_secondary_area_id"] = evidence["secondary_area_id"].map(normalize_secondary_area_id)
    evidence["old_assignment_method"] = evidence["assignment_method"].astype(str)
    evidence["old_assignment_source"] = evidence["assigned_area_source"].astype(str)
    evidence["old_review_required"] = evidence["review_required"].fillna(False).astype(bool)
    evidence["old_review_reason"] = evidence["review_reason"].fillna("").astype(str)

    polygons = load_authoritative_secondary_feeding_areas()
    assigned = assign_points_to_authoritative_polygons(evidence, polygons)
    assigned["new_area_tail"] = assigned["new_secondary_area_id"].map(secondary_area_tail)
    assigned["old_area_tail"] = assigned["old_secondary_area_id"].map(secondary_area_tail)
    pilot_secondary_ids = {f"{AREA_ID_PREFIX}{area_id}" for area_id in pilot_area_ids}
    assigned["in_corrected_pilot_scope"] = assigned["new_secondary_area_id"].isin(pilot_secondary_ids)
    assigned["corrected_pilot_production_load"] = (
        assigned["production_assignment_eligible"].fillna(False)
        & assigned["in_corrected_pilot_scope"].fillna(False)
    )

    production = assigned[assigned["corrected_pilot_production_load"]].copy()
    production = make_corrected_lv_demand_points(production)
    write_corrected_assignment_tables(assigned, production, pilot_area_ids)
    write_corrected_routing_inputs(production, pilot_area_ids)

    print(f"wrote {CORRECTED_LV_DEMAND}")
    print(f"wrote {CORRECTED_PUBLIC_EV}")
    print(f"wrote {REJECTED_OR_REVIEW_EV}")
    print(f"wrote {CORRECTED_ASSIGNMENT_SUMMARY_JSON}")


def get_pilot_area_ids() -> list[str]:
    pilot_area_work = OLD_PILOT_ROOT / "area_work"
    return sorted(
        path.name.replace("phase3_9_secondary_area_", "")
        for path in pilot_area_work.iterdir()
        if path.is_dir() and path.name.startswith("phase3_9_secondary_area_")
    )


def copy_pilot_area_inputs(pilot_area_ids: list[str]) -> None:
    for area_id in pilot_area_ids:
        slug = f"phase3_9_secondary_area_{area_id}"
        source = SOURCE_ROOT / "area_work" / slug
        target = CORRECTED_AREA_WORK / slug
        if not source.exists():
            raise FileNotFoundError(f"missing source area inputs: {source}")
        shutil.copytree(source, target, dirs_exist_ok=True)
        seed = PYLOVO_OUTPUT_SEED_ROOT / "area_work" / slug
        if seed.exists() and seed.resolve() != target.resolve():
            for path in seed.iterdir():
                if path.is_file():
                    shutil.copy2(path, target / path.name)


def make_corrected_lv_demand_points(production: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = production.copy()
    out["secondary_area_id"] = out["new_secondary_area_id"]
    out["area_id"] = out["new_area_tail"]
    out["assigned_area_source"] = ASSIGNMENT_SOURCE
    out["assignment_source"] = ASSIGNMENT_SOURCE
    out["old_secondary_area_id"] = out["old_secondary_area_id"].map(normalize_secondary_area_id)
    out["new_secondary_area_id"] = out["new_secondary_area_id"].map(normalize_secondary_area_id)
    out["old_outside_area_flag"] = out["old_secondary_area_id"].ne(out["new_secondary_area_id"])
    out["new_outside_area_flag"] = ~out["production_assignment_eligible"].fillna(False)
    out["source_class"] = "phase3_9_corrected_authoritative_polygon_assignment"
    out["truth_status"] = "real_or_pseudo_load_location_assigned_by_ukpn_secondary_feeding_area_polygon"
    out["public_ev_capacity_kw"] = pd.to_numeric(out.get("public_ev_capacity_kw"), errors="coerce")
    out["p_ev_capacity_kw"] = np.where(
        out["demand_type"].astype(str).eq("public_ev"),
        out["public_ev_capacity_kw"].fillna(out["p_base_kw"]),
        0.0,
    )
    out["q_ev_capacity_kvar"] = np.where(out["demand_type"].astype(str).eq("public_ev"), out["q_base_kvar"], 0.0)
    out["review_required"] = out["review_required"].fillna(False).astype(bool)
    out["review_reason"] = out["review_reason"].fillna("").astype(str)
    out["geometry"] = out.geometry
    columns = [
        "demand_point_id",
        "source_asset_id",
        "secondary_area_id",
        "area_id",
        "demand_type",
        "old_secondary_area_id",
        "new_secondary_area_id",
        "old_assignment_method",
        "old_assignment_source",
        "assignment_method",
        "assignment_source",
        "assigned_area_source",
        "inside_authoritative_polygon",
        "polygon_overlap_count",
        "distance_to_polygon_boundary_m",
        "reassignment_required",
        "production_assignment_eligible",
        "corrected_pilot_production_load",
        "review_required",
        "review_reason",
        "p_base_kw",
        "q_base_kvar",
        "p_ev_capacity_kw",
        "q_ev_capacity_kvar",
        "public_ev_capacity_kw",
        "source_class",
        "truth_status",
        "x",
        "y",
        "geometry",
    ]
    for col in columns:
        if col not in out.columns:
            out[col] = pd.NA
    return gpd.GeoDataFrame(out[columns], geometry="geometry", crs="EPSG:27700")


def write_corrected_assignment_tables(
    assigned: gpd.GeoDataFrame,
    production: gpd.GeoDataFrame,
    pilot_area_ids: list[str],
) -> None:
    CORRECTED_ROOT.mkdir(parents=True, exist_ok=True)
    production.to_parquet(CORRECTED_LV_DEMAND)
    production.to_parquet(CORRECTED_ROOT / "lv_demand_points.parquet")

    ev = assigned[assigned["demand_type"].astype(str).eq("public_ev")].copy()
    ev["new_public_ev_in_corrected_pilot"] = (
        ev["production_assignment_eligible"].fillna(False) & ev["in_corrected_pilot_scope"].fillna(False)
    )
    ev.to_parquet(CORRECTED_PUBLIC_EV)
    ev[
        ev["review_required"].fillna(False)
        | ~ev["production_assignment_eligible"].fillna(False)
        | ~ev["in_corrected_pilot_scope"].fillna(False)
    ].to_parquet(REJECTED_OR_REVIEW_EV)

    summary = build_assignment_summary(assigned, production, pilot_area_ids)
    CORRECTED_ASSIGNMENT_SUMMARY_JSON.write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    CORRECTED_ASSIGNMENT_SUMMARY_MD.write_text(render_assignment_summary(summary), encoding="utf-8")


def build_assignment_summary(
    assigned: gpd.GeoDataFrame,
    production: gpd.GeoDataFrame,
    pilot_area_ids: list[str],
) -> dict[str, Any]:
    ev = assigned[assigned["demand_type"].astype(str).eq("public_ev")].copy()
    if "new_public_ev_in_corrected_pilot" not in ev.columns:
        ev["new_public_ev_in_corrected_pilot"] = (
            ev["production_assignment_eligible"].fillna(False) & ev["in_corrected_pilot_scope"].fillna(False)
        )
    production_ev = ev[ev["new_public_ev_in_corrected_pilot"].fillna(False)].copy()
    old_counts = ev.groupby("old_area_tail")["demand_point_id"].count().to_dict()
    new_counts = production_ev.groupby("new_area_tail")["demand_point_id"].count().to_dict()
    per_area = []
    for area_id in pilot_area_ids:
        old_in_area = ev[ev["old_area_tail"].eq(area_id)]
        new_in_area = production_ev[production_ev["new_area_tail"].eq(area_id)]
        same_in_area = old_in_area[
            old_in_area["new_area_tail"].eq(area_id)
            & old_in_area["production_assignment_eligible"].fillna(False)
        ]
        moved_out = old_in_area[
            ~(
                old_in_area["new_area_tail"].eq(area_id)
                & old_in_area["production_assignment_eligible"].fillna(False)
            )
        ]
        moved_in = new_in_area[~new_in_area["old_area_tail"].eq(area_id)]
        review_in_area = ev[
            (ev["old_area_tail"].eq(area_id) | ev["new_area_tail"].eq(area_id))
            & (
                ev["review_required"].fillna(False)
                | ~ev["production_assignment_eligible"].fillna(False)
                | ~ev["in_corrected_pilot_scope"].fillna(False)
            )
        ]
        per_area.append(
            {
                "area_id": area_id,
                "old_public_ev_count": int(old_counts.get(area_id, 0)),
                "new_public_ev_count": int(new_counts.get(area_id, 0)),
                "evs_staying_same_area": int(len(same_in_area)),
                "evs_moved_out": int(len(moved_out)),
                "evs_moved_in": int(len(moved_in)),
                "evs_outside_all_authoritative_polygons": int(
                    ((old_in_area["inside_authoritative_polygon"] == False)).sum()
                ),
                "boundary_near_evs": int(old_in_area["assignment_method"].eq("boundary_near_candidate").sum()),
                "rejected_or_review_evs": int(len(review_in_area)),
                "production_eligible_evs": int(len(new_in_area)),
            }
        )

    high_area_corrections = {
        area_id: {
            "old_public_ev_count": int(old_counts.get(area_id, 0)),
            "new_public_ev_count": int(new_counts.get(area_id, 0)),
        }
        for area_id in FAILED_AREAS
    }
    return {
        "artifact": "corrected_assignment_summary",
        "snapshot": str(CORRECTED_ROOT),
        "assignment_source": ASSIGNMENT_SOURCE,
        "polygon_file": "data/processed/ukpn/secondary_feeding_areas_normalized.parquet",
        "pilot_area_count": len(pilot_area_ids),
        "public_ev_rows_audited": int(len(ev)),
        "public_evs_staying_same_area": int(
            (
                ev["old_secondary_area_id"].eq(ev["new_secondary_area_id"])
                & ev["production_assignment_eligible"].fillna(False)
            ).sum()
        ),
        "public_evs_moving_to_different_area": int(
            (
                ev["old_secondary_area_id"].ne(ev["new_secondary_area_id"])
                & ev["production_assignment_eligible"].fillna(False)
            ).sum()
        ),
        "public_evs_outside_all_authoritative_polygons": int((ev["inside_authoritative_polygon"] == False).sum()),
        "public_evs_boundary_near": int(ev["assignment_method"].eq("boundary_near_candidate").sum()),
        "public_evs_not_production_assigned": int((~ev["production_assignment_eligible"].fillna(False)).sum()),
        "public_evs_production_eligible_in_corrected_pilot": int(len(production_ev)),
        "public_evs_rejected_or_review": int(
            (
                ev["review_required"].fillna(False)
                | ~ev["production_assignment_eligible"].fillna(False)
                | ~ev["in_corrected_pilot_scope"].fillna(False)
            ).sum()
        ),
        "assignment_method_counts": ev["assignment_method"].value_counts(dropna=False).to_dict(),
        "old_public_ev_count_per_area": {area: int(old_counts.get(area, 0)) for area in pilot_area_ids},
        "new_public_ev_count_per_area": {area: int(new_counts.get(area, 0)) for area in pilot_area_ids},
        "per_area": per_area,
        "critical_failed_area_corrections": high_area_corrections,
    }


def render_assignment_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Corrected 20-Area Demand Assignment Summary",
        "",
        f"- Assignment source: `{summary['assignment_source']}`",
        f"- Public EV rows audited: {summary['public_ev_rows_audited']}",
        f"- EVs staying in same area: {summary['public_evs_staying_same_area']}",
        f"- EVs moving to different secondary area: {summary['public_evs_moving_to_different_area']}",
        f"- EVs outside all authoritative polygons: {summary['public_evs_outside_all_authoritative_polygons']}",
        f"- Boundary-near EVs: {summary['public_evs_boundary_near']}",
        f"- Production-eligible EVs in corrected 20-area pilot: {summary['public_evs_production_eligible_in_corrected_pilot']}",
        f"- Rejected/review EVs: {summary['public_evs_rejected_or_review']}",
        "",
        "## Critical failed-area correction",
        "",
    ]
    for area_id, counts in summary["critical_failed_area_corrections"].items():
        lines.append(f"- `{area_id}`: {counts['old_public_ev_count']} -> {counts['new_public_ev_count']} public EVs")
    lines.extend(["", "## Per-area counts", ""])
    lines.append("| Area | Old public EVs | New public EVs | Moved out | Moved in | Rejected/review | Production eligible |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary["per_area"]:
        lines.append(
            f"| `{row['area_id']}` | {row['old_public_ev_count']} | {row['new_public_ev_count']} | "
            f"{row['evs_moved_out']} | {row['evs_moved_in']} | {row['rejected_or_review_evs']} | "
            f"{row['production_eligible_evs']} |"
        )
    return "\n".join(lines) + "\n"


def write_corrected_routing_inputs(production: gpd.GeoDataFrame, pilot_area_ids: list[str]) -> None:
    for area_id in pilot_area_ids:
        slug = f"phase3_9_secondary_area_{area_id}"
        routing_dir = CORRECTED_AREA_WORK / slug / "routing"
        routing_dir.mkdir(parents=True, exist_ok=True)
        area_rows = production[production["new_secondary_area_id"].eq(f"{AREA_ID_PREFIX}{area_id}")].copy()
        road_nodes = pd.read_parquet(routing_dir / "road_graph_nodes.parquet")
        snaps = build_road_snaps(area_rows, road_nodes)
        clusters = build_feeder_clusters(area_rows, area_id, snaps)
        snaps.to_parquet(routing_dir / "road_snap_points.parquet", index=False)
        clusters.to_parquet(routing_dir / "feeder_clusters.parquet", index=False)


def build_road_snaps(area_rows: gpd.GeoDataFrame, road_nodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    node_x = pd.to_numeric(road_nodes.get("x"), errors="coerce").to_numpy(dtype=float)
    node_y = pd.to_numeric(road_nodes.get("y"), errors="coerce").to_numpy(dtype=float)
    node_ids = road_nodes.get("road_node_id", pd.Series(dtype=str)).astype(str).to_numpy()

    for idx, row in enumerate(area_rows.sort_values("demand_point_id").itertuples(index=False)):
        point = geometry_point(row)
        nearest_node_id = None
        snap_distance = math.nan
        if point is not None and len(node_ids):
            distances = np.sqrt((node_x - point.x) ** 2 + (node_y - point.y) ** 2)
            best_index = int(np.nanargmin(distances))
            nearest_node_id = node_ids[best_index]
            snap_distance = float(distances[best_index])
        assignment_review = bool(getattr(row, "review_required", False))
        review_parts = [str(getattr(row, "review_reason", "") or "")]
        if not nearest_node_id or not math.isfinite(snap_distance) or snap_distance > MAX_PRODUCTION_SERVICE_CONNECTOR_M:
            assignment_review = True
            review_parts.append("snap_distance_exceeds_threshold_or_isolated")
        review_reason = ";".join(part for part in review_parts if part)
        rows.append(
            {
                "demand_point_id": str(getattr(row, "demand_point_id")),
                "secondary_area_id": str(getattr(row, "new_secondary_area_id")),
                "nearest_road_node_id": nearest_node_id,
                "geometry": point.wkb if point is not None else None,
                "snap_distance_m": snap_distance,
                "snap_method": "polygon_first_nearest_retained_road_graph_node",
                "review_required": bool(assignment_review),
                "review_reason": review_reason,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "demand_point_id",
            "secondary_area_id",
            "nearest_road_node_id",
            "geometry",
            "snap_distance_m",
            "snap_method",
            "review_required",
            "review_reason",
        ],
    )


def build_feeder_clusters(area_rows: gpd.GeoDataFrame, area_id: str, snaps: pd.DataFrame) -> pd.DataFrame:
    snap_review = snaps.set_index("demand_point_id")[["review_required", "review_reason"]].to_dict(orient="index")
    sorted_rows = area_rows.sort_values(["demand_type", "demand_point_id"]).reset_index(drop=True)
    feeder_count = max(1, min(4, len(sorted_rows)))
    rows = []
    for order, row in sorted_rows.iterrows():
        demand_id = str(row["demand_point_id"])
        snap = snap_review.get(demand_id, {})
        review_required = bool(row.get("review_required")) or bool(snap.get("review_required"))
        review_reason = ";".join(
            part
            for part in [
                str(row.get("review_reason") or ""),
                str(snap.get("review_reason") or ""),
            ]
            if part
        )
        feeder_index = int(order % feeder_count)
        p_kw = finite_float(row.get("p_base_kw"), 0.0)
        rows.append(
            {
                "feeder_cluster_id": f"phase3_9_feeder_cluster:{AREA_ID_PREFIX}{area_id}:{feeder_index:02d}",
                "secondary_area_id": f"{AREA_ID_PREFIX}{area_id}",
                "feeder_index": feeder_index,
                "demand_point_id": demand_id,
                "demand_type": str(row.get("demand_type") or ""),
                "cluster_method": str(row.get("assignment_method") or "within_authoritative_polygon"),
                "assignment_source": ASSIGNMENT_SOURCE,
                "cluster_weight": p_kw,
                "estimated_p_kw": p_kw,
                "estimated_q_kvar": finite_float(row.get("q_base_kvar"), 0.0),
                "assigned_order": int(order),
                "review_required": review_required,
                "review_reason": review_reason,
                "customer_proxy": 0.0,
                "source_class": "phase3_9_corrected_authoritative_polygon_assignment",
                "truth_status": "synthetic_feeder_group_after_authoritative_secondary_area_assignment_not_observed_cable_truth",
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "feeder_cluster_id",
            "secondary_area_id",
            "feeder_index",
            "demand_point_id",
            "demand_type",
            "cluster_method",
            "assignment_source",
            "cluster_weight",
            "estimated_p_kw",
            "estimated_q_kvar",
            "assigned_order",
            "review_required",
            "review_reason",
            "customer_proxy",
            "source_class",
            "truth_status",
        ],
    )


def finalize_reports() -> None:
    if not POWERFLOW_RESULTS.exists():
        raise FileNotFoundError(f"missing corrected powerflow results: {POWERFLOW_RESULTS}")
    results = pd.read_parquet(POWERFLOW_RESULTS)
    assignment_summary = json.loads(CORRECTED_ASSIGNMENT_SUMMARY_JSON.read_text(encoding="utf-8"))
    topology_qa = json.loads(TOPOLOGY_QA_JSON.read_text(encoding="utf-8")) if TOPOLOGY_QA_JSON.exists() else {}

    pf_report = build_powerflow_report(results, assignment_summary)
    POWERFLOW_REPORT_JSON.write_text(json.dumps(json_safe(pf_report), indent=2), encoding="utf-8")
    POWERFLOW_REPORT_MD.write_text(render_powerflow_report(pf_report), encoding="utf-8")

    diagnosis = build_failure_diagnosis(results, assignment_summary, topology_qa)
    FAILURE_DIAGNOSIS_JSON.write_text(json.dumps(json_safe(diagnosis), indent=2), encoding="utf-8")
    FAILURE_DIAGNOSIS_MD.write_text(render_failure_diagnosis(diagnosis), encoding="utf-8")

    readiness = build_readiness_decision(results, assignment_summary, topology_qa, diagnosis)
    READINESS_JSON.write_text(json.dumps(json_safe(readiness), indent=2), encoding="utf-8")
    READINESS_MD.write_text(render_readiness_decision(readiness), encoding="utf-8")
    print(f"wrote {POWERFLOW_REPORT_MD}")
    print(f"wrote {FAILURE_DIAGNOSIS_MD}")
    print(f"wrote {READINESS_MD}")


def build_powerflow_report(results: pd.DataFrame, assignment_summary: dict[str, Any]) -> dict[str, Any]:
    candidate_count = int(len(results))
    converged_col = "pf_converged" if "pf_converged" in results.columns else "converged"
    phase4_col = "phase4_valid" if "phase4_valid" in results.columns else "label_valid_for_phase4_pilot"
    converged_count = int(results[converged_col].fillna(False).sum()) if converged_col in results.columns else 0
    topology_qa_pass_count = int(results["topology_qa_pass"].fillna(False).sum()) if "topology_qa_pass" in results.columns else 0
    pf_threshold_pass_count = int(results["pf_threshold_pass"].fillna(False).sum()) if "pf_threshold_pass" in results.columns else 0
    qa_pass_count = int(results["qa_pass"].fillna(False).sum()) if "qa_pass" in results.columns else 0
    phase4_valid_count = (
        int(results[phase4_col].fillna(False).sum())
        if phase4_col in results.columns
        else 0
    )
    strict_public_ev_phase4_valid_count = (
        int(results["strict_public_ev_phase4_valid"].fillna(False).sum())
        if "strict_public_ev_phase4_valid" in results.columns
        else 0
    )
    failure_reasons = (
        results["failure_reason"].fillna("passed").astype(str).value_counts().to_dict()
        if "failure_reason" in results.columns
        else {}
    )
    critical = results[
        [
            col
            for col in [
                "secondary_area_id",
                "failure_reason",
                "critical_element_type",
                "critical_element_id",
                "critical_element_source_class",
                "v_min_pu",
                "line_loading_max_percent",
                "trafo_loading_max_percent",
            ]
            if col in results.columns
        ]
    ].to_dict(orient="records")
    return {
        "artifact": "pylovo_corrected_base_powerflow_report",
        "scope": "bounded_20_area_pylovo_backed_pilot_only_corrected_assignment",
        "candidate_count": candidate_count,
        "converged_count": converged_count,
        "topology_qa_pass_count": topology_qa_pass_count,
        "pf_threshold_pass_count": pf_threshold_pass_count,
        "final_qa_pass_count": qa_pass_count,
        "qa_pass_count": qa_pass_count,
        "phase4_valid_count": phase4_valid_count,
        "strict_public_ev_phase4_valid_count": strict_public_ev_phase4_valid_count,
        "failure_reasons": failure_reasons,
        "v_min_pu": finite_float(results["v_min_pu"].min(skipna=True)) if "v_min_pu" in results.columns else None,
        "line_loading_max_percent": finite_float(results["line_loading_max_percent"].max(skipna=True))
        if "line_loading_max_percent" in results.columns
        else None,
        "trafo_loading_max_percent": finite_float(results["trafo_loading_max_percent"].max(skipna=True))
        if "trafo_loading_max_percent" in results.columns
        else None,
        "critical_element_summary": critical,
        "before_after_comparison": {
            "old_converged_count": OLD_CONVERGED_COUNT,
            "old_candidate_count": 20,
            "new_converged_count": converged_count,
            "new_candidate_count": candidate_count,
            "old_qa_pass_count": OLD_QA_PASS_COUNT,
            "new_qa_pass_count": qa_pass_count,
            "new_topology_qa_pass_count": topology_qa_pass_count,
            "new_pf_threshold_pass_count": pf_threshold_pass_count,
            "old_phase4_valid_count": OLD_PHASE4_VALID_COUNT,
            "new_phase4_valid_count": phase4_valid_count,
            "new_strict_public_ev_phase4_valid_count": strict_public_ev_phase4_valid_count,
            "old_public_ev_rows": OLD_PUBLIC_EV_ROWS,
            "old_flagged_public_ev_rows": OLD_FLAGGED_PUBLIC_EV_ROWS,
            "new_public_ev_rows_in_corrected_pilot": assignment_summary["public_evs_production_eligible_in_corrected_pilot"],
            "new_rejected_or_review_public_ev_rows": assignment_summary["public_evs_rejected_or_review"],
        },
        "critical_failed_area_corrections": assignment_summary["critical_failed_area_corrections"],
    }


def render_powerflow_report(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo Corrected Base Powerflow Report",
        "",
        f"- Candidate count: {report['candidate_count']}",
        f"- Converged count: {report['converged_count']}/{report['candidate_count']}",
        f"- Topology QA pass count: {report.get('topology_qa_pass_count', 0)}/{report['candidate_count']}",
        f"- PF threshold pass count: {report.get('pf_threshold_pass_count', 0)}/{report['candidate_count']}",
        f"- Final QA pass count: {report['qa_pass_count']}/{report['candidate_count']}",
        f"- Phase 4 valid count: {report['phase4_valid_count']}/{report['candidate_count']}",
        f"- Strict public-EV Phase 4 valid count: {report.get('strict_public_ev_phase4_valid_count', 0)}/{report['candidate_count']}",
        f"- Minimum voltage: {format_metric(report['v_min_pu'])} pu",
        f"- Maximum line loading: {format_metric(report['line_loading_max_percent'])}%",
        f"- Maximum transformer loading: {format_metric(report['trafo_loading_max_percent'])}%",
        "",
        "## Before vs after",
        "",
    ]
    comparison = report["before_after_comparison"]
    lines.extend(
        [
            f"- Old converged count: {comparison['old_converged_count']}/20",
            f"- New converged count: {comparison['new_converged_count']}/{comparison['new_candidate_count']}",
            f"- Old QA pass count: {comparison['old_qa_pass_count']}/20",
            f"- New topology QA pass count: {comparison.get('new_topology_qa_pass_count', 0)}/{comparison['new_candidate_count']}",
            f"- New PF threshold pass count: {comparison.get('new_pf_threshold_pass_count', 0)}/{comparison['new_candidate_count']}",
            f"- New final QA pass count: {comparison['new_qa_pass_count']}/{comparison['new_candidate_count']}",
            f"- Old Phase 4 valid count: {comparison['old_phase4_valid_count']}/20",
            f"- New Phase 4 valid count: {comparison['new_phase4_valid_count']}/{comparison['new_candidate_count']}",
            f"- New strict public-EV Phase 4 valid count: {comparison.get('new_strict_public_ev_phase4_valid_count', 0)}/{comparison['new_candidate_count']}",
            f"- Old public EV rows: {comparison['old_public_ev_rows']}",
            f"- Old flagged public EV rows: {comparison['old_flagged_public_ev_rows']}",
            f"- New production-eligible public EV rows in corrected 20-area pilot: {comparison['new_public_ev_rows_in_corrected_pilot']}",
            "",
            "## Failure reasons",
            "",
        ]
    )
    for reason, count in report["failure_reasons"].items():
        lines.append(f"- `{reason}`: {count}")
    return "\n".join(lines) + "\n"


def build_failure_diagnosis(
    results: pd.DataFrame,
    assignment_summary: dict[str, Any],
    topology_qa: dict[str, Any],
) -> dict[str, Any]:
    public_ev_counts = assignment_summary["new_public_ev_count_per_area"]
    qa_failures_by_area = qa_failures(topology_qa)
    rows = []
    for row in results.to_dict(orient="records"):
        area_id = str(row.get("secondary_area_id", "")).split(":")[-1]
        qa_pass = bool(row.get("final_qa_pass", row.get("qa_pass")))
        phase4_valid = bool(row.get("phase4_valid", row.get("label_valid_for_phase4_pilot")))
        converged = bool(row.get("pf_converged", row.get("converged")))
        topology_qa_pass = bool(row.get("topology_qa_pass", area_id not in qa_failures_by_area))
        topology_qa_failed = not topology_qa_pass
        pf_threshold_pass = bool(row.get("pf_threshold_pass", qa_pass))
        failed = (not converged) or (not qa_pass) or (not phase4_valid) or topology_qa_failed
        if not failed:
            continue
        root_cause = classify_failure(row, int(public_ev_counts.get(area_id, 0)), qa_failures_by_area.get(area_id, []))
        rows.append(
            {
                "area_id": area_id,
                "secondary_area_id": row.get("secondary_area_id"),
                "topology_candidate_id": row.get("topology_candidate_id"),
                "new_public_ev_count": int(public_ev_counts.get(area_id, 0)),
                "converged": converged,
                "qa_pass": qa_pass,
                "final_qa_pass": qa_pass,
                "topology_qa_pass": topology_qa_pass,
                "pf_threshold_pass": pf_threshold_pass,
                "topology_qa_failed": topology_qa_failed,
                "topology_qa_failed_checks": qa_failures_by_area.get(area_id, []),
                "phase4_valid": phase4_valid,
                "represented_load_count": int(row.get("represented_load_count") or 0),
                "represented_public_ev_load_count": int(row.get("represented_public_ev_load_count") or 0),
                "unreachable_load_bus_count": int(row.get("unreachable_load_bus_count") or 0),
                "unreachable_public_ev_bus_count": int(row.get("unreachable_public_ev_bus_count") or 0),
                "number_of_loads_not_represented_in_pf": int(row.get("number_of_loads_not_represented_in_pf") or 0),
                "failure_reason": row.get("failure_reason"),
                "v_min_pu": row.get("v_min_pu"),
                "line_loading_max_percent": row.get("line_loading_max_percent"),
                "trafo_loading_max_percent": row.get("trafo_loading_max_percent"),
                "critical_element_type": row.get("critical_element_type"),
                "critical_element_id": row.get("critical_element_id"),
                "root_cause_hypothesis": root_cause,
                "recommended_fix": recommended_fix(root_cause),
                "blocks_dashboard_comparison": root_cause in {"feeder_geometry_problem", "service_connector_problem", "remaining_assignment_problem", "load_assignment_remaining_issue"},
                "blocks_phase4_pilot": not phase4_valid,
                "blocks_scaling": root_cause
                in {"remaining_assignment_problem", "transformer_rating_missing_or_wrong", "service_connector_problem", "feeder_geometry_problem", "load_assignment_remaining_issue"},
            }
        )
    return {
        "artifact": "pylovo_corrected_remaining_failure_diagnosis",
        "scope": "bounded_20_area_pylovo_backed_pilot_only_corrected_assignment",
        "failed_candidate_count": len(rows),
        "failures": rows,
    }


def classify_failure(row: dict[str, Any], public_ev_count: int, qa_failures_for_area: list[str]) -> str:
    reason = str(row.get("failure_reason") or "").lower()
    if int(row.get("unreachable_public_ev_bus_count") or 0) > 0:
        return "service_connector_problem"
    if int(row.get("unreachable_load_bus_count") or 0) > 0:
        return "feeder_geometry_problem"
    if int(row.get("number_of_loads_not_represented_in_pf") or 0) > 0:
        return "load_assignment_remaining_issue"
    if int(row.get("represented_load_count") or 0) == 0:
        return "no_represented_production_load"
    if "assignment" in reason:
        return "remaining_assignment_problem"
    if any("public_ev_has_reachable" in item for item in qa_failures_for_area):
        return "service_connector_problem"
    if any("reachable" in item or "disconnected" in item for item in qa_failures_for_area):
        return "feeder_geometry_problem"
    if "powerflow_not_converged" in reason or not bool(row.get("converged")):
        if public_ev_count == 0:
            return "no_public_ev_after_reassignment"
        return "powerflow_nonconverged"
    if any("service" in item for item in qa_failures_for_area):
        return "service_connector_problem"
    if any("geometry" in item or "straight" in item for item in qa_failures_for_area):
        return "feeder_geometry_problem"
    line_loading = finite_float(row.get("line_loading_max_percent"))
    trafo_loading = finite_float(row.get("trafo_loading_max_percent"))
    v_min = finite_float(row.get("v_min_pu"))
    if line_loading is not None and line_loading > 100:
        return "true_line_overload"
    if trafo_loading is not None and trafo_loading > 100:
        return "true_transformer_overload"
    if v_min is not None and v_min < 0.94:
        return "true_voltage_drop"
    if public_ev_count == 0:
        return "no_public_ev_after_reassignment"
    return "review_only_candidate"


def recommended_fix(root_cause: str) -> str:
    return {
        "true_voltage_drop": "Review corrected feeder length, cable assumptions, and LV voltage-drop mitigation.",
        "true_line_overload": "Review cable sizing and feeder split options inside the authoritative area.",
        "true_transformer_overload": "Check UKPN transformer rating and multi-transformer representation before changing thresholds.",
        "powerflow_nonconverged": "Inspect corrected net topology and element parameters; keep PF thresholds unchanged.",
        "transformer_rating_missing_or_wrong": "Repair transformer rating provenance from UKPN secondary-site records.",
        "feeder_geometry_problem": "Inspect road-routed PyLoVo geometry and repeated trunk/service artefacts.",
        "service_connector_problem": "Review long service connectors and demand-to-road snap quality.",
        "remaining_assignment_problem": "Inspect polygon join and boundary-review rows manually.",
        "load_assignment_remaining_issue": "Repair production demand load-bus mapping before any Phase 4 use.",
        "no_represented_production_load": "Keep as dashboard/review only; no production-eligible load is represented in PF.",
        "no_public_ev_after_reassignment": "Treat as not meaningful for public-EV stress; keep for topology/dashboard review only.",
        "review_only_candidate": "Manual map and QA review before Phase 4 use.",
    }.get(root_cause, "Manual review required.")


def qa_failures(topology_qa: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for row in topology_qa.get("checks", []):
        if row.get("status") != "fail":
            continue
        area_id = str(row.get("secondary_area_id") or "").split(":")[-1]
        out.setdefault(area_id, []).append(str(row.get("check_id") or row.get("check_name") or row.get("check") or "qa_fail"))
    return out


def render_failure_diagnosis(report: dict[str, Any]) -> str:
    lines = [
        "# PyLoVo Corrected Remaining Failure Diagnosis",
        "",
        f"- Failed candidate count: {report['failed_candidate_count']}",
        "",
        "| Area | Public EVs | Root cause | Blocks dashboard | Blocks Phase 4 | Blocks scaling |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in report["failures"]:
        lines.append(
            f"| `{row['area_id']}` | {row['new_public_ev_count']} | `{row['root_cause_hypothesis']}` | "
            f"{bool(row['blocks_dashboard_comparison'])} | {bool(row['blocks_phase4_pilot'])} | {bool(row['blocks_scaling'])} |"
        )
    return "\n".join(lines) + "\n"


def build_readiness_decision(
    results: pd.DataFrame,
    assignment_summary: dict[str, Any],
    topology_qa: dict[str, Any],
    diagnosis: dict[str, Any],
) -> dict[str, Any]:
    phase4_col = "phase4_valid" if "phase4_valid" in results.columns else "label_valid_for_phase4_pilot"
    converged_col = "pf_converged" if "pf_converged" in results.columns else "converged"
    phase4_valid = int(results.get(phase4_col, pd.Series(dtype=bool)).fillna(False).sum())
    valid_public_ev_candidates = (
        int(results.get("strict_public_ev_phase4_valid", pd.Series(dtype=bool)).fillna(False).sum())
        if not results.empty
        else 0
    )
    topology_failed_mask = ~results.get("topology_qa_pass", pd.Series(False, index=results.index)).fillna(False).astype(bool)
    topology_failed_count = int(topology_failed_mask.sum()) if not results.empty else 0
    pf_threshold_pass_count = (
        int(results.get("pf_threshold_pass", pd.Series(dtype=bool)).fillna(False).sum())
        if not results.empty
        else 0
    )
    represented_load_count = int(pd.to_numeric(results.get("represented_load_count", pd.Series(dtype=int)), errors="coerce").fillna(0).sum())
    represented_public_ev_count = int(
        pd.to_numeric(results.get("represented_public_ev_load_count", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()
    )
    unreachable_load_bus_count = int(
        pd.to_numeric(results.get("unreachable_load_bus_count", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()
    )
    unreachable_public_ev_bus_count = int(
        pd.to_numeric(results.get("unreachable_public_ev_bus_count", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()
    )
    unrepresented_demand_count = int(
        pd.to_numeric(results.get("number_of_loads_not_represented_in_pf", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()
    )
    excluded_review_load_count = int(
        pd.to_numeric(results.get("excluded_review_load_count", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()
    )
    contradictory_flag_count = int(
        (
            (topology_failed_mask & results.get(phase4_col, pd.Series(False, index=results.index)).fillna(False).astype(bool))
            | (
                (pd.to_numeric(results.get("unreachable_load_bus_count", pd.Series(dtype=int)), errors="coerce").fillna(0) > 0)
                & results.get(phase4_col, pd.Series(False, index=results.index)).fillna(False).astype(bool)
            )
        ).sum()
    ) if not results.empty else 0
    true_pf_failure_count = int(
        (
            results.get(converged_col, pd.Series(False, index=results.index)).fillna(False).astype(bool)
            & results.get("topology_qa_pass", pd.Series(False, index=results.index)).fillna(False).astype(bool)
            & (pd.to_numeric(results.get("represented_load_count", pd.Series(dtype=int)), errors="coerce").fillna(0) > 0)
            & ~results.get("pf_threshold_pass", pd.Series(False, index=results.index)).fillna(False).astype(bool)
        ).sum()
    ) if not results.empty else 0

    mixed_voltage = int(topology_qa.get("mixed_voltage_line_or_service_count", 0) or 0)
    unlabelled_long = int(topology_qa.get("unlabelled_long_straight_feeder_chord_count", 0) or 0) + int(
        topology_qa.get("unlabelled_straight_service_count", 0) or 0
    )
    corrected_counts = assignment_summary["critical_failed_area_corrections"]
    assignment_block_removed = (
        corrected_counts["LPN-S000000008099"]["new_public_ev_count"] <= 3
        and corrected_counts["LPN-S000000021073"]["new_public_ev_count"] <= 2
        and corrected_counts["LPN-S000000022145"]["new_public_ev_count"] == 0
    )

    if not assignment_block_removed:
        verdict = "PYLOVO_CORRECTED_V2_BLOCKED_BY_LOAD_ATTACHMENT"
        next_action = "Repair authoritative polygon-first demand assignment before any further topology work."
    elif contradictory_flag_count:
        verdict = "PYLOVO_CORRECTED_V2_BLOCKED_BY_REPORTING_SEMANTICS"
        next_action = "Repair contradictory QA/Phase 4 flags before consuming this snapshot."
    elif unreachable_load_bus_count or unreachable_public_ev_bus_count or unrepresented_demand_count:
        verdict = "PYLOVO_CORRECTED_V2_BLOCKED_BY_LOAD_ATTACHMENT"
        next_action = "Repair production load attachment; excluded review demand must remain auditable."
    elif topology_failed_count:
        verdict = "PYLOVO_CORRECTED_V2_BLOCKED_BY_TOPOLOGY_CONNECTIVITY"
        next_action = "Repair remaining graph connectivity QA failures before Phase 4 use."
    elif true_pf_failure_count > 0:
        verdict = "PYLOVO_CORRECTED_V2_READY_FOR_TARGETED_PF_REPAIR"
        next_action = "Use fixed semantics and diagnose only the remaining true PF threshold failures; GNN remains blocked."
    elif phase4_valid > 0:
        verdict = "PYLOVO_CORRECTED_V2_READY_FOR_PHASE4_PILOT"
        next_action = "Use only phase4_valid=true candidates for a bounded Phase 4 pilot; GNN remains blocked."
    elif mixed_voltage == 0 and unlabelled_long == 0 and int(results[converged_col].fillna(False).sum()) > 0:
        verdict = "PYLOVO_CORRECTED_V2_READY_FOR_DASHBOARD_COMPARISON"
        next_action = "Proceed with dashboard comparison only; no Phase 4 candidate is valid under fixed semantics."
    elif diagnosis["failed_candidate_count"] > 0:
        verdict = "PYLOVO_CORRECTED_V2_BLOCKED_BY_LOAD_ATTACHMENT"
        next_action = "Repair corrected PyLoVo connector/topology model issues before dashboard comparison or Phase 4."
    else:
        verdict = "PYLOVO_CORRECTED_V2_BLOCKED_BY_LOAD_ATTACHMENT"
        next_action = "Inspect transformer and connector assumptions before Phase 4."

    return {
        "artifact": "pylovo_corrected_assignment_readiness_decision",
        "verdict": verdict,
        "recommended_next_action": next_action,
        "assignment_source": ASSIGNMENT_SOURCE,
        "assignment_block_removed": assignment_block_removed,
        "candidate_count": int(len(results)),
        "converged_count": int(results[converged_col].fillna(False).sum()),
        "topology_qa_pass_count": int(results.get("topology_qa_pass", pd.Series(dtype=bool)).fillna(False).sum()),
        "pf_threshold_pass_count": pf_threshold_pass_count,
        "qa_pass_count": int(results["qa_pass"].fillna(False).sum()),
        "final_qa_pass_count": int(results["qa_pass"].fillna(False).sum()),
        "phase4_valid_count": phase4_valid,
        "strict_qa_passing_public_ev_candidate_count": valid_public_ev_candidates,
        "strict_public_ev_phase4_valid_count": valid_public_ev_candidates,
        "topology_qa_failed_area_count": topology_failed_count,
        "true_pf_failure_count": true_pf_failure_count,
        "represented_load_count": represented_load_count,
        "represented_public_ev_load_count": represented_public_ev_count,
        "unreachable_load_bus_count": unreachable_load_bus_count,
        "unreachable_public_ev_bus_count": unreachable_public_ev_bus_count,
        "unrepresented_demand_count": unrepresented_demand_count,
        "excluded_review_load_count": excluded_review_load_count,
        "contradictory_flag_count": contradictory_flag_count,
        "mixed_voltage_line_or_service_count": mixed_voltage,
        "unlabelled_long_straight_artifact_count": unlabelled_long,
        "gnn_status": "blocked",
        "phase4_status": "do_not_proceed_unless_verdict_allows_it",
    }


def render_readiness_decision(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# PyLoVo Corrected Assignment Readiness Decision",
            "",
            f"- Verdict: `{report['verdict']}`",
            f"- Recommended next action: {report['recommended_next_action']}",
            f"- Assignment block removed: {report['assignment_block_removed']}",
            f"- Candidates: {report['candidate_count']}",
            f"- Converged: {report['converged_count']}",
            f"- Topology QA pass: {report.get('topology_qa_pass_count', 0)}",
            f"- PF threshold pass: {report.get('pf_threshold_pass_count', 0)}",
            f"- Final QA pass: {report['qa_pass_count']}",
            f"- Phase 4 valid: {report['phase4_valid_count']}",
            f"- Strict-QA public-EV candidates: {report['strict_qa_passing_public_ev_candidate_count']}",
            f"- Topology-QA failed areas: {report['topology_qa_failed_area_count']}",
            f"- Unreachable production load buses: {report.get('unreachable_load_bus_count', 0)}",
            f"- Unreachable production public-EV buses: {report.get('unreachable_public_ev_bus_count', 0)}",
            f"- Unrepresented production demand count: {report.get('unrepresented_demand_count', 0)}",
            f"- Excluded review demand count: {report.get('excluded_review_load_count', 0)}",
            f"- Contradictory flags: {report.get('contradictory_flag_count', 0)}",
            "- GNN remains blocked.",
            "",
        ]
    )


def geometry_point(row: Any) -> Point | None:
    geom = getattr(row, "geometry", None) if not isinstance(row, dict) else row.get("geometry")
    if geom is not None and hasattr(geom, "geom_type"):
        if geom.geom_type == "Point":
            return geom
        return geom.centroid
    if geom is not None:
        try:
            parsed = wkb.loads(geom)
            if parsed.geom_type == "Point":
                return parsed
            return parsed.centroid
        except Exception:
            pass
    x = finite_float(getattr(row, "x", None) if not isinstance(row, dict) else row.get("x"))
    y = finite_float(getattr(row, "y", None) if not isinstance(row, dict) else row.get("y"))
    return Point(x, y) if x is not None and y is not None else None


def finite_float(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def format_metric(value: Any) -> str:
    number = finite_float(value)
    if number is None:
        return "n/a"
    return f"{number:.4g}"


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, bytes, str)) else False:
        return None
    return value


if __name__ == "__main__":
    main()
