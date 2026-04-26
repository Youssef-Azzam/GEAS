"""Convert the bounded PyLoVo-backed pilot into Phase 3.9 schema tables.

This module is intentionally scoped to the 20-area Phase 3.9 PyLoVo-backed
pilot. It reads the adapter exports under the pilot snapshot, preserves the
PyLoVo route evidence, and labels every generated route as representative
synthetic topology rather than observed UKPN hidden cable truth.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from shapely import wkb
from shapely.geometry import LineString, Point


REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE39_ROOT = REPO_ROOT / "implementation_root" / "topology" / "phase3_9"
PILOT_ROOT = Path(
    os.environ.get(
        "PHASE39_PYLOVO_PILOT_ROOT",
        str(PHASE39_ROOT / "snapshot=phase39_pylovo_backed_pilot_020"),
    )
).resolve()
PILOT_AREA_WORK = PILOT_ROOT / "area_work"
SOURCE_ROOT = Path(
    os.environ.get(
        "PHASE39_PYLOVO_SOURCE_ROOT",
        str(PHASE39_ROOT / "snapshot=phase39_rehearsal_1000_topology_001"),
    )
).resolve()
SOURCE_AREA_WORK = SOURCE_ROOT / "area_work"
SNAPSHOT_LABEL = os.environ.get("PHASE39_PYLOVO_SNAPSHOT_LABEL", PILOT_ROOT.name.replace("snapshot=", ""))

SCHEMA_COMPLETENESS_MD = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_SCHEMA_COMPLETENESS_MD",
    "pylovo_backed_schema_completeness_report.md",
)
SCHEMA_COMPLETENESS_JSON = PHASE39_ROOT / os.environ.get(
    "PHASE39_PYLOVO_SCHEMA_COMPLETENESS_JSON",
    "pylovo_backed_schema_completeness_report.json",
)

OUTPUT_NODES = PILOT_ROOT / "electrical_nodes.parquet"
OUTPUT_EDGES = PILOT_ROOT / "electrical_edges.parquet"
OUTPUT_CANDIDATES = PILOT_ROOT / "topology_candidates.parquet"
OUTPUT_DEMAND_EVIDENCE = PILOT_ROOT / "pylovo_backed_demand_evidence.parquet"
OUTPUT_UNREPRESENTED_DEMAND = PILOT_ROOT / os.environ.get(
    "PHASE39_PYLOVO_UNREPRESENTED_DEMAND_NAME",
    "corrected_unrepresented_demand_points.parquet",
)

REQUIRED_AREA_FILES = (
    "pylovo_nodes.parquet",
    "pylovo_edges.parquet",
    "pylovo_service_connectors.parquet",
    "pylovo_transformer_links.parquet",
    "pylovo_candidate_summary.parquet",
    "pylovo_run_report.json",
    "pylovo_run_report.md",
)

OPTIONAL_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg")

CANDIDATE_TYPE = os.environ.get("PHASE39_PYLOVO_CANDIDATE_TYPE", "pylovo_backed_street_routed")
ROUTE_TRUTH_STATUS = "synthetic_route_from_pylovo_backed_road_prior_not_observed_cable"
ELECTRICAL_TRUTH_STATUS = "representative_synthetic_lv_topology_not_hidden_ukpn_truth"
NODE_TRUTH_STATUS = "representative_synthetic_lv_node_not_hidden_ukpn_truth"
TRANSFORMER_TYPE_ID = "pylovo_adapter_single_630kVA_11kV_0.4kV"
LV_NOMINAL_KV = 0.4
CONNECTOR_CURRENT_MARGIN = 1.10
MAX_PRODUCTION_SERVICE_CONNECTOR_M = 100.0
SERVICE_ROUTE_TRUTH_STATUS = "synthetic_service_pcc_approximation_not_observed_cable"
BUSBAR_EQUIVALENT = {
    "cable_type_id": "pylovo_adapter_busbar_equivalent",
    "r_ohm_per_km": 0.001,
    "x_ohm_per_km": 0.0001,
    "max_i_ka": 5.0,
}

PYLOVO_CABLES: dict[str, dict[str, Any]] = {
    "NAYY_4_185": {
        "cable_type_id": "pylovo_adapter_NAYY_4_185",
        "r_ohm_per_km": 0.164,
        "x_ohm_per_km": 0.080,
        "max_i_ka": 0.313,
    },
    "NAYY_4_120": {
        "cable_type_id": "pylovo_adapter_NAYY_4_120",
        "r_ohm_per_km": 0.225,
        "x_ohm_per_km": 0.080,
        "max_i_ka": 0.242,
    },
    "NYY_4_70": {
        "cable_type_id": "pylovo_adapter_NYY_4_70",
        "r_ohm_per_km": 0.268,
        "x_ohm_per_km": 0.082,
        "max_i_ka": 0.232,
    },
    "NYY_4_35": {
        "cable_type_id": "pylovo_adapter_NYY_4_35",
        "r_ohm_per_km": 0.524,
        "x_ohm_per_km": 0.085,
        "max_i_ka": 0.159,
    },
    "NYY_4_16": {
        "cable_type_id": "pylovo_adapter_NYY_4_16",
        "r_ohm_per_km": 1.150,
        "x_ohm_per_km": 0.090,
        "max_i_ka": 0.103,
    },
}

LV_MAIN_BASE_CABLE_ID = "NAYY_4_185"


def build_schema_completeness_report() -> dict[str, Any]:
    """Inspect every pilot area and write schema completeness artifacts."""

    area_rows: list[dict[str, Any]] = []
    for area_dir in pilot_area_dirs():
        area_id = area_id_from_dir(area_dir)
        missing_files = [name for name in REQUIRED_AREA_FILES if not (area_dir / name).exists()]
        malformed_files: list[dict[str, str]] = []
        table_metrics: dict[str, Any] = {}
        for name in REQUIRED_AREA_FILES:
            path = area_dir / name
            if not path.exists():
                continue
            if name.endswith(".parquet"):
                try:
                    df = pd.read_parquet(path)
                    table_metrics[f"{name}:row_count"] = int(len(df))
                    table_metrics[f"{name}:columns"] = list(df.columns)
                except Exception as exc:
                    malformed_files.append({"file": name, "error": repr(exc)})
            elif name.endswith(".json"):
                try:
                    json.loads(path.read_text(encoding="utf-8"))
                except Exception as exc:
                    malformed_files.append({"file": name, "error": repr(exc)})
            else:
                try:
                    path.read_text(encoding="utf-8")
                except Exception as exc:
                    malformed_files.append({"file": name, "error": repr(exc)})

        report = load_json(area_dir / "pylovo_run_report.json")
        summary = read_parquet_or_empty(area_dir / "pylovo_candidate_summary.parquet")
        nodes = read_parquet_or_empty(area_dir / "pylovo_nodes.parquet")
        feeders = read_parquet_or_empty(area_dir / "pylovo_edges.parquet")
        services = read_parquet_or_empty(area_dir / "pylovo_service_connectors.parquet")
        transformer_links = read_parquet_or_empty(area_dir / "pylovo_transformer_links.parquet")
        images = [
            str(path)
            for path in sorted(area_dir.iterdir())
            if path.is_file() and path.suffix.lower() in OPTIONAL_IMAGE_SUFFIXES
        ]
        geometry_source = infer_geometry_source(feeders, services, transformer_links)
        coordinate_system = infer_coordinate_system(nodes)
        required_columns_ok = required_pylovo_columns_present(nodes, feeders, services, transformer_links)
        can_convert = bool(not missing_files and not malformed_files and required_columns_ok)
        area_rows.append(
            {
                "area_id": area_id,
                "secondary_area_id": secondary_area_id(area_id),
                "status": "convertible" if can_convert else "not_convertible_review_required",
                "missing_files": missing_files,
                "malformed_files": malformed_files,
                "comparison_images": images,
                "demand_terminals_connected": nested_get(report, ["pylovo", "connected_demand_count"]),
                "demand_terminals_total": nested_get(report, ["pylovo", "total_demand_count"]),
                "service_connectors_count": int(len(services)),
                "feeder_backbone_count": int(len(feeders)),
                "transformer_link_count": int(len(transformer_links)),
                "geometry_source": geometry_source,
                "coordinate_system": coordinate_system,
                "can_convert_to_phase39_electrical_schema": can_convert,
                "table_metrics": table_metrics,
                "pylovo_pandapower_converged": first_value(summary, "pylovo_pandapower_converged"),
            }
        )

    aggregate = {
        "area_count": len(area_rows),
        "missing_file_area_count": sum(1 for row in area_rows if row["missing_files"]),
        "malformed_file_area_count": sum(1 for row in area_rows if row["malformed_files"]),
        "convertible_area_count": sum(1 for row in area_rows if row["can_convert_to_phase39_electrical_schema"]),
        "total_demand_terminals_connected": int(sum(_int(row["demand_terminals_connected"]) for row in area_rows)),
        "total_demand_terminals": int(sum(_int(row["demand_terminals_total"]) for row in area_rows)),
        "total_service_connectors": int(sum(row["service_connectors_count"] for row in area_rows)),
        "total_feeder_backbone_edges": int(sum(row["feeder_backbone_count"] for row in area_rows)),
        "total_transformer_links": int(sum(row["transformer_link_count"] for row in area_rows)),
    }
    report = {
        "artifact": "pylovo_backed_schema_completeness_report",
        "scope": "bounded_20_area_pylovo_backed_pilot_only",
        "pilot_snapshot": str(PILOT_ROOT),
        "aggregate": aggregate,
        "areas": area_rows,
    }
    write_json(SCHEMA_COMPLETENESS_JSON, report)
    SCHEMA_COMPLETENESS_MD.write_text(render_schema_completeness_md(report), encoding="utf-8")
    return report


def convert_pilot_snapshot() -> dict[str, pd.DataFrame]:
    """Write converted standard Phase 3.9 tables for the PyLoVo pilot."""

    all_nodes: list[dict[str, Any]] = []
    all_edges: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    all_demands: list[dict[str, Any]] = []

    for area_dir in pilot_area_dirs():
        area_id = area_id_from_dir(area_dir)
        converted = convert_area(area_dir, area_id)
        all_nodes.extend(converted["nodes"])
        all_edges.extend(converted["edges"])
        all_candidates.append(converted["candidate"])
        all_demands.extend(converted["demand_evidence"])

    nodes_df = pd.DataFrame(all_nodes)
    edges_df = pd.DataFrame(all_edges)
    candidates_df = pd.DataFrame(all_candidates)
    demand_df = pd.DataFrame(all_demands)

    PILOT_ROOT.mkdir(parents=True, exist_ok=True)
    nodes_df.to_parquet(OUTPUT_NODES, index=False)
    edges_df.to_parquet(OUTPUT_EDGES, index=False)
    candidates_df.to_parquet(OUTPUT_CANDIDATES, index=False)
    demand_df.to_parquet(OUTPUT_DEMAND_EVIDENCE, index=False)
    return {
        "nodes": nodes_df,
        "edges": edges_df,
        "candidates": candidates_df,
        "demand_evidence": demand_df,
    }


def convert_area(area_dir: Path, area_id: str) -> dict[str, Any]:
    """Convert one area directory into nodes, edges, candidate, and demand rows."""

    nodes = pd.read_parquet(area_dir / "pylovo_nodes.parquet")
    feeders = pd.read_parquet(area_dir / "pylovo_edges.parquet")
    services = pd.read_parquet(area_dir / "pylovo_service_connectors.parquet")
    transformer_links = pd.read_parquet(area_dir / "pylovo_transformer_links.parquet")
    summary = read_parquet_or_empty(area_dir / "pylovo_candidate_summary.parquet")
    report = load_json(area_dir / "pylovo_run_report.json")
    candidate_id = topology_candidate_id(area_id)
    area_sid = secondary_area_id(area_id)
    anchor = transformer_anchor_row(nodes, transformer_links)
    node_lookup: dict[int, str] = {}
    converted_nodes: list[dict[str, Any]] = []

    anchor_point = point_from_xy(anchor["x"], anchor["y"])
    mv_node_id = f"{candidate_id}:mv_anchor"
    lv_node_id = f"{candidate_id}:lv_transformer_bus"
    converted_nodes.append(
        electrical_node_row(
            node_id=mv_node_id,
            area_sid=area_sid,
            candidate_id=candidate_id,
            bus_role="mv_anchor",
            vn_kv=11.0,
            point=anchor_point,
            source_class="ukpn_secondary_site_mv_anchor_from_phase39_source",
            truth_status="ukpn_anchor_location_inferred_mv_bus_not_lv_cable_truth",
            linked_asset_id=area_id,
            linked_demand_point_id=None,
            geometry_source="phase39_secondary_anchor",
            pylovo_source_id=str(anchor["pylovo_node_id"]),
        )
    )
    converted_nodes.append(
        electrical_node_row(
            node_id=lv_node_id,
            area_sid=area_sid,
            candidate_id=candidate_id,
            bus_role="lv_transformer_bus",
            vn_kv=0.4,
            point=anchor_point,
            source_class="pylovo_backed_transformer_lv_bus_at_phase39_anchor",
            truth_status=NODE_TRUTH_STATUS,
            linked_asset_id=area_id,
            linked_demand_point_id=None,
            geometry_source="pylovo_transformer_anchor_snapped_road_node",
            pylovo_source_id=str(anchor["pylovo_node_id"]),
        )
    )
    node_lookup[int(anchor["pylovo_node_id"])] = lv_node_id

    anchor_id = int(anchor["pylovo_node_id"])
    for row in nodes.to_dict(orient="records"):
        pylovo_id = int(row["pylovo_node_id"])
        if pylovo_id == anchor_id:
            continue
        role = str(row.get("node_role", ""))
        bus_role = "load_bus" if role == "demand_consumer_node" else "lv_feeder_bus"
        point = point_from_xy(row.get("x"), row.get("y"))
        electrical_id = f"{candidate_id}:pylovo_node:{pylovo_id}"
        node_lookup[pylovo_id] = electrical_id
        converted_nodes.append(
            electrical_node_row(
                node_id=electrical_id,
                area_sid=area_sid,
                candidate_id=candidate_id,
                bus_role=bus_role,
                vn_kv=0.4,
                point=point,
                source_class=f"pylovo_backed_{role or 'node'}",
                truth_status=NODE_TRUTH_STATUS,
                linked_asset_id=None,
                linked_demand_point_id=none_if_nan(row.get("linked_demand_point_id")),
                geometry_source="pylovo_adapter_node_geometry",
                pylovo_source_id=str(pylovo_id),
            )
        )

    ensure_endpoint_nodes(
        converted_nodes=converted_nodes,
        node_lookup=node_lookup,
        edge_tables=(feeders, services, transformer_links),
        area_sid=area_sid,
        candidate_id=candidate_id,
    )

    demand_evidence = load_demand_evidence(area_id, services, anchor_point)
    demand_by_id = demand_summary_by_id(demand_evidence)
    converted_edges: list[dict[str, Any]] = [
        transformer_edge_row(area_id, area_sid, candidate_id, mv_node_id, lv_node_id)
    ]
    feeder_edges = edge_rows_from_pylovo_table(
        feeders,
        area_id=area_id,
        area_sid=area_sid,
        candidate_id=candidate_id,
        node_lookup=node_lookup,
        edge_group="feeder",
        demand_by_id=demand_by_id,
    )
    service_edges = edge_rows_from_pylovo_table(
        services,
        area_id=area_id,
        area_sid=area_sid,
        candidate_id=candidate_id,
        node_lookup=node_lookup,
        edge_group="service",
        demand_by_id=demand_by_id,
    )
    converted_edges.extend(feeder_edges)
    converted_edges.extend(service_edges)
    downstream_by_node = downstream_load_by_node(converted_nodes, [*feeder_edges, *service_edges], demand_by_id)
    transformer_connector_edges = edge_rows_from_pylovo_table(
        transformer_links,
        area_id=area_id,
        area_sid=area_sid,
        candidate_id=candidate_id,
        node_lookup=node_lookup,
        edge_group="transformer_to_feeder",
        demand_by_id=demand_by_id,
        downstream_by_node=downstream_by_node,
    )
    if not transformer_connector_edges:
        fallback = fallback_transformer_to_feeder_edges(
            area_id=area_id,
            area_sid=area_sid,
            candidate_id=candidate_id,
            lv_node_id=lv_node_id,
            converted_nodes=converted_nodes,
            lv_edges=[*feeder_edges, *service_edges],
            downstream_by_node=downstream_by_node,
        )
        transformer_connector_edges.extend(fallback)
    converted_edges.extend(transformer_connector_edges)

    candidate = topology_candidate_row(
        area_id=area_id,
        area_sid=area_sid,
        candidate_id=candidate_id,
        summary=summary,
        report=report,
        converted_nodes=converted_nodes,
        converted_edges=converted_edges,
        demand_evidence=demand_evidence,
    )
    return {
        "nodes": converted_nodes,
        "edges": converted_edges,
        "candidate": candidate,
        "demand_evidence": demand_evidence,
    }


def edge_rows_from_pylovo_table(
    df: pd.DataFrame,
    *,
    area_id: str,
    area_sid: str,
    candidate_id: str,
    node_lookup: dict[int, str],
    edge_group: str,
    demand_by_id: dict[str, dict[str, float | bool]] | None = None,
    downstream_by_node: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    service_endpoint_loads = service_loads_by_endpoint(df, demand_by_id or {}) if edge_group == "service" else {}
    for ordinal, row in enumerate(df.to_dict(orient="records")):
        from_node = node_lookup.get(int(row["from_node_id"]))
        to_node = node_lookup.get(int(row["to_node_id"]))
        if not from_node or not to_node:
            continue
        geom = line_from_wkb(row.get("geometry"))
        length_km = geometry_length_km(geom, row.get("length_km"))
        std_type = str(row.get("std_type") or "")
        load_context = edge_load_context(
            row=row,
            edge_group=edge_group,
            from_node=from_node,
            to_node=to_node,
            demand_by_id=demand_by_id or {},
            downstream_by_node=downstream_by_node or {},
            service_endpoint_loads=service_endpoint_loads,
        )
        selected = select_connector_cable(
            load_context["required_current_ka"],
            default_std_type=std_type,
            allow_parallel=edge_group in {"transformer_to_feeder", "service"},
            force_busbar=False,
        )
        cable = selected["cable"]
        edge_directness = _float(row.get("edge_directness"))
        geometry_source = geometry_source_for_edge(edge_group, geom, edge_directness)
        review_reasons = review_reasons_for_edge(edge_group, geom, edge_directness, row)
        if load_context.get("review_reason"):
            review_reasons.append(str(load_context["review_reason"]))
        source_class = {
            "feeder": "pylovo_backed_road_graph_lv_feeder_or_backbone",
            "service": "pylovo_backed_service_connector_pcc_approximation",
            "transformer_to_feeder": "pylovo_backed_transformer_to_feeder_lv_connector",
        }[edge_group]
        element_type = "service" if edge_group == "service" else "line"
        rows.append(
            {
                "electrical_edge_id": f"{candidate_id}:edge:{edge_group}:{ordinal:04d}",
                "topology_candidate_id": candidate_id,
                "secondary_area_id": area_sid,
                "from_node_id": from_node,
                "to_node_id": to_node,
                "element_type": element_type,
                "vn_kv": 0.4,
                "from_vn_kv": 0.4,
                "to_vn_kv": 0.4,
                "length_km": length_km,
                "geometry": geom.wkb if geom is not None else None,
                "r_ohm_per_km": cable["r_ohm_per_km"],
                "x_ohm_per_km": cable["x_ohm_per_km"],
                "max_i_ka": cable["max_i_ka"],
                "cable_type_id": cable["cable_type_id"],
                "selected_cable_type_id": cable["cable_type_id"],
                "parallel_count": selected["parallel_count"],
                "connector_model": load_context["connector_model"],
                "downstream_p_kw": load_context["downstream_p_kw"],
                "downstream_q_kvar": load_context["downstream_q_kvar"],
                "required_current_ka": load_context["required_current_ka"],
                "ampacity_margin": selected["ampacity_margin"],
                "connected_load_kw": load_context["connected_load_kw"],
                "connected_ev_kw": load_context["connected_ev_kw"],
                "service_connector_length_m": load_context["service_connector_length_m"],
                "service_connector_class": load_context["service_connector_class"],
                "voltage_drop_estimate_pu": voltage_drop_estimate_pu(
                    required_current_ka=load_context["required_current_ka"],
                    p_kw=load_context["connected_load_kw"] or load_context["downstream_p_kw"],
                    q_kvar=load_context["downstream_q_kvar"],
                    length_km=length_km,
                    cable=cable,
                ),
                "transformer_type_id": None,
                "transformer_parallel_count": math.nan,
                "transformer_rating_source": None,
                "installation_type": "underground_pylovo_adapter_assumption",
                "source_class": source_class,
                "route_truth_status": SERVICE_ROUTE_TRUTH_STATUS if edge_group == "service" else ROUTE_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "geometry_source": geometry_source,
                "candidate_type": CANDIDATE_TYPE,
                "review_required": bool(review_reasons),
                "review_reason": ";".join(review_reasons),
                "pylovo_source_id": str(row.get("pylovo_edge_id")),
                "pylovo_source_category": edge_group,
                "pylovo_std_type": std_type,
                "pylovo_reported_length_km": _float(row.get("length_km")),
                "geometry_length_m": geometry_length_m(geom),
                "edge_directness": edge_directness,
                "linked_demand_point_id": none_if_nan(row.get("linked_demand_point_id")),
                "generation_stage": f"{SNAPSHOT_LABEL}_conversion",
                "full_scope_truth_status": ELECTRICAL_TRUTH_STATUS,
                "snapshot": SNAPSHOT_LABEL,
            }
        )
    return rows


def fallback_transformer_to_feeder_edges(
    *,
    area_id: str,
    area_sid: str,
    candidate_id: str,
    lv_node_id: str,
    converted_nodes: list[dict[str, Any]],
    lv_edges: list[dict[str, Any]],
    downstream_by_node: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Add missing LV transformer-to-feeder connectors when PyLoVo omits them."""

    node_by_id = {str(row["electrical_node_id"]): row for row in converted_nodes}
    lv_node = node_by_id.get(lv_node_id)
    if lv_node is None:
        return []

    targets = fallback_transformer_connector_targets(lv_node, converted_nodes, lv_edges)
    if not targets:
        return []

    from_point = point_from_xy(lv_node["x"], lv_node["y"])
    rows: list[dict[str, Any]] = []
    for ordinal, target in enumerate(targets):
        target_id = str(target["electrical_node_id"])
        to_point = point_from_xy(target["x"], target["y"])
        geom = LineString([from_point, to_point])
        length_m = max(geometry_length_m(geom), 1.0)
        downstream = downstream_by_node.get(target_id, {"p_kw": 0.0, "q_kvar": 0.0})
        required_current = required_current_ka(downstream["p_kw"], downstream["q_kvar"])
        connector_model = transformer_connector_model(length_m, target, force_busbar=False)
        selected = select_connector_cable(
            required_current,
            default_std_type=LV_MAIN_BASE_CABLE_ID,
            allow_parallel=True,
            force_busbar=connector_model == "busbar_equivalent",
        )
        cable = selected["cable"]
        electrical_edge_id = (
            f"{candidate_id}:edge:transformer_to_feeder:fallback"
            if len(targets) == 1
            else f"{candidate_id}:edge:transformer_to_feeder:fallback:{ordinal:04d}"
        )
        review_reasons = ["fallback_missing_pylovo_transformer_to_feeder_connector"]
        if str(target.get("bus_role")) == "load_bus":
            review_reasons.append("fallback_connector_targets_load_bus_review")
        if length_m > 100.0:
            review_reasons.append("long_transformer_to_feeder_connector_review")
        if connector_model == "review_required":
            review_reasons.append("fallback_connector_route_requires_manual_review")

        rows.append(
            {
                "electrical_edge_id": electrical_edge_id,
                "topology_candidate_id": candidate_id,
                "secondary_area_id": area_sid,
                "from_node_id": lv_node_id,
                "to_node_id": target_id,
                "element_type": "line",
                "vn_kv": LV_NOMINAL_KV,
                "from_vn_kv": LV_NOMINAL_KV,
                "to_vn_kv": LV_NOMINAL_KV,
                "length_km": 0.001 if connector_model == "busbar_equivalent" else length_m / 1000.0,
                "geometry": geom.wkb,
                "r_ohm_per_km": cable["r_ohm_per_km"],
                "x_ohm_per_km": cable["x_ohm_per_km"],
                "max_i_ka": cable["max_i_ka"],
                "cable_type_id": cable["cable_type_id"],
                "selected_cable_type_id": cable["cable_type_id"],
                "parallel_count": selected["parallel_count"],
                "connector_model": connector_model,
                "downstream_p_kw": downstream["p_kw"],
                "downstream_q_kvar": downstream["q_kvar"],
                "required_current_ka": required_current,
                "ampacity_margin": selected["ampacity_margin"],
                "connected_load_kw": math.nan,
                "connected_ev_kw": math.nan,
                "service_connector_length_m": math.nan,
                "service_connector_class": None,
                "voltage_drop_estimate_pu": voltage_drop_estimate_pu(
                    required_current_ka=required_current,
                    p_kw=downstream["p_kw"],
                    q_kvar=downstream["q_kvar"],
                    length_km=length_m / 1000.0,
                    cable=cable,
                ),
                "transformer_type_id": None,
                "transformer_parallel_count": math.nan,
                "transformer_rating_source": None,
                "installation_type": "substation_busbar" if connector_model == "busbar_equivalent" else "underground_pylovo_adapter_assumption",
                "source_class": "pylovo_backed_transformer_to_feeder_lv_connector",
                "route_truth_status": ROUTE_TRUTH_STATUS,
                "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
                "geometry_source": "fallback_nearest_reachable_transformer_to_feeder_connector",
                "candidate_type": CANDIDATE_TYPE,
                "review_required": True,
                "review_reason": ";".join(review_reasons),
                "pylovo_source_id": area_id,
                "pylovo_source_category": "transformer_to_feeder",
                "pylovo_std_type": cable["cable_type_id"],
                "pylovo_reported_length_km": length_m / 1000.0,
                "geometry_length_m": length_m,
                "edge_directness": 1.0,
                "linked_demand_point_id": None,
                "generation_stage": f"{SNAPSHOT_LABEL}_conversion",
                "full_scope_truth_status": ELECTRICAL_TRUTH_STATUS,
                "snapshot": SNAPSHOT_LABEL,
            }
        )
    return rows


def nearest_transformer_connector_target(
    lv_node: dict[str, Any],
    converted_nodes: list[dict[str, Any]],
) -> dict[str, Any] | None:
    preferred_roles = ("lv_feeder_bus", "load_bus")
    candidates = [
        row
        for row in converted_nodes
        if str(row.get("electrical_node_id")) != str(lv_node.get("electrical_node_id"))
        and str(row.get("bus_role")) in preferred_roles
        and _float(row.get("x")) is not None
        and _float(row.get("y")) is not None
    ]
    if not candidates:
        return None

    lv_point = point_from_xy(lv_node["x"], lv_node["y"])

    def rank(row: dict[str, Any]) -> tuple[int, float, str]:
        role_penalty = 0 if str(row.get("bus_role")) == "lv_feeder_bus" else 1
        point = point_from_xy(row["x"], row["y"])
        return role_penalty, float(lv_point.distance(point)), str(row["electrical_node_id"])

    return min(candidates, key=rank)


def fallback_transformer_connector_targets(
    lv_node: dict[str, Any],
    converted_nodes: list[dict[str, Any]],
    lv_edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one target per disconnected LV feeder/service island."""

    node_by_id = {str(row["electrical_node_id"]): row for row in converted_nodes}
    adjacency: dict[str, set[str]] = {}
    for edge in lv_edges:
        from_id = str(edge.get("from_node_id") or "")
        to_id = str(edge.get("to_node_id") or "")
        if not from_id or not to_id:
            continue
        adjacency.setdefault(from_id, set()).add(to_id)
        adjacency.setdefault(to_id, set()).add(from_id)

    candidates = [
        row
        for row in converted_nodes
        if str(row.get("electrical_node_id")) != str(lv_node.get("electrical_node_id"))
        and str(row.get("bus_role")) in {"lv_feeder_bus", "load_bus"}
        and _float(row.get("x")) is not None
        and _float(row.get("y")) is not None
    ]
    if not candidates:
        return []

    seen: set[str] = set()
    targets: list[dict[str, Any]] = []
    for candidate in candidates:
        node_id = str(candidate["electrical_node_id"])
        if node_id in seen:
            continue
        component = connected_node_component(adjacency, node_id)
        seen.update(component)
        component_nodes = [node_by_id[item] for item in component if item in node_by_id]
        if not component_nodes:
            component_nodes = [candidate]
        targets.append(nearest_transformer_connector_target(lv_node, component_nodes) or candidate)

    return sorted(
        targets,
        key=lambda row: float(point_from_xy(lv_node["x"], lv_node["y"]).distance(point_from_xy(row["x"], row["y"]))),
    )


def connected_node_component(adjacency: dict[str, set[str]], start: str) -> set[str]:
    if start not in adjacency:
        return {start}
    seen = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for neighbour in adjacency.get(current, set()):
            if neighbour in seen:
                continue
            seen.add(neighbour)
            stack.append(neighbour)
    return seen


def transformer_edge_row(area_id: str, area_sid: str, candidate_id: str, mv_node_id: str, lv_node_id: str) -> dict[str, Any]:
    return {
        "electrical_edge_id": f"{candidate_id}:edge:transformer",
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_sid,
        "from_node_id": mv_node_id,
        "to_node_id": lv_node_id,
        "element_type": "transformer",
        "vn_kv": math.nan,
        "from_vn_kv": 11.0,
        "to_vn_kv": 0.4,
        "length_km": 0.0,
        "geometry": LineString().wkb,
        "r_ohm_per_km": math.nan,
        "x_ohm_per_km": math.nan,
        "max_i_ka": math.nan,
        "cable_type_id": None,
        "transformer_type_id": TRANSFORMER_TYPE_ID,
        "transformer_parallel_count": 1,
        "transformer_rating_source": "pylovo_adapter_single_630kva_assumption",
        "installation_type": "substation_transformer",
        "source_class": "ukpn_anchor_with_pylovo_adapter_catalogue_transformer_candidate",
        "route_truth_status": "not_routed_transformer_transition",
        "electrical_truth_status": "synthetic_transformer_metadata_at_phase39_secondary_anchor_not_hidden_ukpn_truth",
        "geometry_source": "phase39_secondary_anchor_transformer_transition",
        "candidate_type": CANDIDATE_TYPE,
        "review_required": True,
        "review_reason": "transformer_rating_from_pylovo_adapter_default_630kva_requires_asset_review",
        "pylovo_source_id": area_id,
        "pylovo_source_category": "transformer",
        "pylovo_std_type": None,
        "pylovo_reported_length_km": 0.0,
        "geometry_length_m": 0.0,
        "edge_directness": None,
        "linked_demand_point_id": None,
        "generation_stage": f"{SNAPSHOT_LABEL}_conversion",
        "full_scope_truth_status": ELECTRICAL_TRUTH_STATUS,
        "snapshot": SNAPSHOT_LABEL,
    }


def electrical_node_row(
    *,
    node_id: str,
    area_sid: str,
    candidate_id: str,
    bus_role: str,
    vn_kv: float,
    point: Point,
    source_class: str,
    truth_status: str,
    linked_asset_id: str | None,
    linked_demand_point_id: str | None,
    geometry_source: str,
    pylovo_source_id: str | None,
) -> dict[str, Any]:
    return {
        "electrical_node_id": node_id,
        "secondary_area_id": area_sid,
        "topology_candidate_id": candidate_id,
        "bus_role": bus_role,
        "vn_kv": vn_kv,
        "x": float(point.x),
        "y": float(point.y),
        "geometry": point.wkb,
        "source_class": source_class,
        "truth_status": truth_status,
        "linked_asset_id": linked_asset_id,
        "linked_demand_point_id": linked_demand_point_id,
        "geometry_source": geometry_source,
        "pylovo_source_id": pylovo_source_id,
        "generation_stage": f"{SNAPSHOT_LABEL}_conversion",
        "full_scope_truth_status": ELECTRICAL_TRUTH_STATUS,
        "snapshot": SNAPSHOT_LABEL,
    }


def ensure_endpoint_nodes(
    *,
    converted_nodes: list[dict[str, Any]],
    node_lookup: dict[int, str],
    edge_tables: tuple[pd.DataFrame, ...],
    area_sid: str,
    candidate_id: str,
) -> None:
    existing = set(node_lookup)
    for table in edge_tables:
        for row in table.to_dict(orient="records"):
            geom = line_from_wkb(row.get("geometry"))
            for endpoint_key, coord_index in (("from_node_id", 0), ("to_node_id", -1)):
                pylovo_id = int(row[endpoint_key])
                if pylovo_id in existing:
                    continue
                point = point_from_line_endpoint(geom, coord_index)
                node_id = f"{candidate_id}:pylovo_node:{pylovo_id}:reconstructed"
                node_lookup[pylovo_id] = node_id
                existing.add(pylovo_id)
                converted_nodes.append(
                    electrical_node_row(
                        node_id=node_id,
                        area_sid=area_sid,
                        candidate_id=candidate_id,
                        bus_role="load_bus" if pylovo_id >= 1_000_000 else "lv_feeder_bus",
                        vn_kv=0.4,
                        point=point,
                        source_class="pylovo_backed_reconstructed_endpoint_node",
                        truth_status=NODE_TRUTH_STATUS,
                        linked_asset_id=None,
                        linked_demand_point_id=none_if_nan(row.get("linked_demand_point_id")),
                        geometry_source="pylovo_edge_endpoint_reconstruction",
                        pylovo_source_id=str(pylovo_id),
                    )
                )


def topology_candidate_row(
    *,
    area_id: str,
    area_sid: str,
    candidate_id: str,
    summary: pd.DataFrame,
    report: dict[str, Any],
    converted_nodes: list[dict[str, Any]],
    converted_edges: list[dict[str, Any]],
    demand_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    demand_count = len(demand_evidence)
    public_ev_count = sum(1 for row in demand_evidence if row.get("demand_type") == "public_ev")
    total_p = sum(_float(row.get("p_base_kw")) or 0.0 for row in demand_evidence)
    total_q = sum(_float(row.get("q_base_kvar")) or 0.0 for row in demand_evidence)
    edge_df = pd.DataFrame(converted_edges)
    return {
        "topology_candidate_id": candidate_id,
        "secondary_area_id": area_sid,
        "candidate_type": CANDIDATE_TYPE,
        "candidate_rank": 1,
        "constructor_name": "phase3_9_pylovo_backed_generator",
        "base_feeder_count": int((edge_df.get("pylovo_source_category", pd.Series(dtype=str)) == "feeder").sum()),
        "candidate_feeder_count": int((edge_df.get("pylovo_source_category", pd.Series(dtype=str)) == "feeder").sum()),
        "demand_point_count": demand_count,
        "estimated_p_kw": total_p,
        "estimated_q_kvar": total_q,
        "public_ev_count": public_ev_count,
        "onan_kva_total": 630.0,
        "feeder_backbone_count": int((edge_df.get("pylovo_source_category", pd.Series(dtype=str)) == "feeder").sum()),
        "service_connector_count": int((edge_df.get("pylovo_source_category", pd.Series(dtype=str)) == "service").sum()),
        "transformer_link_count": int((edge_df.get("pylovo_source_category", pd.Series(dtype=str)) == "transformer_to_feeder").sum()),
        "production_label_allowed": False,
        "dashboard_comparison_label_allowed": True,
        "baseline_existing_grid_candidate": False,
        "review_only": True,
        "description": "PyLoVo-backed road-routed representative LV geometry candidate for bounded Phase 3.9 electrical QA.",
        "source_class": "phase3_9_pylovo_backed_candidate_profile",
        "route_truth_status": ROUTE_TRUTH_STATUS,
        "electrical_truth_status": ELECTRICAL_TRUTH_STATUS,
        "geometry_source": "original_pylovo_install_cables_phase39_adapter",
        "review_required": True,
        "review_reason": "bounded_pilot_not_production;not_observed_ukpn_hidden_cable_truth;transformer_and_cable_metadata_require_electrical_qa",
        "can_convert_to_phase39_electrical_schema": True,
        "pylovo_pandapower_converged": first_value(summary, "pylovo_pandapower_converged", nested_get(report, ["pylovo", "pandapower_converged"])),
        "pylovo_min_voltage_pu": first_value(summary, "pylovo_min_voltage_pu", nested_get(report, ["pylovo", "min_voltage_pu"])),
        "pylovo_max_voltage_pu": first_value(summary, "pylovo_max_voltage_pu", nested_get(report, ["pylovo", "max_voltage_pu"])),
        "pylovo_max_line_loading_percent": first_value(summary, "pylovo_max_line_loading_percent", nested_get(report, ["pylovo", "max_line_loading_percent"])),
        "pylovo_max_transformer_loading_percent": first_value(summary, "pylovo_max_transformer_loading_percent", nested_get(report, ["pylovo", "max_transformer_loading_percent"])),
        "rnm_candidate_path": first_value(summary, "rnm_candidate_path", nested_get(report, ["rnm_lite", "candidate_path"])),
        "rnm_pandapower_converged": first_value(summary, "rnm_pandapower_converged", nested_get(report, ["rnm_lite", "pandapower_converged"])),
        "rnm_min_voltage_pu": first_value(summary, "rnm_min_voltage_pu", nested_get(report, ["rnm_lite", "min_voltage_pu"])),
        "rnm_max_voltage_pu": first_value(summary, "rnm_max_voltage_pu", nested_get(report, ["rnm_lite", "max_voltage_pu"])),
        "rnm_max_line_loading_percent": first_value(summary, "rnm_max_line_loading_percent", nested_get(report, ["rnm_lite", "max_line_loading_percent"])),
        "rnm_max_transformer_loading_percent": first_value(summary, "rnm_max_transformer_loading_percent", nested_get(report, ["rnm_lite", "max_transformer_loading_percent"])),
        "generation_stage": f"{SNAPSHOT_LABEL}_conversion",
        "full_scope_truth_status": ELECTRICAL_TRUTH_STATUS,
        "snapshot": SNAPSHOT_LABEL,
    }


def demand_summary_by_id(demand_evidence: list[dict[str, Any]]) -> dict[str, dict[str, float | bool]]:
    summaries: dict[str, dict[str, float | bool]] = {}
    for row in demand_evidence:
        demand_id = str(row.get("demand_point_id") or "")
        if not demand_id:
            continue
        p_kw = _float(row.get("p_base_kw")) or 0.0
        q_kvar = _float(row.get("q_base_kvar")) or 0.0
        is_public_ev = str(row.get("demand_type") or "") == "public_ev"
        summaries[demand_id] = {
            "p_kw": p_kw,
            "q_kvar": q_kvar,
            "ev_kw": p_kw if is_public_ev else 0.0,
            "is_public_ev": is_public_ev,
            "review_required": bool(row.get("review_required")),
        }
    return summaries


def service_loads_by_endpoint(
    services: pd.DataFrame,
    demand_by_id: dict[str, dict[str, float | bool]],
) -> dict[tuple[str, str], dict[str, float]]:
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for row in services.to_dict(orient="records"):
        demand_id = str(none_if_nan(row.get("linked_demand_point_id")) or "")
        if not demand_id:
            continue
        summary = demand_by_id.get(demand_id)
        if summary is None:
            continue
        key = endpoint_key(row.get("from_node_id"), row.get("to_node_id"))
        out = grouped.setdefault(key, {"p_kw": 0.0, "q_kvar": 0.0, "ev_kw": 0.0})
        out["p_kw"] += float(summary["p_kw"])
        out["q_kvar"] += float(summary["q_kvar"])
        out["ev_kw"] += float(summary["ev_kw"])
    return grouped


def endpoint_key(left: Any, right: Any) -> tuple[str, str]:
    return tuple(sorted([str(left), str(right)]))


def edge_load_context(
    *,
    row: dict[str, Any],
    edge_group: str,
    from_node: str,
    to_node: str,
    demand_by_id: dict[str, dict[str, float | bool]],
    downstream_by_node: dict[str, dict[str, float]],
    service_endpoint_loads: dict[tuple[str, str], dict[str, float]],
) -> dict[str, Any]:
    length_m = geometry_length_m(line_from_wkb(row.get("geometry")))
    if edge_group == "service":
        linked_id = str(none_if_nan(row.get("linked_demand_point_id")) or "")
        endpoint_load = service_endpoint_loads.get(endpoint_key(row.get("from_node_id"), row.get("to_node_id")), {})
        own_load = demand_by_id.get(linked_id, {})
        connected_load_kw = float(endpoint_load.get("p_kw", own_load.get("p_kw", 0.0) or 0.0))
        connected_q_kvar = float(endpoint_load.get("q_kvar", own_load.get("q_kvar", 0.0) or 0.0))
        connected_ev_kw = float(endpoint_load.get("ev_kw", own_load.get("ev_kw", 0.0) or 0.0))
        service_class = "normal_service_pcc_connector"
        review_reason = ""
        if length_m > MAX_PRODUCTION_SERVICE_CONNECTOR_M:
            service_class = "long_service_pcc_review_required"
            review_reason = "long_service_connector_review"
        elif connected_ev_kw > 0.0 or len(endpoint_load) > 0:
            service_class = "sized_service_pcc_connector"
        return {
            "connector_model": "service_pcc_connector",
            "downstream_p_kw": connected_load_kw,
            "downstream_q_kvar": connected_q_kvar,
            "required_current_ka": required_current_ka(connected_load_kw, connected_q_kvar),
            "connected_load_kw": connected_load_kw,
            "connected_ev_kw": connected_ev_kw,
            "service_connector_length_m": length_m,
            "service_connector_class": service_class,
            "review_reason": review_reason,
        }
    if edge_group == "transformer_to_feeder":
        downstream = downstream_by_node.get(to_node, {"p_kw": 0.0, "q_kvar": 0.0})
        return {
            "connector_model": transformer_connector_model(length_m, {}, force_busbar=False),
            "downstream_p_kw": downstream["p_kw"],
            "downstream_q_kvar": downstream["q_kvar"],
            "required_current_ka": required_current_ka(downstream["p_kw"], downstream["q_kvar"]),
            "connected_load_kw": math.nan,
            "connected_ev_kw": math.nan,
            "service_connector_length_m": math.nan,
            "service_connector_class": None,
            "review_reason": "transformer_to_feeder_connector_route_review" if length_m > 250.0 else "",
        }
    return {
        "connector_model": None,
        "downstream_p_kw": math.nan,
        "downstream_q_kvar": math.nan,
        "required_current_ka": math.nan,
        "connected_load_kw": math.nan,
        "connected_ev_kw": math.nan,
        "service_connector_length_m": math.nan,
        "service_connector_class": None,
        "review_reason": "",
    }


def downstream_load_by_node(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    demand_by_id: dict[str, dict[str, float | bool]],
) -> dict[str, dict[str, float]]:
    node_by_id = {str(row["electrical_node_id"]): row for row in nodes}
    load_by_node: dict[str, dict[str, float]] = {}
    for node in nodes:
        demand_id = str(none_if_nan(node.get("linked_demand_point_id")) or "")
        if not demand_id:
            continue
        summary = demand_by_id.get(demand_id)
        if summary is None or bool(summary.get("review_required")):
            continue
        load_by_node[str(node["electrical_node_id"])] = {
            "p_kw": float(summary["p_kw"]),
            "q_kvar": float(summary["q_kvar"]),
        }

    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        from_id = str(edge.get("from_node_id") or "")
        to_id = str(edge.get("to_node_id") or "")
        if not from_id or not to_id:
            continue
        adjacency.setdefault(from_id, set()).add(to_id)
        adjacency.setdefault(to_id, set()).add(from_id)

    out: dict[str, dict[str, float]] = {}
    for node_id in node_by_id:
        component = connected_node_component(adjacency, node_id)
        p_kw = sum(load_by_node.get(item, {}).get("p_kw", 0.0) for item in component)
        q_kvar = sum(load_by_node.get(item, {}).get("q_kvar", 0.0) for item in component)
        out[node_id] = {"p_kw": p_kw, "q_kvar": q_kvar}
    return out


def required_current_ka(p_kw: Any, q_kvar: Any) -> float:
    p_value = _float(p_kw) or 0.0
    q_value = _float(q_kvar) or 0.0
    s_kva = math.hypot(p_value, q_value)
    if s_kva <= 0:
        return 0.0
    return s_kva / (math.sqrt(3.0) * LV_NOMINAL_KV * 1000.0)


def select_connector_cable(
    required_ka: Any,
    *,
    default_std_type: str,
    allow_parallel: bool,
    force_busbar: bool,
) -> dict[str, Any]:
    required = _float(required_ka) or 0.0
    if force_busbar:
        cable = BUSBAR_EQUIVALENT.copy()
        return {
            "cable": cable,
            "parallel_count": 1,
            "ampacity_margin": ampacity_margin(cable["max_i_ka"], required),
        }
    default = cable_for_std_type(default_std_type or "NYY_4_70")
    if required <= 0:
        return {
            "cable": default.copy(),
            "parallel_count": 1,
            "ampacity_margin": 0.0,
        }

    for cable in sorted(PYLOVO_CABLES.values(), key=lambda item: item["max_i_ka"]):
        if cable["max_i_ka"] >= required * CONNECTOR_CURRENT_MARGIN:
            return {
                "cable": cable.copy(),
                "parallel_count": 1,
                "ampacity_margin": ampacity_margin(cable["max_i_ka"], required),
            }

    if allow_parallel:
        base = PYLOVO_CABLES[LV_MAIN_BASE_CABLE_ID]
        parallel = max(2, int(math.ceil(required * CONNECTOR_CURRENT_MARGIN / base["max_i_ka"])))
        cable = {
            "cable_type_id": f"{base['cable_type_id']}_parallel_{parallel}x",
            "r_ohm_per_km": base["r_ohm_per_km"] / parallel,
            "x_ohm_per_km": base["x_ohm_per_km"] / parallel,
            "max_i_ka": base["max_i_ka"] * parallel,
        }
        return {
            "cable": cable,
            "parallel_count": parallel,
            "ampacity_margin": ampacity_margin(cable["max_i_ka"], required),
        }

    largest = max(PYLOVO_CABLES.values(), key=lambda item: item["max_i_ka"])
    return {
        "cable": largest.copy(),
        "parallel_count": 1,
        "ampacity_margin": ampacity_margin(largest["max_i_ka"], required),
    }


def ampacity_margin(max_i_ka: Any, required_ka: Any) -> float | None:
    required = _float(required_ka) or 0.0
    max_i = _float(max_i_ka) or 0.0
    if required <= 0:
        return 0.0
    return (max_i - required) / required


def transformer_connector_model(length_m: float, target: dict[str, Any], *, force_busbar: bool) -> str:
    if force_busbar or length_m <= 5.0:
        return "busbar_equivalent"
    if str(target.get("bus_role")) == "load_bus":
        return "review_required"
    return "lv_main_cable"


def voltage_drop_estimate_pu(
    *,
    required_current_ka: Any,
    p_kw: Any,
    q_kvar: Any,
    length_km: float,
    cable: dict[str, Any],
) -> float | None:
    current = _float(required_current_ka) or 0.0
    if current <= 0 or length_km <= 0:
        return 0.0
    p_value = _float(p_kw) or 0.0
    q_value = _float(q_kvar) or 0.0
    apparent = math.hypot(p_value, q_value)
    if apparent <= 0:
        return 0.0
    cos_phi = p_value / apparent
    sin_phi = q_value / apparent
    impedance = (float(cable["r_ohm_per_km"]) * cos_phi + float(cable["x_ohm_per_km"]) * sin_phi) * length_km
    return math.sqrt(3.0) * current * impedance / LV_NOMINAL_KV


def load_demand_evidence(area_id: str, services: pd.DataFrame, transformer_point: Point) -> list[dict[str, Any]]:
    pilot_routing = PILOT_AREA_WORK / f"phase3_9_secondary_area_{area_id}" / "routing"
    source_routing = SOURCE_AREA_WORK / f"phase3_9_secondary_area_{area_id}" / "routing"
    routing = pilot_routing if pilot_routing.exists() else source_routing
    clusters = read_parquet_or_empty(routing / "feeder_clusters.parquet")
    snaps = read_parquet_or_empty(routing / "road_snap_points.parquet")
    service_by_demand = {
        str(row["linked_demand_point_id"]): row
        for row in services.to_dict(orient="records")
        if none_if_nan(row.get("linked_demand_point_id"))
    }
    snap_by_demand = {
        str(row["demand_point_id"]): row
        for row in snaps.to_dict(orient="records")
        if none_if_nan(row.get("demand_point_id"))
    }
    rows: list[dict[str, Any]] = []
    for cluster in clusters.to_dict(orient="records"):
        demand_id = str(cluster["demand_point_id"])
        service = service_by_demand.get(demand_id, {})
        snap = snap_by_demand.get(demand_id, {})
        demand_point = demand_point_from_service_or_snap(service, snap)
        service_length_m = _float(service.get("geometry_length_m"))
        missing_service_connector = demand_id not in service_by_demand
        long_service_connector = bool(service_length_m is not None and service_length_m > MAX_PRODUCTION_SERVICE_CONNECTOR_M)
        review_required = (
            bool(cluster.get("review_required"))
            or bool(snap.get("review_required"))
            or missing_service_connector
            or long_service_connector
        )
        rows.append(
            {
                "source_asset_id": demand_id,
                "demand_point_id": demand_id,
                "secondary_area_id": secondary_area_id(area_id),
                "area_id": area_id,
                "demand_type": str(cluster.get("demand_type") or ""),
                "assignment_method": str(cluster.get("cluster_method") or snap.get("snap_method") or "phase39_area_work_reconstruction"),
                "assigned_area_source": str(cluster.get("assignment_source") or "phase3_9_area_work_feeder_clusters"),
                "distance_to_area_boundary_m": math.nan,
                "distance_to_transformer_m": float(transformer_point.distance(demand_point)) if demand_point else math.nan,
                "nearest_road_snap_distance_m": _float(snap.get("snap_distance_m")),
                "nearest_pylovo_branch_distance_m": service_length_m,
                "is_boundary_near": "boundary" in str(cluster.get("review_reason") or "").lower(),
                "is_outside_area": "outside_secondary_area" in str(cluster.get("review_reason") or "").lower(),
                "public_ev_capacity_kw": math.nan,
                "p_base_kw": _float(cluster.get("estimated_p_kw")) or 0.0,
                "q_base_kvar": _float(cluster.get("estimated_q_kvar")) or 0.0,
                "feeder_index": _int(cluster.get("feeder_index")),
                "review_required": review_required,
                "review_reason": ";".join(
                    part
                    for part in [
                        str(cluster.get("review_reason") or ""),
                        str(snap.get("review_reason") or ""),
                        "missing_pylovo_service_connector" if missing_service_connector else "",
                        "long_service_connector_review" if long_service_connector else "",
                        "public_ev_capacity_missing_from_area_work_reconstruction"
                        if str(cluster.get("demand_type") or "") == "public_ev"
                        else "",
                    ]
                    if part
                ),
                "source_class": str(cluster.get("source_class") or "phase3_9_area_work_feeder_cluster"),
                "truth_status": str(cluster.get("truth_status") or ELECTRICAL_TRUTH_STATUS),
                "geometry": demand_point.wkb if demand_point else None,
                "x": float(demand_point.x) if demand_point else math.nan,
                "y": float(demand_point.y) if demand_point else math.nan,
            }
        )

    if rows:
        return rows

    for demand_id, service in service_by_demand.items():
        point = demand_point_from_service_or_snap(service, {})
        rows.append(
            {
                "source_asset_id": demand_id,
                "demand_point_id": demand_id,
                "secondary_area_id": secondary_area_id(area_id),
                "area_id": area_id,
                "demand_type": "unknown",
                "assignment_method": "pylovo_service_connector_without_feeder_cluster",
                "assigned_area_source": "pylovo_service_connectors",
                "distance_to_area_boundary_m": math.nan,
                "distance_to_transformer_m": float(transformer_point.distance(point)) if point else math.nan,
                "nearest_road_snap_distance_m": math.nan,
                "nearest_pylovo_branch_distance_m": _float(service.get("geometry_length_m")),
                "is_boundary_near": False,
                "is_outside_area": False,
                "public_ev_capacity_kw": math.nan,
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
                "feeder_index": -1,
                "review_required": True,
                "review_reason": "missing_feeder_cluster_load_evidence",
                "source_class": "pylovo_service_connector",
                "truth_status": ELECTRICAL_TRUTH_STATUS,
                "geometry": point.wkb if point else None,
                "x": float(point.x) if point else math.nan,
                "y": float(point.y) if point else math.nan,
            }
        )
    return rows


def demand_point_from_service_or_snap(service: dict[str, Any], snap: dict[str, Any]) -> Point | None:
    geom = line_from_wkb(service.get("geometry"))
    if geom and not geom.is_empty:
        coords = list(geom.coords)
        if coords:
            return Point(coords[-1])
    point = point_from_wkb(snap.get("geometry"))
    return point


def pilot_area_dirs() -> list[Path]:
    if not PILOT_AREA_WORK.exists():
        return []
    return sorted(path for path in PILOT_AREA_WORK.iterdir() if path.is_dir() and path.name.startswith("phase3_9_secondary_area_"))


def area_id_from_dir(area_dir: Path) -> str:
    return area_dir.name.replace("phase3_9_secondary_area_", "")


def secondary_area_id(area_id: str) -> str:
    return f"phase3_9_secondary_area:{area_id}"


def topology_candidate_id(area_id: str) -> str:
    return f"phase3_9_topology:{secondary_area_id(area_id)}:{CANDIDATE_TYPE}"


def read_parquet_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2), encoding="utf-8")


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
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, bytes, str)) else False:
        return None
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            return str(value)
    return value


def nested_get(value: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def first_value(df: pd.DataFrame, column: str, default: Any = None) -> Any:
    if df.empty or column not in df.columns:
        return default
    value = df.iloc[0][column]
    return none_if_nan(value)


def none_if_nan(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        return value
    return value


def _float(value: Any) -> float | None:
    value = none_if_nan(value)
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _int(value: Any) -> int:
    value = none_if_nan(value)
    if value is None:
        return 0
    try:
        return int(value)
    except Exception:
        return 0


def point_from_xy(x: Any, y: Any) -> Point:
    return Point(float(x), float(y))


def point_from_wkb(value: Any) -> Point | None:
    if value is None:
        return None
    try:
        geom = wkb.loads(value)
    except Exception:
        return None
    if isinstance(geom, Point) and not geom.is_empty:
        return geom
    return None


def line_from_wkb(value: Any) -> LineString | None:
    if value is None:
        return None
    try:
        geom = wkb.loads(value)
    except Exception:
        return None
    if isinstance(geom, LineString) and not geom.is_empty:
        return geom
    return None


def point_from_line_endpoint(line: LineString | None, coord_index: int) -> Point:
    if line is None or line.is_empty:
        return Point(0.0, 0.0)
    coords = list(line.coords)
    return Point(coords[coord_index])


def geometry_length_m(line: LineString | None) -> float:
    if line is None or line.is_empty:
        return 0.0
    return float(line.length)


def geometry_length_km(line: LineString | None, fallback: Any) -> float:
    length_m = geometry_length_m(line)
    if length_m > 0:
        return length_m / 1000.0
    fallback_value = _float(fallback)
    return fallback_value if fallback_value and fallback_value > 0 else 0.001


def transformer_anchor_row(nodes: pd.DataFrame, transformer_links: pd.DataFrame) -> dict[str, Any]:
    anchors = nodes[nodes["node_role"].astype(str).eq("transformer_anchor_snapped_road_node")]
    if not anchors.empty:
        return anchors.iloc[0].to_dict()
    if not transformer_links.empty:
        from_id = int(transformer_links.iloc[0]["from_node_id"])
        matched = nodes[nodes["pylovo_node_id"].astype(int).eq(from_id)]
        if not matched.empty:
            return matched.iloc[0].to_dict()
    if not nodes.empty:
        return nodes.iloc[0].to_dict()
    raise ValueError("Cannot infer PyLoVo transformer anchor from empty node table")


def cable_for_std_type(std_type: str) -> dict[str, Any]:
    if std_type in PYLOVO_CABLES:
        return PYLOVO_CABLES[std_type]
    fallback = PYLOVO_CABLES["NYY_4_70"].copy()
    fallback["cable_type_id"] = f"pylovo_adapter_unknown_{std_type or 'missing'}"
    return fallback


def geometry_source_for_edge(edge_group: str, geom: LineString | None, directness: float | None) -> str:
    if edge_group == "service":
        return "straight_service_pcc_approximation"
    if edge_group == "transformer_to_feeder":
        if is_straight_line(geom, directness):
            return "synthetic_transformer_to_feeder_connector"
        return "pylovo_backed_road_graph_polyline"
    return "pylovo_backed_road_graph_polyline"


def review_reasons_for_edge(edge_group: str, geom: LineString | None, directness: float | None, row: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    length_m = geometry_length_m(geom)
    if edge_group == "service":
        reasons.append("straight_service_pcc_approximation")
        if length_m > 100:
            reasons.append("long_service_connector_review")
    if edge_group == "transformer_to_feeder" and is_straight_line(geom, directness):
        reasons.append("synthetic_transformer_to_feeder_connector")
    if edge_group == "feeder" and is_straight_line(geom, directness) and length_m > 250:
        reasons.append("long_straight_pylovo_road_segment_review_not_hidden_cable_truth")
    reported_km = _float(row.get("length_km"))
    if reported_km and length_m > 0:
        diff_ratio = abs((length_m / 1000.0) - reported_km) / max(reported_km, length_m / 1000.0)
        if diff_ratio > 0.20:
            reasons.append("pylovo_reported_length_differs_from_geometry_length")
    return reasons


def is_straight_line(geom: LineString | None, directness: float | None) -> bool:
    if geom is None or geom.is_empty:
        return False
    return len(geom.coords) <= 2 and directness is not None and directness >= 0.98


def infer_geometry_source(*tables: pd.DataFrame) -> str:
    values = []
    for table in tables:
        if "route_truth_status" in table.columns:
            values.extend(table["route_truth_status"].dropna().astype(str).unique().tolist())
    if not values:
        return "unknown_missing_route_truth_status"
    if any("pylovo_backed_road_graph_route" in value for value in values):
        return "pylovo_backed_road_graph_route_and_straight_service_connectors"
    return ",".join(sorted(set(values)))


def infer_coordinate_system(nodes: pd.DataFrame) -> str:
    if {"x", "y", "lon", "lat"}.issubset(nodes.columns):
        return "EPSG:27700 British National Grid x/y with EPSG:4326 lon/lat sidecar"
    if {"x", "y"}.issubset(nodes.columns):
        return "EPSG:27700 British National Grid inferred"
    return "unknown"


def required_pylovo_columns_present(*tables: pd.DataFrame) -> bool:
    required_by_kind = (
        {"pylovo_node_id", "node_role", "x", "y", "geometry"},
        {"pylovo_edge_id", "from_node_id", "to_node_id", "edge_category", "length_km", "geometry"},
        {"pylovo_edge_id", "from_node_id", "to_node_id", "edge_category", "length_km", "geometry", "linked_demand_point_id"},
        {"pylovo_edge_id", "from_node_id", "to_node_id", "edge_category", "length_km", "geometry"},
    )
    return all(required.issubset(set(table.columns)) for required, table in zip(required_by_kind, tables))


def render_schema_completeness_md(report: dict[str, Any]) -> str:
    aggregate = report["aggregate"]
    lines = [
        "# PyLoVo-Backed Schema Completeness Report",
        "",
        "Scope: bounded 20-area PyLoVo-backed Phase 3.9 pilot only.",
        "",
        "## Summary",
        "",
        f"- Area count: {aggregate['area_count']}",
        f"- Convertible areas: {aggregate['convertible_area_count']}",
        f"- Areas with missing files: {aggregate['missing_file_area_count']}",
        f"- Areas with malformed files: {aggregate['malformed_file_area_count']}",
        f"- Demand terminals connected/total: {aggregate['total_demand_terminals_connected']}/{aggregate['total_demand_terminals']}",
        f"- Service connectors: {aggregate['total_service_connectors']}",
        f"- Feeder/backbone edges: {aggregate['total_feeder_backbone_edges']}",
        f"- Transformer-to-feeder links: {aggregate['total_transformer_links']}",
        "",
        "## Area Status",
        "",
        "| Area | Status | Missing | Malformed | Connected | Service | Feeder | Transformer links | Convert |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["areas"]:
        lines.append(
            "| {area} | {status} | {missing} | {malformed} | {connected}/{total} | {service} | {feeder} | {transformer} | {convert} |".format(
                area=row["area_id"],
                status=row["status"],
                missing=len(row["missing_files"]),
                malformed=len(row["malformed_files"]),
                connected=row["demand_terminals_connected"],
                total=row["demand_terminals_total"],
                service=row["service_connectors_count"],
                feeder=row["feeder_backbone_count"],
                transformer=row["transformer_link_count"],
                convert=row["can_convert_to_phase39_electrical_schema"],
            )
        )
    lines.extend(
        [
            "",
            "All converted geometry remains labelled as synthetic representative PyLoVo-backed road-prior topology, not observed hidden UKPN LV cable truth.",
            "",
        ]
    )
    return "\n".join(lines)
