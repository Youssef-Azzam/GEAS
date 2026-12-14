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
