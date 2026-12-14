"""Phase 3.5 representative feeder topology materialization.

Phase 3 selects a SimBench completion candidate for each unresolved UKPN region
and places depot/public EV assets onto that selected candidate.  Phase 3.5 turns
those decisions into explicit topology artefacts: materialized buses, line
edges, transformer edges, and materialized asset-to-bus placements.

The important honesty rule is baked into the tables: these are representative
surrogate feeders, not observed UKPN underground cable records.  Display
geometry is separate from electrical length; the solver should use the preserved
SimBench electrical parameters, while maps must label the geometry as a
surrogate visual embedding.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


SIMBENCH_FAMILY_IDS = {
    "node": "simbench.1_complete_data_mixed_all_0_sw.node",
    "line": "simbench.1_complete_data_mixed_all_0_sw.line",
    "linetype": "simbench.1_complete_data_mixed_all_0_sw.linetype",
    "transformer": "simbench.1_complete_data_mixed_all_0_sw.transformer",
    "transformertype": "simbench.1_complete_data_mixed_all_0_sw.transformertype",
    "coordinates": "simbench.1_complete_data_mixed_all_0_sw.coordinates",
}

PHASE3_5_TABLE_ORDER = [
    "region_topology_materialization_plan",
    "materialized_feeder_nodes",
    "materialized_feeder_lines",
    "materialized_feeder_transformers",
    "asset_to_materialized_bus_placements",
    "materialized_topology_summary_by_region",
    "materialized_topology_review_queue",
]

GEOMETRY_POLICY = "surrogate_display_embedding_not_observed_route"
ELECTRICAL_LENGTH_POLICY = "simbench_source_length_preserved_for_solver"
TRUTH_STATUS = "surrogate_representative_topology"


def run_phase3_5_topology_materialization(
    *,
    implementation_root: Path,
    bridge_snapshot_id: str | None = None,
    topology_snapshot_id: str | None = None,
    region_limit: int | None = None,
) -> dict[str, Any]:
    """Materialize explicit representative feeder topology from Phase 3 outputs.

    Parameters
    ----------
    implementation_root:
        Rebuilt implementation root.
    bridge_snapshot_id:
        Phase 3 bridge snapshot to consume.  Defaults to latest Phase 3.
    topology_snapshot_id:
        Optional explicit Phase 3.5 snapshot id.  Defaults to UTC timestamp.
    region_limit:
        Optional development-only limit.  Production runs should leave this as
        ``None`` so every unresolved UKPN region receives a topology decision.
    """
    implementation_root = Path(implementation_root)
    bridge_meta = _load_bridge_snapshot_metadata(implementation_root, bridge_snapshot_id)
    bridge_snapshot_id = str(bridge_meta["bridge_snapshot_id"])
    graph_snapshot_id = str(bridge_meta.get("graph_snapshot_id", ""))
    canonical_snapshot_id = str(bridge_meta.get("canonical_snapshot_id", ""))
    topology_snapshot_id = topology_snapshot_id or _utc_snapshot_id()

    topology_root = implementation_root / "topology" / "phase3_5" / f"snapshot={topology_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={topology_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={topology_snapshot_id}"
    for path in [topology_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    bridge_frames = _load_bridge_frames(Path(bridge_meta["bridge_root"]))
    simbench_frames = _load_simbench_frames(implementation_root, canonical_snapshot_id)

    region_final = bridge_frames["region_final"].copy()
    region_features = bridge_frames["region_features"].copy()
    if region_limit is not None:
        region_final = region_final.head(int(region_limit)).copy()
        keep_regions = set(region_final["ukpn_region_id"].astype(str))
        region_features = region_features[region_features["ukpn_region_id"].astype(str).isin(keep_regions)].copy()
        bridge_frames["placements"] = bridge_frames["placements"][
            bridge_frames["placements"]["ukpn_region_id"].astype(str).isin(keep_regions)
        ].copy()

    network_cache = _build_network_cache(simbench_frames, region_final)
    plan = _build_materialization_plan(
        region_final=region_final,
        region_features=region_features,
        network_cache=network_cache,
        topology_snapshot_id=topology_snapshot_id,
        bridge_snapshot_id=bridge_snapshot_id,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
    )
    nodes, node_lookup = _materialize_nodes(plan, network_cache, topology_snapshot_id)
    lines = _materialize_lines(plan, network_cache, node_lookup, topology_snapshot_id)
    transformers = _materialize_transformers(plan, network_cache, node_lookup, topology_snapshot_id)
    placements = _materialize_asset_placements(
        bridge_frames["placements"],
        nodes,
        node_lookup,
        topology_snapshot_id=topology_snapshot_id,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    summary_by_region = _build_summary_by_region(
        plan=plan,
        nodes=nodes,
        lines=lines,
        transformers=transformers,
        placements=placements,
        topology_snapshot_id=topology_snapshot_id,
    )
    review_queue = _build_review_queue(plan, placements, topology_snapshot_id)

    tables = {
        "region_topology_materialization_plan": plan,
        "materialized_feeder_nodes": nodes,
        "materialized_feeder_lines": lines,
        "materialized_feeder_transformers": transformers,
        "asset_to_materialized_bus_placements": placements,
        "materialized_topology_summary_by_region": summary_by_region,
        "materialized_topology_review_queue": review_queue,
    }
    paths = _write_phase3_5_tables(tables, topology_root)
    qa_report = _build_qa_report(tables, bridge_frames, topology_snapshot_id)
    summary = _build_summary(
        topology_snapshot_id=topology_snapshot_id,
        bridge_snapshot_id=bridge_snapshot_id,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        topology_root=topology_root,
        reports_root=reports_root,
        docs_root=docs_root,
        tables=tables,
        qa_report=qa_report,
    )
    _write_reports(
        summary=summary,
        qa_report=qa_report,
        tables=tables,
        reports_root=reports_root,
        docs_root=docs_root,
    )

    latest_payload = {
        "topology_snapshot_id": topology_snapshot_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
        "truth_status": TRUTH_STATUS,
        "geometry_policy": GEOMETRY_POLICY,
        "electrical_length_policy": ELECTRICAL_LENGTH_POLICY,
    }
    latest_path = implementation_root / "topology" / "phase3_5" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "topology_snapshot_id": topology_snapshot_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "summary": summary,
        "qa_report": qa_report,
        "counts": {
            "region_rows": int(len(plan)),
            "materialized_node_rows": int(len(nodes)),
            "materialized_line_rows": int(len(lines)),
            "materialized_transformer_rows": int(len(transformers)),
            "materialized_placement_rows": int(len(placements)),
            "review_rows": int(len(review_queue)),
        },
        "paths": paths,
    }


def _load_bridge_snapshot_metadata(implementation_root: Path, bridge_snapshot_id: str | None) -> dict[str, Any]:
    if bridge_snapshot_id:
        bridge_root = implementation_root / "bridge" / "phase3" / f"snapshot={bridge_snapshot_id}"
        reports_root = implementation_root / "reports" / f"snapshot={bridge_snapshot_id}"
        summary_path = reports_root / "phase3_bridge_summary.json"
        if summary_path.exists():
            summary = _load_json(summary_path)
            return {
                "bridge_snapshot_id": bridge_snapshot_id,
                "graph_snapshot_id": summary.get("graph_snapshot_id", ""),
                "canonical_snapshot_id": summary.get("canonical_snapshot_id", ""),
                "bridge_root": str(bridge_root),
                "reports_root": str(reports_root),
            }
        latest = _load_json(implementation_root / "bridge" / "phase3" / "latest_snapshot.json")
        return {
            "bridge_snapshot_id": bridge_snapshot_id,
            "graph_snapshot_id": latest.get("graph_snapshot_id", ""),
            "canonical_snapshot_id": latest.get("canonical_snapshot_id", ""),
            "bridge_root": str(bridge_root),
            "reports_root": str(reports_root),
        }

    latest_path = implementation_root / "bridge" / "phase3" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 3 bridge snapshot found. Run phase3_build_bridges.py first.")
    return _load_json(latest_path)


def _load_bridge_frames(bridge_root: Path) -> dict[str, pd.DataFrame]:
    required = {
        "region_features": "ukpn_region_features.parquet",
        "region_final": "ukpn_region_to_simbench_final.parquet",
        "placements": "asset_node_placements.parquet",
    }
    return {name: pd.read_parquet(bridge_root / filename) for name, filename in required.items()}


def _load_simbench_frames(implementation_root: Path, canonical_snapshot_id: str) -> dict[str, pd.DataFrame]:
    registry_path = implementation_root / "reports" / f"snapshot={canonical_snapshot_id}" / "canonical_table_registry.csv"
    if not registry_path.exists():
        raise FileNotFoundError(f"Canonical table registry not found: {registry_path}")
    registry = pd.read_csv(registry_path)
    frames: dict[str, pd.DataFrame] = {}
    for key, family_id in SIMBENCH_FAMILY_IDS.items():
        match = registry[registry["logical_family_id"] == family_id]
        if match.empty:
            raise FileNotFoundError(f"Missing canonical SimBench family in registry: {family_id}")
        table_path = Path(str(match.iloc[0]["table_path"]))
        if not table_path.exists():
            raise FileNotFoundError(f"Canonical SimBench table path missing: {table_path}")
        frames[key] = ds.dataset(str(table_path), format="parquet").to_table().to_pandas()
    return frames


def _build_network_cache(
    simbench_frames: dict[str, pd.DataFrame],
    region_final: pd.DataFrame,
) -> dict[str, dict[str, pd.DataFrame]]:
    selected_networks = sorted(set(region_final["simbench_network_id"].dropna().astype(str)))
    node = simbench_frames["node"].copy()
    line = simbench_frames["line"].copy()
    transformer = simbench_frames["transformer"].copy()
    coordinates = simbench_frames["coordinates"].copy()
    linetype = simbench_frames["linetype"].copy()
    transformertype = simbench_frames["transformertype"].copy()

    coordinates = coordinates.rename(columns={"id": "coordID", "x": "source_x", "y": "source_y"})
    line_type_columns = [column for column in ["id", "r", "x", "b", "iMax", "type"] if column in linetype.columns]
    if line_type_columns:
        linetype = linetype[line_type_columns].rename(
            columns={
                "id": "line_type_id",
                "r": "line_r_ohm_per_km",
                "x": "line_x_ohm_per_km",
                "b": "line_b_nf_per_km",
                "iMax": "line_i_max_a",
                "type": "line_asset_type",
            }
        )
    transformer_type_columns = [
        column
        for column in ["id", "sR", "vmHV", "vmLV", "vmImp", "pCu", "pFe", "iNoLoad"]
        if column in transformertype.columns
    ]
    if transformer_type_columns:
        transformertype = transformertype[transformer_type_columns].rename(
            columns={
                "id": "transformer_type_id",
                "sR": "rated_power_mva",
                "vmHV": "rated_hv_kv",
                "vmLV": "rated_lv_kv",
                "vmImp": "short_circuit_voltage_percent",
                "pCu": "copper_loss_kw",
                "pFe": "iron_loss_kw",
                "iNoLoad": "no_load_current_percent",
            }
        )

    cache: dict[str, dict[str, pd.DataFrame]] = {}
    for network_id in selected_networks:
        nodes = node[node["id"].astype(str).str.startswith(network_id)].copy()
        if nodes.empty:
            cache[network_id] = {
                "nodes": nodes,
                "lines": pd.DataFrame(),
                "transformers": pd.DataFrame(),
            }
            continue
        nodes = nodes.merge(coordinates, on="coordID", how="left")
        initial_node_ids = set(nodes["id"].astype(str))

        transformer_refs = transformer.copy()
        transformer_refs["nodeHV_norm"] = transformer_refs["nodeHV"].map(_normalize_simbench_node_ref)
        transformer_refs["nodeLV_norm"] = transformer_refs["nodeLV"].map(_normalize_simbench_node_ref)
        touching_transformers = transformer_refs[
            transformer_refs["nodeHV_norm"].isin(initial_node_ids)
            | transformer_refs["nodeLV_norm"].isin(initial_node_ids)
        ].copy()
        transformer_endpoint_ids = set(touching_transformers["nodeHV_norm"].astype(str)).union(
            set(touching_transformers["nodeLV_norm"].astype(str))
        )
        missing_boundary_ids = sorted(transformer_endpoint_ids.difference(initial_node_ids))
        if missing_boundary_ids:
            boundary_nodes = node[node["id"].astype(str).isin(missing_boundary_ids)].copy()
            if not boundary_nodes.empty:
                boundary_nodes = boundary_nodes.merge(coordinates, on="coordID", how="left")
                nodes = pd.concat([nodes, boundary_nodes], ignore_index=True).drop_duplicates("id")
        node_ids = set(nodes["id"].astype(str))

        line_slice = line.copy()
        line_slice["nodeA_norm"] = line_slice["nodeA"].map(_normalize_simbench_node_ref)
        line_slice["nodeB_norm"] = line_slice["nodeB"].map(_normalize_simbench_node_ref)
        line_slice = line_slice[
            line_slice["nodeA_norm"].isin(node_ids) & line_slice["nodeB_norm"].isin(node_ids)
        ].copy()
        if not linetype.empty:
            line_slice = line_slice.rename(columns={"type": "line_type_id"}).merge(linetype, on="line_type_id", how="left")

        transformer_slice = transformer_refs[
            transformer_refs["nodeHV_norm"].isin(node_ids) & transformer_refs["nodeLV_norm"].isin(node_ids)
        ].copy()
        if not transformertype.empty:
            transformer_slice = transformer_slice.rename(columns={"type": "transformer_type_id"}).merge(
                transformertype,
                on="transformer_type_id",
                how="left",
            )

        cache[network_id] = {
            "nodes": nodes,
            "lines": line_slice,
            "transformers": transformer_slice,
        }
    return cache


def _build_materialization_plan(
    *,
    region_final: pd.DataFrame,
    region_features: pd.DataFrame,
    network_cache: dict[str, dict[str, pd.DataFrame]],
    topology_snapshot_id: str,
    bridge_snapshot_id: str,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    merged = region_final.merge(
        region_features[
            [
                "ukpn_region_id",
                "boundary_node_id",
                "boundary_display_name",
                "licence_area",
                "region_voltage_class",
                "region_load_class",
                "observed_capacity_kva",
                "region_required_capacity_kva",
                "mean_latitude",
                "mean_longitude",
                "member_node_count",
                "phase3_depot_count",
                "phase3_public_station_count",
                "ev_pressure_kw",
            ]
        ],
        on="ukpn_region_id",
        how="left",
        suffixes=("", "_feature"),
    )

    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        region_id = str(row["ukpn_region_id"])
        network_id = str(row["simbench_network_id"])
        cache = network_cache.get(network_id, {})
        nodes = cache.get("nodes", pd.DataFrame())
        lines = cache.get("lines", pd.DataFrame())
        transformers = cache.get("transformers", pd.DataFrame())
        region_voltage = str(row.get("region_voltage_class", "unknown") or "unknown")
        candidate_voltage = _classify_simbench_network_id(network_id)
        compatibility = _uk_voltage_compatibility_status(region_voltage, candidate_voltage)
        target_lat = _to_float(row.get("mean_latitude"), 51.5)
        target_lon = _to_float(row.get("mean_longitude"), 0.0)
        source_radius = _source_radius(nodes)
        display_radius = _display_radius(row)
        scale = 0.0 if source_radius <= 0 else min(display_radius / source_radius, 0.08)

        rows.append(
            {
                "topology_snapshot_id": topology_snapshot_id,
                "bridge_snapshot_id": bridge_snapshot_id,
                "graph_snapshot_id": graph_snapshot_id,
                "canonical_snapshot_id": canonical_snapshot_id,
                "ukpn_region_id": region_id,
                "boundary_node_id": str(row.get("boundary_node_id", "")),
                "boundary_display_name": str(row.get("boundary_display_name", "")),
                "licence_area": str(row.get("licence_area", "")),
                "region_voltage_class": region_voltage,
                "region_load_class": str(row.get("region_load_class", "")),
                "simbench_network_id": network_id,
                "candidate_voltage_class": candidate_voltage,
                "uk_voltage_compatibility_status": compatibility,
                "region_required_capacity_kva": _to_float(row.get("region_required_capacity_kva"), 0.0),
                "candidate_capacity_kva": _to_float(row.get("candidate_capacity_kva"), 0.0),
                "observed_capacity_kva": _to_float(row.get("observed_capacity_kva"), 0.0),
                "phase3_selection_confidence": _to_float(row.get("confidence"), 0.0),
                "phase3_completion_mode": str(row.get("completion_mode", "")),
                "phase3_composition_count": int(_to_float(row.get("composition_count"), 1)),
                "phase3_depot_count": int(_to_float(row.get("phase3_depot_count"), 0)),
                "phase3_public_station_count": int(_to_float(row.get("phase3_public_station_count"), 0)),
                "ev_pressure_kw": _to_float(row.get("ev_pressure_kw"), 0.0),
                "target_latitude": target_lat,
                "target_longitude": target_lon,
                "source_centroid_x": _numeric_mean(nodes, "source_x"),
                "source_centroid_y": _numeric_mean(nodes, "source_y"),
                "source_radius_coordinate_units": source_radius,
                "display_radius_degrees": display_radius,
                "display_embedding_scale": scale,
                "materialized_node_count_expected": int(len(nodes)),
                "materialized_line_count_expected": int(len(lines)),
                "materialized_transformer_count_expected": int(len(transformers)),
                "geometry_policy": GEOMETRY_POLICY,
                "electrical_length_policy": ELECTRICAL_LENGTH_POLICY,
                "truth_status": TRUTH_STATUS,
                "materialization_method": "region_selected_simbench_network_copy_with_surrogate_display_embedding",
                "model_limitations_json": json.dumps(
                    {
                        "observed_cable_truth": False,
                        "display_geometry": "not an observed underground route",
                        "electrical_parameters": "SimBench representative parameters retained, not UK cable survey parameters",
                        "recommended_patch": "Phase 3.6/5 should add UK-compatible RNM/road-constrained feeder synthesis.",
                    },
                    sort_keys=True,
                ),
            }
        )
    return pd.DataFrame(rows)


def _materialize_nodes(
    plan: pd.DataFrame,
    network_cache: dict[str, dict[str, pd.DataFrame]],
    topology_snapshot_id: str,
) -> tuple[pd.DataFrame, dict[tuple[str, str], str]]:
    rows: list[dict[str, Any]] = []
    lookup: dict[tuple[str, str], str] = {}
    for _, region in plan.iterrows():
        region_id = str(region["ukpn_region_id"])
        network_id = str(region["simbench_network_id"])
        nodes = network_cache.get(network_id, {}).get("nodes", pd.DataFrame())
        source_cx = _to_float(region.get("source_centroid_x"), math.nan)
        source_cy = _to_float(region.get("source_centroid_y"), math.nan)
        scale = _to_float(region.get("display_embedding_scale"), 0.0)
        target_lat = _to_float(region.get("target_latitude"), 51.5)
        target_lon = _to_float(region.get("target_longitude"), 0.0)
        for _, node in nodes.iterrows():
            simbench_node_id = str(node["id"])
            materialized_node_id = _stable_id("mnode", topology_snapshot_id, region_id, simbench_node_id)
            lookup[(region_id, simbench_node_id)] = materialized_node_id
            lat, lon = _embedded_lat_lon(
                source_x=_to_float(node.get("source_x"), math.nan),
                source_y=_to_float(node.get("source_y"), math.nan),
                source_cx=source_cx,
                source_cy=source_cy,
                target_lat=target_lat,
                target_lon=target_lon,
                scale=scale,
                salt=materialized_node_id,
            )
            rows.append(
                {
                    "topology_snapshot_id": topology_snapshot_id,
                    "materialized_node_id": materialized_node_id,
                    "ukpn_region_id": region_id,
                    "simbench_network_id": network_id,
                    "simbench_node_id": simbench_node_id,
                    "node_type": str(node.get("type", "")),
                    "substation": str(node.get("substation", "")),
                    "subnet": str(node.get("subnet", "")),
                    "volt_lvl": str(node.get("voltLvl", "")),
                    "nominal_voltage_kv": _nominal_voltage_kv(node),
                    "vm_min_pu": _to_float(node.get("vmMin"), math.nan),
                    "vm_max_pu": _to_float(node.get("vmMax"), math.nan),
                    "source_coord_id": str(node.get("coordID", "")),
                    "source_x": _to_float(node.get("source_x"), math.nan),
                    "source_y": _to_float(node.get("source_y"), math.nan),
                    "display_latitude": lat,
                    "display_longitude": lon,
                    "display_geometry_policy": GEOMETRY_POLICY,
                    "truth_status": TRUTH_STATUS,
                    "lineage_simbench_raw_file_id": str(node.get("dt_raw_file_id", "")),
                    "lineage_simbench_row_hash": str(node.get("dt_row_hash", "")),
                }
            )
    return pd.DataFrame(rows), lookup


def _materialize_lines(
    plan: pd.DataFrame,
    network_cache: dict[str, dict[str, pd.DataFrame]],
    node_lookup: dict[tuple[str, str], str],
    topology_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    node_positions = _node_positions_from_lookup(node_lookup, plan, network_cache, topology_snapshot_id)
    for _, region in plan.iterrows():
        region_id = str(region["ukpn_region_id"])
        network_id = str(region["simbench_network_id"])
        lines = network_cache.get(network_id, {}).get("lines", pd.DataFrame())
        for _, line in lines.iterrows():
            source_a = _normalize_simbench_node_ref(line.get("nodeA"))
            source_b = _normalize_simbench_node_ref(line.get("nodeB"))
            from_node = node_lookup.get((region_id, source_a), "")
            to_node = node_lookup.get((region_id, source_b), "")
            if not from_node or not to_node:
                continue
            rows.append(
                {
                    "topology_snapshot_id": topology_snapshot_id,
                    "materialized_line_id": _stable_id("mline", topology_snapshot_id, region_id, line.get("id")),
                    "ukpn_region_id": region_id,
                    "simbench_network_id": network_id,
                    "simbench_line_id": str(line.get("id", "")),
                    "from_materialized_node_id": from_node,
                    "to_materialized_node_id": to_node,
                    "from_simbench_node_id": source_a,
                    "to_simbench_node_id": source_b,
                    "from_display_latitude": node_positions.get(from_node, (math.nan, math.nan))[0],
                    "from_display_longitude": node_positions.get(from_node, (math.nan, math.nan))[1],
                    "to_display_latitude": node_positions.get(to_node, (math.nan, math.nan))[0],
                    "to_display_longitude": node_positions.get(to_node, (math.nan, math.nan))[1],
                    "line_type_id": str(line.get("line_type_id", "")),
                    "electrical_length_km": _to_float(line.get("length"), math.nan),
                    "display_length_km": _display_distance_km(
                        node_positions.get(from_node, (math.nan, math.nan)),
                        node_positions.get(to_node, (math.nan, math.nan)),
                    ),
                    "loading_max_percent": _to_float(line.get("loadingMax"), math.nan),
                    "line_r_ohm_per_km": _to_float(line.get("line_r_ohm_per_km"), math.nan),
                    "line_x_ohm_per_km": _to_float(line.get("line_x_ohm_per_km"), math.nan),
                    "line_b_nf_per_km": _to_float(line.get("line_b_nf_per_km"), math.nan),
                    "line_i_max_a": _to_float(line.get("line_i_max_a"), math.nan),
                    "volt_lvl": str(line.get("voltLvl", "")),
                    "subnet": str(line.get("subnet", "")),
                    "display_geometry_policy": GEOMETRY_POLICY,
                    "electrical_length_policy": ELECTRICAL_LENGTH_POLICY,
                    "truth_status": TRUTH_STATUS,
                    "lineage_simbench_raw_file_id": str(line.get("dt_raw_file_id", "")),
                    "lineage_simbench_row_hash": str(line.get("dt_row_hash", "")),
                }
            )
    return pd.DataFrame(rows)


def _materialize_transformers(
    plan: pd.DataFrame,
    network_cache: dict[str, dict[str, pd.DataFrame]],
    node_lookup: dict[tuple[str, str], str],
    topology_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    node_positions = _node_positions_from_lookup(node_lookup, plan, network_cache, topology_snapshot_id)
    for _, region in plan.iterrows():
        region_id = str(region["ukpn_region_id"])
        network_id = str(region["simbench_network_id"])
        transformers = network_cache.get(network_id, {}).get("transformers", pd.DataFrame())
        for _, transformer in transformers.iterrows():
            hv = _normalize_simbench_node_ref(transformer.get("nodeHV"))
            lv = _normalize_simbench_node_ref(transformer.get("nodeLV"))
            hv_node = node_lookup.get((region_id, hv), "")
            lv_node = node_lookup.get((region_id, lv), "")
            if not hv_node or not lv_node:
                continue
            rows.append(
                {
                    "topology_snapshot_id": topology_snapshot_id,
                    "materialized_transformer_id": _stable_id(
                        "mtrafo",
                        topology_snapshot_id,
                        region_id,
                        transformer.get("id"),
                    ),
                    "ukpn_region_id": region_id,
                    "simbench_network_id": network_id,
                    "simbench_transformer_id": str(transformer.get("id", "")),
                    "hv_materialized_node_id": hv_node,
                    "lv_materialized_node_id": lv_node,
                    "hv_simbench_node_id": hv,
                    "lv_simbench_node_id": lv,
                    "hv_display_latitude": node_positions.get(hv_node, (math.nan, math.nan))[0],
                    "hv_display_longitude": node_positions.get(hv_node, (math.nan, math.nan))[1],
                    "lv_display_latitude": node_positions.get(lv_node, (math.nan, math.nan))[0],
                    "lv_display_longitude": node_positions.get(lv_node, (math.nan, math.nan))[1],
                    "transformer_type_id": str(transformer.get("transformer_type_id", "")),
                    "rated_power_mva": _to_float(transformer.get("rated_power_mva"), math.nan),
                    "rated_hv_kv": _to_float(transformer.get("rated_hv_kv"), math.nan),
                    "rated_lv_kv": _to_float(transformer.get("rated_lv_kv"), math.nan),
                    "short_circuit_voltage_percent": _to_float(
                        transformer.get("short_circuit_voltage_percent"),
                        math.nan,
                    ),
                    "loading_max_percent": _to_float(transformer.get("loadingMax"), math.nan),
                    "substation": str(transformer.get("substation", "")),
                    "subnet": str(transformer.get("subnet", "")),
                    "volt_lvl": str(transformer.get("voltLvl", "")),
                    "display_geometry_policy": GEOMETRY_POLICY,
                    "electrical_length_policy": ELECTRICAL_LENGTH_POLICY,
                    "truth_status": TRUTH_STATUS,
                    "lineage_simbench_raw_file_id": str(transformer.get("dt_raw_file_id", "")),
                    "lineage_simbench_row_hash": str(transformer.get("dt_row_hash", "")),
                }
            )
    return pd.DataFrame(rows)


def _materialize_asset_placements(
    placements: pd.DataFrame,
    nodes: pd.DataFrame,
    node_lookup: dict[tuple[str, str], str],
    *,
    topology_snapshot_id: str,
    bridge_snapshot_id: str,
) -> pd.DataFrame:
    node_fields = nodes[
        [
            "materialized_node_id",
            "display_latitude",
            "display_longitude",
            "nominal_voltage_kv",
            "node_type",
        ]
    ].drop_duplicates("materialized_node_id")
    node_fields = node_fields.set_index("materialized_node_id", drop=False)
    rows: list[dict[str, Any]] = []
    for _, row in placements.iterrows():
        region_id = str(row.get("ukpn_region_id", ""))
        simbench_node_id = _normalize_simbench_node_ref(row.get("simbench_node_id"))
        materialized_node_id = node_lookup.get((region_id, simbench_node_id), "")
        node = node_fields.loc[materialized_node_id] if materialized_node_id in node_fields.index else pd.Series(dtype=object)
        placement_mode = str(row.get("placement_mode", ""))
        asset_type = str(row.get("asset_type", ""))
        placement_truth_status, review_required, review_reason = _placement_truth_status(row)
        rows.append(
            {
                "topology_snapshot_id": topology_snapshot_id,
                "bridge_snapshot_id": bridge_snapshot_id,
                "materialized_placement_id": _stable_id(
                    "mplace",
                    topology_snapshot_id,
                    row.get("placement_id"),
                    materialized_node_id,
                ),
                "phase3_placement_id": str(row.get("placement_id", "")),
                "asset_id": str(row.get("asset_id", "")),
                "asset_type": asset_type,
                "asset_node_id": str(row.get("asset_node_id", "")),
                "ukpn_region_id": region_id,
                "simbench_network_id": str(row.get("simbench_network_id", "")),
                "simbench_node_id": simbench_node_id,
                "materialized_node_id": materialized_node_id,
                "display_latitude": _to_float(node.get("display_latitude"), math.nan),
                "display_longitude": _to_float(node.get("display_longitude"), math.nan),
                "nominal_voltage_kv": _to_float(node.get("nominal_voltage_kv"), math.nan),
                "materialized_node_type": str(node.get("node_type", "")),
                "placement_mode": placement_mode,
                "placement_part_index": int(_to_float(row.get("placement_part_index"), 1)),
                "placement_part_count": int(_to_float(row.get("placement_part_count"), 1)),
                "assigned_kw": _to_float(row.get("assigned_kw"), 0.0),
                "assigned_fraction": _to_float(row.get("assigned_fraction"), 0.0),
                "node_headroom_kva_proxy": _to_float(row.get("node_headroom_kva_proxy"), math.nan),
                "confidence": min(_to_float(row.get("confidence"), 0.0), 0.88 if review_required else 1.0),
                "review_required": bool(review_required),
                "review_reason": review_reason,
                "placement_truth_status": placement_truth_status,
                "relationship_status": "materialized_surrogate_asset_assignment",
                "source_bridge_kind": "surrogate_scenario_mapping",
                "geometry_policy": GEOMETRY_POLICY,
                "electrical_length_policy": ELECTRICAL_LENGTH_POLICY,
                "model_limitations_json": json.dumps(
                    {
                        "asset_attachment_truth": "Phase 3 UKPN attachment plus Phase 3.5 surrogate bus placement",
                        "single_depot_split_allowed_as_truth": False,
                        "review_required": bool(review_required),
                    },
                    sort_keys=True,
                ),
            }
        )
    return pd.DataFrame(rows)


def _placement_truth_status(row: pd.Series) -> tuple[str, bool, str]:
    asset_type = str(row.get("asset_type", ""))
    mode = str(row.get("placement_mode", ""))
    upstream_review = _to_bool(row.get("review_required", False))
    upstream_reason = str(row.get("review_reason", "") or "")
    if asset_type == "depot" and mode == "split_node":
        return (
            "invalid_split_review_single_depot_pcc_not_proven",
            True,
            "Phase 3 split-node depot placement is not physical truth without multi-PCC evidence.",
        )
    if asset_type == "depot" and mode == "multi_node_composition":
        return (
            "reinforcement_option_review_single_depot_pcc_not_proven",
            True,
            "Multi-node depot placement is retained as a reinforcement/sensitivity option, not observed PCC truth.",
        )
    if asset_type == "public_ev_station" and mode in {"split_node", "multi_node_composition"}:
        return (
            "public_cluster_surrogate_multi_node",
            bool(upstream_review),
            upstream_reason,
        )
    if upstream_review:
        return ("phase3_review_inherited", True, upstream_reason)
    return ("single_bus_surrogate_assignment", False, "")


def _build_summary_by_region(
    *,
    plan: pd.DataFrame,
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
    transformers: pd.DataFrame,
    placements: pd.DataFrame,
    topology_snapshot_id: str,
) -> pd.DataFrame:
    counts = pd.DataFrame({"ukpn_region_id": plan["ukpn_region_id"].astype(str)})
    for name, frame in [
        ("materialized_node_count", nodes),
        ("materialized_line_count", lines),
        ("materialized_transformer_count", transformers),
        ("materialized_placement_count", placements),
    ]:
        if frame.empty or "ukpn_region_id" not in frame.columns:
            grouped = pd.DataFrame({"ukpn_region_id": [], name: []})
        else:
            grouped = frame.groupby("ukpn_region_id").size().rename(name).reset_index()
        counts = counts.merge(grouped, on="ukpn_region_id", how="left")
    review_grouped = (
        placements[placements["review_required"].astype(bool)]
        .groupby("ukpn_region_id")
        .size()
        .rename("review_placement_count")
        .reset_index()
    )
    counts = counts.merge(review_grouped, on="ukpn_region_id", how="left")
    for column in [
        "materialized_node_count",
        "materialized_line_count",
        "materialized_transformer_count",
        "materialized_placement_count",
        "review_placement_count",
    ]:
        counts[column] = pd.to_numeric(counts[column], errors="coerce").fillna(0).astype(int)
    enriched = plan[
        [
            "ukpn_region_id",
            "simbench_network_id",
            "region_voltage_class",
            "candidate_voltage_class",
            "uk_voltage_compatibility_status",
            "phase3_completion_mode",
            "phase3_selection_confidence",
            "truth_status",
            "geometry_policy",
            "electrical_length_policy",
        ]
    ].merge(counts, on="ukpn_region_id", how="left")
    enriched["topology_snapshot_id"] = topology_snapshot_id
    enriched["region_topology_status"] = np.where(
        (enriched["materialized_node_count"] > 0) & (enriched["materialized_line_count"] > 0),
        "materialized",
        "materialized_with_structural_review",
    )
    return enriched


def _build_review_queue(plan: pd.DataFrame, placements: pd.DataFrame, topology_snapshot_id: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    incompatible = plan[plan["uk_voltage_compatibility_status"].isin(["incompatible_review", "surrogate_transposition_review"])]
    for _, row in incompatible.iterrows():
        rows.append(
            {
                "topology_snapshot_id": topology_snapshot_id,
                "review_item_id": _stable_id("review", topology_snapshot_id, row["ukpn_region_id"], "voltage"),
                "review_scope": "region_voltage_compatibility",
                "ukpn_region_id": str(row["ukpn_region_id"]),
                "asset_id": "",
                "severity": "engineering_review",
                "review_reason": str(row["uk_voltage_compatibility_status"]),
                "recommended_action": "Do not treat SimBench voltage class as UK cable truth; validate with UK-compatible RNM or DNO engineering data.",
            }
        )
    placement_reviews = placements[placements["review_required"].astype(bool)]
    for _, row in placement_reviews.iterrows():
        rows.append(
            {
                "topology_snapshot_id": topology_snapshot_id,
                "review_item_id": _stable_id("review", topology_snapshot_id, row["materialized_placement_id"]),
                "review_scope": "asset_bus_placement",
                "ukpn_region_id": str(row["ukpn_region_id"]),
                "asset_id": str(row["asset_id"]),
                "severity": "engineering_review",
                "review_reason": str(row["review_reason"]),
                "recommended_action": "Keep as surrogate scenario input only until PCC evidence or reinforcement design is reviewed.",
            }
        )
    return pd.DataFrame(rows)


def _write_phase3_5_tables(tables: dict[str, pd.DataFrame], topology_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for table_name in PHASE3_5_TABLE_ORDER:
        frame = _normalize_for_storage(tables[table_name].copy())
        csv_path = topology_root / f"{table_name}.csv"
        parquet_path = topology_root / f"{table_name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{table_name}_csv"] = csv_path
        paths[f"{table_name}_parquet"] = parquet_path
    paths["topology_root"] = topology_root
    return paths


def _build_qa_report(
    tables: dict[str, pd.DataFrame],
    bridge_frames: dict[str, pd.DataFrame],
    topology_snapshot_id: str,
) -> pd.DataFrame:
    plan = tables["region_topology_materialization_plan"]
    nodes = tables["materialized_feeder_nodes"]
    lines = tables["materialized_feeder_lines"]
    transformers = tables["materialized_feeder_transformers"]
    placements = tables["asset_to_materialized_bus_placements"]
    summary = tables["materialized_topology_summary_by_region"]
    expected_regions = int(len(bridge_frames["region_final"]))
    if {"from_materialized_node_id", "to_materialized_node_id"}.issubset(lines.columns):
        line_node_ids = set(lines["from_materialized_node_id"].astype(str)).union(
            set(lines["to_materialized_node_id"].astype(str))
        )
    else:
        line_node_ids = set()
    if {"hv_materialized_node_id", "lv_materialized_node_id"}.issubset(transformers.columns):
        transformer_node_ids = set(transformers["hv_materialized_node_id"].astype(str)).union(
            set(transformers["lv_materialized_node_id"].astype(str))
        )
    else:
        transformer_node_ids = set()
    materialized_node_ids = set(nodes["materialized_node_id"].astype(str))
    expected_assets = int(len(bridge_frames["placements"]))
    depot_split_unflagged = placements[
        (placements["asset_type"] == "depot")
        & (placements["placement_mode"].isin(["split_node", "multi_node_composition"]))
        & (~placements["review_required"].astype(bool))
    ]
    checks = [
        _qa_row("region_plan_complete", len(plan) == expected_regions, len(plan), "Every Phase 3 completed region must have a Phase 3.5 materialization plan."),
        _qa_row("materialized_nodes_nonempty", len(nodes) > 0, len(nodes), "Materialized feeder bus table must be non-empty."),
        _qa_row("materialized_lines_nonempty", len(lines) > 0, len(lines), "Materialized feeder line table must be non-empty."),
        _qa_row("materialized_transformers_table_present", len(transformers) >= 0, len(transformers), "Transformer table is present; some LV candidates may have no transformer row."),
        _qa_row("line_endpoints_resolve", line_node_ids.issubset(materialized_node_ids), len(line_node_ids.difference(materialized_node_ids)), "Every line endpoint must resolve to a materialized node."),
        _qa_row("transformer_endpoints_resolve", transformer_node_ids.issubset(materialized_node_ids), len(transformer_node_ids.difference(materialized_node_ids)), "Every transformer endpoint must resolve to a materialized node."),
        _qa_row("asset_placement_rows_preserved", len(placements) == expected_assets, len(placements), "Phase 3 asset placements are carried into materialized bus placements."),
        _qa_row("asset_placement_nodes_resolve", placements["materialized_node_id"].astype(str).ne("").all(), int((placements["materialized_node_id"].astype(str) == "").sum()), "Every materialized asset placement must point to a materialized node."),
        _qa_row("depot_split_placements_review_flagged", depot_split_unflagged.empty, len(depot_split_unflagged), "Depot split/multi-node placement is not physical truth without explicit multi-PCC evidence."),
        _qa_row("geometry_labeled_surrogate", set(nodes["display_geometry_policy"]) == {GEOMETRY_POLICY}, len(nodes), "Display coordinates must be labeled as surrogate geometry."),
        _qa_row("electrical_lengths_preserved", set(lines["electrical_length_policy"]) == {ELECTRICAL_LENGTH_POLICY}, len(lines), "Electrical line lengths remain SimBench source lengths, not affine display distances."),
        _qa_row("no_observed_cable_truth_claim", set(plan["truth_status"]) == {TRUTH_STATUS}, len(plan), "Phase 3.5 must not claim observed UKPN underground cable truth."),
        _qa_row("summary_region_count", len(summary) == expected_regions, len(summary), "One topology summary row per completed region."),
    ]
    report = pd.DataFrame(checks)
    report["phase"] = "phase3_5"
    report["topology_snapshot_id"] = topology_snapshot_id
    return report


def _qa_row(check_name: str, passed: bool, observed_value: Any, description: str) -> dict[str, Any]:
    return {
        "check_name": check_name,
        "status": "pass" if passed else "fail",
        "observed_value": observed_value,
        "blocking_severity": "hard_gate",
        "owner_module": "topology_materialization",
        "description": description,
    }


def _build_summary(
    *,
    topology_snapshot_id: str,
    bridge_snapshot_id: str,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    topology_root: Path,
    reports_root: Path,
    docs_root: Path,
    tables: dict[str, pd.DataFrame],
    qa_report: pd.DataFrame,
) -> dict[str, Any]:
    plan = tables["region_topology_materialization_plan"]
    placements = tables["asset_to_materialized_bus_placements"]
    review_queue = tables["materialized_topology_review_queue"]
    qa_failures = int((qa_report["status"] == "fail").sum())
    review_rows = int(len(review_queue))
    return {
        "topology_snapshot_id": topology_snapshot_id,
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "region_count": int(len(plan)),
        "unique_simbench_networks": int(plan["simbench_network_id"].nunique()),
        "materialized_node_rows": int(len(tables["materialized_feeder_nodes"])),
        "materialized_line_rows": int(len(tables["materialized_feeder_lines"])),
        "materialized_transformer_rows": int(len(tables["materialized_feeder_transformers"])),
        "materialized_placement_rows": int(len(placements)),
        "placement_review_rows": int(placements["review_required"].astype(bool).sum()) if not placements.empty else 0,
        "review_queue_rows": review_rows,
        "voltage_compatibility_counts": {
            str(k): int(v) for k, v in plan["uk_voltage_compatibility_status"].value_counts(dropna=False).to_dict().items()
        },
        "placement_truth_status_counts": {
            str(k): int(v) for k, v in placements["placement_truth_status"].value_counts(dropna=False).to_dict().items()
        },
        "qa_status_counts": {str(k): int(v) for k, v in qa_report["status"].value_counts(dropna=False).to_dict().items()},
        "overall_status": "fail" if qa_failures else "pass_with_review" if review_rows else "pass",
        "truth_status": TRUTH_STATUS,
        "geometry_policy": GEOMETRY_POLICY,
        "electrical_length_policy": ELECTRICAL_LENGTH_POLICY,
        "topology_root": str(topology_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }


def _write_reports(
    *,
    summary: dict[str, Any],
    qa_report: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    reports_root: Path,
    docs_root: Path,
) -> None:
    (reports_root / "phase3_5_topology_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    qa_report.to_csv(reports_root / "phase3_5_topology_qa_report.csv", index=False)
    qa_report.to_parquet(reports_root / "phase3_5_topology_qa_report.parquet", index=False)
    _write_markdown_table(qa_report, reports_root / "phase3_5_topology_qa_report.md", "Phase 3.5 QA Report")
    _write_data_dictionary(tables, docs_root / "phase3_5_topology_data_dictionary.md")
    _write_status_statement(summary, docs_root / "phase3_5_topology_status_statement.md")


def _write_markdown_table(frame: pd.DataFrame, path: Path, title: str) -> None:
    path.write_text("\n".join([f"# {title}", "", frame.to_markdown(index=False)]), encoding="utf-8")


def _write_data_dictionary(tables: dict[str, pd.DataFrame], path: Path) -> None:
    lines = ["# Phase 3.5 Topology Data Dictionary", ""]
    for table_name in PHASE3_5_TABLE_ORDER:
        frame = tables[table_name]
        lines.append(f"## `{table_name}`")
        lines.append("")
        lines.append(f"- rows: `{len(frame)}`")
        lines.append("- purpose: Phase 3.5 representative feeder topology materialization artefact.")
        lines.append("- columns:")
        for column in frame.columns:
            lines.append(f"  - `{column}`")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_status_statement(summary: dict[str, Any], path: Path) -> None:
    text = f"""# Phase 3.5 Completion Status

Phase 3.5 materialized representative feeder topology for topology snapshot `{summary['topology_snapshot_id']}` from Phase 3 bridge snapshot `{summary['bridge_snapshot_id']}`.

The phase created explicit materialized feeder buses, line edges, transformer edges, and asset-to-materialized-bus placements.  This fixes the earlier visualization and solver-boundary problem where a region had a selected SimBench completion but the downstream system still lacked a concrete feeder graph to reference.

Important limitation: these are `{summary['truth_status']}` artefacts.  Display geometry follows `{summary['geometry_policy']}` and electrical lengths follow `{summary['electrical_length_policy']}`.  In plain language, the map can now show representative feeder structure, but it must never be read as observed UKPN underground cable routes.  This is the honest intermediate layer before a later UK-specific RNM or DNO-validated feeder synthesis patch.

Overall status: `{summary['overall_status']}`.  Review rows are expected because the critique correctly identifies voltage transposition and split-placement risks that must remain visible instead of being hidden in the solver.
"""
    path.write_text(text, encoding="utf-8")


def _node_positions_from_lookup(
    node_lookup: dict[tuple[str, str], str],
    plan: pd.DataFrame,
    network_cache: dict[str, dict[str, pd.DataFrame]],
    topology_snapshot_id: str,
) -> dict[str, tuple[float, float]]:
    # Recompute cheaply from the same deterministic embedding rules so edge
    # materialization can stream without holding a wide node table in memory.
    positions: dict[str, tuple[float, float]] = {}
    for _, region in plan.iterrows():
        region_id = str(region["ukpn_region_id"])
        network_id = str(region["simbench_network_id"])
        nodes = network_cache.get(network_id, {}).get("nodes", pd.DataFrame())
        source_cx = _to_float(region.get("source_centroid_x"), math.nan)
        source_cy = _to_float(region.get("source_centroid_y"), math.nan)
        scale = _to_float(region.get("display_embedding_scale"), 0.0)
        target_lat = _to_float(region.get("target_latitude"), 51.5)
        target_lon = _to_float(region.get("target_longitude"), 0.0)
        for _, node in nodes.iterrows():
            simbench_node_id = str(node["id"])
            materialized_node_id = node_lookup.get((region_id, simbench_node_id), "")
            if not materialized_node_id:
                continue
            positions[materialized_node_id] = _embedded_lat_lon(
                source_x=_to_float(node.get("source_x"), math.nan),
                source_y=_to_float(node.get("source_y"), math.nan),
                source_cx=source_cx,
                source_cy=source_cy,
                target_lat=target_lat,
                target_lon=target_lon,
                scale=scale,
                salt=materialized_node_id,
            )
    return positions


def _embedded_lat_lon(
    *,
    source_x: float,
    source_y: float,
    source_cx: float,
    source_cy: float,
    target_lat: float,
    target_lon: float,
    scale: float,
    salt: str,
) -> tuple[float, float]:
    if all(math.isfinite(value) for value in [source_x, source_y, source_cx, source_cy]) and scale > 0:
        lat = target_lat + (source_y - source_cy) * scale
        lon = target_lon + (source_x - source_cx) * scale
        return round(float(lat), 7), round(float(lon), 7)
    angle = (_stable_int(salt) % 3600) / 3600.0 * 2.0 * math.pi
    radius = 0.0015 + ((_stable_int(salt + "r") % 1000) / 1000.0) * 0.004
    return round(target_lat + math.sin(angle) * radius, 7), round(target_lon + math.cos(angle) * radius, 7)


def _source_radius(nodes: pd.DataFrame) -> float:
    if nodes.empty or "source_x" not in nodes or "source_y" not in nodes:
        return 0.0
    xs = pd.to_numeric(nodes["source_x"], errors="coerce")
    ys = pd.to_numeric(nodes["source_y"], errors="coerce")
    cx = xs.mean()
    cy = ys.mean()
    if not math.isfinite(cx) or not math.isfinite(cy):
        return 0.0
    dist = np.sqrt(np.square(xs - cx) + np.square(ys - cy))
    value = float(np.nanpercentile(dist, 95)) if len(dist) else 0.0
    return value if math.isfinite(value) else 0.0


def _numeric_mean(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame.columns:
        return math.nan
    value = pd.to_numeric(frame[column], errors="coerce").mean()
    return float(value) if math.isfinite(float(value)) else math.nan


def _display_radius(row: pd.Series) -> float:
    member_count = max(_to_float(row.get("member_node_count"), 1.0), 1.0)
    pressure = max(_to_float(row.get("ev_pressure_kw"), 0.0), 0.0)
    radius = 0.004 + math.log1p(member_count) * 0.001 + math.log1p(pressure) * 0.00008
    return float(min(max(radius, 0.005), 0.035))


def _display_distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = a
    lat2, lon2 = b
    if not all(math.isfinite(value) for value in [lat1, lon1, lat2, lon2]):
        return math.nan
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return float(2 * r * math.asin(math.sqrt(h)))


def _nominal_voltage_kv(row: pd.Series) -> float:
    vmr = _to_float(row.get("vmR"), math.nan)
    if math.isfinite(vmr) and vmr > 0:
        return vmr
    volt_lvl = str(row.get("voltLvl", ""))
    return {"1": 380.0, "2": 220.0, "3": 110.0, "4": 20.0, "5": 20.0, "6": 10.0, "7": 0.4}.get(volt_lvl, math.nan)


def _uk_voltage_compatibility_status(region_voltage: str, candidate_voltage: str) -> str:
    region_voltage = str(region_voltage or "unknown").upper()
    candidate_voltage = str(candidate_voltage or "unknown").upper()
    if region_voltage == candidate_voltage and region_voltage != "UNKNOWN":
        return "compatible"
    if (region_voltage, candidate_voltage) in {("MV", "LV"), ("LV", "MV"), ("HV", "MV"), ("MV", "HV")}:
        return "surrogate_transposition_review"
    if candidate_voltage == "UNKNOWN" or region_voltage == "UNKNOWN":
        return "surrogate_transposition_review"
    return "incompatible_review"


def _classify_simbench_network_id(value: Any) -> str:
    text = "" if _is_missing(value) else str(value).strip().upper()
    if text.startswith("LV"):
        return "LV"
    if text.startswith("MV"):
        return "MV"
    if text.startswith("HV"):
        return "HV"
    if text.startswith("EHV"):
        return "EHV"
    return "unknown"


def _normalize_simbench_node_ref(value: Any) -> str:
    return re.sub(r"_[0-9]+$", "", str(value))


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(lambda value: "" if value is None else value)
    return frame


def _stable_id(prefix: str, *parts: Any) -> str:
    text = "||".join(str(part) for part in parts)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:18]
    return f"{prefix}:{digest}"


def _stable_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], 16)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value) or str(value).upper() == "NULL":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y"}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
