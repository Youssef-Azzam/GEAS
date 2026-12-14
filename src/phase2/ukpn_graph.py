"""Rebuilt Phase 2 UKPN observed graph construction for the implementation root."""

from __future__ import annotations

import json
import math
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.logging_setup import get_logger

logger = get_logger(__name__)

GRAPH_FAMILY_IDS = {
    "grid_supply_points": "ukpn.network_infrastructure.ukpn_grid_supply_points",
    "grid_and_primary_sites": "ukpn.network_infrastructure.grid_and_primary_sites",
    "primary_transformers": "ukpn.network_infrastructure.ukpn_primary_transformers",
    "secondary_sites": "ukpn.network_infrastructure.ukpn_secondary_sites",
    "secondary_site_transformers": "ukpn.network_infrastructure.ukpn_secondary_site_transformers",
    "ltds_table_1": "ukpn.network_infrastructure.ltds_table_1_circuit_data",
    "ltds_table_2a": "ukpn.network_infrastructure.ltds_table_2a_transformer_2w",
    "ltds_table_2b": "ukpn.network_infrastructure.ltds_table_2b_transformer_data_3w",
    "public_ev_stations": "ukpn.network_infrastructure.uk_ev_charging_stations",
}
REQUIRED_GRAPH_FAMILIES = {
    "grid_supply_points",
    "grid_and_primary_sites",
    "primary_transformers",
    "secondary_sites",
    "secondary_site_transformers",
    "public_ev_stations",
}
EARTH_RADIUS_KM = 6371.0088


def run_phase2_ukpn_graph_build(
    *,
    implementation_root: Path,
    canonical_snapshot_id: str | None = None,
    graph_snapshot_id: str | None = None,
    depot_mapping_path: Path | None = None,
    public_station_secondary_threshold_km: float = 2.5,
    public_station_primary_fallback_threshold_km: float = 10.0,
) -> dict[str, Any]:
    """Build the UKPN observed graph, attachments, and unresolved-region registry."""
    started_at = datetime.now(timezone.utc)
    canonical_snapshot_id = canonical_snapshot_id or _load_latest_canonical_snapshot_id(implementation_root)
    graph_snapshot_id = graph_snapshot_id or started_at.strftime("%Y%m%dT%H%M%SZ")

    graph_root = implementation_root / "graph" / "ukpn" / f"snapshot={graph_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={graph_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={graph_snapshot_id}"
    for path in [graph_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    table_registry_df = _load_phase1_table_registry(implementation_root, canonical_snapshot_id)
    family_frames = {
        family_key: _load_family_frame(
            table_registry_df=table_registry_df,
            family_id=family_id,
            required=family_key in REQUIRED_GRAPH_FAMILIES,
        )
        for family_key, family_id in GRAPH_FAMILY_IDS.items()
    }

    depot_mapping_path = depot_mapping_path or (implementation_root.parent / "bridge" / "depot_to_ukpn_final_v2.csv")
    depot_mapping_df = _load_depot_mapping(depot_mapping_path)

    area_nodes_df = _build_licence_area_nodes(
        family_frames=family_frames,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
    )
    gsp_nodes_df = _build_gsp_nodes(family_frames["grid_supply_points"], graph_snapshot_id, canonical_snapshot_id)
    site_nodes_df = _build_site_nodes(family_frames["grid_and_primary_sites"], graph_snapshot_id, canonical_snapshot_id)
    primary_transformer_nodes_df = _build_primary_transformer_nodes(
        family_frames["primary_transformers"],
        graph_snapshot_id,
        canonical_snapshot_id,
    )
    secondary_site_nodes_df = _build_secondary_site_nodes(
        family_frames["secondary_sites"],
        graph_snapshot_id,
        canonical_snapshot_id,
    )
    secondary_transformer_nodes_df = _build_secondary_transformer_nodes(
        family_frames["secondary_site_transformers"],
        graph_snapshot_id,
        canonical_snapshot_id,
    )
    depot_nodes_df = _build_depot_nodes(depot_mapping_df, graph_snapshot_id, canonical_snapshot_id)
    public_station_nodes_df = _build_public_station_nodes(
        family_frames["public_ev_stations"],
        graph_snapshot_id,
        canonical_snapshot_id,
    )

    site_lookup = _build_node_lookup(site_nodes_df, "native_id")
    gsp_lookup = _build_node_lookup(gsp_nodes_df, "native_id")
    secondary_site_lookup = _build_node_lookup(secondary_site_nodes_df, "native_id")
    secondary_transformer_lookup = _build_node_lookup(secondary_transformer_nodes_df, "native_id")
    secondary_site_context = secondary_site_nodes_df.set_index("node_id")
    area_lookup = _build_node_lookup(area_nodes_df, "native_id")

    engineering_edges = [
        _build_area_edges(
            frames=[
                gsp_nodes_df,
                site_nodes_df,
                primary_transformer_nodes_df,
                secondary_site_nodes_df,
                secondary_transformer_nodes_df,
            ],
            area_lookup=area_lookup,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
        ),
        _build_gsp_site_edges(
            gsp_df=family_frames["grid_supply_points"],
            gsp_lookup=gsp_lookup,
            site_lookup=site_lookup,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
        ),
        _build_site_primary_transformer_edges(
            primary_transformer_nodes_df=primary_transformer_nodes_df,
            site_lookup=site_lookup,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
        ),
        _build_primary_secondary_edges(
            secondary_site_nodes_df=secondary_site_nodes_df,
            site_lookup=site_lookup,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
        ),
        _build_secondary_transformer_edges(
            secondary_transformer_nodes_df=secondary_transformer_nodes_df,
            secondary_site_lookup=secondary_site_lookup,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
        ),
        _build_ltds_edges(
            ltds1_df=family_frames["ltds_table_1"],
            ltds2a_df=family_frames["ltds_table_2a"],
            ltds2b_df=family_frames["ltds_table_2b"],
            site_lookup=site_lookup,
            site_nodes_df=site_nodes_df,
            gsp_lookup=gsp_lookup,
            graph_snapshot_id=graph_snapshot_id,
            canonical_snapshot_id=canonical_snapshot_id,
        ),
    ]

    depot_attachment_edges_df = _build_depot_attachment_edges(
        depot_nodes_df=depot_nodes_df,
        depot_mapping_df=depot_mapping_df,
        secondary_site_lookup=secondary_site_lookup,
        secondary_transformer_lookup=secondary_transformer_lookup,
        site_lookup=site_lookup,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
    )
    public_station_attachment_edges_df = _build_public_station_attachment_edges(
        public_station_nodes_df=public_station_nodes_df,
        secondary_site_nodes_df=secondary_site_nodes_df,
        site_nodes_df=site_nodes_df,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        secondary_threshold_km=public_station_secondary_threshold_km,
        primary_fallback_threshold_km=public_station_primary_fallback_threshold_km,
    )

    nodes_df = _concat_frames(
        [
            area_nodes_df,
            gsp_nodes_df,
            site_nodes_df,
            primary_transformer_nodes_df,
            secondary_site_nodes_df,
            secondary_transformer_nodes_df,
            depot_nodes_df,
            public_station_nodes_df,
        ]
    ).drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    edges_df = _concat_frames(
        engineering_edges + [depot_attachment_edges_df, public_station_attachment_edges_df]
    )
    edges_df = (
        edges_df.drop_duplicates(subset=["from_node_id", "to_node_id", "edge_type", "relation_method"])
        .sort_values(["edge_type", "from_node_id", "to_node_id"])
        .reset_index(drop=True)
    )
    edges_df["edge_id"] = [
        f"edge:{graph_snapshot_id}:{index:07d}" for index in range(1, len(edges_df) + 1)
    ]

    unresolved_regions_df, region_membership_df = _build_unresolved_regions(
        site_nodes_df=site_nodes_df,
        primary_transformer_nodes_df=primary_transformer_nodes_df,
        secondary_site_nodes_df=secondary_site_nodes_df,
        secondary_transformer_nodes_df=secondary_transformer_nodes_df,
        depot_nodes_df=depot_nodes_df,
        public_station_nodes_df=public_station_nodes_df,
        depot_attachment_edges_df=depot_attachment_edges_df,
        public_station_attachment_edges_df=public_station_attachment_edges_df,
    )

    qa_df = _build_graph_qa_report(
        nodes_df=nodes_df,
        edges_df=edges_df,
        unresolved_regions_df=unresolved_regions_df,
        depot_nodes_df=depot_nodes_df,
        public_station_nodes_df=public_station_nodes_df,
        depot_attachment_edges_df=depot_attachment_edges_df,
        public_station_attachment_edges_df=public_station_attachment_edges_df,
        secondary_site_nodes_df=secondary_site_nodes_df,
        secondary_transformer_nodes_df=secondary_transformer_nodes_df,
        secondary_site_context=secondary_site_context,
    )

    summary = _build_graph_summary(
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc),
        nodes_df=nodes_df,
        edges_df=edges_df,
        unresolved_regions_df=unresolved_regions_df,
        qa_df=qa_df,
    )

    paths = _write_phase2_outputs(
        implementation_root=implementation_root,
        graph_root=graph_root,
        reports_root=reports_root,
        docs_root=docs_root,
        nodes_df=nodes_df,
        edges_df=edges_df,
        unresolved_regions_df=unresolved_regions_df,
        region_membership_df=region_membership_df,
        qa_df=qa_df,
        summary=summary,
    )

    latest_snapshot_path = implementation_root / "graph" / "ukpn" / "latest_snapshot.json"
    with open(latest_snapshot_path, "w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(
                {
                    "graph_snapshot_id": graph_snapshot_id,
                    "canonical_snapshot_id": canonical_snapshot_id,
                    "graph_root": str(graph_root),
                    "reports_root": str(reports_root),
                    "docs_root": str(docs_root),
                }
            ),
            handle,
            indent=2,
        )
    paths["graph_latest_snapshot_json"] = latest_snapshot_path

    return {
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "summary": summary,
        "paths": paths,
        "counts": {
            "node_count": len(nodes_df),
            "edge_count": len(edges_df),
            "unresolved_region_count": len(unresolved_regions_df),
            "region_membership_count": len(region_membership_df),
            "qa_row_count": len(qa_df),
        },
    }


def _load_latest_canonical_snapshot_id(implementation_root: Path) -> str:
    latest_snapshot_path = implementation_root / "canonical" / "latest_snapshot.json"
    if not latest_snapshot_path.exists():
        raise FileNotFoundError(
            "No canonical latest snapshot metadata found. Run phase1_canonicalize.py first."
        )
    with open(latest_snapshot_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return str(payload["canonical_snapshot_id"])


def _load_phase1_table_registry(implementation_root: Path, canonical_snapshot_id: str) -> pd.DataFrame:
    table_registry_path = (
        implementation_root
        / "reports"
        / f"snapshot={canonical_snapshot_id}"
        / "canonical_table_registry.csv"
    )
    if not table_registry_path.exists():
        raise FileNotFoundError(
            f"Canonical table registry not found for snapshot {canonical_snapshot_id}: {table_registry_path}"
        )
    return pd.read_csv(table_registry_path)


def _load_family_frame(
    *,
    table_registry_df: pd.DataFrame,
    family_id: str,
    required: bool,
) -> pd.DataFrame:
    matches = table_registry_df[table_registry_df["logical_family_id"] == family_id]
    if matches.empty:
        if required:
            raise KeyError(f"Required canonical family not found in Phase 1 table registry: {family_id}")
        return pd.DataFrame()

    table_path = Path(matches.iloc[0]["table_path"])
    if not table_path.exists():
        if required:
            raise FileNotFoundError(f"Canonical family path missing for {family_id}: {table_path}")
        return pd.DataFrame()

    return pd.read_parquet(table_path)


def _load_depot_mapping(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Working-truth depot mapping not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Working-truth depot mapping is empty: {path}")
    return frame


def _build_licence_area_nodes(
    *,
    family_frames: dict[str, pd.DataFrame],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    areas = set()
    for frame in family_frames.values():
        if frame.empty:
            continue
        for column_name in ("DNO", "LicenceArea", "dno"):
            if column_name in frame.columns:
                areas.update(
                    _canonicalize_licence_area(value)
                    for value in frame[column_name].dropna().astype("string")
                    if _canonicalize_licence_area(value)
                )
    rows = []
    for area in sorted(areas):
        rows.append(
            {
                "node_id": f"context:licence_area:{area}",
                "node_type": "licence_area",
                "native_id": area,
                "display_name": area,
                "source_system": "ukpn",
                "source_family": "derived.context.licence_area",
                "licence_area": area,
                "voltage_kv": pd.NA,
                "capacity_kva": pd.NA,
                "latitude": pd.NA,
                "longitude": pd.NA,
                "graph_snapshot_id": graph_snapshot_id,
                "canonical_snapshot_id": canonical_snapshot_id,
                "attributes_json": _json_dumps({"context_type": "licence_area"}),
                "provenance_json": _json_dumps({"derivation": "phase2_context_from_canonical_families"}),
            }
        )
    return pd.DataFrame(rows, columns=_node_columns())


def _build_gsp_nodes(gsp_df: pd.DataFrame, graph_snapshot_id: str, canonical_snapshot_id: str) -> pd.DataFrame:
    if gsp_df.empty:
        return pd.DataFrame(columns=_node_columns())

    frame = gsp_df.copy()
    lat_lon = frame["Geo Point"].map(_parse_lat_lon_pair)
    frame["latitude"] = [pair[0] for pair in lat_lon]
    frame["longitude"] = [pair[1] for pair in lat_lon]
    frame["native_id"] = frame["grid_supply_point_floc"].fillna(frame["grid_supply_point"]).astype("string")
    frame["display_name"] = frame["grid_supply_point"].fillna(frame["native_id"]).astype("string")
    frame["licence_area"] = frame["dno"].map(_canonicalize_licence_area)
    frame["node_id"] = "ukpn:gsp:" + frame["native_id"].astype("string")
    frame = frame.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        node_type="gsp",
        source_family=GRAPH_FAMILY_IDS["grid_supply_points"],
        attributes_builder=lambda row: {
            "grid_supply_point": row.get("grid_supply_point"),
            "dno": row.get("dno"),
        },
    )


def _build_site_nodes(site_df: pd.DataFrame, graph_snapshot_id: str, canonical_snapshot_id: str) -> pd.DataFrame:
    if site_df.empty:
        return pd.DataFrame(columns=_node_columns())

    frame = site_df.copy()
    lat_lon = frame["Spatial Coordinates"].map(_parse_lat_lon_pair)
    frame["latitude"] = [pair[0] for pair in lat_lon]
    frame["longitude"] = [pair[1] for pair in lat_lon]
    frame["native_id"] = frame["SiteFunctionalLocation"].astype("string")
    frame["display_name"] = frame["SiteName"].fillna(frame["native_id"]).astype("string")
    frame["licence_area"] = frame["LicenceArea"].map(_canonicalize_licence_area)
    frame["voltage_kv"] = frame["SiteVoltage"].map(_parse_numeric)
    frame["capacity_kva"] = pd.NA
    frame["node_type"] = frame["SiteType"].map(_classify_site_node_type)
    frame["node_id"] = "ukpn:site:" + frame["native_id"].astype("string")
    frame = frame.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        source_family=GRAPH_FAMILY_IDS["grid_and_primary_sites"],
        attributes_builder=lambda row: {
            "site_type": row.get("SiteType"),
            "siteclassification": row.get("siteclassification"),
            "local_authority": row.get("local_authority"),
            "postcode": row.get("PostCode"),
            "power_transformer_count": _parse_numeric(row.get("PowerTransformerCount")),
        },
    )


def _build_primary_transformer_nodes(
    primary_transformer_df: pd.DataFrame,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    if primary_transformer_df.empty:
        return pd.DataFrame(columns=_node_columns())

    frame = primary_transformer_df.copy()
    lat_lon = frame["Spatial Coordinates"].map(_parse_lat_lon_pair)
    frame["latitude"] = [pair[0] for pair in lat_lon]
    frame["longitude"] = [pair[1] for pair in lat_lon]
    frame["native_id"] = frame["Functional Location"].astype("string")
    frame["display_name"] = frame["Functional Location Name"].fillna(frame["native_id"]).astype("string")
    frame["licence_area"] = frame["Licence Area"].map(_canonicalize_licence_area)
    frame["voltage_kv"] = frame["Operational Voltage (kV)"].map(_parse_numeric)
    frame["capacity_kva"] = frame["ONAN Rating (kVA)"].map(_parse_numeric)
    frame["site_native_id"] = frame["Site Functional Location"].astype("string")
    frame["node_type"] = "primary_transformer"
    frame["node_id"] = "ukpn:primary_transformer:" + frame["native_id"].astype("string")
    frame = frame.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        source_family=GRAPH_FAMILY_IDS["primary_transformers"],
        attributes_builder=lambda row: {
            "site_native_id": row.get("site_native_id"),
            "site_type": row.get("SiteType"),
            "equipment": row.get("Equipment"),
            "primary_winding_kv": _parse_numeric(row.get("Primary Winding Voltage")),
            "secondary_winding_kv": _parse_numeric(row.get("Secondary Winding Voltage")),
            "transformer_kind": row.get("Type"),
        },
    )


def _build_secondary_site_nodes(
    secondary_site_df: pd.DataFrame,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    if secondary_site_df.empty:
        return pd.DataFrame(columns=_node_columns())

    frame = secondary_site_df.copy()
    frame["native_id"] = frame["functionallocation"].astype("string")
    frame["display_name"] = frame["substationalias"].fillna(frame["native_id"]).astype("string")
    frame["licence_area"] = frame["DNO"].map(_canonicalize_licence_area)
    frame["latitude"] = frame["Latitude"].map(_parse_numeric)
    frame["longitude"] = frame["Longitude"].map(_parse_numeric)
    frame["voltage_kv"] = frame["SubstationVoltage"].map(_parse_numeric)
    frame["capacity_kva"] = frame["onanrating"].map(_parse_numeric)
    frame["parent_primary_site_native_id"] = frame["primaryfeederfunctionallocation"].astype("string")
    frame["node_type"] = "secondary_site"
    frame["node_id"] = "ukpn:secondary_site:" + frame["native_id"].astype("string")
    frame = frame.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        source_family=GRAPH_FAMILY_IDS["secondary_sites"],
        attributes_builder=lambda row: {
            "local_authority": row.get("localauthority"),
            "postcode": row.get("postcode"),
            "primaryfeeder": row.get("primaryfeeder"),
            "primaryfeederfunctionallocation": row.get("parent_primary_site_native_id"),
            "utilisation_band": row.get("Utilisation Band"),
            "demand_headroom": row.get("demand_headroom"),
            "numberoftransformers": _parse_numeric(row.get("numberoftransformers")),
            "customer_count": _parse_numeric(row.get("CustomerCount")),
        },
    )


def _build_secondary_transformer_nodes(
    secondary_transformer_df: pd.DataFrame,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    if secondary_transformer_df.empty:
        return pd.DataFrame(columns=_node_columns())

    frame = secondary_transformer_df.copy()
    lat_lon = frame["geopoint"].map(_parse_lat_lon_pair)
    frame["latitude"] = [pair[0] for pair in lat_lon]
    frame["longitude"] = [pair[1] for pair in lat_lon]
    frame["native_id"] = frame["Transformer Functional Location"].astype("string")
    frame["display_name"] = frame["Transformer Functional Location"].astype("string")
    frame["licence_area"] = frame["DNO"].map(_canonicalize_licence_area)
    frame["voltage_kv"] = frame["Operating Voltage (kV)"].map(_parse_numeric)
    frame["capacity_kva"] = frame["Onan Rating (kVA)"].map(_parse_numeric)
    frame["parent_secondary_site_native_id"] = frame["Secondary Site Functional Location"].astype("string")
    frame["node_type"] = "secondary_transformer"
    frame["node_id"] = "ukpn:secondary_transformer:" + frame["native_id"].astype("string")
    frame = frame.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        source_family=GRAPH_FAMILY_IDS["secondary_site_transformers"],
        attributes_builder=lambda row: {
            "secondary_site_native_id": row.get("parent_secondary_site_native_id"),
            "primary_winding_kv": _parse_numeric(row.get("Primary Winding (kV)")),
            "secondary_winding_v": _parse_numeric(row.get("Secondary Winding (V)")),
            "manufacturer": row.get("Manufacturer"),
            "equipment_class": row.get("Equipment Class"),
        },
    )


def _build_depot_nodes(
    depot_mapping_df: pd.DataFrame,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    frame = depot_mapping_df.copy()
    frame["native_id"] = frame["depot_id"].astype("string")
    frame["display_name"] = frame["depot_name"].astype("string")
    frame["latitude"] = frame["lat"].map(_parse_numeric)
    frame["longitude"] = frame["lon"].map(_parse_numeric)
    frame["voltage_kv"] = pd.NA
    frame["capacity_kva"] = frame["candidate_capacity_kva"].map(_parse_numeric)
    frame["licence_area"] = frame["candidate_area"].map(_canonicalize_licence_area)
    frame["node_type"] = "depot_anchor"
    frame["node_id"] = "optimise_prime:depot:" + frame["native_id"].astype("string")

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        source_family="working_truth.depot_to_ukpn_final_v2",
        attributes_builder=lambda row: {
            "chosen_ukpn_candidate": row.get("chosen_ukpn_candidate"),
            "candidate_class": row.get("candidate_class"),
            "candidate_id": row.get("candidate_id"),
            "candidate_area": row.get("candidate_area"),
            "distance_km": _parse_numeric(row.get("distance_km")),
            "confidence": _parse_numeric(row.get("confidence")),
            "review_status": row.get("review_status"),
        },
    )


def _build_public_station_nodes(
    public_station_df: pd.DataFrame,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    if public_station_df.empty:
        return pd.DataFrame(columns=_node_columns())

    frame = public_station_df.copy()
    frame["native_id"] = frame["station_id"].astype("string")
    frame["display_name"] = frame["name"].fillna(frame["station_id"]).astype("string")
    frame["latitude"] = frame["latitude"].map(_parse_numeric)
    frame["longitude"] = frame["longitude"].map(_parse_numeric)
    frame["voltage_kv"] = pd.NA
    frame["capacity_kva"] = frame["rating_value"].map(_parse_numeric)
    frame["licence_area"] = pd.NA
    frame["node_type"] = "public_ev_station"
    frame["node_id"] = "public_ev:station:" + frame["native_id"].astype("string")
    frame = frame.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    return _finalize_node_frame(
        frame=frame,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        source_family=GRAPH_FAMILY_IDS["public_ev_stations"],
        attributes_builder=lambda row: {
            "operator": row.get("operator"),
            "address": row.get("address"),
            "rating_value": _parse_numeric(row.get("rating_value")),
            "rating_text": row.get("rating_text"),
            "total_devices": row.get("total_devices"),
            "location_url": row.get("location_url"),
        },
    )


def _build_area_edges(
    *,
    frames: list[pd.DataFrame],
    area_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for frame in frames:
        if frame.empty:
            continue
        for row in frame.to_dict(orient="records"):
            area = _canonicalize_licence_area(row.get("licence_area"))
            if not area:
                continue
            area_node_id = area_lookup.get(area)
            if not area_node_id:
                continue
            rows.append(
                _make_edge_row(
                    graph_snapshot_id=graph_snapshot_id,
                    canonical_snapshot_id=canonical_snapshot_id,
                    from_node_id=row["node_id"],
                    to_node_id=area_node_id,
                    edge_type="contextual_assignment",
                    source_family=row.get("source_family", "derived.context.licence_area"),
                    relation_method="shared_licence_area",
                    confidence=1.0,
                    review_required=False,
                    distance_km=pd.NA,
                    attributes={"licence_area": area},
                )
            )
    return pd.DataFrame(rows)


def _build_gsp_site_edges(
    *,
    gsp_df: pd.DataFrame,
    gsp_lookup: dict[str, str],
    site_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if gsp_df.empty:
        return pd.DataFrame(rows)

    for row in gsp_df.to_dict(orient="records"):
        gsp_native_id = _coerce_text(row.get("grid_supply_point_floc")) or _coerce_text(row.get("grid_supply_point"))
        site_native_id = _coerce_text(row.get("grid_supply_point_floc"))
        if not gsp_native_id or not site_native_id:
            continue
        from_node_id = gsp_lookup.get(gsp_native_id)
        to_node_id = site_lookup.get(site_native_id)
        if not from_node_id or not to_node_id:
            continue
        rows.append(
            _make_edge_row(
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                from_node_id=from_node_id,
                to_node_id=to_node_id,
                edge_type="engineering_relation",
                source_family=GRAPH_FAMILY_IDS["grid_supply_points"],
                relation_method="grid_supply_point_functional_location",
                confidence=1.0,
                review_required=False,
                distance_km=pd.NA,
                attributes={"relation": "gsp_to_site"},
            )
        )
    return pd.DataFrame(rows)


def _build_site_primary_transformer_edges(
    *,
    primary_transformer_nodes_df: pd.DataFrame,
    site_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if primary_transformer_nodes_df.empty:
        return pd.DataFrame(rows)

    for row in primary_transformer_nodes_df.to_dict(orient="records"):
        site_native_id = json.loads(row["attributes_json"]).get("site_native_id")
        to_node_id = row["node_id"]
        from_node_id = site_lookup.get(site_native_id)
        if not from_node_id:
            continue
        rows.append(
            _make_edge_row(
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                from_node_id=from_node_id,
                to_node_id=to_node_id,
                edge_type="engineering_relation",
                source_family=GRAPH_FAMILY_IDS["primary_transformers"],
                relation_method="site_to_primary_transformer",
                confidence=1.0,
                review_required=False,
                distance_km=pd.NA,
                attributes={"relation": "site_to_primary_transformer"},
            )
        )
    return pd.DataFrame(rows)


def _build_primary_secondary_edges(
    *,
    secondary_site_nodes_df: pd.DataFrame,
    site_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if secondary_site_nodes_df.empty:
        return pd.DataFrame(rows)

    for row in secondary_site_nodes_df.to_dict(orient="records"):
        attrs = json.loads(row["attributes_json"])
        primary_native_id = attrs.get("primaryfeederfunctionallocation")
        if not primary_native_id:
            continue
        from_node_id = site_lookup.get(primary_native_id)
        if not from_node_id:
            continue
        rows.append(
            _make_edge_row(
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                from_node_id=from_node_id,
                to_node_id=row["node_id"],
                edge_type="engineering_relation",
                source_family=GRAPH_FAMILY_IDS["secondary_sites"],
                relation_method="primaryfeederfunctionallocation",
                confidence=0.95,
                review_required=False,
                distance_km=pd.NA,
                attributes={"relation": "primary_site_to_secondary_site"},
            )
        )
    return pd.DataFrame(rows)


def _build_secondary_transformer_edges(
    *,
    secondary_transformer_nodes_df: pd.DataFrame,
    secondary_site_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if secondary_transformer_nodes_df.empty:
        return pd.DataFrame(rows)

    for row in secondary_transformer_nodes_df.to_dict(orient="records"):
        attrs = json.loads(row["attributes_json"])
        secondary_site_native_id = attrs.get("secondary_site_native_id")
        from_node_id = secondary_site_lookup.get(secondary_site_native_id)
        if not from_node_id:
            continue
        rows.append(
            _make_edge_row(
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                from_node_id=from_node_id,
                to_node_id=row["node_id"],
                edge_type="engineering_relation",
                source_family=GRAPH_FAMILY_IDS["secondary_site_transformers"],
                relation_method="secondary_site_functional_location",
                confidence=1.0,
                review_required=False,
                distance_km=pd.NA,
                attributes={"relation": "secondary_site_to_transformer"},
            )
        )
    return pd.DataFrame(rows)


def _build_ltds_edges(
    *,
    ltds1_df: pd.DataFrame,
    ltds2a_df: pd.DataFrame,
    ltds2b_df: pd.DataFrame,
    site_lookup: dict[str, str],
    site_nodes_df: pd.DataFrame,
    gsp_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    site_name_lookup = _build_normalized_name_lookup(site_nodes_df)
    gsp_name_lookup = { _normalize_name(name): node_id for name, node_id in zip(site_nodes_df["display_name"], site_nodes_df["node_id"]) }
    del gsp_name_lookup  # placeholder to keep linter quiet in the notebook-oriented codebase.

    if not ltds1_df.empty:
        for row in ltds1_df.to_dict(orient="records"):
            from_node_id = site_lookup.get(_coerce_text(row.get("FromSubstation_SiteFunctionalLocation")))
            to_node_id = site_name_lookup.get(_normalize_name(row.get("ToSubstation")))
            if not from_node_id or not to_node_id:
                continue
            rows.append(
                _make_edge_row(
                    graph_snapshot_id=graph_snapshot_id,
                    canonical_snapshot_id=canonical_snapshot_id,
                    from_node_id=from_node_id,
                    to_node_id=to_node_id,
                    edge_type="engineering_relation",
                    source_family=GRAPH_FAMILY_IDS["ltds_table_1"],
                    relation_method="ltds_table_1_site_to_site",
                    confidence=0.9,
                    review_required=False,
                    distance_km=_parse_numeric(row.get("Circuit_Length (km)")),
                    attributes={
                        "line_name": row.get("LineName"),
                        "operating_voltage_kv": _parse_numeric(row.get("OperatingVoltage (kV)")),
                        "circuit_length_km": _parse_numeric(row.get("Circuit_Length (km)")),
                    },
                )
            )

    gsp_name_lookup = _build_gsp_name_lookup(gsp_lookup)
    for family_key, frame in (("ltds_table_2a", ltds2a_df), ("ltds_table_2b", ltds2b_df)):
        if frame.empty:
            continue
        for row in frame.to_dict(orient="records"):
            from_node_id = gsp_name_lookup.get(_normalize_name(row.get("GridSupplyPoint")))
            to_node_id = site_lookup.get(_coerce_text(row.get("SiteFunctionalLocation")))
            if not from_node_id or not to_node_id:
                continue
            rows.append(
                _make_edge_row(
                    graph_snapshot_id=graph_snapshot_id,
                    canonical_snapshot_id=canonical_snapshot_id,
                    from_node_id=from_node_id,
                    to_node_id=to_node_id,
                    edge_type="engineering_relation",
                    source_family=GRAPH_FAMILY_IDS[family_key],
                    relation_method=f"{family_key}_gsp_to_site",
                    confidence=0.92,
                    review_required=False,
                    distance_km=pd.NA,
                    attributes={
                        "hv_substation": row.get("HV_Substation"),
                        "grid_supply_point": row.get("GridSupplyPoint"),
                    },
                )
            )
    return pd.DataFrame(rows)


def _build_depot_attachment_edges(
    *,
    depot_nodes_df: pd.DataFrame,
    depot_mapping_df: pd.DataFrame,
    secondary_site_lookup: dict[str, str],
    secondary_transformer_lookup: dict[str, str],
    site_lookup: dict[str, str],
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    depot_lookup = _build_node_lookup(depot_nodes_df, "native_id")

    for row in depot_mapping_df.to_dict(orient="records"):
        from_node_id = depot_lookup.get(str(row.get("depot_id")))
        candidate_class = _coerce_text(row.get("candidate_class")).lower()
        candidate_id = _coerce_text(row.get("candidate_id"))
        if not from_node_id or not candidate_id:
            continue

        resolved_target_node_type = "unknown"
        if candidate_class == "secondary":
            to_node_id = secondary_site_lookup.get(candidate_id)
            if to_node_id:
                resolved_target_node_type = "secondary_site"
            else:
                to_node_id = secondary_transformer_lookup.get(candidate_id)
                if to_node_id:
                    resolved_target_node_type = "secondary_transformer"
                else:
                    matching_transformers = sorted(
                        node_id
                        for native_id, node_id in secondary_transformer_lookup.items()
                        if native_id.startswith(candidate_id)
                    )
                    if matching_transformers:
                        to_node_id = matching_transformers[0]
                        resolved_target_node_type = "secondary_transformer_prefix"
        else:
            to_node_id = site_lookup.get(candidate_id)
            if to_node_id:
                resolved_target_node_type = "site"
        if not to_node_id:
            continue

        rows.append(
            _make_edge_row(
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                from_node_id=from_node_id,
                to_node_id=to_node_id,
                edge_type="depot_attachment",
                source_family="working_truth.depot_to_ukpn_final_v2",
                relation_method=(
                    "working_truth_baseline_v1"
                    if resolved_target_node_type not in {"secondary_transformer", "secondary_transformer_prefix"}
                    else (
                        "working_truth_transformer_baseline_v1"
                        if resolved_target_node_type == "secondary_transformer"
                        else "working_truth_transformer_prefix_baseline_v1"
                    )
                ),
                confidence=_parse_numeric(row.get("confidence")) or 0.8,
                review_required=(
                    str(row.get("review_status", "")).lower() != "accepted"
                    or resolved_target_node_type == "secondary_transformer_prefix"
                ),
                distance_km=_parse_numeric(row.get("distance_km")),
                attributes={
                    "candidate_class": candidate_class,
                    "candidate_id": candidate_id,
                    "resolved_target_node_type": resolved_target_node_type,
                    "review_status": row.get("review_status"),
                    "upstream_review_status": row.get("upstream_review_status"),
                    "notes": row.get("notes"),
                },
            )
        )
    return pd.DataFrame(rows)


def _build_public_station_attachment_edges(
    *,
    public_station_nodes_df: pd.DataFrame,
    secondary_site_nodes_df: pd.DataFrame,
    site_nodes_df: pd.DataFrame,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    secondary_threshold_km: float,
    primary_fallback_threshold_km: float,
) -> pd.DataFrame:
    if public_station_nodes_df.empty or secondary_site_nodes_df.empty:
        return pd.DataFrame()

    station_candidates = public_station_nodes_df.dropna(subset=["latitude", "longitude"]).copy()
    secondary_candidates = secondary_site_nodes_df.dropna(subset=["latitude", "longitude"]).copy()
    primary_candidates = site_nodes_df[
        site_nodes_df["node_type"].isin(["primary_site", "grid_site"])
    ].dropna(subset=["latitude", "longitude"]).copy()

    if station_candidates.empty or secondary_candidates.empty:
        return pd.DataFrame()

    secondary_tree = BallTree(
        np.deg2rad(secondary_candidates[["latitude", "longitude"]].to_numpy()),
        metric="haversine",
    )
    primary_tree = None
    if not primary_candidates.empty:
        primary_tree = BallTree(
            np.deg2rad(primary_candidates[["latitude", "longitude"]].to_numpy()),
            metric="haversine",
        )

    station_coords = np.deg2rad(station_candidates[["latitude", "longitude"]].to_numpy())
    secondary_distances, secondary_indices = secondary_tree.query(station_coords, k=1)
    if primary_tree is not None:
        primary_distances, primary_indices = primary_tree.query(station_coords, k=1)
    else:
        primary_distances = np.full_like(secondary_distances, np.nan)
        primary_indices = np.full_like(secondary_indices, -1)

    rows: list[dict[str, Any]] = []
    for idx, station_row in enumerate(station_candidates.to_dict(orient="records")):
        secondary_distance_km = float(secondary_distances[idx][0] * EARTH_RADIUS_KM)
        secondary_target = secondary_candidates.iloc[int(secondary_indices[idx][0])]
        primary_distance_km = (
            float(primary_distances[idx][0] * EARTH_RADIUS_KM)
            if primary_tree is not None and int(primary_indices[idx][0]) >= 0
            else math.inf
        )
        primary_target = (
            primary_candidates.iloc[int(primary_indices[idx][0])]
            if primary_tree is not None and int(primary_indices[idx][0]) >= 0
            else None
        )

        target_node = secondary_target
        relation_method = "nearest_secondary_site"
        chosen_distance_km = secondary_distance_km
        if primary_target is not None and secondary_distance_km > secondary_threshold_km and primary_distance_km < secondary_distance_km and primary_distance_km <= primary_fallback_threshold_km:
            target_node = primary_target
            relation_method = "nearest_primary_site_fallback"
            chosen_distance_km = primary_distance_km

        confidence = _distance_confidence(chosen_distance_km)
        rows.append(
            _make_edge_row(
                graph_snapshot_id=graph_snapshot_id,
                canonical_snapshot_id=canonical_snapshot_id,
                from_node_id=station_row["node_id"],
                to_node_id=target_node["node_id"],
                edge_type="public_station_attachment",
                source_family=GRAPH_FAMILY_IDS["public_ev_stations"],
                relation_method=relation_method,
                confidence=confidence,
                review_required=chosen_distance_km > secondary_threshold_km,
                distance_km=round(chosen_distance_km, 6),
                attributes={
                    "operator": json.loads(station_row["attributes_json"]).get("operator"),
                    "target_node_type": target_node["node_type"],
                },
            )
        )

    return pd.DataFrame(rows)


def _build_unresolved_regions(
    *,
    site_nodes_df: pd.DataFrame,
    primary_transformer_nodes_df: pd.DataFrame,
    secondary_site_nodes_df: pd.DataFrame,
    secondary_transformer_nodes_df: pd.DataFrame,
    depot_nodes_df: pd.DataFrame,
    public_station_nodes_df: pd.DataFrame,
    depot_attachment_edges_df: pd.DataFrame,
    public_station_attachment_edges_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    region_memberships: list[dict[str, Any]] = []
    regions: dict[str, dict[str, Any]] = {}

    primary_site_nodes = site_nodes_df[site_nodes_df["node_type"].isin(["primary_site", "grid_site"])].copy()
    primary_site_lookup = primary_site_nodes.set_index("node_id").to_dict(orient="index")
    site_native_to_node = _build_node_lookup(primary_site_nodes, "native_id")

    secondary_site_region_map: dict[str, str] = {}
    for row in secondary_site_nodes_df.to_dict(orient="records"):
        attrs = json.loads(row["attributes_json"])
        primary_native_id = attrs.get("primaryfeederfunctionallocation")
        primary_node_id = site_native_to_node.get(primary_native_id)
        if primary_node_id:
            region_id = f"ukpn_region:{primary_native_id}"
            boundary_node_id = primary_node_id
        else:
            region_id = f"ukpn_region:orphan_secondary:{row['native_id']}"
            boundary_node_id = row["node_id"]
        secondary_site_region_map[row["node_id"]] = region_id
        regions.setdefault(
            region_id,
            _make_region_seed(
                region_id=region_id,
                boundary_node_id=boundary_node_id,
                boundary_native_id=primary_native_id if primary_node_id else row["native_id"],
                boundary_node_type=primary_site_lookup.get(boundary_node_id, {}).get("node_type", row["node_type"]),
                boundary_display_name=primary_site_lookup.get(boundary_node_id, {}).get("display_name", row["display_name"]),
                licence_area=primary_site_lookup.get(boundary_node_id, {}).get("licence_area", row["licence_area"]),
            ),
        )
        region_memberships.append(
            _make_region_membership_row(
                region_id=region_id,
                node_id=row["node_id"],
                node_type=row["node_type"],
                membership_reason="downstream_secondary_site",
            )
        )

    secondary_site_node_ids = set(secondary_site_nodes_df["node_id"])
    secondary_transformer_region_map: dict[str, str] = {}
    for row in secondary_transformer_nodes_df.to_dict(orient="records"):
        attrs = json.loads(row["attributes_json"])
        secondary_site_native_id = attrs.get("secondary_site_native_id")
        secondary_site_node_id = f"ukpn:secondary_site:{secondary_site_native_id}"
        region_id = secondary_site_region_map.get(secondary_site_node_id)
        if not region_id:
            continue
        secondary_transformer_region_map[row["node_id"]] = region_id
        region_memberships.append(
            _make_region_membership_row(
                region_id=region_id,
                node_id=row["node_id"],
                node_type=row["node_type"],
                membership_reason="downstream_secondary_transformer",
            )
        )

    for row in primary_transformer_nodes_df.to_dict(orient="records"):
        attrs = json.loads(row["attributes_json"])
        site_native_id = attrs.get("site_native_id")
        region_id = f"ukpn_region:{site_native_id}"
        if region_id not in regions:
            continue
        region_memberships.append(
            _make_region_membership_row(
                region_id=region_id,
                node_id=row["node_id"],
                node_type=row["node_type"],
                membership_reason="boundary_primary_transformer",
            )
        )

    for row in primary_site_nodes.to_dict(orient="records"):
        region_id = f"ukpn_region:{row['native_id']}"
        if region_id not in regions:
            continue
        region_memberships.append(
            _make_region_membership_row(
                region_id=region_id,
                node_id=row["node_id"],
                node_type=row["node_type"],
                membership_reason="boundary_site",
            )
        )

    for attachment_df, membership_reason in (
        (depot_attachment_edges_df, "attached_depot"),
        (public_station_attachment_edges_df, "attached_public_station"),
    ):
        if attachment_df.empty:
            continue
        for row in attachment_df.to_dict(orient="records"):
            target_node_id = row["to_node_id"]
            if target_node_id in secondary_site_node_ids:
                region_id = secondary_site_region_map.get(target_node_id)
            elif target_node_id in secondary_transformer_region_map:
                region_id = secondary_transformer_region_map.get(target_node_id)
            else:
                target_native_id = target_node_id.split("ukpn:site:", 1)[-1] if target_node_id.startswith("ukpn:site:") else ""
                region_id = f"ukpn_region:{target_native_id}" if target_native_id else ""
            if not region_id or region_id not in regions:
                continue
            region_memberships.append(
                _make_region_membership_row(
                    region_id=region_id,
                    node_id=row["from_node_id"],
                    node_type="depot_anchor" if membership_reason == "attached_depot" else "public_ev_station",
                    membership_reason=membership_reason,
                )
            )

    membership_df = pd.DataFrame(region_memberships).drop_duplicates(
        subset=["ukpn_region_id", "node_id", "membership_reason"]
    )
    if membership_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    node_lookup = _concat_frames(
        [
            site_nodes_df,
            primary_transformer_nodes_df,
            secondary_site_nodes_df,
            secondary_transformer_nodes_df,
            depot_nodes_df,
            public_station_nodes_df,
        ]
    ).drop_duplicates(subset=["node_id"]).set_index("node_id")

    region_rows: list[dict[str, Any]] = []
    for region_id, seed in sorted(regions.items()):
        region_members = membership_df[membership_df["ukpn_region_id"] == region_id]["node_id"].tolist()
        region_nodes = node_lookup.loc[[node_id for node_id in region_members if node_id in node_lookup.index]].copy()
        secondary_nodes = region_nodes[region_nodes["node_type"] == "secondary_site"]
        secondary_transformers = region_nodes[region_nodes["node_type"] == "secondary_transformer"]
        depots = region_nodes[region_nodes["node_type"] == "depot_anchor"]
        public_stations = region_nodes[region_nodes["node_type"] == "public_ev_station"]
        primary_transformers = region_nodes[region_nodes["node_type"] == "primary_transformer"]
        lat_values = pd.to_numeric(region_nodes["latitude"], errors="coerce").dropna()
        lon_values = pd.to_numeric(region_nodes["longitude"], errors="coerce").dropna()
        region_rows.append(
            {
                "ukpn_region_id": region_id,
                "boundary_node_id": seed["boundary_node_id"],
                "boundary_native_id": seed["boundary_native_id"],
                "boundary_node_type": seed["boundary_node_type"],
                "boundary_display_name": seed["boundary_display_name"],
                "licence_area": seed["licence_area"],
                "secondary_site_count": int((region_nodes["node_type"] == "secondary_site").sum()),
                "secondary_transformer_count": int((region_nodes["node_type"] == "secondary_transformer").sum()),
                "primary_transformer_count": int((region_nodes["node_type"] == "primary_transformer").sum()),
                "depot_count": int((region_nodes["node_type"] == "depot_anchor").sum()),
                "public_station_count": int((region_nodes["node_type"] == "public_ev_station").sum()),
                "total_secondary_capacity_kva": float(pd.to_numeric(secondary_nodes["capacity_kva"], errors="coerce").fillna(0).sum()),
                "total_transformer_capacity_kva": float(pd.to_numeric(secondary_transformers["capacity_kva"], errors="coerce").fillna(0).sum()),
                "total_primary_transformer_capacity_kva": float(pd.to_numeric(primary_transformers["capacity_kva"], errors="coerce").fillna(0).sum()),
                "mean_latitude": float(lat_values.mean()) if not lat_values.empty else pd.NA,
                "mean_longitude": float(lon_values.mean()) if not lon_values.empty else pd.NA,
                "member_node_count": len(region_members),
                "unresolved_reason": "public_lv_feeder_topology_missing_below_boundary",
                "region_descriptor_json": _json_dumps(
                    {
                        "secondary_site_ids": secondary_nodes["native_id"].tolist(),
                        "depot_ids": depots["native_id"].tolist(),
                        "public_station_ids": public_stations["native_id"].tolist(),
                    }
                ),
            }
        )

    return pd.DataFrame(region_rows), membership_df.sort_values(["ukpn_region_id", "node_type", "node_id"]).reset_index(drop=True)
