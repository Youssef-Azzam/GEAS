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
