"""Rebuilt Phase 3 bridge and regional SimBench completion implementation.

This module implements the graph-first Phase 3 contract from ``latex/main.tex``.
It treats the older ``src.bridge.phase3`` implementation as salvage/reference and
builds the new artefacts from the Phase 2 UKPN observed graph snapshot.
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


TOP_K_DEPOT_UKPN_CANDIDATES = 10
TOP_K_REGION_SIMBENCH_CANDIDATES = 5
TOP_K_PLACEMENT_CANDIDATES = 3
DEFAULT_PUBLIC_DEVICE_KW = 7.4
DEFAULT_DEPOT_EV_KW = 250.0
MIN_REGION_CAPACITY_KVA = 100.0
MANUAL_REVIEW_CONFIDENCE_THRESHOLD = 0.62

SIMBENCH_FAMILY_IDS = {
    "node": "simbench.1_complete_data_mixed_all_0_sw.node",
    "line": "simbench.1_complete_data_mixed_all_0_sw.line",
    "load": "simbench.1_complete_data_mixed_all_0_sw.load",
    "transformer": "simbench.1_complete_data_mixed_all_0_sw.transformer",
    "transformertype": "simbench.1_complete_data_mixed_all_0_sw.transformertype",
    "substation": "simbench.1_complete_data_mixed_all_0_sw.substation",
}

PHASE3_TABLE_ORDER = [
    "depot_to_ukpn_candidates",
    "depot_to_ukpn_final",
    "depot_to_ukpn_overrides",
    "depot_to_ukpn_review_queue",
    "public_station_to_ukpn_candidates",
    "public_station_to_ukpn_final",
    "public_station_to_ukpn_overrides",
    "public_station_to_ukpn_review_queue",
    "ukpn_region_features",
    "simbench_candidate_library",
    "ukpn_region_to_simbench_candidates",
    "ukpn_region_to_simbench_final",
    "ukpn_region_to_simbench_overrides",
    "ukpn_region_to_simbench_review_queue",
    "completed_region_references",
    "asset_node_placement_candidates",
    "asset_node_placements",
    "asset_node_placement_overrides",
    "asset_node_placement_review_queue",
]


def run_phase3_bridge_completion(
    *,
    implementation_root: Path,
    graph_snapshot_id: str | None = None,
    canonical_snapshot_id: str | None = None,
    bridge_snapshot_id: str | None = None,
    depot_mapping_path: Path | None = None,
) -> dict[str, Any]:
    """Run the rebuilt Phase 3 bridge and regional completion workflow."""
    implementation_root = Path(implementation_root)
    graph_meta = _load_graph_snapshot_metadata(implementation_root, graph_snapshot_id)
    graph_snapshot_id = str(graph_meta["graph_snapshot_id"])
    canonical_snapshot_id = canonical_snapshot_id or str(graph_meta["canonical_snapshot_id"])
    bridge_snapshot_id = bridge_snapshot_id or _utc_snapshot_id()

    bridge_root = implementation_root / "bridge" / "phase3" / f"snapshot={bridge_snapshot_id}"
    reports_root = implementation_root / "reports" / f"snapshot={bridge_snapshot_id}"
    docs_root = implementation_root / "docs" / f"snapshot={bridge_snapshot_id}"
    for path in [bridge_root, reports_root, docs_root]:
        path.mkdir(parents=True, exist_ok=True)

    graph_frames = _load_graph_frames(Path(graph_meta["graph_root"]))
    depot_mapping = _load_depot_mapping(depot_mapping_path)
    simbench_frames = _load_simbench_frames(implementation_root, canonical_snapshot_id)

    node_region_map = _build_node_region_map(graph_frames["region_membership"])
    region_features = _build_region_features(
        graph_frames=graph_frames,
        node_region_map=node_region_map,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    simbench_candidate_library, simbench_load_nodes = _build_simbench_candidate_library(
        simbench_frames,
        bridge_snapshot_id=bridge_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
    )

    depot_tables = _build_depot_to_ukpn_tables(
        graph_frames=graph_frames,
        depot_mapping=depot_mapping,
        node_region_map=node_region_map,
        region_features=region_features,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    public_tables = _build_public_station_to_ukpn_tables(
        graph_frames=graph_frames,
        node_region_map=node_region_map,
        region_features=region_features,
        bridge_snapshot_id=bridge_snapshot_id,
    )

    region_features = _attach_asset_pressure_to_regions(
        region_features,
        depot_tables["depot_to_ukpn_final"],
        public_tables["public_station_to_ukpn_final"],
    )
    region_candidates = _build_region_to_simbench_candidates(
        region_features,
        simbench_candidate_library,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    region_final = _select_region_to_simbench_final(
        region_candidates,
        region_features,
        simbench_candidate_library,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    completed_region_references = _build_completed_region_references(
        region_final,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    region_review_queue = _build_region_review_queue(region_final, bridge_snapshot_id)

    placement_candidates, placements, placement_review_queue = _build_asset_node_placements(
        depot_final=depot_tables["depot_to_ukpn_final"],
        public_station_final=public_tables["public_station_to_ukpn_final"],
        region_final=region_final,
        simbench_load_nodes=simbench_load_nodes,
        bridge_snapshot_id=bridge_snapshot_id,
    )

    tables: dict[str, pd.DataFrame] = {
        **depot_tables,
        **public_tables,
        "ukpn_region_features": region_features,
        "simbench_candidate_library": simbench_candidate_library,
        "ukpn_region_to_simbench_candidates": region_candidates,
        "ukpn_region_to_simbench_final": region_final,
        "ukpn_region_to_simbench_overrides": _empty_region_override_table(bridge_snapshot_id),
        "ukpn_region_to_simbench_review_queue": region_review_queue,
        "completed_region_references": completed_region_references,
        "asset_node_placement_candidates": placement_candidates,
        "asset_node_placements": placements,
        "asset_node_placement_overrides": _empty_placement_override_table(bridge_snapshot_id),
        "asset_node_placement_review_queue": placement_review_queue,
    }

    paths = _write_phase3_tables(tables, bridge_root)
    qa_report = _build_phase3_qa_report(
        graph_frames=graph_frames,
        tables=tables,
        bridge_snapshot_id=bridge_snapshot_id,
    )
    summary = _build_phase3_summary(
        bridge_snapshot_id=bridge_snapshot_id,
        graph_snapshot_id=graph_snapshot_id,
        canonical_snapshot_id=canonical_snapshot_id,
        tables=tables,
        qa_report=qa_report,
        bridge_root=bridge_root,
        reports_root=reports_root,
        docs_root=docs_root,
    )
    _write_phase3_reports(
        summary=summary,
        qa_report=qa_report,
        tables=tables,
        reports_root=reports_root,
        docs_root=docs_root,
    )

    latest_payload = {
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "bridge_root": str(bridge_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }
    latest_path = implementation_root / "bridge" / "phase3" / "latest_snapshot.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    paths["latest_snapshot_json"] = latest_path

    return {
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "summary": summary,
        "qa_report": qa_report,
        "counts": {
            "depot_final_rows": len(tables["depot_to_ukpn_final"]),
            "public_station_final_rows": len(tables["public_station_to_ukpn_final"]),
            "region_final_rows": len(tables["ukpn_region_to_simbench_final"]),
            "placement_rows": len(tables["asset_node_placements"]),
        },
        "paths": paths,
    }


def _load_graph_snapshot_metadata(implementation_root: Path, graph_snapshot_id: str | None) -> dict[str, Any]:
    if graph_snapshot_id:
        graph_root = implementation_root / "graph" / "ukpn" / f"snapshot={graph_snapshot_id}"
        reports_root = implementation_root / "reports" / f"snapshot={graph_snapshot_id}"
        docs_root = implementation_root / "docs" / f"snapshot={graph_snapshot_id}"
        canonical_snapshot_id = _load_latest_canonical_snapshot_id(implementation_root)
        return {
            "graph_snapshot_id": graph_snapshot_id,
            "canonical_snapshot_id": canonical_snapshot_id,
            "graph_root": str(graph_root),
            "reports_root": str(reports_root),
            "docs_root": str(docs_root),
        }

    latest_path = implementation_root / "graph" / "ukpn" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 2 graph latest snapshot found. Run Phase 2 before Phase 3.")
    return json.loads(latest_path.read_text(encoding="utf-8"))


def _load_latest_canonical_snapshot_id(implementation_root: Path) -> str:
    latest_path = implementation_root / "canonical" / "latest_snapshot.json"
    if not latest_path.exists():
        raise FileNotFoundError("No Phase 1 canonical latest snapshot found.")
    return str(json.loads(latest_path.read_text(encoding="utf-8"))["canonical_snapshot_id"])


def _load_graph_frames(graph_root: Path) -> dict[str, pd.DataFrame]:
    required = {
        "nodes": graph_root / "nodes.parquet",
        "edges": graph_root / "edges.parquet",
        "unresolved_regions": graph_root / "unresolved_regions.parquet",
        "region_membership": graph_root / "region_membership.parquet",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Phase 2 graph artefacts: {missing}")
    return {key: pd.read_parquet(path) for key, path in required.items()}


def _load_depot_mapping(depot_mapping_path: Path | None) -> pd.DataFrame:
    path = depot_mapping_path or Path("bridge") / "depot_to_ukpn_final_v2.csv"
    if not path.exists():
        raise FileNotFoundError(f"Working-truth depot mapping not found: {path}")
    frame = pd.read_csv(path)
    required = {"depot_id", "depot_name", "candidate_id", "candidate_class", "confidence"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Depot mapping is missing required columns: {missing}")
    return frame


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


def _build_node_region_map(region_membership: pd.DataFrame) -> dict[str, str]:
    if region_membership.empty:
        return {}
    frame = region_membership.dropna(subset=["node_id", "ukpn_region_id"]).drop_duplicates("node_id")
    return dict(zip(frame["node_id"].astype(str), frame["ukpn_region_id"].astype(str)))


def _build_region_features(
    *,
    graph_frames: dict[str, pd.DataFrame],
    node_region_map: dict[str, str],
    bridge_snapshot_id: str,
) -> pd.DataFrame:
    regions = graph_frames["unresolved_regions"].copy()
    numeric_columns = [
        "secondary_site_count",
        "secondary_transformer_count",
        "primary_transformer_count",
        "depot_count",
        "public_station_count",
        "total_secondary_capacity_kva",
        "total_transformer_capacity_kva",
        "total_primary_transformer_capacity_kva",
        "member_node_count",
        "mean_latitude",
        "mean_longitude",
    ]
    for column in numeric_columns:
        if column in regions.columns:
            regions[column] = pd.to_numeric(regions[column], errors="coerce").fillna(0)

    regions["region_voltage_class"] = regions.apply(_infer_region_voltage_class, axis=1)
    regions["region_load_class"] = regions.apply(_infer_region_load_class, axis=1)
    regions["observed_capacity_kva"] = regions[
        [
            "total_secondary_capacity_kva",
            "total_transformer_capacity_kva",
            "total_primary_transformer_capacity_kva",
        ]
    ].max(axis=1)
    regions["observed_capacity_kva"] = regions["observed_capacity_kva"].clip(lower=MIN_REGION_CAPACITY_KVA)
    regions["demand_proxy_kva"] = regions["observed_capacity_kva"].mul(0.55).clip(lower=50.0)
    regions["topology_richness"] = (
        regions["member_node_count"].fillna(0)
        + regions["secondary_site_count"].fillna(0)
        + regions["secondary_transformer_count"].fillna(0)
    )
    regions["bridge_snapshot_id"] = bridge_snapshot_id
    regions["node_region_map_coverage_note"] = f"{len(node_region_map)} graph nodes have direct region membership"
    return regions


def _build_simbench_candidate_library(
    frames: dict[str, pd.DataFrame],
    *,
    bridge_snapshot_id: str,
    canonical_snapshot_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    node = frames["node"].copy()
    line = frames["line"].copy()
    load = frames["load"].copy()
    transformer = frames["transformer"].copy()
    transformertype = frames["transformertype"].copy()
    substation = frames["substation"].copy()

    for frame in [node, line, load, transformer, substation]:
        if "subnet" not in frame.columns:
            frame["subnet"] = ""
        frame["simbench_network_id"] = frame["subnet"].map(_parse_root_network_id)

    transformertype = transformertype.rename(columns={"id": "transformer_type_id"})
    transformer = transformer.merge(
        transformertype[["transformer_type_id", "sR", "vmHV", "vmLV"]],
        left_on="type",
        right_on="transformer_type_id",
        how="left",
    )
    transformer["sR"] = _numeric(transformer.get("sR", pd.Series(dtype=float)))
    transformer["transformer_capacity_kva"] = transformer["sR"].fillna(0).mul(1000.0)

    node["vmR_numeric"] = _numeric(node.get("vmR", pd.Series(dtype=float)))
    line["length_numeric"] = _numeric(line.get("length", pd.Series(dtype=float)))
    load["pLoad_numeric"] = _numeric(load.get("pLoad", pd.Series(dtype=float)))
    load["qLoad_numeric"] = _numeric(load.get("qLoad", pd.Series(dtype=float)))
    load["sR_numeric"] = _numeric(load.get("sR", pd.Series(dtype=float)))

    node_rollup = node.groupby("simbench_network_id", dropna=True).agg(
        simbench_node_count=("id", "nunique"),
        median_node_voltage_kv=("vmR_numeric", "median"),
        raw_subnet_count=("subnet", "nunique"),
    ).reset_index()
    line_rollup = line.groupby("simbench_network_id", dropna=True).agg(
        simbench_line_count=("id", "nunique"),
        total_line_length_km=("length_numeric", "sum"),
    ).reset_index()
    transformer_rollup = transformer.groupby("simbench_network_id", dropna=True).agg(
        simbench_transformer_count=("id", "nunique"),
        transformer_capacity_total_kva=("transformer_capacity_kva", "sum"),
        transformer_capacity_median_kva=("transformer_capacity_kva", "median"),
        transformer_capacity_max_kva=("transformer_capacity_kva", "max"),
    ).reset_index()
    load_rollup = load.groupby("simbench_network_id", dropna=True).agg(
        simbench_load_count=("id", "nunique"),
        connected_load_total_kw=("pLoad_numeric", lambda s: s.fillna(0).sum() * 1000.0),
        connected_load_total_kvar=("qLoad_numeric", lambda s: s.fillna(0).sum() * 1000.0),
        connected_load_total_kva=("sR_numeric", lambda s: s.fillna(0).sum() * 1000.0),
        load_class_proxy=("profile", _infer_simbench_load_class),
    ).reset_index()

    features = node_rollup.merge(line_rollup, on="simbench_network_id", how="outer")
    features = features.merge(transformer_rollup, on="simbench_network_id", how="outer")
    features = features.merge(load_rollup, on="simbench_network_id", how="outer")
    fill_values = {
        "simbench_node_count": 0,
        "median_node_voltage_kv": 0.0,
        "raw_subnet_count": 0,
        "simbench_line_count": 0,
        "total_line_length_km": 0.0,
        "simbench_transformer_count": 0,
        "transformer_capacity_total_kva": 0.0,
        "transformer_capacity_median_kva": 0.0,
        "transformer_capacity_max_kva": 0.0,
        "simbench_load_count": 0,
        "connected_load_total_kw": 0.0,
        "connected_load_total_kvar": 0.0,
        "connected_load_total_kva": 0.0,
        "load_class_proxy": "unknown",
    }
    features = features.fillna(fill_values)
    features = features[features["simbench_network_id"].notna()].copy()
    features["simbench_voltage_class"] = features["simbench_network_id"].map(_classify_simbench_network_id)
    features["candidate_capacity_kva"] = features["transformer_capacity_total_kva"]
    features["candidate_capacity_kva"] = np.where(
        features["candidate_capacity_kva"] > 0,
        features["candidate_capacity_kva"],
        np.maximum(features["connected_load_total_kw"] * 1.4, 50.0),
    )
    features["topology_richness"] = (
        features["simbench_node_count"].astype(float)
        + features["simbench_line_count"].astype(float)
        + features["simbench_transformer_count"].astype(float) * 5.0
    )
    features["candidate_id"] = "simbench:" + features["simbench_network_id"].astype(str)
    features["bridge_snapshot_id"] = bridge_snapshot_id
    features["canonical_snapshot_id"] = canonical_snapshot_id
    features["provenance_json"] = features.apply(
        lambda row: _json_dumps(
            {
                "source": "canonical_simbench_mixed_all_0_sw",
                "root_network_id": row["simbench_network_id"],
                "phase": "phase3_candidate_library",
            }
        ),
        axis=1,
    )

    load_nodes = load.copy()
    load_nodes["simbench_network_id"] = load_nodes["subnet"].map(_parse_root_network_id)
    load_nodes["p_load_kw"] = load_nodes["pLoad_numeric"].fillna(0).mul(1000.0)
    load_nodes["s_r_kva"] = load_nodes["sR_numeric"].fillna(0).mul(1000.0)
    load_nodes["node_headroom_kva_proxy"] = np.maximum(
        load_nodes["s_r_kva"].where(load_nodes["s_r_kva"] > 0, load_nodes["p_load_kw"] * 1.5),
        25.0,
    )
    load_nodes["simbench_node_id"] = load_nodes["node"].astype(str)
    load_nodes["placement_node_id"] = (
        "simbench:"
        + load_nodes["simbench_network_id"].fillna("unknown").astype(str)
        + ":"
        + load_nodes["simbench_node_id"].astype(str)
    )
    load_nodes = load_nodes[
        [
            "simbench_network_id",
            "simbench_node_id",
            "placement_node_id",
            "id",
            "profile",
            "p_load_kw",
            "s_r_kva",
            "node_headroom_kva_proxy",
        ]
    ].dropna(subset=["simbench_network_id", "simbench_node_id"])

    return features.sort_values("simbench_network_id").reset_index(drop=True), load_nodes.reset_index(drop=True)


def _build_depot_to_ukpn_tables(
    *,
    graph_frames: dict[str, pd.DataFrame],
    depot_mapping: pd.DataFrame,
    node_region_map: dict[str, str],
    region_features: pd.DataFrame,
    bridge_snapshot_id: str,
) -> dict[str, pd.DataFrame]:
    nodes = graph_frames["nodes"].copy()
    edges = graph_frames["edges"].copy()
    depot_nodes = nodes[nodes["node_type"] == "depot_anchor"].copy()
    depot_edges = edges[edges["edge_type"] == "depot_attachment"].copy()
    ukpn_candidates = nodes[
        nodes["node_type"].isin(
            ["secondary_site", "secondary_transformer", "primary_site", "primary_transformer", "grid_site", "site"]
        )
    ].copy()
    ukpn_candidates = ukpn_candidates.dropna(subset=["latitude", "longitude"])

    region_coords = region_features[["ukpn_region_id", "mean_latitude", "mean_longitude"]].copy()
    candidate_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []
    override_rows: list[dict[str, Any]] = []

    depot_edge_by_node = {str(row["from_node_id"]): row for _, row in depot_edges.iterrows()}
    mapping_by_depot = {str(row["depot_id"]): row for _, row in depot_mapping.iterrows()}

    for _, depot in depot_nodes.iterrows():
        depot_id = str(depot["native_id"])
        mapping = mapping_by_depot.get(depot_id)
        edge = depot_edge_by_node.get(str(depot["node_id"]))
        target_node_id = str(edge["to_node_id"]) if edge is not None else ""
        target_node = _lookup_node(nodes, target_node_id)
        ukpn_region_id = _infer_asset_region_id(
            asset_node_id=str(depot["node_id"]),
            target_node_id=target_node_id,
            asset_lat=_safe_float(depot.get("latitude")),
            asset_lon=_safe_float(depot.get("longitude")),
            node_region_map=node_region_map,
            region_coords=region_coords,
        )
        expected_kw = _estimate_depot_kw(mapping, depot)
        candidate_subset = _nearest_ukpn_candidates(
            asset_lat=_safe_float(depot.get("latitude")),
            asset_lon=_safe_float(depot.get("longitude")),
            ukpn_candidates=ukpn_candidates,
            top_n=TOP_K_DEPOT_UKPN_CANDIDATES,
        )
        if target_node is not None and target_node_id not in set(candidate_subset["node_id"].astype(str)):
            candidate_subset = pd.concat([candidate_subset, target_node.to_frame().T], ignore_index=True)

        scored = _score_depot_ukpn_candidates(
            depot=depot,
            mapping=mapping,
            candidates=candidate_subset,
            expected_kw=expected_kw,
            target_node_id=target_node_id,
            node_region_map=node_region_map,
            depot_region_id=ukpn_region_id,
            bridge_snapshot_id=bridge_snapshot_id,
        )
        candidate_rows.extend(scored)

        edge_confidence = _safe_float(edge.get("confidence")) if edge is not None else None
        mapping_confidence = _safe_float(mapping.get("confidence")) if mapping is not None else None
        confidence = _coalesce_float(edge_confidence, mapping_confidence, 0.0)
        review_status = str(mapping.get("review_status", "")) if mapping is not None else ""
        review_required = review_status == "manual_review" or confidence < 0.9 or not ukpn_region_id
        final_row = {
            "bridge_snapshot_id": bridge_snapshot_id,
            "bridge_id": _stable_id("depot_to_ukpn_final", depot_id, target_node_id),
            "depot_id": depot_id,
            "depot_name": str(depot.get("display_name", "")),
            "depot_node_id": str(depot["node_id"]),
            "ukpn_node_id": target_node_id,
            "ukpn_native_id": str(target_node.get("native_id", "")) if target_node is not None else "",
            "ukpn_node_type": str(target_node.get("node_type", "")) if target_node is not None else "",
            "ukpn_region_id": ukpn_region_id,
            "source_bridge_kind": "anchored_inferred_join",
            "relationship_status": "inferred_working_truth_baseline_v1",
            "confidence": confidence,
            "review_required": bool(review_required),
            "review_reason": _review_reason(review_required, confidence, ukpn_region_id),
            "estimated_depot_kw": expected_kw,
            "provenance_json": _json_dumps(
                {
                    "source": "bridge/depot_to_ukpn_final_v2.csv",
                    "phase2_edge": _row_to_json_safe(edge) if edge is not None else None,
                    "manual_override_policy": "working_truth_baseline_v1",
                }
            ),
        }
        final_rows.append(final_row)
        override_rows.append(
            {
                "bridge_snapshot_id": bridge_snapshot_id,
                "override_id": _stable_id("depot_override", depot_id, target_node_id),
                "depot_id": depot_id,
                "ukpn_node_id": target_node_id,
                "override_status": "active_working_truth_baseline_v1",
                "author": "project_team",
                "override_date_utc": _utcnow_iso(),
                "rationale": "Current 9 depot mappings are fixed Phase 3 working-truth baseline v1.",
                "supersession_policy": "May be superseded only by explicit bridge review with provenance.",
                "source_file": "bridge/depot_to_ukpn_final_v2.csv",
            }
        )

    candidates = pd.DataFrame(candidate_rows).sort_values(["depot_id", "candidate_rank"])
    final = pd.DataFrame(final_rows).sort_values("depot_id")
    overrides = pd.DataFrame(override_rows).sort_values("depot_id")
    review = final[final["review_required"]].copy()
    review.insert(0, "review_id", [_stable_id("depot_review", x) for x in review["bridge_id"]])
    review["review_queue"] = "depot_to_ukpn"
    review["blocking_severity"] = np.where(review["ukpn_region_id"].astype(str).eq(""), "high", "medium")

    return {
        "depot_to_ukpn_candidates": candidates.reset_index(drop=True),
        "depot_to_ukpn_final": final.reset_index(drop=True),
        "depot_to_ukpn_overrides": overrides.reset_index(drop=True),
        "depot_to_ukpn_review_queue": review.reset_index(drop=True),
    }
