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


def _build_public_station_to_ukpn_tables(
    *,
    graph_frames: dict[str, pd.DataFrame],
    node_region_map: dict[str, str],
    region_features: pd.DataFrame,
    bridge_snapshot_id: str,
) -> dict[str, pd.DataFrame]:
    nodes = graph_frames["nodes"].copy()
    edges = graph_frames["edges"].copy()
    station_nodes = nodes[nodes["node_type"] == "public_ev_station"].copy()
    station_edges = edges[edges["edge_type"] == "public_station_attachment"].copy()
    station_edge_by_node = {str(row["from_node_id"]): row for _, row in station_edges.iterrows()}
    region_coords = region_features[["ukpn_region_id", "mean_latitude", "mean_longitude"]].copy()

    candidate_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []

    for _, station in station_nodes.iterrows():
        edge = station_edge_by_node.get(str(station["node_id"]))
        target_node_id = str(edge["to_node_id"]) if edge is not None else ""
        target_node = _lookup_node(nodes, target_node_id)
        ukpn_region_id = _infer_asset_region_id(
            asset_node_id=str(station["node_id"]),
            target_node_id=target_node_id,
            asset_lat=_safe_float(station.get("latitude")),
            asset_lon=_safe_float(station.get("longitude")),
            node_region_map=node_region_map,
            region_coords=region_coords,
        )
        estimated_kw = _estimate_public_station_kw(station)
        confidence = _safe_float(edge.get("confidence")) if edge is not None else 0.0
        review_required = bool(edge.get("review_required")) if edge is not None else True
        review_required = review_required or confidence < 0.7 or not ukpn_region_id

        candidate_rows.append(
            {
                "bridge_snapshot_id": bridge_snapshot_id,
                "candidate_id": _stable_id("public_station_candidate", station["node_id"], target_node_id),
                "public_station_id": str(station["native_id"]),
                "public_station_node_id": str(station["node_id"]),
                "candidate_rank": 1,
                "ukpn_node_id": target_node_id,
                "ukpn_native_id": str(target_node.get("native_id", "")) if target_node is not None else "",
                "ukpn_node_type": str(target_node.get("node_type", "")) if target_node is not None else "",
                "ukpn_region_id": ukpn_region_id,
                "distance_km": _safe_float(edge.get("distance_km")) if edge is not None else np.nan,
                "confidence": confidence,
                "relationship_status": "spatial_contextual_attachment",
                "source_bridge_kind": "anchored_inferred_join",
                "review_required": review_required,
                "estimated_public_ev_kw": estimated_kw,
                "provenance_json": _json_dumps({"source": "phase2_public_station_attachment_edge"}),
            }
        )
        final_rows.append(
            {
                "bridge_snapshot_id": bridge_snapshot_id,
                "bridge_id": _stable_id("public_station_final", station["node_id"], target_node_id),
                "public_station_id": str(station["native_id"]),
                "public_station_name": str(station.get("display_name", "")),
                "public_station_node_id": str(station["node_id"]),
                "ukpn_node_id": target_node_id,
                "ukpn_native_id": str(target_node.get("native_id", "")) if target_node is not None else "",
                "ukpn_node_type": str(target_node.get("node_type", "")) if target_node is not None else "",
                "ukpn_region_id": ukpn_region_id,
                "source_bridge_kind": "anchored_inferred_join",
                "relationship_status": "spatial_contextual_attachment",
                "confidence": confidence,
                "review_required": review_required,
                "review_reason": _review_reason(review_required, confidence, ukpn_region_id),
                "estimated_public_ev_kw": estimated_kw,
                "provenance_json": _json_dumps({"source": "phase2_public_station_attachment_edge"}),
            }
        )

    candidates = pd.DataFrame(candidate_rows)
    final = pd.DataFrame(final_rows)
    review = final[final["review_required"]].copy()
    review.insert(0, "review_id", [_stable_id("public_station_review", x) for x in review["bridge_id"]])
    review["review_queue"] = "public_station_to_ukpn"
    review["blocking_severity"] = np.where(review["ukpn_region_id"].astype(str).eq(""), "medium", "low")

    overrides = pd.DataFrame(
        columns=[
            "bridge_snapshot_id",
            "override_id",
            "public_station_id",
            "ukpn_node_id",
            "override_status",
            "author",
            "override_date_utc",
            "rationale",
            "supersession_policy",
        ]
    )
    return {
        "public_station_to_ukpn_candidates": candidates.reset_index(drop=True),
        "public_station_to_ukpn_final": final.reset_index(drop=True),
        "public_station_to_ukpn_overrides": overrides,
        "public_station_to_ukpn_review_queue": review.reset_index(drop=True),
    }


def _attach_asset_pressure_to_regions(
    region_features: pd.DataFrame,
    depot_final: pd.DataFrame,
    public_station_final: pd.DataFrame,
) -> pd.DataFrame:
    regions = region_features.copy()
    depot_pressure = depot_final.groupby("ukpn_region_id", dropna=False).agg(
        phase3_depot_count=("depot_id", "nunique"),
        estimated_depot_ev_kw=("estimated_depot_kw", "sum"),
    ).reset_index()
    public_pressure = public_station_final.groupby("ukpn_region_id", dropna=False).agg(
        phase3_public_station_count=("public_station_id", "nunique"),
        estimated_public_ev_kw=("estimated_public_ev_kw", "sum"),
    ).reset_index()
    regions = regions.merge(depot_pressure, on="ukpn_region_id", how="left")
    regions = regions.merge(public_pressure, on="ukpn_region_id", how="left")
    for column in [
        "phase3_depot_count",
        "estimated_depot_ev_kw",
        "phase3_public_station_count",
        "estimated_public_ev_kw",
    ]:
        regions[column] = pd.to_numeric(regions[column], errors="coerce").fillna(0)
    regions["ev_pressure_kw"] = regions["estimated_depot_ev_kw"] + regions["estimated_public_ev_kw"]
    regions["demand_proxy_kva"] = np.maximum(
        regions["demand_proxy_kva"],
        regions["ev_pressure_kw"].mul(1.3).clip(lower=50.0),
    )
    regions["region_required_capacity_kva"] = np.maximum(
        regions["observed_capacity_kva"],
        regions["demand_proxy_kva"].mul(1.2),
    ).clip(lower=MIN_REGION_CAPACITY_KVA)
    return regions


def _build_region_to_simbench_candidates(
    region_features: pd.DataFrame,
    candidate_library: pd.DataFrame,
    *,
    bridge_snapshot_id: str,
) -> pd.DataFrame:
    candidate_rows: list[dict[str, Any]] = []
    candidates = candidate_library.copy()
    for _, region in region_features.iterrows():
        scored_rows: list[dict[str, Any]] = []
        for _, candidate in candidates.iterrows():
            score_parts = _score_region_candidate(region, candidate)
            hard_reject_reason = _region_candidate_hard_reject_reason(region, candidate)
            score = score_parts["score"]
            if hard_reject_reason:
                score = max(0.0, score - 0.35)
            scored_rows.append(
                {
                    "bridge_snapshot_id": bridge_snapshot_id,
                    "candidate_id": _stable_id(
                        "region_simbench_candidate",
                        region["ukpn_region_id"],
                        candidate["simbench_network_id"],
                    ),
                    "ukpn_region_id": region["ukpn_region_id"],
                    "simbench_network_id": candidate["simbench_network_id"],
                    "candidate_rank": 0,
                    "score": score,
                    "voltage_match_score": score_parts["voltage_match_score"],
                    "transformer_capacity_score": score_parts["transformer_capacity_score"],
                    "load_scale_score": score_parts["load_scale_score"],
                    "graph_topology_similarity": score_parts["graph_topology_similarity"],
                    "ev_pressure_support_score": score_parts["ev_pressure_support_score"],
                    "headroom_margin_score": score_parts["headroom_margin_score"],
                    "undersized_penalty": score_parts["undersized_penalty"],
                    "hard_reject_reason": hard_reject_reason,
                    "region_required_capacity_kva": region["region_required_capacity_kva"],
                    "candidate_capacity_kva": candidate["candidate_capacity_kva"],
                    "region_member_node_count": region["member_node_count"],
                    "candidate_node_count": candidate["simbench_node_count"],
                    "completion_kind": "surrogate_completion_join",
                    "provenance_json": _json_dumps(
                        {
                            "method": "region_first_topk_simbench_scoring",
                            "score_formula": "weighted similarity with hard undersize penalty",
                        }
                    ),
                }
            )
        scored = pd.DataFrame(scored_rows)
        scored = scored.sort_values(["score", "candidate_capacity_kva"], ascending=[False, False]).head(
            TOP_K_REGION_SIMBENCH_CANDIDATES
        )
        scored["candidate_rank"] = range(1, len(scored) + 1)
        candidate_rows.extend(scored.to_dict("records"))
    return pd.DataFrame(candidate_rows).reset_index(drop=True)


def _select_region_to_simbench_final(
    candidates: pd.DataFrame,
    region_features: pd.DataFrame,
    candidate_library: pd.DataFrame,
    *,
    bridge_snapshot_id: str,
) -> pd.DataFrame:
    final_rows: list[dict[str, Any]] = []
    reuse_counts: dict[str, int] = {}
    regions_by_id = region_features.set_index("ukpn_region_id")
    candidates_by_id = candidate_library.set_index("simbench_network_id")

    region_order = region_features.sort_values(
        ["region_required_capacity_kva", "member_node_count"],
        ascending=[False, False],
    )["ukpn_region_id"].astype(str)
    for region_id in region_order:
        subset = candidates[candidates["ukpn_region_id"].astype(str) == region_id].copy()
        if subset.empty:
            continue
        subset["reuse_penalty_applied"] = subset["simbench_network_id"].map(
            lambda value: min(0.20, reuse_counts.get(str(value), 0) * 0.01)
        )
        subset["adjusted_score"] = subset["score"] - subset["reuse_penalty_applied"]
        selected = subset.sort_values(["adjusted_score", "candidate_rank"], ascending=[False, True]).iloc[0]
        simbench_id = str(selected["simbench_network_id"])
        reuse_counts[simbench_id] = reuse_counts.get(simbench_id, 0) + 1
        region = regions_by_id.loc[region_id]
        candidate = candidates_by_id.loc[simbench_id]
        composition_count, composition_reason = _composition_decision(region, candidate)
        confidence = float(max(0.0, min(1.0, selected["adjusted_score"])))
        if composition_count > 1:
            confidence = max(0.0, confidence - min(0.15, 0.015 * (composition_count - 1)))
        review_required = (
            confidence < MANUAL_REVIEW_CONFIDENCE_THRESHOLD
            or composition_count > 5
            or bool(selected["hard_reject_reason"])
        )
        final_rows.append(
            {
                "bridge_snapshot_id": bridge_snapshot_id,
                "bridge_id": _stable_id("region_to_simbench_final", region_id, simbench_id),
                "ukpn_region_id": region_id,
                "simbench_network_id": simbench_id,
                "selected_candidate_rank": int(selected["candidate_rank"]),
                "selection_score": float(selected["score"]),
                "reuse_penalty_applied": float(selected["reuse_penalty_applied"]),
                "confidence": confidence,
                "completion_mode": "multi_network_composition" if composition_count > 1 else "single_network",
                "composition_count": int(composition_count),
                "composition_reason": composition_reason,
                "review_required": bool(review_required),
                "review_reason": _region_review_reason(review_required, confidence, composition_count, selected),
                "region_required_capacity_kva": float(region["region_required_capacity_kva"]),
                "candidate_capacity_kva": float(candidate["candidate_capacity_kva"]),
                "region_member_node_count": int(region["member_node_count"]),
                "candidate_node_count": int(candidate["simbench_node_count"]),
                "relationship_status": "selected_surrogate_completion",
                "source_bridge_kind": "surrogate_completion_join",
                "provenance_json": _json_dumps(
                    {
                        "phase": "Phase 3C",
                        "method": "region_first_topk_selection_with_reuse_penalty",
                        "hard_reject_reason": selected["hard_reject_reason"],
                    }
                ),
            }
        )
    return pd.DataFrame(final_rows).sort_values("ukpn_region_id").reset_index(drop=True)


def _build_completed_region_references(region_final: pd.DataFrame, *, bridge_snapshot_id: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in region_final.iterrows():
        for slot in range(1, int(row["composition_count"]) + 1):
            rows.append(
                {
                    "bridge_snapshot_id": bridge_snapshot_id,
                    "completed_region_reference_id": _stable_id(
                        "completed_region_reference",
                        row["ukpn_region_id"],
                        row["simbench_network_id"],
                        slot,
                    ),
                    "ukpn_region_id": row["ukpn_region_id"],
                    "simbench_network_id": row["simbench_network_id"],
                    "composition_slot": slot,
                    "completion_mode": row["completion_mode"],
                    "reference_kind": "virtual_completed_graph_reference",
                    "materialization_policy": "instantiate_from_simbench_template_when_solver_case_is_built",
                    "provenance_json": _json_dumps(
                        {
                            "phase": "Phase 3C",
                            "note": "References avoid copying SimBench node/edge tables thousands of times.",
                        }
                    ),
                }
            )
    return pd.DataFrame(rows)


def _build_asset_node_placements(
    *,
    depot_final: pd.DataFrame,
    public_station_final: pd.DataFrame,
    region_final: pd.DataFrame,
    simbench_load_nodes: pd.DataFrame,
    bridge_snapshot_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    region_lookup = region_final.set_index("ukpn_region_id").to_dict("index")
    load_nodes_by_network = {
        key: frame.sort_values("node_headroom_kva_proxy", ascending=False).reset_index(drop=True)
        for key, frame in simbench_load_nodes.groupby("simbench_network_id")
    }
    assets = _asset_frame_for_placement(depot_final, public_station_final)
    candidate_rows: list[dict[str, Any]] = []
    placement_rows: list[dict[str, Any]] = []

    for _, asset in assets.iterrows():
        region = region_lookup.get(str(asset["ukpn_region_id"]))
        if region is None:
            placement_rows.append(_unplaced_asset_row(asset, bridge_snapshot_id, "missing_region_completion"))
            continue
        network_id = str(region["simbench_network_id"])
        load_nodes = load_nodes_by_network.get(network_id)
        if load_nodes is None or load_nodes.empty:
            placement_rows.append(_unplaced_asset_row(asset, bridge_snapshot_id, "missing_simbench_load_nodes"))
            continue

        selected_candidates = _candidate_placement_nodes(asset, load_nodes, TOP_K_PLACEMENT_CANDIDATES)
        for rank, (_, node) in enumerate(selected_candidates.iterrows(), start=1):
            candidate_rows.append(
                {
                    "bridge_snapshot_id": bridge_snapshot_id,
                    "placement_candidate_id": _stable_id(
                        "placement_candidate",
                        asset["asset_node_id"],
                        node["placement_node_id"],
                        rank,
                    ),
                    "asset_id": asset["asset_id"],
                    "asset_type": asset["asset_type"],
                    "asset_node_id": asset["asset_node_id"],
                    "ukpn_region_id": asset["ukpn_region_id"],
                    "simbench_network_id": network_id,
                    "candidate_rank": rank,
                    "simbench_node_id": node["simbench_node_id"],
                    "placement_node_id": node["placement_node_id"],
                    "node_headroom_kva_proxy": float(node["node_headroom_kva_proxy"]),
                    "estimated_asset_kw": float(asset["estimated_kw"]),
                    "capacity_score": _bounded_similarity(asset["estimated_kw"], node["node_headroom_kva_proxy"]),
                    "relationship_status": "placement_candidate",
                }
            )

        placement_parts = _final_placement_parts(asset, selected_candidates, region)
        for part in placement_parts:
            placement_rows.append({**part, "bridge_snapshot_id": bridge_snapshot_id})

    placements = pd.DataFrame(placement_rows)
    candidates = pd.DataFrame(candidate_rows)
    review = placements[placements["review_required"]].copy() if not placements.empty else pd.DataFrame()
    if not review.empty:
        review.insert(0, "review_id", [_stable_id("placement_review", x) for x in review["placement_id"]])
        review["review_queue"] = "asset_node_placement"
        review["blocking_severity"] = np.where(review["placement_mode"].eq("unplaced"), "high", "medium")
    else:
        review = pd.DataFrame(
            columns=[
                "review_id",
                "review_queue",
                "blocking_severity",
                "placement_id",
                "asset_id",
                "asset_type",
                "ukpn_region_id",
                "review_reason",
            ]
        )
    return candidates.reset_index(drop=True), placements.reset_index(drop=True), review.reset_index(drop=True)


def _asset_frame_for_placement(depot_final: pd.DataFrame, public_station_final: pd.DataFrame) -> pd.DataFrame:
    depot_assets = depot_final.rename(
        columns={
            "depot_id": "asset_id",
            "depot_node_id": "asset_node_id",
            "estimated_depot_kw": "estimated_kw",
        }
    ).copy()
    depot_assets["asset_type"] = "depot"
    depot_assets["asset_confidence"] = depot_assets["confidence"]
    depot_assets = depot_assets[
        ["asset_id", "asset_type", "asset_node_id", "ukpn_region_id", "estimated_kw", "asset_confidence"]
    ]

    public_assets = public_station_final.rename(
        columns={
            "public_station_id": "asset_id",
            "public_station_node_id": "asset_node_id",
            "estimated_public_ev_kw": "estimated_kw",
        }
    ).copy()
    public_assets["asset_type"] = "public_ev_station"
    public_assets["asset_confidence"] = public_assets["confidence"]
    public_assets = public_assets[
        ["asset_id", "asset_type", "asset_node_id", "ukpn_region_id", "estimated_kw", "asset_confidence"]
    ]
    return pd.concat([depot_assets, public_assets], ignore_index=True)


def _candidate_placement_nodes(asset: pd.Series, load_nodes: pd.DataFrame, top_k: int) -> pd.DataFrame:
    if asset["asset_type"] == "depot":
        return load_nodes.sort_values("node_headroom_kva_proxy", ascending=False).head(top_k).copy()
    if len(load_nodes) <= top_k:
        return load_nodes.copy()
    start = _stable_int(asset["asset_id"]) % len(load_nodes)
    indices = [(start + offset) % len(load_nodes) for offset in range(top_k)]
    return load_nodes.iloc[indices].copy()


def _final_placement_parts(asset: pd.Series, selected_candidates: pd.DataFrame, region: dict[str, Any]) -> list[dict[str, Any]]:
    estimated_kw = float(asset["estimated_kw"])
    region_confidence = float(region.get("confidence", 0.0))
    asset_confidence = float(asset.get("asset_confidence", 0.0))
    selected_candidates = selected_candidates.sort_values("node_headroom_kva_proxy", ascending=False).reset_index(drop=True)
    top_headroom = float(selected_candidates.iloc[0]["node_headroom_kva_proxy"])
    if estimated_kw <= max(25.0, top_headroom * 0.85):
        mode = "single_node"
        split_count = 1
    elif estimated_kw <= float(selected_candidates["node_headroom_kva_proxy"].head(2).sum()) * 0.85:
        mode = "split_node"
        split_count = min(2, len(selected_candidates))
    else:
        mode = "multi_node_composition"
        split_count = min(len(selected_candidates), TOP_K_PLACEMENT_CANDIDATES)

    parts: list[dict[str, Any]] = []
    total_headroom = float(selected_candidates["node_headroom_kva_proxy"].head(split_count).sum())
    for part_index, (_, node) in enumerate(selected_candidates.head(split_count).iterrows(), start=1):
        share = float(node["node_headroom_kva_proxy"]) / total_headroom if total_headroom > 0 else 1.0 / split_count
        capacity_score = min(1.0, float(node["node_headroom_kva_proxy"]) / max(estimated_kw * share, 1.0))
        confidence = max(0.0, min(1.0, region_confidence * 0.55 + asset_confidence * 0.30 + capacity_score * 0.15))
        review_required = confidence < MANUAL_REVIEW_CONFIDENCE_THRESHOLD or mode == "multi_node_composition"
        parts.append(
            {
                "placement_id": _stable_id(
                    "asset_node_placement",
                    asset["asset_node_id"],
                    node["placement_node_id"],
                    part_index,
                ),
                "asset_id": asset["asset_id"],
                "asset_type": asset["asset_type"],
                "asset_node_id": asset["asset_node_id"],
                "ukpn_region_id": asset["ukpn_region_id"],
                "simbench_network_id": region["simbench_network_id"],
                "simbench_node_id": node["simbench_node_id"],
                "placement_node_id": node["placement_node_id"],
                "placement_mode": mode,
                "placement_part_index": part_index,
                "placement_part_count": split_count,
                "assigned_kw": estimated_kw * share,
                "assigned_fraction": share,
                "node_headroom_kva_proxy": float(node["node_headroom_kva_proxy"]),
                "confidence": confidence,
                "review_required": bool(review_required),
                "review_reason": "low_confidence_or_multi_node" if review_required else "",
                "relationship_status": "synthetic_scenario_mapping",
                "source_bridge_kind": "synthetic_scenario_mapping",
                "provenance_json": _json_dumps(
                    {
                        "phase": "Phase 3D",
                        "method": "joint_region_asset_placement",
                        "note": "Depot and public station assets are placed only after UKPN region completion.",
                    }
                ),
            }
        )
    return parts


def _unplaced_asset_row(asset: pd.Series, bridge_snapshot_id: str, reason: str) -> dict[str, Any]:
    return {
        "bridge_snapshot_id": bridge_snapshot_id,
        "placement_id": _stable_id("asset_node_placement_unplaced", asset["asset_node_id"], reason),
        "asset_id": asset["asset_id"],
        "asset_type": asset["asset_type"],
        "asset_node_id": asset["asset_node_id"],
        "ukpn_region_id": asset.get("ukpn_region_id", ""),
        "simbench_network_id": "",
        "simbench_node_id": "",
        "placement_node_id": "",
        "placement_mode": "unplaced",
        "placement_part_index": 0,
        "placement_part_count": 0,
        "assigned_kw": 0.0,
        "assigned_fraction": 0.0,
        "node_headroom_kva_proxy": 0.0,
        "confidence": 0.0,
        "review_required": True,
        "review_reason": reason,
        "relationship_status": "unplaced_review_required",
        "source_bridge_kind": "synthetic_scenario_mapping",
        "provenance_json": _json_dumps({"phase": "Phase 3D", "reason": reason}),
    }


def _build_region_review_queue(region_final: pd.DataFrame, bridge_snapshot_id: str) -> pd.DataFrame:
    review = region_final[region_final["review_required"]].copy()
    if review.empty:
        return pd.DataFrame(
            columns=[
                "review_id",
                "bridge_snapshot_id",
                "review_queue",
                "blocking_severity",
                "ukpn_region_id",
                "simbench_network_id",
                "review_reason",
            ]
        )
    review.insert(0, "review_id", [_stable_id("region_review", x) for x in review["bridge_id"]])
    review["review_queue"] = "ukpn_region_to_simbench"
    review["blocking_severity"] = np.where(review["completion_mode"].eq("multi_network_composition"), "medium", "low")
    return review[
        [
            "review_id",
            "bridge_snapshot_id",
            "review_queue",
            "blocking_severity",
            "ukpn_region_id",
            "simbench_network_id",
            "review_reason",
            "confidence",
            "completion_mode",
            "composition_count",
        ]
    ].reset_index(drop=True)


def _empty_region_override_table(bridge_snapshot_id: str) -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "bridge_snapshot_id",
            "override_id",
            "ukpn_region_id",
            "simbench_network_id",
            "override_status",
            "author",
            "override_date_utc",
            "rationale",
            "supersession_policy",
        ]
    ).assign(bridge_snapshot_id=pd.Series(dtype=str))


def _empty_placement_override_table(bridge_snapshot_id: str) -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "bridge_snapshot_id",
            "override_id",
            "asset_id",
            "asset_type",
            "ukpn_region_id",
            "simbench_node_id",
            "override_status",
            "author",
            "override_date_utc",
            "rationale",
            "supersession_policy",
        ]
    ).assign(bridge_snapshot_id=pd.Series(dtype=str))


def _write_phase3_tables(tables: dict[str, pd.DataFrame], bridge_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for table_name in PHASE3_TABLE_ORDER:
        frame = tables[table_name].copy()
        frame = _normalize_for_storage(frame)
        csv_path = bridge_root / f"{table_name}.csv"
        parquet_path = bridge_root / f"{table_name}.parquet"
        frame.to_csv(csv_path, index=False)
        frame.to_parquet(parquet_path, index=False)
        paths[f"{table_name}_csv"] = csv_path
        paths[f"{table_name}_parquet"] = parquet_path
    return paths


def _build_phase3_qa_report(
    *,
    graph_frames: dict[str, pd.DataFrame],
    tables: dict[str, pd.DataFrame],
    bridge_snapshot_id: str,
) -> pd.DataFrame:
    depot_expected = int((graph_frames["nodes"]["node_type"] == "depot_anchor").sum())
    public_expected = int((graph_frames["nodes"]["node_type"] == "public_ev_station").sum())
    region_expected = int(len(graph_frames["unresolved_regions"]))
    depot_final = tables["depot_to_ukpn_final"]
    public_final = tables["public_station_to_ukpn_final"]
    region_final = tables["ukpn_region_to_simbench_final"]
    candidates = tables["ukpn_region_to_simbench_candidates"]
    placements = tables["asset_node_placements"]
    expected_assets = len(depot_final) + len(public_final)
    placement_assets = placements[placements["placement_mode"] != "unplaced"]["asset_node_id"].nunique()
    large_region_final = region_final[
        (region_final["region_required_capacity_kva"] > region_final["candidate_capacity_kva"] * 2.0)
        & (region_final["composition_count"] <= 1)
    ]

    checks = [
        _qa_row("depot_final_count", len(depot_final), len(depot_final) == depot_expected, f"Expected {depot_expected} depot anchors."),
        _qa_row(
            "depot_region_coverage_pct",
            _coverage_pct(depot_final["ukpn_region_id"]),
            depot_final["ukpn_region_id"].astype(str).ne("").all(),
            "Every depot final bridge has an observed or inferred unresolved region.",
        ),
        _qa_row(
            "public_station_final_count",
            len(public_final),
            len(public_final) == public_expected,
            f"Expected {public_expected} public station anchors.",
        ),
        _qa_row(
            "public_station_region_coverage_pct",
            _coverage_pct(public_final["ukpn_region_id"]),
            public_final["ukpn_region_id"].astype(str).ne("").all(),
            "Every public station bridge has an observed or inferred unresolved region.",
        ),
        _qa_row(
            "region_feature_count",
            len(tables["ukpn_region_features"]),
            len(tables["ukpn_region_features"]) == region_expected,
            "One feature row per unresolved UKPN region.",
        ),
        _qa_row(
            "region_completion_count",
            len(region_final),
            len(region_final) == region_expected,
            "Every unresolved region has a SimBench completion decision.",
        ),
        _qa_row(
            "region_topk_candidate_coverage_pct",
            _coverage_pct(candidates.groupby("ukpn_region_id")["candidate_rank"].count()),
            candidates["ukpn_region_id"].nunique() == region_expected,
            "Every unresolved region has stored top-k SimBench candidates.",
        ),
        _qa_row(
            "placement_asset_coverage_pct",
            round(100.0 * placement_assets / max(expected_assets, 1), 4),
            placement_assets == expected_assets,
            "Every bridged depot/public station has at least one completed-node placement.",
        ),
        _qa_row(
            "no_tiny_feeder_for_large_region_count",
            len(large_region_final),
            len(large_region_final) == 0,
            "Large regions must use composition when a single candidate is undersized.",
        ),
        _qa_row(
            "working_truth_depot_override_count",
            len(tables["depot_to_ukpn_overrides"]),
            len(tables["depot_to_ukpn_overrides"]) == depot_expected,
            "All depot working-truth baseline overrides are explicit.",
        ),
    ]
    frame = pd.DataFrame(checks)
    frame.insert(0, "bridge_snapshot_id", bridge_snapshot_id)
    return frame


def _build_phase3_summary(
    *,
    bridge_snapshot_id: str,
    graph_snapshot_id: str,
    canonical_snapshot_id: str,
    tables: dict[str, pd.DataFrame],
    qa_report: pd.DataFrame,
    bridge_root: Path,
    reports_root: Path,
    docs_root: Path,
) -> dict[str, Any]:
    return {
        "bridge_snapshot_id": bridge_snapshot_id,
        "graph_snapshot_id": graph_snapshot_id,
        "canonical_snapshot_id": canonical_snapshot_id,
        "started_and_finished_note": "Phase 3 summary records final artefacts for this run.",
        "table_counts": {name: int(len(frame)) for name, frame in tables.items()},
        "qa_status_counts": qa_report["status"].value_counts().to_dict(),
        "overall_status": "pass" if qa_report["status"].eq("pass").all() else "pass_with_review",
        "bridge_root": str(bridge_root),
        "reports_root": str(reports_root),
        "docs_root": str(docs_root),
    }


def _write_phase3_reports(
    *,
    summary: dict[str, Any],
    qa_report: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    reports_root: Path,
    docs_root: Path,
) -> None:
    summary_path = reports_root / "phase3_bridge_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    qa_report.to_csv(reports_root / "phase3_bridge_qa_report.csv", index=False)
    qa_report.to_parquet(reports_root / "phase3_bridge_qa_report.parquet", index=False)
    (reports_root / "phase3_bridge_qa_report.md").write_text(_qa_markdown(qa_report, summary), encoding="utf-8")
    (docs_root / "phase3_bridge_data_dictionary.md").write_text(_dictionary_markdown(tables), encoding="utf-8")


def _qa_markdown(qa_report: pd.DataFrame, summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 3 Bridge QA Report",
        "",
        f"- Bridge snapshot: `{summary['bridge_snapshot_id']}`",
        f"- Graph snapshot: `{summary['graph_snapshot_id']}`",
        f"- Canonical snapshot: `{summary['canonical_snapshot_id']}`",
        f"- Overall status: `{summary['overall_status']}`",
        "",
        "| Metric | Value | Status | Notes |",
        "|---|---:|---|---|",
    ]
    for _, row in qa_report.iterrows():
        lines.append(f"| {row['metric_name']} | {row['metric_value']} | {row['status']} | {row['notes']} |")
    lines.append("")
    return "\n".join(lines)


def _dictionary_markdown(tables: dict[str, pd.DataFrame]) -> str:
    lines = [
        "# Phase 3 Bridge Data Dictionary",
        "",
        "This dictionary describes the rebuilt graph-first Phase 3 artefacts.",
        "",
    ]
    for table_name in PHASE3_TABLE_ORDER:
        frame = tables[table_name]
        lines.extend(
            [
                f"## `{table_name}`",
                "",
                f"- Rows: `{len(frame)}`",
                "- Columns:",
            ]
        )
        for column in frame.columns:
            lines.append(f"  - `{column}`")
        lines.append("")
    return "\n".join(lines)


def _score_depot_ukpn_candidates(
    *,
    depot: pd.Series,
    mapping: pd.Series | None,
    candidates: pd.DataFrame,
    expected_kw: float,
    target_node_id: str,
    node_region_map: dict[str, str],
    depot_region_id: str,
    bridge_snapshot_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if candidates.empty:
        return rows
    depot_lat = _safe_float(depot.get("latitude"))
    depot_lon = _safe_float(depot.get("longitude"))
    mapping_candidate_id = str(mapping.get("candidate_id", "")) if mapping is not None else ""
    for _, candidate in candidates.iterrows():
        candidate_node_id = str(candidate["node_id"])
        distance_km = _haversine_km(
            depot_lat,
            depot_lon,
            _safe_float(candidate.get("latitude")),
            _safe_float(candidate.get("longitude")),
        )
        distance_score = 1.0 / (1.0 + max(distance_km, 0.0) / 2.0) if not math.isnan(distance_km) else 0.3
        capacity_kva = _coalesce_float(_safe_float(candidate.get("capacity_kva")), expected_kw * 1.5)
        capacity_score = min(1.0, capacity_kva / max(expected_kw, 1.0))
        candidate_region_id = node_region_map.get(candidate_node_id, "")
        region_score = 1.0 if candidate_region_id and candidate_region_id == depot_region_id else 0.65 if depot_region_id else 0.5
        working_truth_score = (
            1.0
            if candidate_node_id == target_node_id or str(candidate.get("native_id", "")) == mapping_candidate_id
            else 0.0
        )
        confidence = (
            0.35 * distance_score
            + 0.25 * capacity_score
            + 0.25 * region_score
            + 0.15 * working_truth_score
        )
        rows.append(
            {
                "bridge_snapshot_id": bridge_snapshot_id,
                "candidate_id": _stable_id("depot_ukpn_candidate", depot["node_id"], candidate_node_id),
                "depot_id": str(depot["native_id"]),
                "depot_node_id": str(depot["node_id"]),
                "candidate_rank": 0,
                "ukpn_node_id": candidate_node_id,
                "ukpn_native_id": str(candidate.get("native_id", "")),
                "ukpn_node_type": str(candidate.get("node_type", "")),
                "ukpn_region_id": candidate_region_id,
                "distance_km": distance_km,
                "expected_depot_kw": expected_kw,
                "candidate_capacity_kva": capacity_kva,
                "spatial_proximity_score": distance_score,
                "capacity_plausibility_score": capacity_score,
                "regional_consistency_score": region_score,
                "working_truth_match_score": working_truth_score,
                "confidence": confidence,
                "source_bridge_kind": "anchored_inferred_join",
                "relationship_status": "candidate",
            }
        )
    scored = pd.DataFrame(rows).sort_values(["confidence", "working_truth_match_score"], ascending=[False, False])
    scored["candidate_rank"] = range(1, len(scored) + 1)
    return scored.to_dict("records")


def _nearest_ukpn_candidates(
    *,
    asset_lat: float | None,
    asset_lon: float | None,
    ukpn_candidates: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    if asset_lat is None or asset_lon is None or ukpn_candidates.empty:
        return ukpn_candidates.head(top_n).copy()
    frame = ukpn_candidates.copy()
    frame["__distance_km"] = frame.apply(
        lambda row: _haversine_km(asset_lat, asset_lon, _safe_float(row.get("latitude")), _safe_float(row.get("longitude"))),
        axis=1,
    )
    return frame.sort_values("__distance_km").head(top_n).drop(columns=["__distance_km"])


def _score_region_candidate(region: pd.Series, candidate: pd.Series) -> dict[str, float]:
    voltage_match = _voltage_match_score(region["region_voltage_class"], candidate["simbench_voltage_class"])
    capacity_score = _log_similarity(region["region_required_capacity_kva"], candidate["candidate_capacity_kva"])
    load_scale_score = _log_similarity(region["demand_proxy_kva"], candidate["connected_load_total_kw"])
    topology_score = _log_similarity(region["topology_richness"], candidate["topology_richness"])
    ev_support = min(
        1.0,
        float(candidate["simbench_load_count"]) / max(float(region["phase3_public_station_count"]) + float(region["phase3_depot_count"]) * 3.0, 1.0),
    )
    headroom = min(1.0, float(candidate["candidate_capacity_kva"]) / max(float(region["demand_proxy_kva"]), 1.0))
    undersized_penalty = 1.0 - min(
        1.0,
        float(candidate["candidate_capacity_kva"]) / max(float(region["region_required_capacity_kva"]) * 0.5, 1.0),
    )
    score = (
        0.20 * voltage_match
        + 0.20 * capacity_score
        + 0.20 * load_scale_score
        + 0.15 * topology_score
        + 0.10 * ev_support
        + 0.15 * headroom
        - 0.15 * undersized_penalty
    )
    return {
        "score": max(0.0, min(1.0, score)),
        "voltage_match_score": voltage_match,
        "transformer_capacity_score": capacity_score,
        "load_scale_score": load_scale_score,
        "graph_topology_similarity": topology_score,
        "ev_pressure_support_score": ev_support,
        "headroom_margin_score": headroom,
        "undersized_penalty": undersized_penalty,
    }


def _region_candidate_hard_reject_reason(region: pd.Series, candidate: pd.Series) -> str:
    if float(candidate["candidate_capacity_kva"]) <= 0:
        return "zero_candidate_capacity"
    if float(candidate["simbench_node_count"]) < 3:
        return "candidate_too_few_nodes"
    if float(region["ev_pressure_kw"]) > 0 and float(candidate["candidate_capacity_kva"]) < float(region["ev_pressure_kw"]) * 0.25:
        return "candidate_below_ev_pressure_floor"
    return ""


def _composition_decision(region: pd.Series, candidate: pd.Series) -> tuple[int, str]:
    capacity_ratio = float(region["region_required_capacity_kva"]) / max(float(candidate["candidate_capacity_kva"]), 1.0)
    topology_ratio = float(region["member_node_count"]) / max(float(candidate["simbench_node_count"]), 1.0)
    count = int(math.ceil(max(capacity_ratio, topology_ratio / 3.0, 1.0)))
    count = max(1, min(count, 12))
    if count == 1:
        return 1, "single_candidate_capacity_and_topology_are_plausible"
    return count, "region_scale_exceeds_single_candidate_capacity_or_topology"


def _infer_asset_region_id(
    *,
    asset_node_id: str,
    target_node_id: str,
    asset_lat: float | None,
    asset_lon: float | None,
    node_region_map: dict[str, str],
    region_coords: pd.DataFrame,
) -> str:
    for node_id in [asset_node_id, target_node_id]:
        region_id = node_region_map.get(node_id)
        if region_id:
            return region_id
    if asset_lat is None or asset_lon is None or region_coords.empty:
        return ""
    coords = region_coords.dropna(subset=["mean_latitude", "mean_longitude"]).copy()
    if coords.empty:
        return ""
    coords["__distance_km"] = coords.apply(
        lambda row: _haversine_km(asset_lat, asset_lon, _safe_float(row["mean_latitude"]), _safe_float(row["mean_longitude"])),
        axis=1,
    )
    return str(coords.sort_values("__distance_km").iloc[0]["ukpn_region_id"])


def _lookup_node(nodes: pd.DataFrame, node_id: str) -> pd.Series | None:
    if not node_id:
        return None
    match = nodes[nodes["node_id"].astype(str) == str(node_id)]
    if match.empty:
        return None
    return match.iloc[0]


def _estimate_depot_kw(mapping: pd.Series | None, depot: pd.Series) -> float:
    capacity_kva = _safe_float(mapping.get("candidate_capacity_kva")) if mapping is not None else None
    if capacity_kva is None:
        capacity_kva = _safe_float(depot.get("capacity_kva"))
    if capacity_kva is None or capacity_kva <= 0:
        return DEFAULT_DEPOT_EV_KW
    return float(min(max(capacity_kva * 0.40, 100.0), 2000.0))


def _estimate_public_station_kw(station: pd.Series) -> float:
    attrs = _parse_json(station.get("attributes_json"))
    rating = _safe_float(attrs.get("rating_value"))
    if rating is None:
        rating = _parse_first_number(attrs.get("rating_text"))
    devices = _parse_first_number(attrs.get("total_devices"))
    devices = devices if devices is not None and devices > 0 else 1.0
    if rating is None or rating <= 0:
        return float(DEFAULT_PUBLIC_DEVICE_KW * devices)
    return float(min(max(rating * devices, DEFAULT_PUBLIC_DEVICE_KW), 700.0))


def _infer_region_voltage_class(row: pd.Series) -> str:
    boundary_type = str(row.get("boundary_node_type", "")).lower()
    if "secondary" in boundary_type:
        return "LV"
    return "MV"


def _infer_region_load_class(row: pd.Series) -> str:
    licence_area = str(row.get("licence_area", "")).upper()
    public_count = float(row.get("public_station_count", 0) or 0)
    secondary_count = float(row.get("secondary_site_count", 0) or 0)
    if licence_area == "LPN" or public_count >= 20:
        return "urban"
    if secondary_count >= 50 or public_count > 0:
        return "semiurban"
    return "rural"


def _infer_simbench_load_class(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return "unknown"
    text = " ".join(values.unique()).lower()
    if "urban" in text:
        return "urban"
    if "semi" in text:
        return "semiurban"
    if "rural" in text:
        return "rural"
    if re.search(r"\bg\d", text):
        return "commercial"
    if re.search(r"\bl\d", text):
        return "industrial"
    return "mixed"


def _parse_root_network_id(value: Any) -> str | None:
    text = "" if _is_missing(value) else str(value).strip()
    if not text:
        return None
    if "_LV" in text and text.endswith("_eq"):
        return text.split("_LV")[0]
    if "_Feeder" in text:
        return text.split("_Feeder")[0]
    direct = re.match(r"^(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)$", text)
    if direct:
        return direct.group(1)
    parts = re.findall(r"(EHV\d+|HV\d+|MV\d+\.\d+|LV\d+\.\d+)", text)
    return parts[0] if parts else text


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


def _voltage_match_score(region_voltage: str, candidate_voltage: str) -> float:
    if region_voltage == candidate_voltage:
        return 1.0
    relaxed = {("MV", "LV"), ("LV", "MV"), ("MV", "HV")}
    if (region_voltage, candidate_voltage) in relaxed:
        return 0.65
    if candidate_voltage == "unknown":
        return 0.45
    return 0.25


def _bounded_similarity(a: Any, b: Any) -> float:
    if _is_missing(a) or _is_missing(b):
        return 0.5
    af = float(a)
    bf = float(b)
    denom = max(abs(af), abs(bf), 1.0)
    return max(0.0, 1.0 - abs(af - bf) / denom)


def _log_similarity(a: Any, b: Any) -> float:
    if _is_missing(a) or _is_missing(b):
        return 0.5
    af = math.log1p(max(float(a), 0.0))
    bf = math.log1p(max(float(b), 0.0))
    denom = max(af, bf, 1.0)
    return max(0.0, 1.0 - abs(af - bf) / denom)


def _haversine_km(lat1: float | None, lon1: float | None, lat2: float | None, lon2: float | None) -> float:
    if None in [lat1, lon1, lat2, lon2]:
        return float("nan")
    radius_km = 6371.0088
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    d_phi = math.radians(float(lat2) - float(lat1))
    d_lambda = math.radians(float(lon2) - float(lon1))
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return float(2 * radius_km * math.asin(math.sqrt(a)))


def _safe_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _coalesce_float(*values: Any) -> float:
    for value in values:
        number = _safe_float(value)
        if number is not None:
            return float(number)
    return 0.0


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"NULL": np.nan, "": np.nan}), errors="coerce")


def _parse_first_number(value: Any) -> float | None:
    if _is_missing(value):
        return None
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    if not match:
        return None
    return float(match.group(0))


def _parse_json(value: Any) -> dict[str, Any]:
    if _is_missing(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        payload = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _row_to_json_safe(row: pd.Series | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: _json_safe(value) for key, value in row.to_dict().items()}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if math.isnan(float(value)):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if _is_missing(value):
        return None
    return value


def _json_dumps(value: Any) -> str:
    return json.dumps(_json_safe_recursive(value), sort_keys=True)


def _json_safe_recursive(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe_recursive(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe_recursive(item) for item in value]
    return _json_safe(value)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _normalize_for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in normalized.columns:
        if normalized[column].dtype == "object":
            normalized[column] = normalized[column].map(lambda value: "" if _is_missing(value) else value)
    return normalized


def _coverage_pct(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    return round(float(series.astype(str).ne("").mean() * 100.0), 4)


def _qa_row(metric_name: str, metric_value: Any, passed: bool, notes: str) -> dict[str, Any]:
    return {
        "metric_name": metric_name,
        "metric_value": metric_value,
        "status": "pass" if passed else "fail",
        "notes": notes,
    }


def _review_reason(review_required: bool, confidence: float, region_id: str) -> str:
    reasons: list[str] = []
    if confidence < 0.7:
        reasons.append("low_confidence")
    if not region_id:
        reasons.append("missing_region")
    if review_required and not reasons:
        reasons.append("source_marked_manual_review")
    return ";".join(reasons)


def _region_review_reason(review_required: bool, confidence: float, composition_count: int, selected: pd.Series) -> str:
    if not review_required:
        return ""
    reasons: list[str] = []
    if confidence < MANUAL_REVIEW_CONFIDENCE_THRESHOLD:
        reasons.append("low_confidence")
    if composition_count > 5:
        reasons.append("large_composition_count")
    if str(selected.get("hard_reject_reason", "")):
        reasons.append(str(selected["hard_reject_reason"]))
    return ";".join(reasons)


def _stable_id(*parts: Any) -> str:
    payload = "|".join("" if part is None else str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _stable_int(value: Any) -> int:
    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8], 16)


def _utc_snapshot_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
