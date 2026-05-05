"""Build a lazy, operator-facing dashboard payload from PF surrogate v2 batches.

The output is intentionally static and chunked:

* startup files are compact indexes and summary counts;
* each secondary area has its own region chunk;
* full scenario PF rows are served from canonical parquet by the local dashboard API;
* each area has a compact operator detail JSON with provenance and table counts.

This keeps all currently staged data reachable from the dashboard without
duplicating the whole PF surrogate data lake into static browser assets.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from implementation_root.surrogate.pf_opf_v2.live_intake import (
    DEFAULT_PF_CLEANING_POLICY,
    clean_labels_for_pf_training,
)

try:
    from pyproj import Transformer
except Exception:  # pragma: no cover - only used in very small fallback envs
    Transformer = None

try:
    from shapely import wkb
except Exception:  # pragma: no cover
    wkb = None


INTAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs" / "hf_downloads" / "intake_registry"
DEFAULT_POLICY = INTAKE_ROOT / "training_unique_area_source_policy.csv"
DEFAULT_V3_POLICY = INTAKE_ROOT / "dashboard_v3_latest_area_source_policy.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-cleaned"
DEFAULT_REPORT = INTAKE_ROOT / "dashboard_payload_build_report.json"

REQUIRED_SOLVER_FILES = [
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
]

SUMMARY_SCENARIO_FIELDS = [
    "graph_id",
    "scenario_id",
    "secondary_area_id",
    "region_key",
    "scenario_family",
    "primary_class",
    "overall_tier",
    "stress_score",
    "v_min_pu",
    "v_max_pu",
    "max_line_loading_percent",
    "max_trafo_loading_percent",
    "critical_element_type",
    "critical_element_id",
    "critical_node_id",
    "critical_edge_id",
    "critical_time_index",
    "pf_converged",
    "label_valid_for_gnn",
    "invalid_reason",
    "production_proxy",
    "stress_training",
    "synthetic_stress",
    "boundary_target",
    "target_overall_tier",
    "target_subtier",
    "stress_ladder_step",
    "worker_id",
    "shard_id",
    "area_offset",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-areas", type=int, default=None, help="Optional smoke-build limit.")
    parser.add_argument("--archive-existing", action="store_true", help="Archive existing output root before writing.")
    parser.add_argument("--detail", choices=["full", "summary"], default="full")
    parser.add_argument(
        "--full-static-details",
        action="store_true",
        help="Write full scenario PF detail JSON into public data. Default uses the local API for heavy rows.",
    )
    parser.add_argument(
        "--include-all-labels",
        action="store_true",
        help="Expose all solver labels in the dashboard instead of applying the training-only clean-label policy.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_payload(
        policy_path=args.policy,
        output_root=args.output_root,
        report_path=args.report_path,
        max_areas=args.max_areas,
        archive_existing=args.archive_existing,
        detail_mode=args.detail,
        api_backed=not args.full_static_details,
        include_all_labels=args.include_all_labels,
    )
    print(json.dumps(result, indent=2))


def build_payload(
    *,
    policy_path: Path,
    output_root: Path,
    report_path: Path,
    max_areas: int | None = None,
    archive_existing: bool = False,
    detail_mode: str = "full",
    api_backed: bool = True,
    include_all_labels: bool = False,
) -> dict[str, Any]:
    policy = pd.read_csv(policy_path)
    if max_areas:
        policy = policy.head(max_areas).copy()

    if archive_existing and output_root.exists():
        archive_target = (
            PROJECT_ROOT
            / "archive"
            / "dashboard_data"
            / f"{output_root.name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        )
        archive_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(output_root), str(archive_target))

    if output_root.exists():
        shutil.rmtree(output_root)
    regions_root = output_root / "regions"
    regions_root.mkdir(parents=True, exist_ok=True)

    root_to_areas: dict[str, list[str]] = defaultdict(list)
    for row in policy.itertuples(index=False):
        root_to_areas[str(row.keep_root)].append(str(row.secondary_area_id))

    transformer = _make_transformer()
    region_index: list[dict[str, Any]] = []
    scenario_index: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    scenario_family_counts: Counter[str] = Counter()
    invalid_reason_counts: Counter[str] = Counter()
    cleaning_drop_reason_counts: Counter[str] = Counter()
    worker_counts: Counter[str] = Counter()
    totals = Counter()
    errors: list[dict[str, Any]] = []

    root_items = sorted(root_to_areas.items())
    for root_index, (root_text, area_ids) in enumerate(root_items, start=1):
        if root_index == 1 or root_index % 25 == 0 or root_index == len(root_items):
            print(
                f"[dashboard_payload] root {root_index}/{len(root_items)} areas={len(area_ids)} {Path(root_text).name}",
                flush=True,
            )
        solver_root = Path(root_text)
        try:
            _assert_solver_root(solver_root)
            topology_root = _matching_topology_root(solver_root)
            scenario_root = _matching_scenario_root(solver_root)

            labels = pd.read_parquet(solver_root / "labels.parquet")
            labels = labels[labels["secondary_area_id"].astype(str).isin(area_ids)].copy()
            nodes = pd.read_parquet(solver_root / "pf_node_labels.parquet")
            nodes = nodes[nodes["secondary_area_id"].astype(str).isin(area_ids)].copy()
            edges = pd.read_parquet(solver_root / "pf_edge_labels.parquet")
            edges = edges[edges["secondary_area_id"].astype(str).isin(area_ids)].copy()
            steps = pd.read_parquet(solver_root / "per_step_summary.parquet")
            steps = steps[steps["secondary_area_id"].astype(str).isin(area_ids)].copy()
            margins = pd.read_parquet(solver_root / "timeseries_margins.parquet")
            margins = margins[margins["secondary_area_id"].astype(str).isin(area_ids)].copy()
            ladder = pd.read_parquet(solver_root / "boundary_ladder_summary.parquet")
            ladder = ladder[ladder["secondary_area_id"].astype(str).isin(area_ids)].copy()

            topology_tables = _load_topology_tables(topology_root, area_ids)
            scenario_tables = _load_scenario_tables(scenario_root, area_ids, include_injections=not api_backed)

            for area_id in area_ids:
                area_labels_raw = labels[labels["secondary_area_id"].astype(str) == area_id].copy()
                if area_labels_raw.empty:
                    continue
                if include_all_labels:
                    area_labels = area_labels_raw
                    area_cleaning_report = {
                        "cleaning_drop_reason_counts": {},
                        "operator_dashboard_policy": "all_solver_rows_exposed",
                    }
                else:
                    area_labels, area_cleaning_report = clean_labels_for_pf_training(area_labels_raw)
                    cleaning_drop_reason_counts.update(area_cleaning_report.get("cleaning_drop_reason_counts", {}))
                if area_labels.empty:
                    continue
                valid_graph_ids = set(area_labels["graph_id"].dropna().astype(str)) if "graph_id" in area_labels.columns else set()
                area_nodes = nodes[nodes["secondary_area_id"].astype(str) == area_id].copy()
                area_edges = edges[edges["secondary_area_id"].astype(str) == area_id].copy()
                area_steps = steps[steps["secondary_area_id"].astype(str) == area_id].copy()
                area_margins = margins[margins["secondary_area_id"].astype(str) == area_id].copy()
                if valid_graph_ids:
                    area_nodes = area_nodes[area_nodes["graph_id"].astype(str).isin(valid_graph_ids)].copy()
                    area_edges = area_edges[area_edges["graph_id"].astype(str).isin(valid_graph_ids)].copy()
                    if "graph_id" in area_steps.columns:
                        area_steps = area_steps[area_steps["graph_id"].astype(str).isin(valid_graph_ids)].copy()
                    if "graph_id" in area_margins.columns:
                        area_margins = area_margins[area_margins["graph_id"].astype(str).isin(valid_graph_ids)].copy()
                area_ladder = ladder[ladder["secondary_area_id"].astype(str) == area_id].copy()
                area_topology = _slice_tables(topology_tables, area_id)
                area_scenarios = _slice_tables(scenario_tables, area_id)

                payload = _build_area_payload(
                    area_id=area_id,
                    solver_root=solver_root,
                    topology_root=topology_root,
                    scenario_root=scenario_root,
                    labels=area_labels,
                    node_labels=area_nodes,
                    edge_labels=area_edges,
                    per_step=area_steps,
                    margins=area_margins,
                    ladder=area_ladder,
                    topology=area_topology,
                    scenarios=area_scenarios,
                    transformer=transformer,
                    output_root=output_root,
                    detail_mode=detail_mode,
                    api_backed=api_backed,
                )
                region_index.append(payload["region_index"])
                scenario_index.extend(payload["priority_scenario_index"])
                class_counts.update(area_labels["primary_class"].fillna("UNKNOWN").astype(str))
                scenario_family_counts.update(area_labels["scenario_family"].fillna("unknown").astype(str))
                invalid_reason_counts.update(area_labels["invalid_reason"].fillna("").astype(str).replace("", "valid"))
                worker_counts.update(area_labels["worker_id"].fillna("unknown").astype(str))
                totals.update(payload["totals"])
        except Exception as exc:  # keep building other roots
            errors.append({"root": str(solver_root), "error": repr(exc)})

    region_index = sorted(region_index, key=lambda row: (row.get("area_numeric_id") or 0))
    scenario_index = sorted(
        scenario_index,
        key=lambda row: (str(row.get("secondary_area_id", "")), -float(row.get("stress_score") or 0.0)),
    )
    summary = _build_summary(region_index, scenario_index, class_counts, scenario_family_counts, invalid_reason_counts, worker_counts, totals)
    manifest = {
        "payload_version": "pf_surrogate_operator_lazy_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_policy": str(policy_path),
        "startup_files": ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"],
        "region_chunk_files": [
            "nodes.json",
            "edges.json",
            "cables.json",
            "assets.json",
            "loads.json",
            "transformers.json",
            "scenarios.json",
            "validation.json",
            "gnn.json",
        ],
        "area_detail_chunk_pattern": "regions/{region_key}/area-detail.json.gz plus /api/pf-surrogate/areas/{region_key}/detail",
        "scenario_index_policy": "global scenario_index.json contains one priority/worst scenario per area; all area scenarios are in regions/{region_key}/scenarios.json",
        "scenario_load_chunk_pattern": "API-backed by default: /api/pf-surrogate/areas/{region_key}/scenario-loads/{scenario_id}",
        "lazy_loading_policy": "startup indexes and compact region chunks only; full PF parquet rows are fetched from the local API on demand",
        "cleaning_policy": DEFAULT_PF_CLEANING_POLICY,
        "cleaning_drop_reason_counts": dict(cleaning_drop_reason_counts),
        "detail_mode": "local_api_from_canonical_parquet" if api_backed else "full_static_json_gzip",
        "label_visibility_policy": "all_solver_rows" if include_all_labels else "training_clean_valid_rows",
        "truth_status": "representative_ukpn_lpn_v3_physical_pf_not_hidden_cable_truth",
        "critical_mode_caveat": "V3 full48 roots support all 48 solved time steps; critical roots remain critical-state only when present.",
    }

    _write_json(output_root / "manifest.json", manifest)
    _write_json(output_root / "summary.json", summary)
    _write_json(output_root / "region_index.json", region_index)
    _write_json(output_root / "scenario_index.json", scenario_index)

    report = {
        "output_root": str(output_root),
        "area_count": len(region_index),
        "scenario_count": int(totals.get("labels", len(scenario_index))),
        "priority_scenario_count": len(scenario_index),
        "errors": errors,
        "class_counts": dict(class_counts),
        "cleaning_drop_reason_counts": dict(cleaning_drop_reason_counts),
        "label_visibility_policy": "all_solver_rows" if include_all_labels else "training_clean_valid_rows",
        "totals": dict(totals),
    }
    _write_json(report_path, report)
    return report


def _assert_solver_root(root: Path) -> None:
    missing = [name for name in REQUIRED_SOLVER_FILES if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"{root} missing {missing}")


def _matching_topology_root(solver_root: Path) -> Path:
    sibling = _matching_v3_sibling_root(solver_root, "topology")
    if sibling is not None:
        return sibling
    name = solver_root.name.replace("snapshot=pylovo_backbone_uprn_simbench_pf_labels_", "snapshot=pylovo_backbone_uprn_simbench_")
    return PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9" / name


def _matching_scenario_root(solver_root: Path) -> Path:
    sibling = _matching_v3_sibling_root(solver_root, "scenario_factory")
    if sibling is not None:
        return sibling
    name = solver_root.name.replace("snapshot=pylovo_backbone_uprn_simbench_pf_labels_", "snapshot=pylovo_backbone_uprn_simbench_scenarios_")
    return PROJECT_ROOT / "implementation_root" / "scenario_factory" / name


def _matching_v3_sibling_root(solver_root: Path, kind: str) -> Path | None:
    """Resolve V3 downloaded-bundle topology/scenario siblings.

    Current V3 bundles are self-contained under one `implementation_root`:
    `solver/snapshot=*`, `scenario_factory/snapshot=*`, and
    `topology/phase3_9/snapshot=*` share the same snapshot name. Historical V2
    roots used a name transform, which remains the fallback above.
    """
    try:
        if solver_root.parent.name != "solver":
            return None
        implementation_root = solver_root.parent.parent
        if kind == "scenario_factory":
            candidate = implementation_root / "scenario_factory" / solver_root.name
        elif kind == "topology":
            candidate = implementation_root / "topology" / "phase3_9" / solver_root.name
        else:
            return None
        return candidate if candidate.exists() else None
    except Exception:
        return None


def _load_topology_tables(root: Path, area_ids: list[str]) -> dict[str, pd.DataFrame]:
    return _load_tables(root, area_ids, [
        "electrical_nodes.parquet",
        "electrical_edges.parquet",
        "service_terminals.parquet",
        "topology_candidates.parquet",
        "topology_qa.parquet",
        "cable_sizing.parquet",
        "feeder_split.parquet",
    ])


def _load_scenario_tables(root: Path, area_ids: list[str], include_injections: bool = True) -> dict[str, pd.DataFrame]:
    names = [
        "scenario_manifest.parquet",
        "scenarios.parquet",
        "ev_bus_injections.parquet",
        "base_load_timeseries.parquet",
        "base_load_calibration.parquet",
        "ev_station_profiles.parquet",
        "profile_assignments.parquet",
        "scenario_candidate_rejections.parquet",
    ]
    if include_injections:
        names.insert(1, "injection_timeseries.parquet")
    return _load_tables(root, area_ids, names)


def _load_tables(root: Path, area_ids: list[str], names: list[str]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if not root.exists():
        return tables
    area_set = set(map(str, area_ids))
    for name in names:
        path = root / name
        if not path.exists():
            continue
        try:
            frame = pd.read_parquet(path, filters=[("secondary_area_id", "in", list(area_set))])
        except Exception:
            frame = pd.read_parquet(path)
        if "secondary_area_id" in frame.columns:
            frame = frame[frame["secondary_area_id"].astype(str).isin(area_set)].copy()
        tables[name.removesuffix(".parquet")] = frame
    return tables


def _slice_tables(tables: dict[str, pd.DataFrame], area_id: str) -> dict[str, pd.DataFrame]:
    result = {}
    for name, frame in tables.items():
        if "secondary_area_id" in frame.columns:
            result[name] = frame[frame["secondary_area_id"].astype(str) == str(area_id)].copy()
        else:
            result[name] = frame.copy()
    return result


def _build_area_payload(
    *,
    area_id: str,
    solver_root: Path,
    topology_root: Path,
    scenario_root: Path,
    labels: pd.DataFrame,
    node_labels: pd.DataFrame,
    edge_labels: pd.DataFrame,
    per_step: pd.DataFrame,
    margins: pd.DataFrame,
    ladder: pd.DataFrame,
    topology: dict[str, pd.DataFrame],
    scenarios: dict[str, pd.DataFrame],
    transformer: Any,
    output_root: Path,
    detail_mode: str,
    api_backed: bool,
) -> dict[str, Any]:
    region_key = _safe_key(area_id)
    region_dir = output_root / "regions" / region_key
    scenario_dir = region_dir / "scenario-loads"
    scenario_dir.mkdir(parents=True, exist_ok=True)

    topo_nodes = topology.get("electrical_nodes", pd.DataFrame()).copy()
    topo_edges = topology.get("electrical_edges", pd.DataFrame()).copy()
    service_terminals = topology.get("service_terminals", pd.DataFrame()).copy()
    topology_qa = topology.get("topology_qa", pd.DataFrame()).copy()
    topology_candidates = topology.get("topology_candidates", pd.DataFrame()).copy()
    injections = scenarios.get("injection_timeseries", pd.DataFrame()).copy()

    nodes = _dashboard_nodes(topo_nodes, transformer)
    edges = _dashboard_edges(topo_edges, transformer)
    cables = [row for row in edges if str(row.get("edge_type", "")).lower() != "transformer_link"]
    transformers = [row for row in edges if str(row.get("edge_type", "")).lower() == "transformer_link"]
    assets = _dashboard_assets(service_terminals, topo_nodes, transformer)
    loads = _load_payload(injections)
    scenario_records = _scenario_index_records(labels, region_key)
    priority_scenario_records = sorted(
        scenario_records,
        key=lambda row: (float(row.get("stress_max") or 0.0), float(row.get("max_loading_percent") or 0.0)),
        reverse=True,
    )[:1]
    validation = _validation_payload(topology_qa, topology_candidates, ladder, labels)

    if api_backed:
        _write_json(
            scenario_dir / "README.json",
            {
                "secondary_area_id": area_id,
                "scenario_count": int(labels["scenario_id"].nunique()),
                "mode": "api_backed",
                "endpoint_pattern": f"/api/pf-surrogate/areas/{region_key}/scenario-loads/{{safe_scenario_id}}",
                "note": "Full PF node/edge/time-step rows are served from canonical parquet on demand.",
            },
        )
    else:
        scenario_payloads = {}
        for scenario_id in labels["scenario_id"].dropna().astype(str).unique().tolist():
            scenario_payloads[_safe_key(scenario_id)] = _scenario_load_payload(
                area_id=area_id,
                scenario_id=scenario_id,
                labels=labels,
                node_labels=node_labels,
                edge_labels=edge_labels,
                per_step=per_step,
                margins=margins,
                injections=injections,
            )
        _write_json_gzip(
            scenario_dir / "all.json.gz",
            {
                "secondary_area_id": area_id,
                "scenario_count": len(scenario_payloads),
                "scenarios": scenario_payloads,
            },
        )

    _write_json(region_dir / "nodes.json", nodes)
    _write_json(region_dir / "edges.json", edges)
    _write_json(region_dir / "cables.json", cables)
    _write_json(region_dir / "assets.json", assets)
    _write_json(region_dir / "loads.json", loads)
    _write_json(region_dir / "transformers.json", transformers)
    _write_json(region_dir / "scenarios.json", scenario_records)
    _write_json(region_dir / "validation.json", validation)
    _write_json(region_dir / "gnn.json", _gnn_placeholder(labels, node_labels, edge_labels))
    _write_json_gzip(
        region_dir / "area-detail.json.gz",
        _area_detail_payload(
            solver_root=solver_root,
            topology_root=topology_root,
            scenario_root=scenario_root,
            labels=labels,
            node_labels=node_labels,
            edge_labels=edge_labels,
            per_step=per_step,
            margins=margins,
            ladder=ladder,
            topology=topology,
            scenarios=scenarios,
            detail_mode="summary" if api_backed else detail_mode,
        ),
    )

    latitudes = [row.get("latitude") for row in nodes if _finite(row.get("latitude"))]
    longitudes = [row.get("longitude") for row in nodes if _finite(row.get("longitude"))]
    class_counts = labels["primary_class"].fillna("UNKNOWN").astype(str).value_counts().to_dict()
    invalid_counts = labels["invalid_reason"].fillna("").astype(str).replace("", "valid").value_counts().to_dict()
    region_index = {
        "region_key": region_key,
        "ukpn_region_id": area_id,
        "secondary_area_id": area_id,
        "area_numeric_id": _area_number(area_id),
        "latitude": _median(latitudes),
        "longitude": _median(longitudes),
        "node_count": len(nodes),
        "cable_count": len(cables),
        "engineering_edge_count": len(edges),
        "asset_count": len(assets),
        "depot_count": 0,
        "public_station_count": sum(1 for row in assets if row.get("asset_type") == "public_ev_station"),
        "scenario_count": int(labels["scenario_id"].nunique()),
        "valid_scenario_count": int(labels["label_valid_for_gnn"].astype(bool).sum()) if "label_valid_for_gnn" in labels else 0,
        "violation_count": int((labels["primary_class"].astype(str) == "VIOLATION").sum()),
        "near_count": int((labels["primary_class"].astype(str) == "NEAR").sum()),
        "safe_count": int((labels["primary_class"].astype(str) == "SAFE").sum()),
        "infeasible_count": int((labels["primary_class"].astype(str) == "INFEASIBLE").sum()),
        "worst_stress": _safe_max(labels.get("stress_score")),
        "min_voltage_pu": _safe_min(labels.get("v_min_pu")),
        "max_line_loading_percent": _safe_max(labels.get("max_line_loading_percent")),
        "max_trafo_loading_percent": _safe_max(labels.get("max_trafo_loading_percent")),
        "label_class": _region_label(labels),
        "class_counts": class_counts,
        "invalid_reason_counts": invalid_counts,
        "chunk_base_path": f"regions/{region_key}",
        "truth_status": "representative_synthetic_not_hidden_ukpn_cable_truth",
        "route_truth_status": _mode(topo_edges.get("route_truth_status")) or "representative_road_routed_not_observed_cable_truth",
    }
    totals = Counter({
        "areas": 1,
        "labels": len(labels),
        "node_label_rows": len(node_labels),
        "edge_label_rows": len(edge_labels),
        "per_step_rows": len(per_step),
        "margin_rows": len(margins),
        "topology_nodes": len(topo_nodes),
        "topology_edges": len(topo_edges),
    })
    return {"region_index": region_index, "scenario_index": scenario_records, "priority_scenario_index": priority_scenario_records, "totals": totals}


def _dashboard_nodes(nodes: pd.DataFrame, transformer: Any) -> list[dict[str, Any]]:
    if nodes.empty:
        return []
    rows = []
    for idx, record in enumerate(nodes.to_dict(orient="records")):
        lat, lon = _lat_lon_from_xy(record.get("x"), record.get("y"), transformer)
        clean = _clean_dict(record)
        clean.update({
            "synthetic_bus_id": record.get("electrical_node_id"),
            "bus_index": idx,
            "ukpn_region_id": record.get("secondary_area_id"),
            "bus_kind": record.get("bus_role") or record.get("node_type"),
            "nominal_voltage_kv": record.get("vn_kv"),
            "latitude": lat,
            "longitude": lon,
            "asset_attached_count": record.get("customer_count_proxy"),
            "confidence": 1.0,
        })
        rows.append(clean)
    return rows


def _dashboard_edges(edges: pd.DataFrame, transformer: Any) -> list[dict[str, Any]]:
    if edges.empty:
        return []
    rows = []
    for record in edges.to_dict(orient="records"):
        clean = _clean_dict(record)
        route = _geometry_to_route(record.get("geometry"), transformer)
        clean.update({
            "synthetic_cable_id": record.get("electrical_edge_id"),
            "from_synthetic_bus_id": record.get("from_node_id"),
            "to_synthetic_bus_id": record.get("to_node_id"),
            "ukpn_region_id": record.get("secondary_area_id"),
            "route_geometry_json": json.dumps(route, separators=(",", ":")),
            "thermal_rating_kva": record.get("max_i_ka"),
            "confidence": 1.0,
            "review_required": bool(record.get("review_required", False) or False),
        })
        rows.append(clean)
    return rows


def _dashboard_assets(service_terminals: pd.DataFrame, nodes: pd.DataFrame, transformer: Any) -> list[dict[str, Any]]:
    assets: list[dict[str, Any]] = []
    for record in service_terminals.to_dict(orient="records") if not service_terminals.empty else []:
        point = record.get("road_attachment_node")
        x, y = None, None
        if isinstance(point, str) and "," in point:
            try:
                values = json.loads(point) if point.strip().startswith("[") else [float(v.strip()) for v in point.strip("[]").split(",")]
                x, y = values[0], values[1]
            except Exception:
                pass
        x = x if x is not None else record.get("road_attachment_x")
        y = y if y is not None else record.get("road_attachment_y")
        lat, lon = _lat_lon_from_xy(x, y, transformer)
        assets.append({
            **_clean_dict(record),
            "synthetic_asset_placement_id": record.get("service_terminal_id"),
            "asset_id": record.get("service_terminal_id"),
            "asset_type": "service_terminal",
            "synthetic_bus_id": record.get("service_terminal_id"),
            "feeder_synthetic_bus_id": record.get("road_attachment_node"),
            "asset_pcc_synthetic_bus_id": record.get("service_terminal_id"),
            "simbench_node_id": record.get("service_terminal_id"),
            "service_edge_id": None,
            "latitude": lat,
            "longitude": lon,
            "assigned_kw": record.get("p_base_kw"),
            "placement_truth_status": record.get("terminal_position_caveat") or "representative_service_terminal",
            "confidence": 1.0,
        })
    if not nodes.empty:
        public = nodes[
            nodes.get("synthetic_ev", pd.Series(False, index=nodes.index)).fillna(False).astype(str).str.lower().isin({"true", "1", "yes"})
            | nodes.get("node_type", pd.Series("", index=nodes.index)).astype(str).str.contains("public_ev", case=False, na=False)
        ].copy()
        for record in public.to_dict(orient="records"):
            lat, lon = _lat_lon_from_xy(record.get("x"), record.get("y"), transformer)
            assets.append({
                **_clean_dict(record),
                "synthetic_asset_placement_id": record.get("electrical_node_id"),
                "asset_id": record.get("station_id") or record.get("electrical_node_id"),
                "asset_type": "public_ev_station",
                "synthetic_bus_id": record.get("electrical_node_id"),
                "feeder_synthetic_bus_id": record.get("electrical_node_id"),
                "asset_pcc_synthetic_bus_id": record.get("electrical_node_id"),
                "simbench_node_id": record.get("electrical_node_id"),
                "service_edge_id": None,
                "latitude": lat,
                "longitude": lon,
                "assigned_kw": record.get("p_ev_capacity_kw"),
                "placement_truth_status": record.get("truth_status"),
                "confidence": 1.0,
            })
    return assets


def _load_payload(injections: pd.DataFrame) -> dict[str, Any]:
    if injections.empty:
        return {"node_loads": [], "asset_loads": [], "asset_load_totals": [], "region_loads": [], "component_totals": []}
    safe = injections.copy()
    safe["p_kw"] = pd.to_numeric(safe.get("p_kw", 0), errors="coerce").fillna(0.0)
    safe["q_kvar"] = pd.to_numeric(safe.get("q_kvar", 0), errors="coerce").fillna(0.0)
    group_cols = ["secondary_area_id", "electrical_node_id", "injection_type"]
    node_loads = safe.groupby(group_cols, dropna=False).agg(
        peak_kw=("p_kw", "max"),
        mean_kw=("p_kw", "mean"),
        energy_kwh=("p_kw", lambda s: float(s.sum()) * 0.5),
        scenario_count=("scenario_id", "nunique"),
    ).reset_index()
    asset_totals = node_loads.rename(columns={"electrical_node_id": "asset_id", "injection_type": "asset_type"}).copy()
    return {
        "node_loads": _records(node_loads),
        "asset_loads": _records(safe.head(0)),
        "asset_load_totals": _records(asset_totals),
        "region_loads": _records(node_loads.groupby("secondary_area_id", dropna=False).agg(
            peak_load_kw=("peak_kw", "sum"),
            mean_load_kw=("mean_kw", "sum"),
            energy_kwh=("energy_kwh", "sum"),
        ).reset_index()),
        "component_totals": _records(safe.groupby("injection_type", dropna=False).agg(
            peak_kw=("p_kw", "max"),
            mean_kw=("p_kw", "mean"),
            energy_kwh=("p_kw", lambda s: float(s.sum()) * 0.5),
        ).reset_index()),
    }


def _scenario_index_records(labels: pd.DataFrame, region_key: str) -> list[dict[str, Any]]:
    rows = labels.copy()
    rows["region_key"] = region_key
    rows["ukpn_region_id"] = rows["secondary_area_id"]
    rows["stress_max"] = rows.get("stress_score")
    rows["max_loading_percent"] = rows[["max_line_loading_percent", "max_trafo_loading_percent"]].max(axis=1)
    rows["repair_status"] = "not_started"
    rows["qa_pass"] = ~(rows.get("density_hard", False).astype(bool) | rows.get("topology_hard", False).astype(bool))
    rows["label_valid"] = rows.get("label_valid_for_gnn", False)
    return _records(rows, SUMMARY_SCENARIO_FIELDS + [
        "ukpn_region_id",
        "stress_max",
        "max_loading_percent",
        "repair_status",
        "qa_pass",
        "label_valid",
    ])


def _scenario_load_payload(
    *,
    area_id: str,
    scenario_id: str,
    labels: pd.DataFrame,
    node_labels: pd.DataFrame,
    edge_labels: pd.DataFrame,
    per_step: pd.DataFrame,
    margins: pd.DataFrame,
    injections: pd.DataFrame,
    detail_level: str = "full",
) -> dict[str, Any]:
    label = labels[labels["scenario_id"].astype(str) == str(scenario_id)].copy()
    n = node_labels[node_labels["scenario_id"].astype(str) == str(scenario_id)].copy()
    e = edge_labels[edge_labels["scenario_id"].astype(str) == str(scenario_id)].copy()
    s = per_step[per_step["scenario_id"].astype(str) == str(scenario_id)].copy()
    m = margins[margins["scenario_id"].astype(str) == str(scenario_id)].copy()
    inj = injections[injections.get("scenario_id", pd.Series("", index=injections.index)).astype(str) == str(scenario_id)].copy() if not injections.empty else pd.DataFrame()
    if not inj.empty:
        inj["p_kw"] = pd.to_numeric(inj.get("p_kw", 0), errors="coerce").fillna(0.0)
        inj["q_kvar"] = pd.to_numeric(inj.get("q_kvar", 0), errors="coerce").fillna(0.0)
    inj_view_cols = [
        "secondary_area_id",
        "scenario_id",
        "time_index",
        "electrical_node_id",
        "injection_type",
        "p_kw",
        "q_kvar",
        "production_proxy",
        "stress_training",
        "synthetic_stress",
        "synthetic_ev_session",
        "profile_source",
        "base_profile_source",
        "ev_profile_source",
        "source_dataset",
        "ev_session_source_mix_json",
        "ev_session_use_case_mix_json",
        "ev_charger_current_mix_json",
        "power_factor",
    ]
    inj_view = pd.DataFrame()
    if not inj.empty:
        inj_view = inj[[col for col in inj_view_cols if col in inj.columns]].copy()
        if "electrical_node_id" in inj_view:
            inj_view["synthetic_bus_id"] = inj_view["electrical_node_id"]
    step_totals = pd.DataFrame()
    if not inj.empty:
        step_totals = inj.groupby("time_index", dropna=False).agg(
            active_power_kw=("p_kw", "sum"),
            reactive_power_kvar=("q_kvar", "sum"),
        ).reset_index().rename(columns={"time_index": "step"})
    if not step_totals.empty:
        step_totals["injected_mw"] = pd.to_numeric(step_totals["active_power_kw"], errors="coerce") / 1000.0
        step_totals["injected_mvar"] = pd.to_numeric(step_totals["reactive_power_kvar"], errors="coerce") / 1000.0
    injection_component_totals = pd.DataFrame()
    ev_session_replay = _ev_session_replay_payload(inj)
    if not inj.empty:
        injection_component_totals = inj.groupby(["time_index", "injection_type"], dropna=False).agg(
            active_power_kw=("p_kw", "sum"),
            reactive_power_kvar=("q_kvar", "sum"),
            row_count=("p_kw", "size"),
        ).reset_index().rename(columns={"time_index": "step"})
    bus_step = n.rename(columns={
        "time_index": "step",
        "node_id": "synthetic_bus_id",
        "base_p_kw": "p_load_mw",
        "base_q_kvar": "q_load_mvar",
    }).copy()
    if "total_p_kw" in bus_step:
        bus_step["p_load_mw"] = pd.to_numeric(bus_step["total_p_kw"], errors="coerce")
    if "total_q_kvar" in bus_step:
        bus_step["q_load_mvar"] = pd.to_numeric(bus_step["total_q_kvar"], errors="coerce")
    if "p_load_mw" in bus_step:
        bus_step["p_load_mw"] = pd.to_numeric(bus_step["p_load_mw"], errors="coerce") / 1000.0
    if "q_load_mvar" in bus_step:
        bus_step["q_load_mvar"] = pd.to_numeric(bus_step["q_load_mvar"], errors="coerce") / 1000.0
    bus_step_cols = [
        "step",
        "synthetic_bus_id",
        "bus_ref",
        "node_type",
        "feeder_id",
        "depth_to_root",
        "base_p_kw",
        "base_q_kvar",
        "ev_p_kw",
        "ev_q_kvar",
        "total_p_kw",
        "total_q_kvar",
        "p_load_mw",
        "q_load_mvar",
        "vm_pu",
        "va_degree",
        "voltage_low_violation",
        "voltage_high_violation",
        "pf_converged",
    ]
    bus_step = bus_step[[col for col in bus_step_cols if col in bus_step.columns]].copy()
    line_step = e.rename(columns={
        "time_index": "step",
        "edge_id": "synthetic_cable_id",
        "from_node_id": "from_synthetic_bus_id",
        "to_node_id": "to_synthetic_bus_id",
        "p_from_kw": "p_from_mw",
        "q_from_kvar": "q_from_mvar",
        "p_to_kw": "p_to_mw",
        "q_to_kvar": "q_to_mvar",
    }).copy()
    for col in ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"]:
        if col in line_step:
            line_step[col] = pd.to_numeric(line_step[col], errors="coerce") / 1000.0
    line_topology_index = pd.DataFrame()
    if not line_step.empty and "synthetic_cable_id" in line_step:
        line_topology_cols = [
            "synthetic_cable_id",
            "line_ref",
            "trafo_ref",
            "synthetic_transformer_link_id",
            "edge_type",
            "from_synthetic_bus_id",
            "to_synthetic_bus_id",
            "feeder_id",
            "length_km",
            "max_i_ka",
        ]
        line_topology_index = (
            line_step[[col for col in line_topology_cols if col in line_step.columns]]
            .drop_duplicates(subset=["synthetic_cable_id"])
            .copy()
        )
    line_step_cols = [
        "step",
        "synthetic_cable_id",
        "line_ref",
        "trafo_ref",
        "synthetic_transformer_link_id",
        "edge_type",
        "p_from_mw",
        "q_from_mvar",
        "loading_percent",
        "voltage_drop_pu",
        "thermal_violation",
        "pf_converged",
    ]
    line_step = line_step[[col for col in line_step_cols if col in line_step.columns]].copy()
    trafo_step = line_step[line_step.get("edge_type", pd.Series("", index=line_step.index)).astype(str).str.contains("transformer", case=False, na=False)].copy()
    metric_source = m if not m.empty else s
    metrics = metric_source.rename(columns={"time_index": "step"}).copy()
    metric_rows = _records(metrics)
    loading_series = [{
        "step": row.get("step"),
        "loading_percent": max(_num(row.get("max_line_loading_percent")), _num(row.get("max_trafo_loading_percent"))),
        "max_line_loading_percent": row.get("max_line_loading_percent"),
        "max_trafo_loading_percent": row.get("max_trafo_loading_percent"),
        "min_v_pu": row.get("min_v_pu", row.get("v_min_pu")),
    } for row in metric_rows]
    payload = {
        "scenario_id": scenario_id,
        "ukpn_region_id": area_id,
        "secondary_area_id": area_id,
        "scenario_summary": _records(label)[0] if not label.empty else {},
        "step_totals": _records(step_totals),
        "node_step_loads": [],
        "asset_step_loads": _records(inj_view.rename(columns={"time_index": "step", "electrical_node_id": "asset_id", "p_kw": "active_power_kw", "q_kvar": "reactive_power_kvar"})) if not inj_view.empty else [],
        "injection_component_totals": _records(injection_component_totals),
        "ev_session_replay": ev_session_replay,
        "bus_step_results": _records(bus_step),
        "line_step_results": _records(line_step),
        "trafo_step_results": _records(trafo_step),
        "line_topology_index": _records(line_topology_index),
        "metric_scopes": {
            "scenario_global": {
                "scenario_total_injection_series": _records(step_totals),
                "scenario_worst_loading_series": loading_series,
                "scenario_voltage_series": [{"step": row.get("step"), "min_v_pu": row.get("min_v_pu", row.get("v_min_pu"))} for row in metric_rows],
                "scenario_stress_score_series": [{"step": row.get("step"), "stress_score": row.get("stress_score")} for row in metric_rows],
                "scenario_headroom_series": [{"step": row.get("step"), "headroom_percent": row.get("margin_line")} for row in metric_rows],
                "critical_element_id": label.iloc[0].get("critical_element_id") if not label.empty else None,
                "critical_element_type": label.iloc[0].get("critical_element_type") if not label.empty else None,
                "critical_step": label.iloc[0].get("critical_time_index") if not label.empty else None,
            },
            "metadata": {
                "topology_source": "pylovo_backbone_uprn_simbench",
                "secondary_area_id": area_id,
                "scenario_family": label.iloc[0].get("scenario_family") if not label.empty else None,
                "phase4_snapshot_id": "pf_surrogate_v2_full6700_b50",
                "screening_label_not_operational_approval": True,
                "source_truth_caveat": "Representative UKPN/LPN anchored synthetic LV topology; not hidden UKPN cable truth.",
            },
        },
        "raw_tables": {
            "labels": _records(label),
            "per_step_summary": _records(s),
            "timeseries_margins": _records(m),
            "injection_timeseries": [],
            "injection_timeseries_rows": int(len(inj)),
            "injection_timeseries_served_as": "asset_step_loads plus ev_session_replay; repeated long session ID arrays are stored once in ev_session_replay.session_ids.",
            "note": "Full raw node and edge PF tables stay on disk; this API returns compact chart-ready PF rows and operator injection rows in asset_step_loads for stable dashboard interaction.",
        },
    }
    if detail_level == "base":
        step_values = []
        if not step_totals.empty and "step" in step_totals:
            step_values = pd.to_numeric(step_totals["step"], errors="coerce").dropna().astype(int).tolist()
        total_steps = (max(step_values) + 1) if step_values else 0
        if not total_steps:
            total_steps = len(step_values)
        chunk_sizes = {"injections": 4, "pf_buses": 1, "pf_edges": 1}
        payload["asset_step_loads"] = []
        payload["injection_component_totals"] = []
        payload["bus_step_results"] = []
        payload["line_step_results"] = []
        payload["trafo_step_results"] = []
        payload["line_topology_index"] = []
        if isinstance(payload.get("ev_session_replay"), dict):
            replay = dict(payload["ev_session_replay"])
            session_ids = replay.get("session_ids")
            if isinstance(session_ids, list) and len(session_ids) > 25:
                replay["session_ids_preview"] = session_ids[:25]
                replay["session_ids"] = []
                replay["session_ids_complete"] = False
                replay["complete_session_ids_served_as"] = "scenario-loads/{safe_scenario_id}/injections/0 ev_session_replay.session_ids"
            payload["ev_session_replay"] = replay
        payload["raw_tables"] = {
            "injection_timeseries_rows": payload["raw_tables"].get("injection_timeseries_rows", 0),
            "note": "Heavy selected-scenario rows are served by lazy detail endpoints: injections, pf-buses, and pf-edges.",
        }
        payload["detail_endpoints"] = {
            "injections": "scenario-loads/{safe_scenario_id}/injections",
            "pf_buses": "scenario-loads/{safe_scenario_id}/pf-buses",
            "pf_edges": "scenario-loads/{safe_scenario_id}/pf-edges",
        }
        payload["detail_chunking"] = {
            "total_steps": int(total_steps),
            "chunk_strategy": "time_index_pages",
            "why": "Operator detail rows are complete but served in time-step pages so the browser can inspect full all48 scenarios without one oversized JSON response.",
            "parts": {
                name: {
                    "steps_per_chunk": int(size),
                    "chunk_count": int(math.ceil(total_steps / size)) if total_steps else 0,
                }
                for name, size in chunk_sizes.items()
            },
        }
    return payload


def _operator_injection_rows(injections: pd.DataFrame) -> pd.DataFrame:
    if injections is None or injections.empty:
        return pd.DataFrame()
    safe = injections.copy()
    if "session_ids_json" in safe.columns:
        safe = safe.drop(columns=["session_ids_json"])
        safe["session_ids_ref"] = "ev_session_replay.session_ids"
    return safe


def _parse_jsonish(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _merge_count_json(frame: pd.DataFrame, column: str, *, mode: str = "max") -> dict[str, int]:
    if frame.empty or column not in frame.columns:
        return {}
    totals: Counter[str] = Counter()
    maximums: dict[str, int] = {}
    for value in frame[column].dropna().tolist():
        parsed = _parse_jsonish(value)
        if not isinstance(parsed, dict):
            continue
        for key, raw_count in parsed.items():
            try:
                count = int(float(raw_count))
            except (TypeError, ValueError):
                count = 0
            if mode == "sum":
                totals[str(key)] += count
            else:
                maximums[str(key)] = max(maximums.get(str(key), 0), count)
    return dict(totals if mode == "sum" else maximums)


def _ev_session_replay_payload(injections: pd.DataFrame) -> dict[str, Any]:
    if injections is None or injections.empty:
        return {
            "available": False,
            "row_count": 0,
            "session_id_count": 0,
            "session_ids": [],
            "source_mix": {},
            "use_case_mix": {},
            "charger_current_mix": {},
            "trace_scope": "no_injection_rows",
        }
    injection_type = injections.get("injection_type", pd.Series("", index=injections.index)).astype(str)
    synthetic_ev = injections.get("synthetic_ev_session", pd.Series(False, index=injections.index)).astype(str).str.lower().isin({"true", "1", "yes"})
    ev_rows = injections[injection_type.str.contains("ev", case=False, na=False) | synthetic_ev].copy()
    session_ids: set[str] = set()
    if "session_ids_json" in ev_rows.columns:
        for value in ev_rows["session_ids_json"].dropna().tolist():
            parsed = _parse_jsonish(value)
            if isinstance(parsed, list):
                session_ids.update(str(item) for item in parsed if str(item))
    step_totals = pd.DataFrame()
    if not ev_rows.empty:
        step_totals = ev_rows.groupby("time_index", dropna=False).agg(
            active_power_kw=("p_kw", "sum"),
            reactive_power_kvar=("q_kvar", "sum"),
            ev_injection_row_count=("p_kw", "size"),
        ).reset_index().rename(columns={"time_index": "step"})
    return {
        "available": not ev_rows.empty,
        "row_count": int(len(ev_rows)),
        "session_id_count": int(len(session_ids)),
        "session_ids": sorted(session_ids),
        "source_mix": _merge_count_json(ev_rows, "ev_session_source_mix_json"),
        "use_case_mix": _merge_count_json(ev_rows, "ev_session_use_case_mix_json"),
        "charger_current_mix": _merge_count_json(ev_rows, "ev_charger_current_mix_json"),
        "step_totals": _records(step_totals),
        "trace_scope": "selected_scenario_ev_replay_rows",
        "trace_caveat": "Session IDs are replay provenance for the electrical PCC injection. When a visual station has no direct injection row, the dashboard can show the area/PCC EV replay rather than claiming the station has no data.",
    }


def _area_detail_payload(**kwargs: Any) -> dict[str, Any]:
    detail_mode = kwargs["detail_mode"]
    labels = kwargs["labels"]
    payload = {
        "sources": {
            "solver_root": str(kwargs["solver_root"]),
            "topology_root": str(kwargs["topology_root"]),
            "scenario_root": str(kwargs["scenario_root"]),
        },
        "quality": _validation_payload(kwargs["topology"].get("topology_qa", pd.DataFrame()), kwargs["topology"].get("topology_candidates", pd.DataFrame()), kwargs["ladder"], labels),
        "table_counts": {
            "labels": len(labels),
            "pf_node_labels": len(kwargs["node_labels"]),
            "pf_edge_labels": len(kwargs["edge_labels"]),
            "per_step_summary": len(kwargs["per_step"]),
            "timeseries_margins": len(kwargs["margins"]),
            "boundary_ladder_summary": len(kwargs["ladder"]),
            **{f"topology.{name}": len(frame) for name, frame in kwargs["topology"].items()},
            **{f"scenario.{name}": len(frame) for name, frame in kwargs["scenarios"].items()},
        },
    }
    if detail_mode == "summary":
        return payload
    payload["tables"] = {
        "labels": _records(labels),
        "boundary_ladder_summary": _records(kwargs["ladder"]),
        "topology": {name: _records(frame) for name, frame in kwargs["topology"].items()},
        "scenario": {
            name: _records(frame if name != "injection_timeseries" else frame.head(0))
            for name, frame in kwargs["scenarios"].items()
        },
        "note": "Full per-scenario injection/node/edge PF rows live in scenario-loads/{scenario_id}.json to avoid loading the whole area into memory.",
    }
    return payload


def _validation_payload(topology_qa: pd.DataFrame, topology_candidates: pd.DataFrame, ladder: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any]:
    return {
        "topology_qa": _records(topology_qa),
        "topology_candidates": _records(topology_candidates),
        "boundary_ladder_summary": _records(ladder),
        "class_counts": labels["primary_class"].fillna("UNKNOWN").astype(str).value_counts().to_dict() if not labels.empty else {},
        "invalid_reason_counts": labels["invalid_reason"].fillna("").astype(str).replace("", "valid").value_counts().to_dict() if not labels.empty else {},
        "pf_converged_counts": labels["pf_converged"].fillna(False).astype(bool).value_counts().rename(index={True: "true", False: "false"}).to_dict() if "pf_converged" in labels else {},
        "label_valid_for_gnn_counts": labels["label_valid_for_gnn"].fillna(False).astype(bool).value_counts().rename(index={True: "true", False: "false"}).to_dict() if "label_valid_for_gnn" in labels else {},
    }


def _gnn_placeholder(labels: pd.DataFrame, node_labels: pd.DataFrame, edge_labels: pd.DataFrame) -> dict[str, Any]:
    return {
        "status": "training_pending",
        "labels": [{
            "scenario_count": int(labels["scenario_id"].nunique()) if not labels.empty else 0,
            "gnn_valid_label_count": int(labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if "label_valid_for_gnn" in labels else 0,
            "node_label_rows": int(len(node_labels)),
            "edge_label_rows": int(len(edge_labels)),
        }],
        "note": "Prediction overlays will be populated after Notebook 30 training exports model predictions.",
    }


def _build_summary(region_index: list[dict[str, Any]], scenario_index: list[dict[str, Any]], class_counts: Counter[str], family_counts: Counter[str], invalid_counts: Counter[str], worker_counts: Counter[str], totals: Counter[str]) -> dict[str, Any]:
    return {
        "title": "V3 Physical PF Operator Twin",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "readiness_tier": "live_generation_partial",
        "overall_status": "operator_dashboard_payload_ready_for_v3_physical_pf",
        "region_count": len(region_index),
        "area_count": len(region_index),
        "scenario_count": int(totals.get("labels", len(scenario_index))),
        "priority_scenario_count": len(scenario_index),
        "node_count": int(sum(row.get("node_count", 0) for row in region_index)),
        "cable_count": int(sum(row.get("cable_count", 0) for row in region_index)),
        "engineering_edge_count": int(sum(row.get("engineering_edge_count", 0) for row in region_index)),
        "asset_count": int(sum(row.get("asset_count", 0) for row in region_index)),
        "class_distribution": dict(class_counts),
        "scenario_family_distribution": dict(family_counts),
        "invalid_reason_distribution": dict(invalid_counts),
        "worker_distribution": dict(worker_counts),
        "totals": dict(totals),
        "truth_boundary": "Representative UKPN/LPN anchored synthetic LV digital twin; not exact hidden UKPN LV cable reconstruction.",
        "critical_mode_caveat": "V3 full48 roots expose all 48 solved time steps; critical roots, if loaded, are not full time-slice PF.",
        "source_truth_caveat": "Synthetic representative topology and scenario labels from completed V3 physical PF batches.",
    }


def _records(frame: pd.DataFrame | list[dict[str, Any]], fields: list[str] | None = None) -> list[dict[str, Any]]:
    if isinstance(frame, list):
        return [_clean_dict(row) for row in frame]
    if frame is None or frame.empty:
        return []
    safe = frame.copy()
    if fields is not None:
        for field in fields:
            if field not in safe.columns:
                safe[field] = None
        safe = safe[fields]
    return [_clean_dict(row) for row in safe.to_dict(orient="records")]


def _clean_dict(record: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _clean_value(value) for key, value in record.items()}


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(k): _clean_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean_value(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            listed = value.tolist()
            if isinstance(listed, list):
                return [_clean_value(v) for v in listed]
            value = listed
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def _write_json_gzip(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(_jsonable(payload), handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return _clean_value(value)


def _make_transformer() -> Any:
    if Transformer is None:
        return None
    return Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)


def _lat_lon_from_xy(x: Any, y: Any, transformer: Any) -> tuple[float | None, float | None]:
    try:
        xf, yf = float(x), float(y)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(xf) or not math.isfinite(yf):
        return None, None
    if transformer is None:
        return yf, xf
    lon, lat = transformer.transform(xf, yf)
    return float(lat), float(lon)


def _geometry_to_route(geometry: Any, transformer: Any) -> list[list[float]]:
    if geometry is None or wkb is None:
        return []
    try:
        geom = wkb.loads(geometry if isinstance(geometry, bytes) else bytes.fromhex(str(geometry)))
        coords = list(geom.coords)
    except Exception:
        return []
    points = []
    for x, y, *_ in coords:
        lat, lon = _lat_lon_from_xy(x, y, transformer)
        if lat is not None and lon is not None:
            points.append([lat, lon])
    return points


def _safe_key(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")[:160] or "unknown"


def _area_number(area_id: str) -> int | None:
    match = re.search(r"(\d+)$", str(area_id))
    return int(match.group(1)) if match else None


def _finite(value: Any) -> bool:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(parsed)


def _median(values: list[Any]) -> float | None:
    clean = sorted(float(v) for v in values if _finite(v))
    if not clean:
        return None
    return clean[len(clean) // 2]


def _safe_max(series: Any) -> float | None:
    if series is None:
        return None
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.max()) if not values.empty else None


def _safe_min(series: Any) -> float | None:
    if series is None:
        return None
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.min()) if not values.empty else None


def _region_label(labels: pd.DataFrame) -> str:
    if labels.empty:
        return "unknown"
    classes = set(labels["primary_class"].fillna("").astype(str))
    if "VIOLATION" in classes:
        return "violation_prone"
    if "NEAR" in classes:
        return "stress_prone"
    if "SAFE" in classes:
        return "mostly_safe"
    return "unknown"


def _mode(series: Any) -> Any:
    if series is None:
        return None
    try:
        clean = pd.Series(series).dropna().astype(str)
        return clean.mode().iloc[0] if not clean.empty else None
    except Exception:
        return None


def _num(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) else 0.0


if __name__ == "__main__":
    main()
