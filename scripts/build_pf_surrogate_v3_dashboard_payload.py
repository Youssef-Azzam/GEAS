"""Build the active V3 physical PF dashboard payload.

This script is intentionally V3-only. It discovers downloaded V3 physical PF
solver roots, writes a de-duplicated area-to-root policy, archives/removes the
old active dashboard payload, and delegates the chunked dashboard build to the
shared lazy payload builder.
"""

from __future__ import annotations

import argparse
import json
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

from scripts.build_pf_surrogate_v2_dashboard_payload import (  # noqa: E402
    _area_detail_payload,
    _area_number,
    _build_summary,
    _dashboard_assets,
    _dashboard_edges,
    _dashboard_nodes,
    _finite,
    _load_scenario_tables,
    _load_topology_tables,
    _make_transformer,
    _median,
    _region_label,
    _safe_key,
    _safe_max,
    _safe_min,
    _scenario_index_records,
    _slice_tables,
    _validation_payload,
    _write_json,
    _write_json_gzip,
)


DATA_LAKE_ROOT = PROJECT_ROOT / "data" / "digital_twin_outputs"
INTAKE_ROOT = DATA_LAKE_ROOT / "hf_downloads" / "intake_registry"
DEFAULT_POLICY = INTAKE_ROOT / "dashboard_v3_latest_area_source_policy.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "dashboard" / "public" / "data" / "final-twin-v3"
DEFAULT_REPORT = DATA_LAKE_ROOT / "reports" / "dashboard_v3_payload_build_report.json"
DEFAULT_DOC = PROJECT_ROOT / "docs" / "obsidian" / "smart_grid_ev_load_integration_rebuild" / "30_V3_Dashboard_Data_Contract.md"

REQUIRED_SOLVER_FILES = {
    "labels.parquet",
    "pf_node_labels.parquet",
    "pf_edge_labels.parquet",
    "per_step_summary.parquet",
    "timeseries_margins.parquet",
    "boundary_ladder_summary.parquet",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-lake-root", type=Path, default=DATA_LAKE_ROOT)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--doc-path", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--max-areas", type=int, default=None)
    parser.add_argument("--archive-existing", action="store_true", default=True)
    parser.add_argument("--no-archive-existing", action="store_false", dest="archive_existing")
    parser.add_argument("--full-static-details", action="store_true")
    parser.add_argument(
        "--legacy-full-builder",
        action="store_true",
        help="Use the slower legacy builder that materializes node/edge label summaries during payload build.",
    )
    parser.add_argument("--include-smoke", action="store_true", help="Include V3 smoke/canary roots. Off by default for final dashboard.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy, inventory = build_v3_policy(
        data_lake_root=args.data_lake_root,
        policy_path=args.policy,
        include_smoke=args.include_smoke,
    )
    if args.legacy_full_builder:
        from scripts.build_pf_surrogate_v2_dashboard_payload import build_payload

        report = build_payload(
            policy_path=args.policy,
            output_root=args.output_root,
            report_path=args.report_path,
            max_areas=args.max_areas,
            archive_existing=args.archive_existing,
            detail_mode="full",
            api_backed=not args.full_static_details,
            include_all_labels=True,
        )
    else:
        report = build_fast_v3_static_payload(
            policy_path=args.policy,
            output_root=args.output_root,
            report_path=args.report_path,
            max_areas=args.max_areas,
            archive_existing=args.archive_existing,
        )
    full_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_path": str(args.policy),
        "output_root": str(args.output_root),
        "policy_rows": int(len(policy)),
        "policy_area_count": int(policy["secondary_area_id"].nunique()) if not policy.empty else 0,
        "inventory": inventory,
        "payload_report": report,
        "active_dashboard_base": "/data/final-twin-v3",
        "label_visibility_policy": "all_v3_solver_rows_exposed",
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(full_report, indent=2, default=str), encoding="utf-8")
    write_dashboard_doc(args.doc_path, full_report)
    print(json.dumps(full_report, indent=2, default=str))


def build_v3_policy(*, data_lake_root: Path, policy_path: Path, include_smoke: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    roots = discover_v3_solver_roots(data_lake_root, include_smoke=include_smoke)
    rows: list[dict[str, Any]] = []
    inventory_counter: Counter[str] = Counter()
    class_counter: Counter[str] = Counter()
    mode_counter: Counter[str] = Counter()
    root_errors: list[dict[str, str]] = []

    for root in roots:
        campaign = campaign_for_root(root)
        priority = campaign_priority(campaign, root)
        try:
            labels = pd.read_parquet(
                root / "labels.parquet",
                columns=["secondary_area_id", "scenario_id", "primary_class", "pf_mode_used", "worker_id", "area_offset"],
            )
        except Exception as exc:
            root_errors.append({"root": str(root), "error": repr(exc)})
            continue
        inventory_counter[campaign] += int(labels["secondary_area_id"].astype(str).nunique())
        class_counter.update(labels["primary_class"].fillna("UNKNOWN").astype(str))
        mode_counter.update(labels["pf_mode_used"].fillna("unknown").astype(str))
        for area_id, area_frame in labels.groupby(labels["secondary_area_id"].astype(str), dropna=False):
            rows.append(
                {
                    "secondary_area_id": str(area_id),
                    "keep_root": str(root.resolve()),
                    "keep_root_name": root.name,
                    "keep_priority": priority,
                    "campaign": campaign,
                    "worker_id": _first(area_frame.get("worker_id")),
                    "area_offset": _first(area_frame.get("area_offset")),
                    "actual_area_count": int(labels["secondary_area_id"].astype(str).nunique()),
                    "scenario_count": int(area_frame["scenario_id"].nunique()) if "scenario_id" in area_frame else int(len(area_frame)),
                    "label_rows": int(len(area_frame)),
                    "class_counts_json": json.dumps(area_frame["primary_class"].fillna("UNKNOWN").astype(str).value_counts().to_dict(), sort_keys=True),
                    "pf_mode_counts_json": json.dumps(area_frame["pf_mode_used"].fillna("unknown").astype(str).value_counts().to_dict(), sort_keys=True),
                    "candidate_count": 1,
                    "candidate_roots": root.name,
                    "dedupe_policy": "prefer latest V3 boundary-heavy recovery, then V3 remaining all48, then legacy V3 all48; exclude V2 and smoke by default",
                }
            )

    raw = pd.DataFrame(rows)
    if raw.empty:
        raise RuntimeError(f"No V3 dashboard roots found under {data_lake_root}")
    raw["location_priority"] = raw["keep_root"].map(location_priority)
    raw["tie_breaker"] = raw["keep_root_name"].map(root_sort_key)
    chosen = (
        raw.sort_values(["secondary_area_id", "keep_priority", "location_priority", "tie_breaker"])
        .drop_duplicates("secondary_area_id", keep="first")
        .drop(columns=["location_priority", "tie_breaker"])
        .reset_index(drop=True)
    )
    candidate_counts = raw.groupby("secondary_area_id").size().rename("candidate_count_actual")
    candidate_roots = raw.groupby("secondary_area_id")["keep_root_name"].apply(lambda s: "|".join(sorted(set(map(str, s))))).rename("candidate_roots_actual")
    chosen = chosen.merge(candidate_counts, on="secondary_area_id", how="left").merge(candidate_roots, on="secondary_area_id", how="left")
    chosen["candidate_count"] = chosen["candidate_count_actual"].fillna(chosen["candidate_count"]).astype(int)
    chosen["candidate_roots"] = chosen["candidate_roots_actual"].fillna(chosen["candidate_roots"])
    chosen = chosen.drop(columns=["candidate_count_actual", "candidate_roots_actual"])

    policy_path.parent.mkdir(parents=True, exist_ok=True)
    chosen.to_csv(policy_path, index=False)
    chosen.to_parquet(policy_path.with_suffix(".parquet"), index=False)
    policy_path.with_suffix(".json").write_text(json.dumps(chosen.to_dict("records"), indent=2, default=str), encoding="utf-8")

    inventory = {
        "discovered_solver_roots": len(roots),
        "raw_area_root_pairs": int(len(raw)),
        "deduped_area_count": int(chosen["secondary_area_id"].nunique()),
        "chosen_campaign_counts": chosen["campaign"].value_counts().to_dict(),
        "observed_campaign_area_mentions": dict(inventory_counter),
        "raw_class_distribution": dict(class_counter),
        "raw_pf_mode_distribution": dict(mode_counter),
        "root_errors": root_errors,
    }
    return chosen, inventory


def build_fast_v3_static_payload(
    *,
    policy_path: Path,
    output_root: Path,
    report_path: Path,
    max_areas: int | None = None,
    archive_existing: bool = True,
) -> dict[str, Any]:
    """Write V3 startup/region chunks without duplicating heavy PF rows.

    Heavy all48 node/edge/time-step tables remain in parquet and are served by
    `scripts/serve_pf_surrogate_dashboard.py` when the operator clicks an area
    or scenario. This keeps all data accessible while making the public payload
    small and buildable.
    """
    policy = pd.read_csv(policy_path)
    if max_areas is not None:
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
    worker_counts: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    errors: list[dict[str, Any]] = []
    root_items = sorted(root_to_areas.items())

    for root_index, (root_text, area_ids) in enumerate(root_items, start=1):
        solver_root = Path(root_text)
        if root_index == 1 or root_index % 25 == 0 or root_index == len(root_items):
            print(
                f"[v3_dashboard_fast] root {root_index}/{len(root_items)} areas={len(area_ids)} {solver_root.name}",
                flush=True,
            )
        try:
            labels = pd.read_parquet(solver_root / "labels.parquet")
            labels = labels[labels["secondary_area_id"].astype(str).isin(area_ids)].copy()
            ladder = pd.read_parquet(solver_root / "boundary_ladder_summary.parquet")
            ladder = ladder[ladder["secondary_area_id"].astype(str).isin(area_ids)].copy()
            topology_root = _matching_v3_topology_root(solver_root)
            scenario_root = _matching_v3_scenario_root(solver_root)
            topology_tables = _load_topology_tables(topology_root, area_ids)
            scenario_tables = _load_scenario_tables(scenario_root, area_ids, include_injections=False)

            for area_id in area_ids:
                area_labels = labels[labels["secondary_area_id"].astype(str) == area_id].copy()
                if area_labels.empty:
                    continue
                area_ladder = ladder[ladder["secondary_area_id"].astype(str) == area_id].copy()
                area_topology = _slice_tables(topology_tables, area_id)
                area_scenarios = _slice_tables(scenario_tables, area_id)
                region_key = _safe_key(area_id)
                region_dir = regions_root / region_key
                scenario_dir = region_dir / "scenario-loads"
                scenario_dir.mkdir(parents=True, exist_ok=True)

                topo_nodes = area_topology.get("electrical_nodes", pd.DataFrame()).copy()
                topo_edges = area_topology.get("electrical_edges", pd.DataFrame()).copy()
                service_terminals = area_topology.get("service_terminals", pd.DataFrame()).copy()
                topology_qa = area_topology.get("topology_qa", pd.DataFrame()).copy()
                topology_candidates = area_topology.get("topology_candidates", pd.DataFrame()).copy()

                nodes = _dashboard_nodes(topo_nodes, transformer)
                edges = _dashboard_edges(topo_edges, transformer)
                cables = [row for row in edges if str(row.get("edge_type", "")).lower() != "transformer_link"]
                transformers = [row for row in edges if str(row.get("edge_type", "")).lower() == "transformer_link"]
                assets = _dashboard_assets(service_terminals, topo_nodes, transformer)
                scenario_records = _scenario_index_records(area_labels, region_key)
                priority_records = sorted(
                    scenario_records,
                    key=lambda row: (float(row.get("stress_max") or 0.0), float(row.get("max_loading_percent") or 0.0)),
                    reverse=True,
                )[:1]
                validation = _validation_payload(topology_qa, topology_candidates, area_ladder, area_labels)

                _write_json(region_dir / "nodes.json", nodes)
                _write_json(region_dir / "edges.json", edges)
                _write_json(region_dir / "cables.json", cables)
                _write_json(region_dir / "assets.json", assets)
                _write_json(region_dir / "loads.json", {
                    "node_loads": [],
                    "asset_loads": [],
                    "asset_load_totals": [],
                    "region_loads": [],
                    "component_totals": [],
                    "note": "Full injection series load on demand from the local PF API.",
                })
                _write_json(region_dir / "transformers.json", transformers)
                _write_json(region_dir / "scenarios.json", scenario_records)
                _write_json(region_dir / "validation.json", validation)
                _write_json(region_dir / "gnn.json", {
                    "status": "training_or_prediction_overlay_pending",
                    "labels": [{
                        "scenario_count": int(area_labels["scenario_id"].nunique()),
                        "gnn_valid_label_count": int(area_labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if "label_valid_for_gnn" in area_labels else 0,
                        "node_label_rows": "api_backed",
                        "edge_label_rows": "api_backed",
                    }],
                    "note": "PF labels are available from parquet API; GNN prediction overlays are separate.",
                })
                _write_json(
                    scenario_dir / "README.json",
                    {
                        "secondary_area_id": area_id,
                        "scenario_count": int(area_labels["scenario_id"].nunique()),
                        "mode": "api_backed",
                        "endpoint_pattern": f"/api/pf-surrogate/areas/{region_key}/scenario-loads/{{safe_scenario_id}}",
                        "note": "All48 PF node/edge/time-step rows are served from canonical parquet on demand.",
                    },
                )
                _write_json_gzip(
                    region_dir / "area-detail.json.gz",
                    _area_detail_payload(
                        solver_root=solver_root,
                        topology_root=topology_root,
                        scenario_root=scenario_root,
                        labels=area_labels,
                        node_labels=pd.DataFrame(),
                        edge_labels=pd.DataFrame(),
                        per_step=pd.DataFrame(),
                        margins=pd.DataFrame(),
                        ladder=area_ladder,
                        topology=area_topology,
                        scenarios=area_scenarios,
                        detail_mode="full",
                    ),
                )

                latitudes = [row.get("latitude") for row in nodes if _finite(row.get("latitude"))]
                longitudes = [row.get("longitude") for row in nodes if _finite(row.get("longitude"))]
                class_count = area_labels["primary_class"].fillna("UNKNOWN").astype(str).value_counts().to_dict()
                invalid_counts = area_labels["invalid_reason"].fillna("").astype(str).replace("", "valid").value_counts().to_dict()
                region_index.append({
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
                    "scenario_count": int(area_labels["scenario_id"].nunique()),
                    "valid_scenario_count": int(area_labels["label_valid_for_gnn"].fillna(False).astype(bool).sum()) if "label_valid_for_gnn" in area_labels else 0,
                    "violation_count": int((area_labels["primary_class"].astype(str) == "VIOLATION").sum()),
                    "near_count": int((area_labels["primary_class"].astype(str) == "NEAR").sum()),
                    "safe_count": int((area_labels["primary_class"].astype(str) == "SAFE").sum()),
                    "infeasible_count": int((area_labels["primary_class"].astype(str) == "INFEASIBLE").sum()),
                    "worst_stress": _safe_max(area_labels.get("stress_score")),
                    "min_voltage_pu": _safe_min(area_labels.get("v_min_pu")),
                    "max_line_loading_percent": _safe_max(area_labels.get("max_line_loading_percent")),
                    "max_trafo_loading_percent": _safe_max(area_labels.get("max_trafo_loading_percent")),
                    "label_class": _region_label(area_labels),
                    "class_counts": class_count,
                    "invalid_reason_counts": invalid_counts,
                    "chunk_base_path": f"regions/{region_key}",
                    "truth_status": "representative_synthetic_not_hidden_ukpn_cable_truth",
                    "route_truth_status": "representative_road_routed_not_observed_cable_truth",
                    "dashboard_detail_mode": "api_backed_all48_pf_rows",
                })
                scenario_index.extend(priority_records)
                class_counts.update(area_labels["primary_class"].fillna("UNKNOWN").astype(str))
                scenario_family_counts.update(area_labels["scenario_family"].fillna("unknown").astype(str))
                invalid_reason_counts.update(area_labels["invalid_reason"].fillna("").astype(str).replace("", "valid"))
                if "worker_id" in area_labels:
                    worker_counts.update(area_labels["worker_id"].fillna("unknown").astype(str))
                totals.update({
                    "areas": 1,
                    "labels": len(area_labels),
                    "topology_nodes": len(topo_nodes),
                    "topology_edges": len(topo_edges),
                })
        except Exception as exc:
            errors.append({"root": str(solver_root), "error": repr(exc)})

    region_index = sorted(region_index, key=lambda row: (row.get("area_numeric_id") or 0))
    scenario_index = sorted(
        scenario_index,
        key=lambda row: (str(row.get("secondary_area_id", "")), -float(row.get("stress_score") or 0.0)),
    )
    summary = _build_summary(region_index, scenario_index, class_counts, scenario_family_counts, invalid_reason_counts, worker_counts, totals)
    summary.update({
        "title": "V3 Physical PF Operator Twin",
        "overall_status": "operator_dashboard_payload_ready_for_v3_physical_pf",
        "readiness_tier": "v3_physical_all48_partial_campaign",
        "api_backed_heavy_rows": True,
    })
    manifest = {
        "payload_version": "pf_surrogate_v3_operator_lazy_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_policy": str(policy_path),
        "startup_files": ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"],
        "region_chunk_files": ["nodes.json", "edges.json", "cables.json", "assets.json", "loads.json", "transformers.json", "scenarios.json", "validation.json", "gnn.json"],
        "scenario_load_chunk_pattern": "API-backed: /api/pf-surrogate/areas/{region_key}/scenario-loads/{safe_scenario_id}",
        "label_visibility_policy": "all_v3_solver_rows",
        "pf_time_slice_status": "full48 where pf_mode_used=full48; sampled roots remain sampled.",
        "truth_status": "representative_ukpn_lpn_v3_physical_pf_not_hidden_cable_truth",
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
        "totals": dict(totals),
        "label_visibility_policy": "all_v3_solver_rows",
        "heavy_rows_policy": "served_on_demand_from_parquet_api",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def discover_v3_solver_roots(data_lake_root: Path, *, include_smoke: bool = False) -> list[Path]:
    roots: list[Path] = []
    for root in data_lake_root.glob("**/solver/snapshot=pf_surrogate_v3*"):
        if not root.is_dir():
            continue
        if not all((root / name).exists() for name in REQUIRED_SOLVER_FILES):
            continue
        text = str(root).lower()
        if not include_smoke and ("smoke" in text or "canary" in text):
            continue
        if _matching_v3_scenario_root(root).exists() and _matching_v3_topology_root(root).exists():
            roots.append(root)
    return sorted(set(roots), key=lambda p: str(p).lower())


def _matching_v3_scenario_root(solver_root: Path) -> Path:
    return solver_root.parent.parent / "scenario_factory" / solver_root.name


def _matching_v3_topology_root(solver_root: Path) -> Path:
    return solver_root.parent.parent / "topology" / "phase3_9" / solver_root.name


def campaign_for_root(root: Path) -> str:
    text = str(root).lower()
    if "remaining510" in text or "boundary_heavy" in text or "rv3" in text:
        return "v3_remaining510_boundary_heavy_recovery_all48"
    if "remaining3446" in text:
        return "v3_remaining3446_pdf_status_all48"
    if "eligible4395" in text:
        return "v3_eligible4395_legacy_all48_or_sampled6"
    if "smoke" in text:
        return "v3_smoke"
    return "v3_other"


def campaign_priority(campaign: str, root: Path) -> int:
    if campaign == "v3_remaining510_boundary_heavy_recovery_all48":
        return 0
    if campaign == "v3_remaining3446_pdf_status_all48":
        return 10
    if campaign == "v3_eligible4395_legacy_all48_or_sampled6":
        return 20 if "all48" in str(root).lower() else 30
    if campaign == "v3_smoke":
        return 90
    return 50


def location_priority(root_text: str) -> int:
    text = str(root_text).replace("\\", "/").lower()
    if "/data/digital_twin_outputs/v3/" in text:
        return 0
    if "/data/digital_twin_outputs/hf_downloads/" in text:
        return 1
    if "/data/digital_twin_outputs/reports/" in text:
        return 5
    return 9


def root_sort_key(name: str) -> str:
    return re.sub(r"\d+", lambda m: m.group(0).zfill(8), str(name).lower())


def _first(series: pd.Series | None) -> Any:
    if series is None or series.empty:
        return None
    values = series.dropna()
    return values.iloc[0] if not values.empty else None


def write_dashboard_doc(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# V3 Dashboard Data Contract",
        "",
        "This dashboard payload is V3-only. Old V2 training/dashboard payloads are not used by the active React loader.",
        "",
        "## Active Paths",
        "",
        f"- Public dashboard base: `{report['active_dashboard_base']}`",
        f"- Policy CSV: `{report['policy_path']}`",
        f"- Output root: `{report['output_root']}`",
        "",
        "## Coverage",
        "",
        f"- Deduped V3 areas: `{report['policy_area_count']}`",
        f"- Policy rows: `{report['policy_rows']}`",
        f"- Solver labels exposed: `{report['payload_report'].get('scenario_count')}`",
        f"- Region chunks written: `{report['payload_report'].get('area_count')}`",
        "",
        "## Class Distribution",
        "",
        "```json",
        json.dumps(report["payload_report"].get("class_counts", {}), indent=2, default=str),
        "```",
        "",
        "## Operator Data Rule",
        "",
        "The dashboard exposes all V3 solver labels. It does not apply the Notebook 30 training-only clean-label filter. Invalid or non-training rows remain visible with `label_valid_for_gnn`, `invalid_reason`, PF convergence, stress, voltage, line loading, transformer loading, and source caveats.",
        "",
        "## Lazy Loading",
        "",
        "Startup JSON contains compact region/scenario indexes. Full node/edge/time-step PF rows are fetched from the local API in `scripts/serve_pf_surrogate_dashboard.py` when an operator selects an area and scenario.",
        "",
        "## Claim Boundary",
        "",
        "V3 `full48` roots expose all 48 solved PF steps for their scenarios. This is still a representative UKPN/LPN synthetic LV digital twin, not hidden UKPN underground LV cable truth. OPF proxy data is separate and is not claimed unless OPF proxy tables exist.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
