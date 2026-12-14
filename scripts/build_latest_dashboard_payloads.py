"""Build the dashboard payloads that the lazy Final Twin UI expects.

This replaces the stale phase-frontends export for day-to-day dashboard use:

* restores the latest solved V3 operator bundle from the local archive
* builds a lazy empirical-balanced topology bundle from the V3.6 worker inputs
* removes obsolete Phase 2/3/4 frontend payloads from dashboard/public/data
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pyproj import Transformer


SCENARIO_FAMILIES = [
    "production_current_public_ev_proxy",
    "production_daytime_destination",
    "production_evening_residential_public_mix",
    "production_fleet_depot",
    "production_high_adoption_ev",
    "production_low_public_private_ev",
    "production_medium_public_private_ev",
    "production_overnight_slow_charge",
    "boundary_near_thermal_1",
    "boundary_near_thermal_2",
    "boundary_near_voltage_evening",
    "boundary_violation_thermal_1",
    "boundary_violation_thermal_2",
    "rare_infeasible_probe",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_inside(path: Path, parent: Path) -> Path:
    resolved = path if path.is_absolute() else Path.cwd() / path
    resolved = resolved.absolute()
    resolved_parent = parent.resolve()
    resolved_text = str(resolved).casefold()
    parent_text = str(resolved_parent).casefold()
    parent_prefix = parent_text.rstrip("\\/") + os.sep
    if resolved_text != parent_text and not resolved_text.startswith(parent_prefix):
        raise RuntimeError(f"Refusing to write outside {resolved_parent}: {resolved}")
    return resolved


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(payload), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def write_json_gzip(path: Path, payload: Any) -> None:
    gzip_path = path.with_name(f"{path.name}.gz")
    gzip_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gzip_path, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(sanitize(payload), handle, separators=(",", ":"), allow_nan=False)


def sanitize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, bytes):
        return value.hex()
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return sanitize(value.tolist())
    if hasattr(value, "item"):
        return sanitize(value.item())
    if isinstance(value, dict):
        return {str(key): sanitize(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize(item) for item in value]
    if pd.isna(value):
        return None
    return str(value)


def safe_region_key(area_id: str) -> str:
    return str(area_id).replace(":", "_")


def safe_chunk_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(value or "unknown"))
    cleaned = cleaned.strip("_")[:160]
    return cleaned or "unknown"


def clean_stale_phase_payloads(public_data: Path) -> None:
    stale = ensure_inside(public_data / "phase-frontends", public_data)
    if stale.exists():
        shutil.rmtree(stale)
        print(f"Removed stale phase frontend payloads: {stale}")


def is_reparse_point(path: Path) -> bool:
    return bool(getattr(path.stat(), "st_file_attributes", 0) & 0x400)


def remove_generated_dir(path: Path) -> None:
    if not path.exists():
        return
    if path.is_symlink() or is_reparse_point(path):
        path.rmdir()
    else:
        shutil.rmtree(path)


def restore_solved_v3(public_data: Path, root: Path) -> None:
    archive = root / "archive" / "dashboard_data" / "final-twin-v3_20260523T000047Z"
    target = ensure_inside(public_data / "final-twin-v3", public_data)
    if not archive.exists():
        print(f"Warning: solved V3 archive unavailable: {archive}")
        return
    if (target / "manifest.json").exists() and (target / "summary.json").exists():
        print(f"Solved V3 payload already present: {target}")
        return
    if target.exists():
        remove_generated_dir(target)
    try:
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(target), str(archive)], check=True, capture_output=True, text=True)
        else:
            target.symlink_to(archive, target_is_directory=True)
        print(f"Linked solved V3 payload: {target} -> {archive}")
    except Exception as error:
        print(f"Warning: solved V3 junction failed ({error}); copying archive instead.")
        shutil.copytree(archive, target)
        print(f"Restored solved V3 payload: {archive} -> {target}")


def read_plan_rows(config_csv: Path) -> dict[str, dict[str, Any]]:
    by_area: dict[str, dict[str, Any]] = {}
    with config_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                area_ids = json.loads(row.get("area_ids_json") or "[]")
            except json.JSONDecodeError:
                area_ids = []
            for area_id in area_ids:
                by_area[str(area_id)] = row
    return by_area


def dataframe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [sanitize(row) for row in df.to_dict(orient="records")]


def make_lat_lon(transformer: Transformer, x: Any, y: Any) -> tuple[float | None, float | None]:
    try:
        x_value = float(x)
        y_value = float(y)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(x_value) or not math.isfinite(y_value):
        return None, None
    lon, lat = transformer.transform(x_value, y_value)
    if not math.isfinite(lat) or not math.isfinite(lon):
        return None, None
    return lat, lon


def route_from_endpoints(edge: dict[str, Any], node_lookup: dict[str, dict[str, Any]]) -> str:
    start = node_lookup.get(str(edge.get("from_node_id")))
    end = node_lookup.get(str(edge.get("to_node_id")))
    if not start or not end:
        return "[]"
    points = [
        [start.get("latitude"), start.get("longitude")],
        [end.get("latitude"), end.get("longitude")],
    ]
    points = [
        [float(lat), float(lon)]
        for lat, lon in points
        if lat is not None and lon is not None and math.isfinite(float(lat)) and math.isfinite(float(lon))
    ]
    return json.dumps(points, separators=(",", ":"))


def scenario_rows(area_id: str, region_key: str, plan: dict[str, Any], selection: dict[str, Any]) -> list[dict[str, Any]]:
    worker_id = plan.get("worker_id") or "unassigned"
    rows = []
    base_loading = selection.get("base_load_pct_of_transformer_rating")
    base_kw = selection.get("base_peak_kw")
    transformer_kva = selection.get("transformer_kva")
    for index, family in enumerate(SCENARIO_FAMILIES):
        scenario_id = f"pf_surrogate_v3_empirical_balanced::{region_key}::{family}"
        rows.append(
            {
                "graph_id": f"{scenario_id}__planned",
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "region_key": region_key,
                "scenario_family": family,
                "primary_class": "PLANNED",
                "overall_tier": "planned",
                "stress_score": None,
                "stress_max": None,
                "v_min_pu": None,
                "v_max_pu": None,
                "max_line_loading_percent": None,
                "max_trafo_loading_percent": base_loading,
                "max_loading_percent": base_loading,
                "critical_time_index": None,
                "pf_converged": None,
                "label_valid_for_gnn": False,
                "invalid_reason": "PF label outputs are not present in the local empirical-balanced package.",
                "production_proxy": family.startswith("production_"),
                "stress_training": True,
                "synthetic_stress": True,
                "boundary_target": family.startswith("boundary_"),
                "target_overall_tier": "PLANNED",
                "worker_id": worker_id,
                "shard_id": plan.get("snapshot_id"),
                "ukpn_region_id": area_id,
                "expected_pf_steps": int(float(plan.get("timesteps") or 48)),
                "expected_pf_runs": int(float(plan.get("expected_pf_runs") or 0)),
                "base_peak_kw": base_kw,
                "transformer_kva": transformer_kva,
                "repair_status": "not_started",
                "qa_pass": not bool(selection.get("topology_hard")),
                "label_valid": False,
                "safe_scenario_id": safe_chunk_name(scenario_id),
            }
        )
    return rows


def build_empirical_balanced(public_data: Path, root: Path) -> None:
    source = root / "kaggle_v3_physical_empirical_balanced_v2_all48_full4395"
    target = ensure_inside(public_data / "final-twin-v3-empirical-balanced", public_data)
    if not source.exists():
        print(f"Warning: empirical-balanced source unavailable: {source}")
        return
    if (target / "manifest.json").exists() and (target / "region_index.json").exists():
        print(f"Empirical-balanced payload already present: {target}")
        return

    if target.exists():
        remove_generated_dir(target)
    target.mkdir(parents=True, exist_ok=True)

    selection_path = source / "physical_smoke_area_selection_4395.parquet"
    config_csv = source / "configs" / "shards_v3_physical_empirical_balanced_v2_all48_full4395_88workers.csv"
    selection_df = pd.read_parquet(selection_path)
    selection_by_area = {str(row["secondary_area_id"]): row for row in dataframe_records(selection_df)}
    plans_by_area = read_plan_rows(config_csv)
    transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

    region_index: list[dict[str, Any]] = []
    scenario_index: list[dict[str, Any]] = []
    totals = {
        "nodes": 0,
        "edges": 0,
        "assets": 0,
        "transformers": 0,
        "service_terminals": 0,
        "load_buses": 0,
    }

    worker_dirs = sorted(path for path in (source / "worker_inputs").iterdir() if path.is_dir())
    generated_regions = 0
    generated_area_ids: set[str] = set()
    for worker_dir in worker_dirs:
        topology_dir = worker_dir / "topology"
        node_path = topology_dir / "electrical_nodes.parquet"
        edge_path = topology_dir / "electrical_edges.parquet"
        qa_path = topology_dir / "topology_qa.parquet"
        if not node_path.exists() or not edge_path.exists():
            continue

        nodes_df = pd.read_parquet(node_path)
        edges_df = pd.read_parquet(edge_path)
        qa_df = pd.read_parquet(qa_path) if qa_path.exists() else pd.DataFrame()
        qa_by_area = {
            str(row["secondary_area_id"]): row
            for row in dataframe_records(qa_df)
            if row.get("secondary_area_id")
        }

        for area_id, area_nodes_df in nodes_df.groupby("secondary_area_id", sort=False):
            area_id = str(area_id)
            if area_id in generated_area_ids or area_id not in selection_by_area:
                continue
            generated_area_ids.add(area_id)
            selection = selection_by_area.get(area_id, {})
            plan = plans_by_area.get(area_id, {"worker_id": worker_dir.name})
            region_key = safe_region_key(area_id)
            region_dir = target / "regions" / region_key
            region_dir.mkdir(parents=True, exist_ok=True)

            nodes = []
            for bus_index, row in enumerate(dataframe_records(area_nodes_df)):
                lat, lon = make_lat_lon(transformer, row.get("x"), row.get("y"))
                node = {
                    **row,
                    "synthetic_bus_id": row.get("electrical_node_id"),
                    "bus_index": bus_index,
                    "ukpn_region_id": area_id,
                    "bus_kind": row.get("bus_role") or row.get("node_type"),
                    "nominal_voltage_kv": row.get("vn_kv"),
                    "latitude": lat,
                    "longitude": lon,
                    "asset_attached_count": 1 if row.get("station_id") or float(row.get("p_ev_capacity_kw") or 0) > 0 else 0,
                    "confidence": 1.0,
                }
                nodes.append(node)
            node_lookup = {str(node["synthetic_bus_id"]): node for node in nodes}

            area_edges_df = edges_df[edges_df["secondary_area_id"].astype(str) == area_id]
            edges = []
            for row in dataframe_records(area_edges_df):
                length_km = float(row.get("length_km") or 0)
                edge = {
                    **row,
                    "synthetic_cable_id": row.get("electrical_edge_id"),
                    "from_synthetic_bus_id": row.get("from_node_id"),
                    "to_synthetic_bus_id": row.get("to_node_id"),
                    "ukpn_region_id": area_id,
                    "route_geometry_json": route_from_endpoints(row, node_lookup),
                    "r_total_ohm": (float(row.get("r_ohm_per_km") or 0) * length_km) if length_km else None,
                    "x_total_ohm": (float(row.get("x_ohm_per_km") or 0) * length_km) if length_km else None,
                    "thermal_rating_kva": row.get("max_i_ka"),
                    "confidence": 1.0,
                    "review_required": bool(selection.get("visual_hard") or selection.get("density_hard") or selection.get("topology_hard")),
                }
                edges.append(edge)
            cables = [edge for edge in edges if str(edge.get("edge_type")) != "transformer_link"]

            assets = []
            transformers = []
            for node in nodes:
                bus_role = str(node.get("bus_kind") or "").lower()
                if "transformer" in bus_role or str(node.get("node_type") or "").lower() == "transformer":
                    transformers.append(
                        {
                            "transformer_id": node.get("synthetic_bus_id"),
                            "synthetic_bus_id": node.get("synthetic_bus_id"),
                            "ukpn_region_id": area_id,
                            "latitude": node.get("latitude"),
                            "longitude": node.get("longitude"),
                            "rated_kva": selection.get("transformer_kva") or selection.get("onan_kva_total"),
                            "truth_status": node.get("truth_status"),
                        }
                    )
                if node.get("station_id") or float(node.get("p_ev_capacity_kw") or 0) > 0:
                    asset_type = "public_ev_station" if node.get("station_id") else "service_terminal"
                    assets.append(
                        {
                            **node,
                            "synthetic_asset_placement_id": node.get("synthetic_bus_id"),
                            "asset_id": node.get("station_id") or node.get("synthetic_bus_id"),
                            "asset_type": asset_type,
                            "feeder_synthetic_bus_id": node.get("synthetic_bus_id"),
                            "asset_pcc_synthetic_bus_id": node.get("synthetic_bus_id"),
                            "simbench_node_id": node.get("synthetic_bus_id"),
                            "assigned_kw": node.get("p_ev_capacity_kw"),
                            "placement_truth_status": node.get("truth_status"),
                        }
                    )

            local_scenarios = scenario_rows(area_id, region_key, plan, selection)
            scenario_index.extend(local_scenarios)
            loads = {
                "node_loads": [
                    {
                        "synthetic_bus_id": node.get("synthetic_bus_id"),
                        "active_power_kw": node.get("p_base_kw"),
                        "reactive_power_kvar": node.get("q_base_kvar"),
                    }
                    for node in nodes
                    if float(node.get("p_base_kw") or 0) or float(node.get("q_base_kvar") or 0)
                ],
                "asset_loads": [],
                "asset_load_totals": [
                    {
                        "asset_id": asset.get("asset_id"),
                        "synthetic_bus_id": asset.get("synthetic_bus_id"),
                        "peak_kw": asset.get("assigned_kw"),
                        "mean_kw": None,
                    }
                    for asset in assets
                ],
                "region_loads": [
                    {
                        "ukpn_region_id": area_id,
                        "base_peak_kw": selection.get("base_peak_kw"),
                        "base_mean_kw": selection.get("base_mean_kw"),
                        "daily_energy_kwh": selection.get("daily_energy_kwh"),
                        "transformer_kva": selection.get("transformer_kva"),
                    }
                ],
                "component_totals": {},
                "note": "Empirical-balanced package contains planned topology inputs; solved PF time-series labels are not local.",
            }

            qa_row = qa_by_area.get(area_id, {})
            validation = {
                "qa_pass": not bool(selection.get("topology_hard")),
                "visual_hard": selection.get("visual_hard"),
                "density_hard": selection.get("density_hard"),
                "topology_hard": selection.get("topology_hard"),
                "topology_qa": qa_row,
                "label_outputs_available": False,
                "claim_boundary": plan.get("pf_claim_boundary"),
            }
            area_detail = {
                "region_key": region_key,
                "ukpn_region_id": area_id,
                "metadata": {
                    "worker_id": plan.get("worker_id") or worker_dir.name,
                    "pool": plan.get("pool"),
                    "wave": plan.get("wave"),
                    "snapshot_id": plan.get("snapshot_id"),
                    "scenario_suite": plan.get("scenario_suite"),
                    "scenario_family_mode": plan.get("scenario_family_mode"),
                    "class_balance_mode": plan.get("class_balance_mode"),
                    "label_outputs_available": False,
                },
                "selection": selection,
                "validation": validation,
                "table_counts": {
                    "electrical_nodes": len(nodes),
                    "electrical_edges": len(edges),
                    "assets": len(assets),
                    "scenarios": len(local_scenarios),
                },
                "tables": {
                    "topology": {
                        "electrical_nodes": nodes[:250],
                        "electrical_edges": edges[:250],
                        "topology_qa": [qa_row] if qa_row else [],
                    }
                },
                "limitations": [
                    "This bundle is generated from V3 empirical-balanced topology worker inputs.",
                    "PF labels and 48-step solved time-series were not present locally, so scenario details are planned stubs.",
                    "Region chunks are static lazy JSON; scenario loads can be replaced by API-backed solved chunks later.",
                ],
            }
            scenario_bundle = {
                "scenarios": {
                    scenario["safe_scenario_id"]: {
                        "scenario_id": scenario["scenario_id"],
                        "ukpn_region_id": area_id,
                        "scenario_summary": scenario,
                        "detail_status": "planned_only_no_pf_labels_local",
                        "step_totals": [],
                        "asset_step_loads": [],
                        "bus_step_results": [],
                        "line_step_results": [],
                        "trafo_step_results": [],
                        "raw_tables": {},
                    }
                    for scenario in local_scenarios
                }
            }

            write_json_gzip(region_dir / "nodes.json", nodes)
            write_json_gzip(region_dir / "edges.json", edges)
            write_json_gzip(region_dir / "cables.json", cables)
            write_json_gzip(region_dir / "assets.json", assets)
            write_json_gzip(region_dir / "loads.json", loads)
            write_json_gzip(region_dir / "transformers.json", transformers)
            write_json_gzip(region_dir / "scenarios.json", local_scenarios)
            write_json_gzip(region_dir / "validation.json", validation)
            write_json_gzip(region_dir / "gnn.json", {"status": "not_available_in_topology_input_bundle"})
            write_json_gzip(region_dir / "area-detail.json", area_detail)
            write_json_gzip(region_dir / "scenario-loads" / "all.json", scenario_bundle)

            lat_values = [node.get("latitude") for node in nodes if node.get("latitude") is not None]
            lon_values = [node.get("longitude") for node in nodes if node.get("longitude") is not None]
            region_index.append(
                {
                    "region_key": region_key,
                    "ukpn_region_id": area_id,
                    "secondary_area_id": area_id,
                    "secondary_site_id": selection.get("secondary_site_id"),
                    "latitude": sum(lat_values) / len(lat_values) if lat_values else None,
                    "longitude": sum(lon_values) / len(lon_values) if lon_values else None,
                    "scenario_count": len(local_scenarios),
                    "node_count": len(nodes),
                    "edge_count": len(edges),
                    "cable_count": len(cables),
                    "asset_count": len(assets),
                    "public_station_count": sum(1 for asset in assets if asset.get("asset_type") == "public_ev_station"),
                    "depot_count": 0,
                    "transformer_count": len(transformers),
                    "service_terminal_count": selection.get("service_terminal_count"),
                    "load_bus_count": selection.get("load_bus_count"),
                    "base_peak_kw": selection.get("base_peak_kw"),
                    "transformer_kva": selection.get("transformer_kva"),
                    "utilisation_band": selection.get("utilisation_band"),
                    "class_balance_mode": plan.get("class_balance_mode"),
                    "worker_id": plan.get("worker_id") or worker_dir.name,
                    "truth_status": "representative_v3_empirical_balanced_topology_inputs",
                }
            )

            totals["nodes"] += len(nodes)
            totals["edges"] += len(edges)
            totals["assets"] += len(assets)
            totals["transformers"] += len(transformers)
            totals["service_terminals"] += int(float(selection.get("service_terminal_count") or 0))
            totals["load_buses"] += int(float(selection.get("load_bus_count") or 0))
            generated_regions += 1
            if generated_regions % 250 == 0:
                print(f"Generated empirical-balanced regions: {generated_regions}")

    region_index.sort(key=lambda row: str(row.get("ukpn_region_id") or ""))
    scenario_index.sort(key=lambda row: (str(row.get("ukpn_region_id") or ""), str(row.get("scenario_family") or "")))
    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest = {
        "payload_version": "pf_surrogate_v3_empirical_balanced_topology_lazy_v1",
        "generated_at_utc": generated_at,
        "bundle_key": "empirical-balanced",
        "source_root": str(source),
        "source_selection": str(selection_path),
        "source_config": str(config_csv),
        "region_chunk_pattern": "/data/final-twin-v3-empirical-balanced/regions/{region_key}/{chunk}.json",
        "scenario_load_chunk_pattern": "/data/final-twin-v3-empirical-balanced/regions/{region_key}/scenario-loads/all.json",
        "lazy_loading": {
            "startup_files": ["manifest.json", "summary.json", "region_index.json", "scenario_index.json"],
            "region_files": ["nodes.json", "edges.json", "cables.json", "assets.json", "loads.json", "transformers.json", "scenarios.json", "validation.json", "gnn.json"],
            "detail_files": ["area-detail.json", "scenario-loads/all.json"],
        },
        "truth_status": "V3 empirical-balanced topology inputs; local solved PF labels not present.",
    }
    with config_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        expected_pf_runs = sum(int(float(row.get("expected_pf_runs") or 0)) for row in csv.DictReader(handle))
    summary = {
        "title": "V3 Empirical-Balanced Operator Twin",
        "readiness_tier": "topology_payload_ready_labels_not_local",
        "region_count": len(region_index),
        "area_count": len(region_index),
        "scenario_count": len(scenario_index),
        "expected_pf_runs": expected_pf_runs,
        "scenario_family_count": len(SCENARIO_FAMILIES),
        "node_count": totals["nodes"],
        "edge_count": totals["edges"],
        "cable_count": totals["edges"],
        "asset_count": totals["assets"],
        "transformer_count": totals["transformers"],
        "class_distribution": {"PLANNED": len(scenario_index)},
        "topology_source": "kaggle_v3_physical_empirical_balanced_v2_all48_full4395",
        "source_truth_caveat": "Topology is representative V3 empirical-balanced worker input. Solved PF labels/time-series are expected campaign outputs but are not present in this local package.",
        "api_backed_heavy_rows": False,
        "static_lazy_region_chunks": True,
    }

    write_json(target / "manifest.json", manifest)
    write_json(target / "summary.json", summary)
    write_json(target / "region_index.json", region_index)
    write_json(target / "scenario_index.json", scenario_index)
    print(f"Generated empirical-balanced payload: {target} ({len(region_index)} regions)")


def main() -> None:
    root = repo_root()
    public_data = ensure_inside(root / "dashboard" / "public" / "data", root / "dashboard" / "public")
    public_data.mkdir(parents=True, exist_ok=True)
    clean_stale_phase_payloads(public_data)
    restore_solved_v3(public_data, root)
    build_empirical_balanced(public_data, root)


if __name__ == "__main__":
    main()
